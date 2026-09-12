"""
Pipeline video YOLO/SAHI + SAM3 con export strutturato per SII.

Correzioni principali rispetto alla versione allegata:
1. Il modello YOLO/SAHI viene costruito una sola volta.
2. La propagazione SAM3 usa `propagation_direction="both"` e
   `start_frame_idx=anchor_idx`, come previsto dall'API.
3. Gli `out_obj_ids` nativi di SAM3 vengono conservati come identità locali.
4. Gli ID locali vengono riconciliati fra finestre in ID globali.
5. Ogni frame viene esportato in JSONL, comprese le finestre senza detection.
6. Le maschere PNG, i poligoni e i quadrilateri sono salvati per il compositing.
7. VideoCapture, VideoWriter, file temporanei e sessioni SAM3 sono sempre chiusi.
8. Le finestre SAM3 non attraversano i cambi netti d'inquadratura.
9. Le maschere con piu componenti vengono divise in pannelli indipendenti.
10. I quadrilateri degeneri e le componenti frammentarie vengono scartati.
11. Gli ID dei pannelli vengono riconciliati senza attraversare gli hard cut.
12. surface_track_id mantiene stabile il contenuto fra componenti e occlusioni.
13. L'anchor viene preferito nella parte centrale di ogni inquadratura.
14. Un secondo anchor anticipato recupera automaticamente i prefissi vuoti.
15. Le strutture tipo porta e le maschere troppo estese rispetto ai box YOLO
    vengono escluse prima della propagazione e dell'export.
16. Il prefix recovery prova anchor e prompt alternativi quando il primo
    tentativo produce soltanto maschere scartate dal filtro anti-porta.

La pipeline SII deve usare il video originale insieme a:
  - video_info.json
  - detections.jsonl
  - masks/*.png

Il video annotated_video.mp4 è soltanto una preview.
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from tqdm import tqdm

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import (
    build_sam3_image_model,
    build_sam3_video_predictor,
)


# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------

YOLO_MODEL_PATH = (
    "/content/drive/MyDrive/ProgettoDL/risultati_yolov11mseg/"
    "esperimento_seg11_datasetunificato/weights/best.pt"
)
INPUT_VIDEO_PATH = "/content/video_inferenza.mp4"
OUTPUT_ROOT = "/content/dl_output"

OUTPUT_VIDEO_PATH = str(Path(OUTPUT_ROOT) / "annotated_video.mp4")
JSONL_PATH = str(Path(OUTPUT_ROOT) / "detections.jsonl")
VIDEO_INFO_PATH = str(Path(OUTPUT_ROOT) / "video_info.json")
MASK_DIR = str(Path(OUTPUT_ROOT) / "masks")

YOLO_BOX_CONF_BASE = 0.40
YOLO_SAHI_CONF = 0.10
SAHI_SLICE_SIZE = 640
SAHI_OVERLAP_RATIO = 0.25

SAM3_IMAGE_CONFIDENCE = 0.30
SAM3_MAX_SIDE = 768

WINDOW_SIZE = 60
ANCHOR_SAMPLE_STEP = 5
ANCHOR_CENTRAL_FRACTION = 0.70
ANCHOR_COUNT_TOLERANCE = 1
PREFIX_RECOVERY_MIN_EMPTY_FRAMES = 10
PREFIX_RECOVERY_SAMPLE_STEP = 5
PREFIX_RECOVERY_MIN_COVERAGE_RATIO = 0.90
PREFIX_RECOVERY_SUFFIX_TOLERANCE_FRAMES = 5
PREFIX_RECOVERY_MAX_ANCHOR_ATTEMPTS = 4
PREFIX_RECOVERY_MAX_PROMPT_ATTEMPTS = 3
SMALL_BOX_AREA_THRESH = 0.02
CROP_PAD_FACTOR = 0.30
MAX_PROMPT_ATTEMPTS = 3

SAVE_MASKS = True
CLEAN_OUTPUT_MASKS = True

# Le finestre vengono interrotte sui cambi netti d'inquadratura. Questo evita
# di scegliere come anchor un frame appartenente alla ripresa successiva e di
# propagare SAM3 oltre un hard cut.
SHOT_CUT_HIST_THRESHOLD = 0.55
SHOT_CUT_PIXEL_THRESHOLD = 0.12
SHOT_CUT_STRONG_PIXEL_THRESHOLD = 0.32

# Qualita minima delle singole componenti connesse. Una maschera SAM3 puo
# contenere piu pannelli o piu tratti visibili dello stesso pannello: vengono
# esportati separatamente per ottenere bbox, poligoni e quad coerenti.
COMPONENT_MIN_AREA_FRACTION = 0.0003
COMPONENT_MIN_PARENT_AREA_RATIO = 0.03
COMPONENT_MIN_ASPECT_RATIO = 1.50
COMPONENT_MIN_BBOX_FILL = 0.12
COMPONENT_MAX_AREA_FRACTION = 0.20
MAX_COMPONENTS_PER_SAM_OBJECT = 12
COMPONENT_TRACK_MAX_GAP_FRAMES = 10
COMPONENT_TRACK_MIN_IOU = 0.10
COMPONENT_TRACK_MIN_VERTICAL_OVERLAP = 0.35
COMPONENT_TRACK_MAX_CENTER_DISTANCE = 0.75
COMPONENT_TRACK_MIN_SIZE_RATIO = 0.25

# Filtro anti-porta. Una porta da calcio segmentata insieme alla rete forma
# tipicamente una componente grande, alta, abbastanza piena e poco allungata.
# Le soglie sono espresse in frazioni del frame e restano quindi valide anche
# quando il controllo viene eseguito alla risoluzione interna di SAM3.
GOAL_LIKE_MIN_HEIGHT_FRACTION = 0.14
GOAL_LIKE_MIN_WIDTH_FRACTION = 0.12
GOAL_LIKE_MAX_ASPECT_RATIO = 2.00
GOAL_LIKE_MIN_BBOX_FILL = 0.35
GOAL_LIKE_MIN_AREA_FRACTION = 0.01

# Soppressione di componenti duplicate prodotte da oggetti SAM3 differenti.
DUPLICATE_MASK_IOU = 0.70
DUPLICATE_MASK_CONTAINMENT = 0.85

# Validita del quadrilatero destinato alla futura omografia.
QUAD_MIN_AREA_PIXELS = 100.0
QUAD_MIN_SIDE_PIXELS = 3.0

# Filtri anti-HUD / anti-grafica televisiva.
# Una maschera interamente contenuta nel 18% superiore del frame viene
# considerata una probabile scoreboard, logo del broadcaster o overlay TV.
HUD_TOP_FRACTION = 0.18

# Un oggetto SAM3 è autorizzato a essere propagato soltanto se, nell'anchor
# frame, coincide sufficientemente con almeno una detection YOLO.
ANCHOR_MIN_MASK_COVERAGE = 0.25
ANCHOR_MIN_MASK_BOX_IOU = 0.10
ANCHOR_MIN_UNION_BOX_COVERAGE = 0.40
ANCHOR_BOX_PAD_FRACTION = 0.10

# Riconciliazione degli ID tra due finestre consecutive.
GLOBAL_ID_MIN_IOU = 0.35
GLOBAL_ID_MAX_GAP_FRAMES = 5
SURFACE_GLOBAL_ID_MIN_IOU = 0.20
SURFACE_GLOBAL_ID_MAX_GAP_FRAMES = 15

STADIUM_AD_PROMPTS = [
    value.strip()
    for value in """
advertising board
stadium ad hoarding
sponsor billboard
commercial advertising panel
pitch-side advertising panel
advertising hoarding
sponsor panel
advertisement board
ad board
sponsor board
perimeter sponsor hoarding along the field
sideline advertising boards
advertising banners behind the goal
stadium boundary wall with advertisements
field perimeter sponsor signs
pitch perimeter advertising board
touchline advertising hoarding
goal line advertising board
byline sponsor board
behind the goal sponsor hoarding
corner flag advertising panel
pitch boundary advertising fence
along the pitch advertising wall
football field side advertising board
pitch edge sponsor display
long rectangular advertising banner
continuous flat boundary ad board
long horizontal sponsor signs
low rectangular perimeter wall
flat horizontal rectangular panel with logo
wide low banner at pitch level
thin horizontal strip with sponsor name
elongated rectangular sign along the grass
narrow horizontal hoarding at ground level
low flat panel running along the pitch
bright LED advertising screen
digital LED perimeter board
electronic glowing billboard
scrolling digital ad display
animated LED sponsor board
electronic perimeter display screen
digital rotating advertisement panel
glowing electronic sideline screen
LED ribbon board along the pitch
high brightness digital signage panel
backlit sponsor display board
static printed advertising banner
printed vinyl sponsor hoarding
non-digital flat advertising board
solid color sponsor panel with text
white board with sponsor logo
colored rectangular printed advertisement
brand advertisement along the touchline
company name on stadium hoarding
product advertisement on football field fence
branding panel next to the playing field
football stadium perimeter advertising
soccer match sideline sponsor board
premier league advertising hoarding
champions league pitch-side sponsor panel
football ground commercial display
stadium pitch surroundings advertisement
professional football match ad board
live football game sponsor signage
match day advertising hoarding in stadium
grass-level sponsor board at football game
stadium inner perimeter commercial panel
football club sponsor display fence
rectangular sign at the edge of football pitch
advertising strip running along football field
low wall with sponsor branding at stadium
""".splitlines()
    if value.strip()
]


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def inference_autocast(device: str):
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def free_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def clip_box(
    box_xyxy: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    x1, y1, x2, y2 = np.asarray(box_xyxy, dtype=float)
    return np.array(
        [
            np.clip(x1, 0, width),
            np.clip(y1, 0, height),
            np.clip(x2, 0, width),
            np.clip(y2, 0, height),
        ],
        dtype=np.float32,
    )


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = np.asarray(box_a, dtype=float)
    bx1, by1, bx2, by2 = np.asarray(box_b, dtype=float)
    inter_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_width * inter_height
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def component_box_match_score(
    box_a: np.ndarray,
    box_b: np.ndarray,
    minimum_iou: float = COMPONENT_TRACK_MIN_IOU,
) -> float:
    """
    Similarità robusta fra componenti prima/dopo una breve occlusione.

    L'IoU resta il criterio principale. Quando l'oggetto si e spostato e
    l'IoU diventa nullo, sono ammessi soltanto box allineati verticalmente,
    vicini e con dimensioni compatibili.
    """
    box_a = np.asarray(box_a, dtype=np.float32)
    box_b = np.asarray(box_b, dtype=np.float32)
    iou = box_iou(box_a, box_b)
    if iou >= minimum_iou:
        return 1.0 + iou

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    width_a = max(1.0, float(ax2 - ax1))
    height_a = max(1.0, float(ay2 - ay1))
    width_b = max(1.0, float(bx2 - bx1))
    height_b = max(1.0, float(by2 - by1))

    vertical_intersection = max(
        0.0,
        min(float(ay2), float(by2)) - max(float(ay1), float(by1)),
    )
    vertical_overlap = vertical_intersection / min(
        height_a,
        height_b,
    )
    center_a = np.array(
        [(ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0],
        dtype=np.float32,
    )
    center_b = np.array(
        [(bx1 + bx2) / 2.0, (by1 + by2) / 2.0],
        dtype=np.float32,
    )
    normalization = max(
        1.0,
        float(np.hypot(max(width_a, width_b), max(height_a, height_b))),
    )
    normalized_center_distance = float(
        np.linalg.norm(center_a - center_b) / normalization
    )
    area_a = width_a * height_a
    area_b = width_b * height_b
    size_ratio = min(area_a, area_b) / max(area_a, area_b)

    if (
        vertical_overlap < COMPONENT_TRACK_MIN_VERTICAL_OVERLAP
        or normalized_center_distance
        > COMPONENT_TRACK_MAX_CENTER_DISTANCE
        or size_ratio < COMPONENT_TRACK_MIN_SIZE_RATIO
    ):
        return 0.0

    distance_score = 1.0 - (
        normalized_center_distance
        / COMPONENT_TRACK_MAX_CENTER_DISTANCE
    )
    return float(
        0.45 * vertical_overlap
        + 0.35 * distance_score
        + 0.20 * size_ratio
    )


def mask_box_iou(mask: np.ndarray, box_xyxy: np.ndarray) -> float:
    height, width = mask.shape
    x1, y1, x2, y2 = clip_box(
        box_xyxy,
        height,
        width,
    ).astype(int)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    box_mask = np.zeros_like(mask, dtype=bool)
    box_mask[y1:y2, x1:x2] = True
    intersection = np.logical_and(mask, box_mask).sum()
    union = np.logical_or(mask, box_mask).sum()
    return float(intersection / union) if union > 0 else 0.0


def resize_image(
    image_bgr: np.ndarray,
    max_side: int = SAM3_MAX_SIDE,
) -> tuple[np.ndarray, float]:
    height, width = image_bgr.shape[:2]
    long_side = max(height, width)
    if long_side <= max_side:
        return image_bgr, 1.0
    scale = max_side / long_side
    resized = cv2.resize(
        image_bgr,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def scene_cut_scores(
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
) -> tuple[float, float]:
    """
    Restituisce distanza fra istogrammi HSV e differenza media dei pixel.

    Le immagini sono ridotte prima del confronto: il controllo e leggero e
    non dipende dalla risoluzione del video.
    """
    target_size = (160, 90)
    previous_small = cv2.resize(
        previous_bgr,
        target_size,
        interpolation=cv2.INTER_AREA,
    )
    current_small = cv2.resize(
        current_bgr,
        target_size,
        interpolation=cv2.INTER_AREA,
    )

    previous_hsv = cv2.cvtColor(previous_small, cv2.COLOR_BGR2HSV)
    current_hsv = cv2.cvtColor(current_small, cv2.COLOR_BGR2HSV)
    previous_hist = cv2.calcHist(
        [previous_hsv],
        [0, 1],
        None,
        [32, 32],
        [0, 180, 0, 256],
    )
    current_hist = cv2.calcHist(
        [current_hsv],
        [0, 1],
        None,
        [32, 32],
        [0, 180, 0, 256],
    )
    cv2.normalize(previous_hist, previous_hist)
    cv2.normalize(current_hist, current_hist)
    histogram_distance = float(
        cv2.compareHist(
            previous_hist,
            current_hist,
            cv2.HISTCMP_BHATTACHARYYA,
        )
    )

    previous_gray = cv2.cvtColor(previous_small, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current_small, cv2.COLOR_BGR2GRAY)
    previous_gray = cv2.GaussianBlur(previous_gray, (5, 5), 0)
    current_gray = cv2.GaussianBlur(current_gray, (5, 5), 0)
    pixel_difference = float(
        cv2.absdiff(previous_gray, current_gray).mean() / 255.0
    )
    return histogram_distance, pixel_difference


def is_hard_scene_cut(
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
) -> bool:
    histogram_distance, pixel_difference = scene_cut_scores(
        previous_bgr,
        current_bgr,
    )
    return bool(
        pixel_difference >= SHOT_CUT_STRONG_PIXEL_THRESHOLD
        or (
            histogram_distance >= SHOT_CUT_HIST_THRESHOLD
            and pixel_difference >= SHOT_CUT_PIXEL_THRESHOLD
        )
    )


def read_scene_aligned_window(
    capture: cv2.VideoCapture,
    pending_frame: np.ndarray | None,
    previous_frame: np.ndarray | None,
) -> tuple[
    list[np.ndarray],
    np.ndarray | None,
    bool,
    bool,
]:
    """
    Legge al massimo WINDOW_SIZE frame senza attraversare un hard cut.

    Restituisce:
      frames, frame_in_attesa, video_finito, nuova_inquadratura.
    """
    starts_new_shot = pending_frame is not None

    if pending_frame is not None:
        first_frame = pending_frame
        pending_frame = None
    else:
        read_ok, first_frame = capture.read()
        if not read_ok:
            return [], None, True, False
        if previous_frame is not None:
            starts_new_shot = is_hard_scene_cut(
                previous_frame,
                first_frame,
            )

    frames = [first_frame]
    video_finished = False

    while len(frames) < WINDOW_SIZE:
        read_ok, next_frame = capture.read()
        if not read_ok:
            video_finished = True
            break
        if is_hard_scene_cut(frames[-1], next_frame):
            pending_frame = next_frame
            break
        frames.append(next_frame)

    return (
        frames,
        pending_frame,
        video_finished,
        starts_new_shot,
    )


def smooth_mask_contour(
    mask: np.ndarray,
    epsilon_frac: float = 0.002,
) -> np.ndarray:
    mask_u8 = mask.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )
    contours, _ = cv2.findContours(
        mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    smoothed = np.zeros_like(mask_u8)
    for contour in contours:
        epsilon = epsilon_frac * cv2.arcLength(contour, closed=True)
        approximation = cv2.approxPolyDP(
            contour,
            epsilon,
            closed=True,
        )
        cv2.fillPoly(smoothed, [approximation], 255)
    return smoothed > 127


def is_adboard_shape(
    mask: np.ndarray,
    min_aspect: float = 2.5,
    min_area_frac: float = 0.0005,
    max_area_frac: float = 0.30,
) -> bool:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return False
    image_height, image_width = mask.shape
    object_width = xs.max() - xs.min() + 1
    object_height = ys.max() - ys.min() + 1
    if object_height <= 0:
        return False
    aspect = object_width / object_height
    area_fraction = float(mask.sum() / (image_height * image_width))
    effective_min_aspect = (
        min_aspect if area_fraction > 0.005 else 1.8
    )
    return (
        aspect >= effective_min_aspect
        and min_area_frac <= area_fraction <= max_area_frac
    )


def mask_bbox(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return np.array(
        [
            xs.min(),
            ys.min(),
            xs.max() + 1,
            ys.max() + 1,
        ],
        dtype=np.float32,
    )


def is_goal_like_component_geometry(
    width: int,
    height: int,
    area: int,
    frame_height: int,
    frame_width: int,
) -> bool:
    """
    Riconosce la geometria tipica di una porta/rete presa come unica superficie.

    Il controllo richiede contemporaneamente altezza, larghezza, area,
    riempimento e aspect ratio compatibili con il falso positivo osservato.
    I pannelli perimetrali, piu bassi e allungati, non soddisfano questa
    combinazione.
    """
    if (
        width <= 0
        or height <= 0
        or frame_height <= 0
        or frame_width <= 0
    ):
        return False

    frame_area = frame_height * frame_width
    aspect_ratio = width / height
    bbox_fill = area / (width * height)
    return (
        height / frame_height >= GOAL_LIKE_MIN_HEIGHT_FRACTION
        and width / frame_width >= GOAL_LIKE_MIN_WIDTH_FRACTION
        and aspect_ratio <= GOAL_LIKE_MAX_ASPECT_RATIO
        and bbox_fill >= GOAL_LIKE_MIN_BBOX_FILL
        and area / frame_area >= GOAL_LIKE_MIN_AREA_FRACTION
    )


def split_adboard_components(
    mask: np.ndarray,
) -> list[np.ndarray]:
    """
    Divide una maschera SAM3 nelle componenti utilizzabili per il compositing.

    Piccoli frammenti, scritte isolate e componenti quasi vuote vengono
    eliminate. L'ordinamento da sinistra a destra rende il risultato
    deterministico; la stabilita temporale e poi affidata al component tracker.
    """
    binary = np.ascontiguousarray(mask.astype(np.uint8))
    frame_height, frame_width = binary.shape
    frame_area = frame_height * frame_width
    parent_area = int(binary.sum())
    if parent_area == 0:
        return []

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    minimum_area = max(
        1,
        int(round(frame_area * COMPONENT_MIN_AREA_FRACTION)),
        int(round(parent_area * COMPONENT_MIN_PARENT_AREA_RATIO)),
    )

    candidates: list[tuple[int, np.ndarray]] = []
    for component_label in range(1, component_count):
        x = int(stats[component_label, cv2.CC_STAT_LEFT])
        y = int(stats[component_label, cv2.CC_STAT_TOP])
        width = int(stats[component_label, cv2.CC_STAT_WIDTH])
        height = int(stats[component_label, cv2.CC_STAT_HEIGHT])
        area = int(stats[component_label, cv2.CC_STAT_AREA])
        if area < minimum_area or width <= 0 or height <= 0:
            continue

        area_fraction = area / frame_area
        aspect_ratio = width / height
        bbox_fill = area / (width * height)
        if not (
            COMPONENT_MIN_AREA_FRACTION
            <= area_fraction
            <= COMPONENT_MAX_AREA_FRACTION
        ):
            continue
        if aspect_ratio < COMPONENT_MIN_ASPECT_RATIO:
            continue
        if bbox_fill < COMPONENT_MIN_BBOX_FILL:
            continue
        if is_goal_like_component_geometry(
            width,
            height,
            area,
            frame_height,
            frame_width,
        ):
            continue

        component_mask = labels == component_label
        if is_broadcast_overlay(component_mask):
            continue
        candidates.append((x, component_mask))

    candidates.sort(key=lambda item: item[0])
    if len(candidates) > MAX_COMPONENTS_PER_SAM_OBJECT:
        candidates = sorted(
            candidates,
            key=lambda item: int(item[1].sum()),
            reverse=True,
        )[:MAX_COMPONENTS_PER_SAM_OBJECT]
        candidates.sort(key=lambda item: item[0])
    return [component for _, component in candidates]


def mask_overlap_metrics(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[float, float]:
    intersection = int(np.logical_and(mask_a, mask_b).sum())
    if intersection == 0:
        return 0.0, 0.0
    area_a = int(mask_a.sum())
    area_b = int(mask_b.sum())
    union = area_a + area_b - intersection
    iou = intersection / union if union > 0 else 0.0
    containment = intersection / min(area_a, area_b)
    return float(iou), float(containment)


def is_broadcast_overlay(
    mask: np.ndarray,
    top_fraction: float = HUD_TOP_FRACTION,
) -> bool:
    """
    Riconosce scorebug, loghi del broadcaster e altre grafiche televisive
    interamente contenute nella fascia superiore del frame.

    Il controllo usa il bordo inferiore della maschera, non il centroide:
    un vero pannello che comincia in alto ma si estende verso il campo non
    viene eliminato.
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return False
    frame_height = mask.shape[0]
    mask_bottom = int(ys.max()) + 1
    return mask_bottom <= int(round(frame_height * top_fraction))


def mask_coverage_by_box(
    mask: np.ndarray,
    box_xyxy: np.ndarray,
) -> float:
    """
    Frazione dei pixel della maschera contenuta nel box.

    È più permissiva dell'IoU per pannelli molto lunghi o per box YOLO
    leggermente più piccoli della maschera SAM3.
    """
    mask_area = int(mask.sum())
    if mask_area == 0:
        return 0.0
    height, width = mask.shape
    x1, y1, x2, y2 = clip_box(
        box_xyxy,
        height,
        width,
    ).astype(int)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = int(mask[y1:y2, x1:x2].sum())
    return float(intersection / mask_area)


def mask_coverage_by_box_union(
    mask: np.ndarray,
    boxes_xyxy: np.ndarray,
    pad_fraction: float = ANCHOR_BOX_PAD_FRACTION,
) -> float:
    """
    Frazione della maschera coperta dall'unione dei box YOLO espansi.

    L'unione non penalizza un pannello lungo rilevato da YOLO come piu box
    adiacenti, ma impedisce di autorizzare una grande superficie soltanto
    perche contiene un piccolo tratto pubblicitario.
    """
    mask_area = int(mask.sum())
    if mask_area == 0 or len(boxes_xyxy) == 0:
        return 0.0

    height, width = mask.shape
    box_union = np.zeros((height, width), dtype=bool)
    for box_xyxy in boxes_xyxy:
        x1, y1, x2, y2 = np.asarray(box_xyxy, dtype=np.float32)
        box_width = max(0.0, float(x2 - x1))
        box_height = max(0.0, float(y2 - y1))
        padded_box = np.array(
            [
                x1 - box_width * pad_fraction,
                y1 - box_height * pad_fraction,
                x2 + box_width * pad_fraction,
                y2 + box_height * pad_fraction,
            ],
            dtype=np.float32,
        )
        px1, py1, px2, py2 = clip_box(
            padded_box,
            height,
            width,
        ).astype(int)
        if px2 > px1 and py2 > py1:
            box_union[py1:py2, px1:px2] = True

    intersection = int(np.logical_and(mask, box_union).sum())
    return float(intersection / mask_area)


def order_quad(points: np.ndarray) -> np.ndarray:
    """
    Ordina quattro punti come TL, TR, BR, BL senza duplicarli.

    Il classico metodo somma/differenza può selezionare due volte lo stesso
    vertice nei rettangoli molto sottili e ruotati. L'ordinamento angolare
    conserva invece sempre tutti i quattro punti.
    """
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if len(np.unique(np.round(points, 4), axis=0)) != 4:
        raise ValueError("Il quadrilatero contiene vertici duplicati.")

    center = points.mean(axis=0)
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0],
    )
    ordered = points[np.argsort(angles)]

    # In coordinate immagine TL->TR->BR->BL ha area orientata positiva.
    start_index = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start_index, axis=0)
    signed_area = 0.5 * float(
        np.sum(
            ordered[:, 0] * np.roll(ordered[:, 1], -1)
            - np.roll(ordered[:, 0], -1) * ordered[:, 1]
        )
    )
    if signed_area < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered


def quad_area(quad: np.ndarray | list[list[float]]) -> float:
    points = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if len(points) != 4:
        return 0.0
    return abs(
        0.5
        * float(
            np.sum(
                points[:, 0] * np.roll(points[:, 1], -1)
                - np.roll(points[:, 0], -1) * points[:, 1]
            )
        )
    )


def is_valid_quad(
    quad: np.ndarray | list[list[float]],
) -> bool:
    points = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if len(points) != 4:
        return False
    if not np.isfinite(points).all():
        return False
    if len(np.unique(np.round(points, 2), axis=0)) != 4:
        return False
    side_lengths = np.linalg.norm(
        points - np.roll(points, -1, axis=0),
        axis=1,
    )
    return bool(
        quad_area(points) >= QUAD_MIN_AREA_PIXELS
        and float(side_lengths.min()) >= QUAD_MIN_SIDE_PIXELS
        and cv2.isContourConvex(points.astype(np.float32))
    )


def extract_polygon_and_quad(
    mask: np.ndarray,
) -> tuple[list[list[int]], list[list[float]]]:
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return [], []

    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, closed=True)
    polygon = cv2.approxPolyDP(
        contour,
        0.002 * perimeter,
        closed=True,
    ).reshape(-1, 2).astype(int).tolist()

    hull = cv2.convexHull(contour)
    quad_points = None
    hull_perimeter = cv2.arcLength(hull, closed=True)
    for epsilon_fraction in (0.01, 0.02, 0.03, 0.04, 0.06, 0.08):
        candidate = cv2.approxPolyDP(
            hull,
            epsilon_fraction * hull_perimeter,
            closed=True,
        )
        if len(candidate) == 4:
            quad_points = candidate.reshape(4, 2)
            break

    if quad_points is None:
        quad_points = cv2.boxPoints(cv2.minAreaRect(contour))

    try:
        ordered_quad = order_quad(quad_points)
    except ValueError:
        ordered_quad = order_quad(
            cv2.boxPoints(cv2.minAreaRect(contour))
        )

    if not is_valid_quad(ordered_quad):
        ordered_quad = order_quad(
            cv2.boxPoints(cv2.minAreaRect(contour))
        )
    if not is_valid_quad(ordered_quad):
        return polygon, []

    quad = ordered_quad.round(2).tolist()
    return polygon, quad


def empty_detections() -> sv.Detections:
    return sv.Detections.empty()


# ---------------------------------------------------------------------------
# YOLO + SAHI: modello costruito una sola volta
# ---------------------------------------------------------------------------

def build_sahi_model(
    yolo_model_path: str,
    device: str,
) -> Any:
    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=yolo_model_path,
        confidence_threshold=YOLO_SAHI_CONF,
        device=device,
    )


def run_yolo_sahi(
    frame_bgr: np.ndarray,
    detection_model: Any,
) -> sv.Detections:
    prediction = get_sliced_prediction(
        image=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
        detection_model=detection_model,
        slice_height=SAHI_SLICE_SIZE,
        slice_width=SAHI_SLICE_SIZE,
        overlap_height_ratio=SAHI_OVERLAP_RATIO,
        overlap_width_ratio=SAHI_OVERLAP_RATIO,
        perform_standard_pred=True,
        postprocess_type="NMM",
        postprocess_match_threshold=0.30,
        verbose=0,
    )

    boxes = []
    confidences = []
    class_ids = []
    for object_prediction in prediction.object_prediction_list:
        bbox = object_prediction.bbox
        boxes.append([bbox.minx, bbox.miny, bbox.maxx, bbox.maxy])
        confidences.append(float(object_prediction.score.value))
        category = object_prediction.category
        class_ids.append(int(category.id) if category is not None else 0)

    if not boxes:
        return empty_detections()

    return sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        confidence=np.asarray(confidences, dtype=np.float32),
        class_id=np.asarray(class_ids, dtype=int),
    )


def adaptive_confidence(
    box_xyxy: np.ndarray,
    height: int,
    width: int,
) -> float:
    x1, y1, x2, y2 = box_xyxy
    area_fraction = (
        max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ) / (height * width)
    if area_fraction < 0.002:
        return 0.12
    if area_fraction < 0.005:
        return 0.15
    if area_fraction < 0.01:
        return 0.20
    if area_fraction < 0.03:
        return 0.30
    return YOLO_BOX_CONF_BASE


def filter_detections_adaptive(
    detections: sv.Detections,
    height: int,
    width: int,
) -> sv.Detections:
    if len(detections) == 0:
        return detections
    keep = np.asarray(
        [
            index
            for index, box in enumerate(detections.xyxy)
            if detections.confidence[index]
            >= adaptive_confidence(box, height, width)
        ],
        dtype=int,
    )
    return detections[keep] if len(keep) else empty_detections()


def pick_anchor_frame(
    window_frames: list[np.ndarray],
    detection_model: Any,
    sample_step: int,
) -> tuple[int, np.ndarray, sv.Detections]:
    if not window_frames:
        raise ValueError("La finestra video è vuota.")

    sampled_indices = list(range(0, len(window_frames), sample_step))
    if (len(window_frames) - 1) not in sampled_indices:
        sampled_indices.append(len(window_frames) - 1)

    candidates: list[dict[str, Any]] = []
    for frame_index in sampled_indices:
        frame = window_frames[frame_index]
        detections = run_yolo_sahi(frame, detection_model)
        detections = filter_detections_adaptive(
            detections,
            frame.shape[0],
            frame.shape[1],
        )
        mean_confidence = (
            float(detections.confidence.mean())
            if len(detections)
            else 0.0
        )
        candidates.append(
            {
                "index": frame_index,
                "detections": detections,
                "count": len(detections),
                "mean_confidence": mean_confidence,
            }
        )

    center = (len(window_frames) - 1) / 2.0
    half_central_width = (
        max(0.0, min(1.0, ANCHOR_CENTRAL_FRACTION))
        * max(1, len(window_frames) - 1)
        / 2.0
    )
    central_candidates = [
        item
        for item in candidates
        if abs(float(item["index"]) - center) <= half_central_width
        and int(item["count"]) > 0
    ]
    usable_candidates = central_candidates or [
        item for item in candidates if int(item["count"]) > 0
    ]

    if not usable_candidates:
        best = min(
            candidates,
            key=lambda item: abs(float(item["index"]) - center),
        )
    else:
        maximum_count = max(
            int(item["count"]) for item in usable_candidates
        )
        minimum_accepted_count = max(
            1,
            maximum_count - ANCHOR_COUNT_TOLERANCE,
        )
        near_best = [
            item
            for item in usable_candidates
            if int(item["count"]) >= minimum_accepted_count
        ]
        best = max(
            near_best,
            key=lambda item: (
                -abs(float(item["index"]) - center),
                int(item["count"]),
                float(item["mean_confidence"]),
            ),
        )

    return (
        int(best["index"]),
        window_frames[int(best["index"])],
        best["detections"],
    )


def pick_prefix_recovery_anchors(
    window_frames: list[np.ndarray],
    detection_model: Any,
    prefix_end_index: int,
) -> list[tuple[int, sv.Detections]]:
    """
    Seleziona anchor YOLO diversificati nel prefisso non coperto da SAM3.

    Il primo candidato resta il frame affidabile più anticipato. Gli altri
    rappresentano il frame migliore, quello centrale e quello più avanzato:
    questo evita retry quasi identici quando la porta interferisce con SAM3.
    """
    if not window_frames or prefix_end_index < 0:
        return []
    prefix_end_index = min(
        prefix_end_index,
        len(window_frames) - 1,
    )
    sampled_indices = list(
        range(
            0,
            prefix_end_index + 1,
            PREFIX_RECOVERY_SAMPLE_STEP,
        )
    )
    if prefix_end_index not in sampled_indices:
        sampled_indices.append(prefix_end_index)

    candidates: list[dict[str, Any]] = []
    for frame_index in sampled_indices:
        frame = window_frames[frame_index]
        detections = run_yolo_sahi(frame, detection_model)
        detections = filter_detections_adaptive(
            detections,
            frame.shape[0],
            frame.shape[1],
        )
        if len(detections) == 0:
            continue
        candidates.append(
            {
                "index": frame_index,
                "detections": detections,
                "count": len(detections),
                "mean_confidence": float(
                    detections.confidence.mean()
                ),
            }
        )

    if not candidates:
        return []

    maximum_count = max(int(item["count"]) for item in candidates)
    minimum_accepted_count = max(
        1,
        maximum_count - ANCHOR_COUNT_TOLERANCE,
    )
    near_best = [
        item
        for item in candidates
        if int(item["count"]) >= minimum_accepted_count
    ]
    prefix_center = prefix_end_index / 2.0
    proposals = [
        min(
            near_best,
            key=lambda item: (
                int(item["index"]),
                -int(item["count"]),
                -float(item["mean_confidence"]),
            ),
        ),
        max(
            near_best,
            key=lambda item: (
                int(item["count"]),
                float(item["mean_confidence"]),
                -int(item["index"]),
            ),
        ),
        min(
            near_best,
            key=lambda item: (
                abs(int(item["index"]) - prefix_center),
                -int(item["count"]),
                -float(item["mean_confidence"]),
            ),
        ),
        max(
            near_best,
            key=lambda item: (
                int(item["index"]),
                int(item["count"]),
                float(item["mean_confidence"]),
            ),
        ),
    ]
    proposals.extend(
        sorted(
            candidates,
            key=lambda item: (
                -int(item["count"]),
                -float(item["mean_confidence"]),
                int(item["index"]),
            ),
        )
    )

    selected: list[tuple[int, sv.Detections]] = []
    used_indices: set[int] = set()
    for item in proposals:
        frame_index = int(item["index"])
        if frame_index in used_indices:
            continue
        used_indices.add(frame_index)
        selected.append((frame_index, item["detections"]))
        if len(selected) >= PREFIX_RECOVERY_MAX_ANCHOR_ATTEMPTS:
            break
    return selected


# ---------------------------------------------------------------------------
# Selezione prompt con SAM3 image
# ---------------------------------------------------------------------------

def run_prompt_ranking(
    image_bgr: np.ndarray,
    yolo_detections: sv.Detections,
    sam_processor: Sam3Processor,
    device: str,
) -> list[tuple[float, str]]:
    image_bgr_sam, scale = resize_image(image_bgr)
    image_pil = Image.fromarray(
        cv2.cvtColor(image_bgr_sam, cv2.COLOR_BGR2RGB)
    )
    yolo_found = len(yolo_detections) > 0

    with torch.inference_mode(), inference_autocast(device):
        shared_state = sam_processor.set_image(image_pil)

    yolo_boxes_sam = (
        yolo_detections.xyxy * scale if yolo_found else None
    )
    if yolo_found:
        union_box_sam = np.array(
            [
                yolo_boxes_sam[:, 0].min(),
                yolo_boxes_sam[:, 1].min(),
                yolo_boxes_sam[:, 2].max(),
                yolo_boxes_sam[:, 3].max(),
            ],
            dtype=np.float32,
        )
    else:
        union_box_sam = None

    ranking = []
    for prompt in STADIUM_AD_PROMPTS:
        kwargs: dict[str, Any] = {
            "state": shared_state,
            "prompt": prompt,
        }
        if union_box_sam is not None:
            kwargs["boxes"] = torch.tensor(
                union_box_sam,
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0)

        try:
            with torch.inference_mode(), inference_autocast(device):
                output = sam_processor.set_text_prompt(**kwargs)
        except TypeError:
            kwargs.pop("boxes", None)
            with torch.inference_mode(), inference_autocast(device):
                output = sam_processor.set_text_prompt(**kwargs)

        number_of_masks = int(output["masks"].shape[0])
        if number_of_masks == 0:
            del output
            continue

        masks = (
            output["masks"][:, 0].detach().cpu().numpy().astype(bool)
        )
        scores = output["scores"].detach().cpu().float().numpy()
        del output

        if yolo_found:
            average_iou = sum(
                max(mask_box_iou(mask, box) for box in yolo_boxes_sam)
                for mask in masks
            ) / number_of_masks
            average_score = float(scores.mean())
            coverage = min(
                number_of_masks / len(yolo_detections),
                1.0,
            )
            combined = (
                0.5 * average_iou
                + 0.3 * average_score
                + 0.2 * coverage
            )
        else:
            valid_indices = [
                index
                for index, mask in enumerate(masks)
                if is_adboard_shape(mask)
            ]
            if not valid_indices:
                del masks, scores
                continue
            combined = (
                0.6 * float(scores[valid_indices].mean())
                + 0.4 * min(len(valid_indices) / 5.0, 1.0)
            )

        ranking.append((float(combined), prompt))
        del masks, scores

    del shared_state, image_bgr_sam, image_pil
    free_vram()
    ranking.sort(key=lambda item: item[0], reverse=True)
    return ranking


def select_ranked_prompts(
    image_bgr: np.ndarray,
    yolo_detections: sv.Detections,
    sam_processor: Sam3Processor,
    device: str,
) -> list[tuple[float, str]]:
    height, width = image_bgr.shape[:2]
    use_crop = False

    if len(yolo_detections) > 0:
        boxes = yolo_detections.xyxy
        area_fractions = (
            (boxes[:, 2] - boxes[:, 0])
            * (boxes[:, 3] - boxes[:, 1])
        ) / (height * width)
        use_crop = bool(area_fractions.max() < SMALL_BOX_AREA_THRESH)

    if not use_crop:
        return run_prompt_ranking(
            image_bgr,
            yolo_detections,
            sam_processor,
            device,
        )

    boxes = yolo_detections.xyxy
    # Padding proporzionale alla dimensione del cluster, non all'intero frame.
    cluster_width = max(1.0, boxes[:, 2].max() - boxes[:, 0].min())
    cluster_height = max(1.0, boxes[:, 3].max() - boxes[:, 1].min())
    pad_x = int(CROP_PAD_FACTOR * cluster_width)
    pad_y = int(CROP_PAD_FACTOR * cluster_height)

    crop_x1 = int(max(0, boxes[:, 0].min() - pad_x))
    crop_y1 = int(max(0, boxes[:, 1].min() - pad_y))
    crop_x2 = int(min(width, boxes[:, 2].max() + pad_x))
    crop_y2 = int(min(height, boxes[:, 3].max() + pad_y))
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return []

    crop = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
    offset = np.array(
        [crop_x1, crop_y1, crop_x1, crop_y1],
        dtype=np.float32,
    )
    crop_boxes = yolo_detections.xyxy - offset
    crop_boxes[:, [0, 2]] = np.clip(
        crop_boxes[:, [0, 2]],
        0,
        crop.shape[1],
    )
    crop_boxes[:, [1, 3]] = np.clip(
        crop_boxes[:, [1, 3]],
        0,
        crop.shape[0],
    )
    crop_detections = sv.Detections(
        xyxy=crop_boxes,
        confidence=yolo_detections.confidence,
        class_id=yolo_detections.class_id,
    )
    return run_prompt_ranking(
        crop,
        crop_detections,
        sam_processor,
        device,
    )


# ---------------------------------------------------------------------------
# SAM3 video
# ---------------------------------------------------------------------------

def dump_window_to_jpeg(
    frames: list[np.ndarray],
    output_directory: str,
) -> None:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    for frame_index, frame in enumerate(frames):
        frame_path = output_path / f"{frame_index:05d}.jpg"
        written = cv2.imwrite(
            str(frame_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        if not written:
            raise OSError(f"Impossibile salvare: {frame_path}")


def run_sam3_video_window(
    video_predictor: Any,
    jpeg_directory: str,
    anchor_index: int,
    prompt: str,
) -> dict[int, dict[str, Any]] | None:
    session_id = None
    try:
        response = video_predictor.handle_request(
            request={
                "type": "start_session",
                "resource_path": jpeg_directory,
            }
        )
        session_id = response["session_id"]

        prompt_response = video_predictor.handle_request(
            request={
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": anchor_index,
                "text": prompt,
            }
        )
        anchor_outputs = prompt_response.get("outputs")
        if (
            anchor_outputs is None
            or len(anchor_outputs.get("out_binary_masks", [])) == 0
        ):
            return None

        outputs_per_frame: dict[int, dict[str, Any]] = {
            anchor_index: anchor_outputs
        }

        # Il parametro corretto dell'API è propagation_direction.
        # "both" effettua forward e backward in una singola richiesta.
        for frame_response in video_predictor.handle_stream_request(
            request={
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "both",
                "start_frame_idx": anchor_index,
            }
        ):
            outputs_per_frame[int(frame_response["frame_index"])] = (
                frame_response["outputs"]
            )

        return outputs_per_frame
    finally:
        if session_id is not None:
            try:
                video_predictor.handle_request(
                    request={
                        "type": "close_session",
                        "session_id": session_id,
                    }
                )
            except Exception as close_error:
                print(
                    "Avviso: chiusura sessione SAM3 non riuscita: "
                    f"{close_error}"
                )
        free_vram()


def parse_video_output(
    outputs: dict[str, Any] | None,
    original_height: int,
    original_width: int,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """
    Restituisce masks, boxes, scores e out_obj_ids.

    SAM3 restituisce out_boxes_xywh normalizzati nel formato:
      [x_top_left, y_top_left, width, height].
    """
    if outputs is None:
        return None, None, None, None

    masks_raw = np.asarray(outputs.get("out_binary_masks", []))
    boxes_xywh = np.asarray(outputs.get("out_boxes_xywh", []))
    probabilities = np.asarray(outputs.get("out_probs", []))
    object_ids = np.asarray(outputs.get("out_obj_ids", []))

    if len(masks_raw) == 0:
        return None, None, None, None

    if masks_raw.ndim == 4 and masks_raw.shape[1] == 1:
        masks_raw = masks_raw[:, 0]
    if masks_raw.ndim != 3:
        raise ValueError(
            f"Shape out_binary_masks non supportata: {masks_raw.shape}"
        )

    number_of_objects = len(masks_raw)
    if not (
        len(boxes_xywh)
        == len(probabilities)
        == len(object_ids)
        == number_of_objects
    ):
        raise ValueError(
            "Output SAM3 incoerente: masks, boxes, probs e obj_ids "
            "hanno lunghezze differenti."
        )

    masks = np.stack(
        [
            cv2.resize(
                mask.astype(np.uint8) * 255,
                (original_width, original_height),
                interpolation=cv2.INTER_NEAREST,
            )
            > 127
            for mask in masks_raw
        ]
    )

    boxes = np.zeros((number_of_objects, 4), dtype=np.float32)
    for index, (x, y, box_width, box_height) in enumerate(boxes_xywh):
        boxes[index] = clip_box(
            np.array(
                [
                    x * original_width,
                    y * original_height,
                    (x + box_width) * original_width,
                    (y + box_height) * original_height,
                ]
            ),
            original_height,
            original_width,
        )

    return (
        masks,
        boxes,
        probabilities.astype(np.float32),
        object_ids.astype(np.int64),
    )


def select_anchor_allowed_object_ids(
    anchor_outputs: dict[str, Any] | None,
    yolo_detections: sv.Detections,
    original_height: int,
    original_width: int,
) -> set[int]:
    """
    Crea la whitelist degli ID SAM3 autorizzati per l'intera finestra.

    Un ID viene accettato quando:
      1. la sua maschera non è una grafica TV nella fascia superiore;
      2. presenta la geometria di un pannello;
      3. se YOLO ha prodotto detection, la maschera coincide con l'unione
         dei box YOLO oppure con un singolo box tramite coverage e IoU.

    In questo modo SAM3 conserva il tracking nativo, ma non può introdurre
    autonomamente score, loghi televisivi o watermark.
    """
    masks, _, _, object_ids = parse_video_output(
        anchor_outputs,
        original_height,
        original_width,
    )
    if masks is None or object_ids is None:
        return set()

    allowed_ids: set[int] = set()
    for mask, object_id in zip(masks, object_ids):
        smoothed = smooth_mask_contour(mask)

        if is_broadcast_overlay(smoothed):
            continue
        valid_components = split_adboard_components(smoothed)
        if not valid_components:
            continue

        if len(yolo_detections) == 0:
            # Fallback: quando YOLO non trova nulla, restano attivi i filtri
            # HUD e geometrici. In questo caso SAM3 può comunque recuperare
            # pannelli molto piccoli non rilevati da YOLO.
            allowed_ids.add(int(object_id))
            continue

        maximum_single_box_coverage = max(
            mask_coverage_by_box(component, yolo_box)
            for component in valid_components
            for yolo_box in yolo_detections.xyxy
        )
        maximum_union_coverage = max(
            mask_coverage_by_box_union(
                component,
                yolo_detections.xyxy,
            )
            for component in valid_components
        )
        maximum_iou = max(
            mask_box_iou(component, yolo_box)
            for component in valid_components
            for yolo_box in yolo_detections.xyxy
        )
        if (
            maximum_union_coverage >= ANCHOR_MIN_UNION_BOX_COVERAGE
            or (
                maximum_single_box_coverage
                >= ANCHOR_MIN_MASK_COVERAGE
                and maximum_iou >= ANCHOR_MIN_MASK_BOX_IOU
            )
        ):
            allowed_ids.add(int(object_id))

    return allowed_ids


def valid_output_frame_indices(
    outputs_per_frame: dict[int, dict[str, Any]],
    allowed_local_ids: set[int],
    original_height: int,
    original_width: int,
) -> set[int]:
    """
    Restituisce i frame che contengono almeno una componente valida.

    Il controllo viene eseguito alla risoluzione nativa dell'output SAM3:
    area, aspect ratio e posizione relativa restano invarianti e si evita di
    ridimensionare tutte le maschere a 1440p soltanto per misurare la copertura.
    """
    del original_height, original_width
    valid_frame_indices: set[int] = set()

    for frame_index, frame_outputs in outputs_per_frame.items():
        masks_raw = np.asarray(
            frame_outputs.get("out_binary_masks", [])
        )
        object_ids = np.asarray(frame_outputs.get("out_obj_ids", []))
        if len(masks_raw) == 0 or len(object_ids) == 0:
            continue
        if masks_raw.ndim == 4 and masks_raw.shape[1] == 1:
            masks_raw = masks_raw[:, 0]
        if masks_raw.ndim != 3 or len(masks_raw) != len(object_ids):
            continue

        for mask_raw, object_id in zip(masks_raw, object_ids):
            if int(object_id) not in allowed_local_ids:
                continue
            mask = mask_raw.astype(bool)
            smoothed = smooth_mask_contour(mask)
            if is_broadcast_overlay(smoothed):
                continue
            if split_adboard_components(smoothed):
                valid_frame_indices.add(int(frame_index))
                break

    return valid_frame_indices


def recovery_improves_coverage(
    primary_valid_frames: set[int],
    recovery_valid_frames: set[int],
    window_length: int,
) -> bool:
    """
    Accetta il retry solo se anticipa la prima maschera senza perdere la coda.

    Viene scelta una sola sessione SAM3 per l'intera finestra: in questo modo
    gli out_obj_ids restano coerenti e non occorre fondere identità locali
    provenienti da due sessioni differenti.
    """
    if not recovery_valid_frames:
        return False
    if not primary_valid_frames:
        return True

    primary_first = min(primary_valid_frames)
    primary_last = max(primary_valid_frames)
    recovery_first = min(recovery_valid_frames)
    recovery_last = max(recovery_valid_frames)
    minimum_recovery_count = int(
        np.ceil(
            len(primary_valid_frames)
            * PREFIX_RECOVERY_MIN_COVERAGE_RATIO
        )
    )

    return bool(
        recovery_first < primary_first
        and recovery_last
        >= min(
            window_length - 1,
            primary_last
            - PREFIX_RECOVERY_SUFFIX_TOLERANCE_FRAMES,
        )
        and len(recovery_valid_frames) >= minimum_recovery_count
    )


def try_prefix_recovery(
    video_predictor: Any,
    jpeg_directory: str,
    window_frames: list[np.ndarray],
    primary_outputs: dict[int, dict[str, Any]],
    primary_allowed_ids: set[int],
    prompt: str,
    prompt_score: float | None,
    detection_model: Any,
    sam_processor: Sam3Processor,
    device: str,
    original_height: int,
    original_width: int,
) -> tuple[
    dict[int, dict[str, Any]],
    set[int],
    int | None,
    str,
    float | None,
]:
    """
    Esegue un secondo tentativo soltanto per finestre con prefisso scoperto.

    Il retry prova più anchor YOLO anticipati. Su ciascun anchor usa prima il
    prompt corrente e poi i migliori prompt ricalcolati su quel frame. Un
    tentativo che produce soltanto maschere anti-porta non viene considerato
    valido; se nessun retry migliora davvero la copertura resta la sessione
    primaria.
    """
    primary_valid_frames = valid_output_frame_indices(
        primary_outputs,
        primary_allowed_ids,
        original_height,
        original_width,
    )
    first_primary_valid = (
        min(primary_valid_frames)
        if primary_valid_frames
        else len(window_frames)
    )
    if first_primary_valid < PREFIX_RECOVERY_MIN_EMPTY_FRAMES:
        return (
            primary_outputs,
            primary_allowed_ids,
            None,
            prompt,
            prompt_score,
        )

    prefix_end_index = min(
        len(window_frames) - 1,
        first_primary_valid - 1,
    )
    recovery_anchors = pick_prefix_recovery_anchors(
        window_frames,
        detection_model,
        prefix_end_index,
    )
    if not recovery_anchors:
        return (
            primary_outputs,
            primary_allowed_ids,
            None,
            prompt,
            prompt_score,
        )

    for recovery_anchor_index, recovery_yolo_detections in recovery_anchors:
        recovery_prompt_candidates: list[tuple[float | None, str]] = [
            (prompt_score, prompt)
        ]
        for prompt_attempt_index in range(
            PREFIX_RECOVERY_MAX_PROMPT_ATTEMPTS
        ):
            # Il ranking SAM3 image è costoso: viene calcolato soltanto se il
            # prompt corrente non ha già prodotto un recovery accettabile.
            if prompt_attempt_index == 1:
                ranked_recovery_prompts = select_ranked_prompts(
                    window_frames[recovery_anchor_index],
                    recovery_yolo_detections,
                    sam_processor,
                    device,
                )
                for candidate_score, candidate_prompt in (
                    ranked_recovery_prompts
                ):
                    if candidate_prompt == prompt:
                        continue
                    recovery_prompt_candidates.append(
                        (candidate_score, candidate_prompt)
                    )
                    if (
                        len(recovery_prompt_candidates)
                        >= PREFIX_RECOVERY_MAX_PROMPT_ATTEMPTS
                    ):
                        break

            if prompt_attempt_index >= len(recovery_prompt_candidates):
                break
            (
                recovery_prompt_score,
                recovery_prompt,
            ) = recovery_prompt_candidates[prompt_attempt_index]
            recovery_outputs = run_sam3_video_window(
                video_predictor,
                jpeg_directory,
                recovery_anchor_index,
                recovery_prompt,
            )
            if recovery_outputs is None:
                continue

            recovery_allowed_ids = select_anchor_allowed_object_ids(
                recovery_outputs.get(recovery_anchor_index),
                recovery_yolo_detections,
                original_height,
                original_width,
            )
            if not recovery_allowed_ids:
                print(
                    "Prefix recovery rifiutato: anchor locale "
                    f"{recovery_anchor_index}, prompt "
                    f"'{recovery_prompt}', soltanto maschere non valide "
                    "o compatibili con la porta."
                )
                del recovery_outputs
                free_vram()
                continue

            recovery_valid_frames = valid_output_frame_indices(
                recovery_outputs,
                recovery_allowed_ids,
                original_height,
                original_width,
            )
            if not recovery_improves_coverage(
                primary_valid_frames,
                recovery_valid_frames,
                len(window_frames),
            ):
                print(
                    "Prefix recovery non migliorativo: anchor locale "
                    f"{recovery_anchor_index}, prompt "
                    f"'{recovery_prompt}', frame validi "
                    f"{len(recovery_valid_frames)}."
                )
                del recovery_outputs
                free_vram()
                continue

            print(
                "Prefix recovery accettato: anchor locale "
                f"{recovery_anchor_index}, prompt "
                f"'{recovery_prompt}', frame validi "
                f"{len(primary_valid_frames)} -> "
                f"{len(recovery_valid_frames)}, prima maschera "
                f"{first_primary_valid} -> "
                f"{min(recovery_valid_frames)}."
            )
            return (
                recovery_outputs,
                recovery_allowed_ids,
                recovery_anchor_index,
                recovery_prompt,
                recovery_prompt_score,
            )

    return (
        primary_outputs,
        primary_allowed_ids,
        None,
        prompt,
        prompt_score,
    )


# ---------------------------------------------------------------------------
# ID globali fra finestre
# ---------------------------------------------------------------------------

class ComponentTrackResolver:
    """
    Assegna ID locali stabili alle componenti di uno stesso oggetto SAM3.

    Un singolo out_obj_id può contenere più pannelli disconnessi. Questo
    tracker evita di confonderli e permette al resolver globale di trattarli
    come entità differenti.
    """

    def __init__(
        self,
        minimum_iou: float = COMPONENT_TRACK_MIN_IOU,
        max_gap_frames: int = COMPONENT_TRACK_MAX_GAP_FRAMES,
    ) -> None:
        self.minimum_iou = minimum_iou
        self.max_gap_frames = max_gap_frames
        self.next_component_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}

    def resolve(
        self,
        frame_id: int,
        sam_local_ids: np.ndarray,
        boxes: np.ndarray,
    ) -> np.ndarray:
        assigned_track_ids: set[int] = set()
        resolved_ids: list[int] = []

        for sam_local_id_raw, box in zip(sam_local_ids, boxes):
            sam_local_id = int(sam_local_id_raw)
            best_track_id = None
            best_match_score = 0.0

            for component_id, state in self.tracks.items():
                if component_id in assigned_track_ids:
                    continue
                if int(state["sam_local_id"]) != sam_local_id:
                    continue
                gap = frame_id - int(state["last_seen"])
                if gap < 0 or gap > self.max_gap_frames:
                    continue
                current_match_score = component_box_match_score(
                    np.asarray(box, dtype=np.float32),
                    np.asarray(state["box"], dtype=np.float32),
                    minimum_iou=self.minimum_iou,
                )
                current_match_score *= max(0.0, 1.0 - 0.02 * gap)
                if current_match_score > best_match_score:
                    best_match_score = current_match_score
                    best_track_id = component_id

            if best_track_id is None or best_match_score <= 0.0:
                best_track_id = self.next_component_id
                self.next_component_id += 1

            self.tracks[best_track_id] = {
                "sam_local_id": sam_local_id,
                "box": np.asarray(box, dtype=np.float32),
                "last_seen": frame_id,
            }
            assigned_track_ids.add(best_track_id)
            resolved_ids.append(best_track_id)

        expired_ids = [
            component_id
            for component_id, state in self.tracks.items()
            if frame_id - int(state["last_seen"]) > self.max_gap_frames
        ]
        for component_id in expired_ids:
            self.tracks.pop(component_id, None)

        return np.asarray(resolved_ids, dtype=np.int64)


class GlobalTrackResolver:
    def __init__(
        self,
        minimum_iou: float = GLOBAL_ID_MIN_IOU,
        max_gap_frames: int = GLOBAL_ID_MAX_GAP_FRAMES,
    ) -> None:
        self.minimum_iou = minimum_iou
        self.max_gap_frames = max_gap_frames
        self.next_global_id = 1
        self.local_to_global: dict[tuple[int, int], int] = {}
        self.last_box: dict[int, np.ndarray] = {}
        self.last_seen: dict[int, int] = {}
        self.window_assignments: dict[int, set[int]] = {}

    def start_new_shot(self) -> None:
        """Impedisce l'associazione di ID fra due inquadrature differenti."""
        self.last_box.clear()
        self.last_seen.clear()

    def resolve(
        self,
        window_index: int,
        frame_id: int,
        local_ids: np.ndarray,
        boxes: np.ndarray,
    ) -> np.ndarray:
        assigned_in_window = self.window_assignments.setdefault(
            window_index,
            set(),
        )
        global_ids = []

        for local_id_raw, box in zip(local_ids, boxes):
            local_id = int(local_id_raw)
            key = (window_index, local_id)

            if key in self.local_to_global:
                global_id = self.local_to_global[key]
            else:
                best_global_id = None
                best_iou = 0.0
                for candidate_id, candidate_box in self.last_box.items():
                    if candidate_id in assigned_in_window:
                        continue
                    gap = frame_id - self.last_seen[candidate_id]
                    if gap < 0 or gap > self.max_gap_frames:
                        continue
                    current_iou = box_iou(box, candidate_box)
                    if current_iou > best_iou:
                        best_iou = current_iou
                        best_global_id = candidate_id

                if (
                    best_global_id is not None
                    and best_iou >= self.minimum_iou
                ):
                    global_id = best_global_id
                else:
                    global_id = self.next_global_id
                    self.next_global_id += 1

                self.local_to_global[key] = global_id
                assigned_in_window.add(global_id)

            self.last_box[global_id] = np.asarray(box, dtype=np.float32)
            self.last_seen[global_id] = frame_id
            global_ids.append(global_id)

        return np.asarray(global_ids, dtype=np.int64)


def postprocess_video_detections(
    masks: np.ndarray | None,
    scores: np.ndarray | None,
    local_ids: np.ndarray | None,
    allowed_local_ids: set[int] | None,
    window_index: int,
    global_frame_id: int,
    component_resolver: ComponentTrackResolver,
    component_id_resolver: GlobalTrackResolver,
    surface_id_resolver: GlobalTrackResolver,
) -> tuple[sv.Detections, list[int], list[int], list[int]]:
    if masks is None or scores is None or local_ids is None:
        return empty_detections(), [], [], []

    surface_records: list[dict[str, Any]] = []

    for mask, score, local_id in zip(masks, scores, local_ids):
        local_id_int = int(local_id)
        if (
            allowed_local_ids is not None
            and local_id_int not in allowed_local_ids
        ):
            continue

        smoothed = smooth_mask_contour(mask)
        if is_broadcast_overlay(smoothed):
            continue
        components = split_adboard_components(smoothed)
        if not components:
            continue
        combined_surface_mask = np.logical_or.reduce(components)
        surface_box = mask_bbox(combined_surface_mask)
        if surface_box is None:
            continue
        surface_records.append(
            {
                "sam_local_id": local_id_int,
                "score": float(score),
                "components": components,
                "box": surface_box,
            }
        )

    if not surface_records:
        return empty_detections(), [], [], []

    surface_sam_local_ids = np.asarray(
        [item["sam_local_id"] for item in surface_records],
        dtype=np.int64,
    )
    surface_boxes = np.stack(
        [item["box"] for item in surface_records]
    )
    surface_global_ids = surface_id_resolver.resolve(
        window_index,
        global_frame_id,
        surface_sam_local_ids,
        surface_boxes,
    )

    candidates: list[dict[str, Any]] = []
    for surface_record, surface_global_id in zip(
        surface_records,
        surface_global_ids,
    ):
        components = surface_record["components"]
        for source_component_index, component in enumerate(components):
            component_box = mask_bbox(component)
            if component_box is None:
                continue
            _, quad = extract_polygon_and_quad(component)
            if not quad or not is_valid_quad(quad):
                continue
            candidates.append(
                {
                    "mask": component,
                    "box": component_box,
                    "score": float(surface_record["score"]),
                    "sam_local_id": int(
                        surface_record["sam_local_id"]
                    ),
                    "surface_track_id": int(surface_global_id),
                    "source_component_index": source_component_index,
                }
            )

    if not candidates:
        return empty_detections(), [], [], []

    # Rimuove componenti quasi identiche generate da oggetti SAM3 diversi.
    kept_candidates: list[dict[str, Any]] = []
    for candidate in sorted(
        candidates,
        key=lambda item: (
            float(item["score"]),
            int(item["mask"].sum()),
        ),
        reverse=True,
    ):
        duplicate = False
        for kept in kept_candidates:
            if box_iou(candidate["box"], kept["box"]) == 0.0:
                continue
            iou, containment = mask_overlap_metrics(
                candidate["mask"],
                kept["mask"],
            )
            if (
                iou >= DUPLICATE_MASK_IOU
                or containment >= DUPLICATE_MASK_CONTAINMENT
            ):
                duplicate = True
                break
        if not duplicate:
            kept_candidates.append(candidate)

    kept_candidates.sort(
        key=lambda item: (
            float(item["box"][0]),
            float(item["box"][1]),
        )
    )
    valid_masks = [item["mask"] for item in kept_candidates]
    boxes_array = np.stack(
        [item["box"] for item in kept_candidates]
    )
    valid_scores = [
        float(item["score"]) for item in kept_candidates
    ]
    sam_local_ids_array = np.asarray(
        [item["sam_local_id"] for item in kept_candidates],
        dtype=np.int64,
    )
    component_local_ids = component_resolver.resolve(
        global_frame_id,
        sam_local_ids_array,
        boxes_array,
    )
    component_global_ids = component_id_resolver.resolve(
        window_index,
        global_frame_id,
        component_local_ids,
        boxes_array,
    )

    detections = sv.Detections(
        xyxy=boxes_array,
        mask=np.stack(valid_masks),
        confidence=np.asarray(valid_scores, dtype=np.float32),
        class_id=np.zeros(len(valid_masks), dtype=int),
        tracker_id=component_global_ids,
    )
    return (
        detections,
        sam_local_ids_array.astype(int).tolist(),
        component_local_ids.astype(int).tolist(),
        [
            int(item["surface_track_id"])
            for item in kept_candidates
        ],
    )


# ---------------------------------------------------------------------------
# Export SII e annotazione
# ---------------------------------------------------------------------------

class SIIExporter:
    def __init__(
        self,
        output_root: str,
        source_video: str,
        fps: float,
        width: int,
        height: int,
        declared_total_frames: int,
    ) -> None:
        self.root = Path(output_root)
        self.mask_directory = self.root / "masks"
        self.jsonl_path = self.root / "detections.jsonl"
        self.info_path = self.root / "video_info.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.mask_directory.mkdir(parents=True, exist_ok=True)
        if CLEAN_OUTPUT_MASKS:
            for old_mask_path in self.mask_directory.glob(
                "frame_*_track_*.png"
            ):
                old_mask_path.unlink()
        self.jsonl_file = self.jsonl_path.open("w", encoding="utf-8")
        self.frames_written = 0
        self.masks_written = 0

        self.info_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.6",
                    "source_video": str(Path(source_video)),
                    "fps": fps,
                    "width": width,
                    "height": height,
                    "declared_total_frames": declared_total_frames,
                    "frame_index_base": 0,
                    "bbox_format": "xyxy",
                    "quad_order": [
                        "top_left",
                        "top_right",
                        "bottom_right",
                        "bottom_left",
                    ],
                    "tracking": {
                        "local_id": "SAM3 out_obj_ids",
                        "component_local_id": (
                            "connected-component tracking inside a window"
                        ),
                        "track_id": (
                            "component IoU reconciliation across windows"
                        ),
                        "surface_track_id": (
                            "stable SAM3 advertising-surface identity; "
                            "use this ID to keep the recommended content"
                        ),
                        "recommendation_key": "surface_track_id",
                        "surface_min_iou": SURFACE_GLOBAL_ID_MIN_IOU,
                        "surface_max_gap_frames": (
                            SURFACE_GLOBAL_ID_MAX_GAP_FRAMES
                        ),
                    },
                    "shot_detection": {
                        "histogram_threshold": SHOT_CUT_HIST_THRESHOLD,
                        "pixel_threshold": SHOT_CUT_PIXEL_THRESHOLD,
                        "strong_pixel_threshold": (
                            SHOT_CUT_STRONG_PIXEL_THRESHOLD
                        ),
                    },
                    "prefix_recovery": {
                        "minimum_empty_frames": (
                            PREFIX_RECOVERY_MIN_EMPTY_FRAMES
                        ),
                        "minimum_coverage_ratio": (
                            PREFIX_RECOVERY_MIN_COVERAGE_RATIO
                        ),
                        "suffix_tolerance_frames": (
                            PREFIX_RECOVERY_SUFFIX_TOLERANCE_FRAMES
                        ),
                        "maximum_anchor_attempts": (
                            PREFIX_RECOVERY_MAX_ANCHOR_ATTEMPTS
                        ),
                        "maximum_prompt_attempts_per_anchor": (
                            PREFIX_RECOVERY_MAX_PROMPT_ATTEMPTS
                        ),
                    },
                    "component_filters": {
                        "minimum_area_fraction": (
                            COMPONENT_MIN_AREA_FRACTION
                        ),
                        "minimum_aspect_ratio": (
                            COMPONENT_MIN_ASPECT_RATIO
                        ),
                        "minimum_bbox_fill": COMPONENT_MIN_BBOX_FILL,
                    },
                    "anti_goal_filter": {
                        "minimum_height_fraction": (
                            GOAL_LIKE_MIN_HEIGHT_FRACTION
                        ),
                        "minimum_width_fraction": (
                            GOAL_LIKE_MIN_WIDTH_FRACTION
                        ),
                        "maximum_aspect_ratio": (
                            GOAL_LIKE_MAX_ASPECT_RATIO
                        ),
                        "minimum_bbox_fill": GOAL_LIKE_MIN_BBOX_FILL,
                        "minimum_area_fraction": (
                            GOAL_LIKE_MIN_AREA_FRACTION
                        ),
                    },
                    "anchor_yolo_consistency": {
                        "minimum_single_box_coverage": (
                            ANCHOR_MIN_MASK_COVERAGE
                        ),
                        "minimum_union_box_coverage": (
                            ANCHOR_MIN_UNION_BOX_COVERAGE
                        ),
                        "minimum_mask_box_iou": (
                            ANCHOR_MIN_MASK_BOX_IOU
                        ),
                        "box_pad_fraction": ANCHOR_BOX_PAD_FRACTION,
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def write_frame(
        self,
        frame_id: int,
        timestamp_seconds: float,
        window_index: int,
        shot_index: int,
        anchor_frame_id: int,
        anchor_strategy: str,
        prompt: str | None,
        prompt_score: float | None,
        detections: sv.Detections,
        sam_local_ids: list[int],
        component_local_ids: list[int],
        surface_track_ids: list[int],
    ) -> None:
        if not (
            len(sam_local_ids)
            == len(component_local_ids)
            == len(surface_track_ids)
            == len(detections)
        ):
            raise ValueError(
                "Gli ID locali non coincidono con le detection."
            )

        panels = []
        for index in range(len(detections)):
            global_id = int(detections.tracker_id[index])
            sam_local_id = int(sam_local_ids[index])
            component_local_id = int(component_local_ids[index])
            surface_track_id = int(surface_track_ids[index])
            mask = detections.mask[index].astype(bool)
            polygon, quad = extract_polygon_and_quad(mask)
            if not polygon or not quad or not is_valid_quad(quad):
                raise ValueError(
                    "Geometria non valida al frame "
                    f"{frame_id}, track {global_id}."
                )
            bbox = detections.xyxy[index]
            bbox_area = max(
                1.0,
                float(
                    (bbox[2] - bbox[0])
                    * (bbox[3] - bbox[1])
                ),
            )
            bbox_fill = float(mask.sum() / bbox_area)

            relative_mask_path = None
            if SAVE_MASKS:
                mask_name = (
                    f"frame_{frame_id:06d}_track_{global_id:06d}.png"
                )
                mask_path = self.mask_directory / mask_name
                if not cv2.imwrite(
                    str(mask_path),
                    mask.astype(np.uint8) * 255,
                ):
                    raise OSError(
                        f"Impossibile salvare la maschera: {mask_path}"
                    )
                relative_mask_path = str(
                    Path("masks") / mask_name
                ).replace("\\", "/")
                self.masks_written += 1

            panels.append(
                {
                    "track_id": global_id,
                    "surface_track_id": surface_track_id,
                    "sam3_local_id": sam_local_id,
                    "component_local_id": component_local_id,
                    "confidence": round(
                        float(detections.confidence[index]),
                        6,
                    ),
                    "bbox": [
                        round(float(value), 2)
                        for value in detections.xyxy[index].tolist()
                    ],
                    "polygon": polygon,
                    "quad": quad,
                    "quad_valid": True,
                    "mask_path": relative_mask_path,
                    "visible_area_pixels": int(mask.sum()),
                    "bbox_fill_ratio": round(bbox_fill, 6),
                }
            )

        record = {
            "frame_id": frame_id,
            "timestamp_seconds": round(timestamp_seconds, 6),
            "window_index": window_index,
            "shot_index": shot_index,
            "anchor_frame_id": anchor_frame_id,
            "anchor_strategy": anchor_strategy,
            "selected_sam3_prompt": prompt,
            "prompt_score": (
                round(float(prompt_score), 6)
                if prompt_score is not None
                else None
            ),
            "panels": panels,
        }
        self.jsonl_file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )
        self.frames_written += 1

    def close(self) -> None:
        if not self.jsonl_file.closed:
            self.jsonl_file.flush()
            self.jsonl_file.close()

        info = json.loads(self.info_path.read_text(encoding="utf-8"))
        info["processed_frames"] = self.frames_written
        info["saved_masks"] = self.masks_written
        self.info_path.write_text(
            json.dumps(info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def annotate_frame(
    image_bgr: np.ndarray,
    detections: sv.Detections,
    surface_track_ids: list[int],
) -> np.ndarray:
    if len(detections) == 0:
        return image_bgr.copy()
    if len(surface_track_ids) != len(detections):
        raise ValueError(
            "surface_track_ids non coincide con le detection."
        )

    colors = [
        (255, 80, 80),
        (80, 255, 80),
        (80, 80, 255),
        (255, 255, 80),
        (255, 80, 255),
        (80, 255, 255),
    ]
    output = image_bgr.copy()

    for index, mask in enumerate(detections.mask):
        surface_track_id = int(surface_track_ids[index])
        color = colors[surface_track_id % len(colors)]
        overlay = output.copy()
        overlay[mask] = color
        output = cv2.addWeighted(
            overlay,
            0.40,
            output,
            0.60,
            0,
        )

    preview_detections = sv.Detections(
        xyxy=detections.xyxy,
        mask=detections.mask,
        confidence=detections.confidence,
        class_id=detections.class_id,
        tracker_id=np.asarray(surface_track_ids, dtype=np.int64),
    )
    output = sv.BoxAnnotator(
        thickness=2,
        color_lookup=sv.ColorLookup.TRACK,
    ).annotate(scene=output, detections=preview_detections)
    labels = [
        (
            f"surface #{int(surface_id)} "
            f"component #{int(component_id)} {float(score):.2f}"
        )
        for surface_id, component_id, score in zip(
            surface_track_ids,
            detections.tracker_id,
            detections.confidence,
        )
    ]
    return sv.LabelAnnotator(
        text_scale=0.5,
        text_thickness=1,
        color_lookup=sv.ColorLookup.TRACK,
    ).annotate(
        scene=output,
        detections=preview_detections,
        labels=labels,
    )


def validate_export(output_root: str) -> None:
    root = Path(output_root)
    info = json.loads(
        (root / "video_info.json").read_text(encoding="utf-8")
    )
    expected_frame_id = 0
    mask_count = 0
    previous_shot_index = -1

    with (root / "detections.jsonl").open(
        "r",
        encoding="utf-8",
    ) as jsonl_file:
        for line_number, line in enumerate(jsonl_file, start=1):
            record = json.loads(line)
            if int(record["frame_id"]) != expected_frame_id:
                raise ValueError(
                    f"Frame non sequenziale alla riga {line_number}."
                )
            shot_index = int(record["shot_index"])
            if shot_index < previous_shot_index:
                raise ValueError(
                    f"shot_index non monotono alla riga {line_number}."
                )
            if int(record["anchor_frame_id"]) < 0:
                raise ValueError("anchor_frame_id non valido.")
            if record.get("anchor_strategy") not in {
                "primary",
                "prefix_recovery",
            }:
                raise ValueError("anchor_strategy non valido.")
            previous_shot_index = shot_index
            expected_frame_id += 1
            for panel in record["panels"]:
                if panel["track_id"] is None:
                    raise ValueError("track_id mancante.")
                if panel.get("component_local_id") is None:
                    raise ValueError("component_local_id mancante.")
                if panel.get("surface_track_id") is None:
                    raise ValueError("surface_track_id mancante.")
                if not is_valid_quad(panel.get("quad", [])):
                    raise ValueError(
                        "Quadrilatero non valido al frame "
                        f"{record['frame_id']}."
                    )
                if float(panel.get("bbox_fill_ratio", 0.0)) < (
                    COMPONENT_MIN_BBOX_FILL
                ):
                    raise ValueError(
                        "Maschera troppo frammentata al frame "
                        f"{record['frame_id']}."
                    )
                mask_path = panel.get("mask_path")
                if mask_path is not None:
                    if not (root / mask_path).exists():
                        raise FileNotFoundError(root / mask_path)
                    mask_count += 1

    if expected_frame_id != int(info["processed_frames"]):
        raise ValueError(
            "Il numero di righe JSONL non coincide con processed_frames."
        )
    if mask_count != int(info["saved_masks"]):
        raise ValueError(
            "Il numero di maschere non coincide con saved_masks."
        )
    print(
        "Export validato: "
        f"{expected_frame_id} frame, {mask_count} maschere."
    )


# ---------------------------------------------------------------------------
# Pipeline principale
# ---------------------------------------------------------------------------

def process_video() -> None:
    if not Path(YOLO_MODEL_PATH).exists():
        raise FileNotFoundError(YOLO_MODEL_PATH)
    if not Path(INPUT_VIDEO_PATH).exists():
        raise FileNotFoundError(INPUT_VIDEO_PATH)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Questa pipeline SAM3-video richiede una GPU CUDA."
        )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch_device = "cuda"
    sahi_device = f"cuda:{torch.cuda.current_device()}"

    output_root = Path(OUTPUT_ROOT)
    output_root.mkdir(parents=True, exist_ok=True)
    free_vram()

    print("Caricamento YOLO/SAHI...")
    sahi_model = build_sahi_model(YOLO_MODEL_PATH, sahi_device)

    print("Caricamento SAM3 image model...")
    sam_image_model = build_sam3_image_model()
    sam_image_model.to(torch_device)
    sam_processor = Sam3Processor(
        sam_image_model,
        confidence_threshold=SAM3_IMAGE_CONFIDENCE,
    )

    print("Caricamento SAM3 video predictor...")
    try:
        video_predictor = build_sam3_video_predictor(
            gpus_to_use=[torch.cuda.current_device()]
        )
    except TypeError:
        video_predictor = build_sam3_video_predictor()

    capture = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not capture.isOpened():
        raise OSError(f"Video non apribile: {INPUT_VIDEO_PATH}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(
            f"Metadati video non validi: fps={fps}, {width}x{height}"
        )

    video_writer = cv2.VideoWriter(
        OUTPUT_VIDEO_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not video_writer.isOpened():
        capture.release()
        raise OSError(
            f"VideoWriter non apribile: {OUTPUT_VIDEO_PATH}"
        )

    exporter = SIIExporter(
        output_root=OUTPUT_ROOT,
        source_video=INPUT_VIDEO_PATH,
        fps=fps,
        width=width,
        height=height,
        declared_total_frames=total_frames,
    )
    component_id_resolver = GlobalTrackResolver()
    surface_id_resolver = GlobalTrackResolver(
        minimum_iou=SURFACE_GLOBAL_ID_MIN_IOU,
        max_gap_frames=SURFACE_GLOBAL_ID_MAX_GAP_FRAMES,
    )
    progress = tqdm(total=total_frames, desc="Elaborazione frame")

    global_frame_id = 0
    window_index = 0
    shot_index = 0
    persistent_prompt: str | None = None
    persistent_prompt_score: float | None = None
    pending_frame: np.ndarray | None = None
    previous_frame: np.ndarray | None = None

    try:
        while True:
            (
                window_frames,
                pending_frame,
                video_finished,
                starts_new_shot,
            ) = read_scene_aligned_window(
                capture,
                pending_frame,
                previous_frame,
            )
            if not window_frames:
                break
            previous_frame = window_frames[-1]

            if starts_new_shot and global_frame_id > 0:
                shot_index += 1
                persistent_prompt = None
                persistent_prompt_score = None
                component_id_resolver.start_new_shot()
                surface_id_resolver.start_new_shot()
                print(
                    f"\nNuova inquadratura rilevata: shot {shot_index}."
                )

            anchor_index, anchor_frame, yolo_detections = (
                pick_anchor_frame(
                    window_frames,
                    sahi_model,
                    ANCHOR_SAMPLE_STEP,
                )
            )
            print(
                f"\nFinestra {window_index}, shot {shot_index}: "
                f"anchor locale "
                f"{anchor_index}, detection YOLO={len(yolo_detections)}"
            )

            ranked_prompts: list[tuple[float, str]] = []
            if persistent_prompt is None:
                ranked_prompts = select_ranked_prompts(
                    anchor_frame,
                    yolo_detections,
                    sam_processor,
                    torch_device,
                )
                prompt_candidates = ranked_prompts[:MAX_PROMPT_ATTEMPTS]
            else:
                prompt_candidates = [
                    (
                        persistent_prompt_score
                        if persistent_prompt_score is not None
                        else -1.0,
                        persistent_prompt,
                    )
                ]

            outputs_per_frame = None
            selected_prompt = None
            selected_prompt_score = None
            selected_allowed_local_ids: set[int] | None = None
            prefix_recovery_applied = False

            with tempfile.TemporaryDirectory(
                prefix=f"sam3_window_{window_index:04d}_"
            ) as jpeg_directory:
                dump_window_to_jpeg(window_frames, jpeg_directory)

                for score, prompt in prompt_candidates:
                    candidate_outputs = run_sam3_video_window(
                        video_predictor,
                        jpeg_directory,
                        anchor_index,
                        prompt,
                    )
                    if candidate_outputs is not None:
                        allowed_ids = select_anchor_allowed_object_ids(
                            candidate_outputs.get(anchor_index),
                            yolo_detections,
                            height,
                            width,
                        )
                        if not allowed_ids:
                            print(
                                f"Prompt '{prompt}' rifiutato: le maschere "
                                "dell'anchor non coincidono con pannelli YOLO "
                                "oppure sono grafiche televisive."
                            )
                            continue
                        outputs_per_frame = candidate_outputs
                        selected_prompt = prompt
                        selected_prompt_score = (
                            score if score >= 0 else None
                        )
                        selected_allowed_local_ids = allowed_ids
                        break

                # Se il prompt persistente fallisce, classifica nuovamente
                # ed esclude il prompt appena fallito.
                if (
                    outputs_per_frame is None
                    and persistent_prompt is not None
                ):
                    failed_prompt = persistent_prompt
                    ranked_prompts = select_ranked_prompts(
                        anchor_frame,
                        yolo_detections,
                        sam_processor,
                        torch_device,
                    )
                    alternatives = [
                        item
                        for item in ranked_prompts
                        if item[1] != failed_prompt
                    ][:MAX_PROMPT_ATTEMPTS]

                    for score, prompt in alternatives:
                        candidate_outputs = run_sam3_video_window(
                            video_predictor,
                            jpeg_directory,
                            anchor_index,
                            prompt,
                        )
                        if candidate_outputs is not None:
                            allowed_ids = select_anchor_allowed_object_ids(
                                candidate_outputs.get(anchor_index),
                                yolo_detections,
                                height,
                                width,
                            )
                            if not allowed_ids:
                                print(
                                    f"Prompt '{prompt}' rifiutato: "
                                    "nessun pannello valido nell'anchor."
                                )
                                continue
                            outputs_per_frame = candidate_outputs
                            selected_prompt = prompt
                            selected_prompt_score = score
                            selected_allowed_local_ids = allowed_ids
                            break

                if (
                    outputs_per_frame is not None
                    and selected_prompt is not None
                    and selected_allowed_local_ids is not None
                ):
                    (
                        outputs_per_frame,
                        selected_allowed_local_ids,
                        recovered_anchor_index,
                        selected_prompt,
                        selected_prompt_score,
                    ) = try_prefix_recovery(
                        video_predictor=video_predictor,
                        jpeg_directory=jpeg_directory,
                        window_frames=window_frames,
                        primary_outputs=outputs_per_frame,
                        primary_allowed_ids=(
                            selected_allowed_local_ids
                        ),
                        prompt=selected_prompt,
                        prompt_score=selected_prompt_score,
                        detection_model=sahi_model,
                        sam_processor=sam_processor,
                        device=torch_device,
                        original_height=height,
                        original_width=width,
                    )
                    if recovered_anchor_index is not None:
                        anchor_index = recovered_anchor_index
                        prefix_recovery_applied = True

            anchor_frame_id = global_frame_id + anchor_index
            if outputs_per_frame is None:
                print(
                    f"Finestra {window_index}: nessun prompt valido."
                )
                persistent_prompt = None
                persistent_prompt_score = None
            else:
                persistent_prompt = selected_prompt
                persistent_prompt_score = selected_prompt_score

            produced_valid_mask = False
            component_resolver = ComponentTrackResolver()
            for local_frame_index, frame_bgr in enumerate(window_frames):
                frame_outputs = (
                    outputs_per_frame.get(local_frame_index)
                    if outputs_per_frame is not None
                    else None
                )
                masks, _, scores, local_object_ids = parse_video_output(
                    frame_outputs,
                    height,
                    width,
                )
                (
                    detections,
                    valid_sam_local_ids,
                    valid_component_local_ids,
                    valid_surface_track_ids,
                ) = (
                    postprocess_video_detections(
                        masks=masks,
                        scores=scores,
                        local_ids=local_object_ids,
                        allowed_local_ids=selected_allowed_local_ids,
                        window_index=window_index,
                        global_frame_id=global_frame_id,
                        component_resolver=component_resolver,
                        component_id_resolver=(
                            component_id_resolver
                        ),
                        surface_id_resolver=surface_id_resolver,
                    )
                )

                if len(detections) > 0:
                    produced_valid_mask = True

                exporter.write_frame(
                    frame_id=global_frame_id,
                    timestamp_seconds=global_frame_id / fps,
                    window_index=window_index,
                    shot_index=shot_index,
                    anchor_frame_id=anchor_frame_id,
                    anchor_strategy=(
                        "prefix_recovery"
                        if prefix_recovery_applied
                        else "primary"
                    ),
                    prompt=selected_prompt,
                    prompt_score=selected_prompt_score,
                    detections=detections,
                    sam_local_ids=valid_sam_local_ids,
                    component_local_ids=(
                        valid_component_local_ids
                    ),
                    surface_track_ids=valid_surface_track_ids,
                )
                video_writer.write(
                    annotate_frame(
                        frame_bgr,
                        detections,
                        valid_surface_track_ids,
                    )
                )
                global_frame_id += 1
                progress.update(1)

            if not produced_valid_mask:
                persistent_prompt = None
                persistent_prompt_score = None
                print(
                    f"Finestra {window_index}: nessuna maschera valida; "
                    "il prompt verrà rieletto."
                )

            window_index += 1
            free_vram()
            if video_finished and pending_frame is None:
                break

    finally:
        capture.release()
        video_writer.release()
        progress.close()
        exporter.close()
        del (
            sam_processor,
            sam_image_model,
            video_predictor,
            sahi_model,
        )
        free_vram()

    validate_export(OUTPUT_ROOT)
    print(f"Preview: {OUTPUT_VIDEO_PATH}")
    print(f"JSONL: {JSONL_PATH}")
    print(f"Manifest: {VIDEO_INFO_PATH}")
    print(f"Maschere: {MASK_DIR}")


if __name__ == "__main__":
    process_video()
