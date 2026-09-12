"""
Consolida più export DL consecutivi in un unico dataset per la pipeline SII.

Il consolidatore:
1. valida video_info.json, detections.jsonl e tutte le maschere PNG;
2. riallinea frame, timestamp, finestre, shot e anchor;
3. riconcilia track_id e surface_track_id al confine tramite IoU;
4. copia le maschere con nomi globalmente univoci;
5. concatena facoltativamente i video originali senza ricodifica;
6. genera manifest, mapping degli ID e report di validazione.

Gli export sorgente non vengono modificati.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import struct
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


CONSOLIDATED_SCHEMA_VERSION = "sii-dl-consolidated-1.0"
DEFAULT_BOUNDARY_FRAMES = 5
DEFAULT_TRACK_IOU_THRESHOLD = 0.25
DEFAULT_SURFACE_IOU_THRESHOLD = 0.25
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass
class SegmentData:
    index: int
    root: Path
    source_video: Path | None
    info: dict[str, Any]
    rows: list[dict[str, Any]]
    track_ids: set[int]
    surface_ids: set[int]
    mask_count: int
    issues: list[str]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Consolida export DL consecutivi e prepara il dataset SII."
        )
    )
    parser.add_argument(
        "--segment",
        action="append",
        type=Path,
        required=True,
        help=(
            "Cartella dl_output sorgente. Ripetere l'opzione nell'ordine "
            "temporale."
        ),
    )
    parser.add_argument(
        "--video",
        action="append",
        type=Path,
        help=(
            "Video originale del segmento, nello stesso ordine di --segment. "
            "L'opzione è facoltativa."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            project_root
            / "data"
            / "ingestion"
            / "dl"
            / "consolidated"
        ),
        help=(
            "Cartella di destinazione "
            "(default: data/ingestion/dl/consolidated)."
        ),
    )
    parser.add_argument(
        "--boundary-frames",
        type=int,
        default=DEFAULT_BOUNDARY_FRAMES,
        help="Frame usati per riconciliare gli ID ai confini.",
    )
    parser.add_argument(
        "--track-iou",
        type=float,
        default=DEFAULT_TRACK_IOU_THRESHOLD,
        help="IoU minima per riconciliare track_id.",
    )
    parser.add_argument(
        "--surface-iou",
        type=float,
        default=DEFAULT_SURFACE_IOU_THRESHOLD,
        help="IoU minima per riconciliare surface_track_id.",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Non concatena i video originali.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sostituisce la cartella di destinazione se esiste.",
    )
    args = parser.parse_args()

    if args.video is None:
        args.video = []

    if args.video and len(args.video) != len(args.segment):
        parser.error(
            "Il numero di --video deve coincidere con il numero di --segment."
        )
    if args.boundary_frames < 1:
        parser.error("--boundary-frames deve essere almeno 1.")
    for name in ("track_iou", "surface_iou"):
        value = float(getattr(args, name))
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} deve essere tra 0 e 1.")
    return args


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSON non leggibile: {path}") from exc


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    raise ValueError(
                        f"Riga vuota in {path}, linea {line_number}."
                    )
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSONL non valido: {path}, linea {line_number}."
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"Record non-oggetto: {path}, linea {line_number}."
                    )
                rows.append(row)
    except OSError as exc:
        raise ValueError(f"JSONL non leggibile: {path}") from exc
    return rows


def read_png_size(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as stream:
            header = stream.read(24)
    except OSError as exc:
        raise ValueError(f"Maschera non leggibile: {path}") from exc
    if len(header) != 24 or header[:8] != PNG_SIGNATURE:
        raise ValueError(f"File non PNG o troncato: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def resolve_mask_path(root: Path, relative_path: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"mask_path esce dalla cartella sorgente: {relative_path}"
        ) from exc
    return candidate


def validate_segment(
    index: int,
    root: Path,
    source_video: Path | None,
) -> SegmentData:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Cartella segmento inesistente: {root}")
    info_path = root / "video_info.json"
    jsonl_path = root / "detections.jsonl"
    mask_directory = root / "masks"
    if not info_path.is_file() or not jsonl_path.is_file():
        raise ValueError(
            f"Export incompleto in {root}: mancano manifest o JSONL."
        )
    if not mask_directory.is_dir():
        raise ValueError(f"Cartella masks mancante: {mask_directory}")

    info = load_json(info_path)
    rows = load_jsonl(jsonl_path)
    width = int(info.get("width", 0))
    height = int(info.get("height", 0))
    fps = float(info.get("fps", 0.0))
    declared_frames = int(info.get("declared_total_frames", -1))
    processed_frames = int(info.get("processed_frames", len(rows)))
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError(f"Metadati video non validi in {info_path}")
    if declared_frames != len(rows) or processed_frames != len(rows):
        raise ValueError(
            f"Conteggio frame incoerente in {root}: dichiarati "
            f"{declared_frames}, processati {processed_frames}, JSONL "
            f"{len(rows)}."
        )

    track_ids: set[int] = set()
    surface_ids: set[int] = set()
    referenced_masks: set[str] = set()
    frame_track_pairs: set[tuple[int, int]] = set()
    issues: list[str] = []
    for expected_frame_id, row in enumerate(rows):
        frame_id = int(row.get("frame_id", -1))
        if frame_id != expected_frame_id:
            raise ValueError(
                f"frame_id discontinuo in {root}: atteso "
                f"{expected_frame_id}, trovato {frame_id}."
            )
        panels = row.get("panels")
        if not isinstance(panels, list):
            raise ValueError(
                f"panels non è una lista: segmento {index}, frame {frame_id}."
            )
        for panel in panels:
            track_id = int(panel["track_id"])
            surface_id = int(panel["surface_track_id"])
            pair = (frame_id, track_id)
            if pair in frame_track_pairs:
                raise ValueError(
                    f"track_id {track_id} duplicato al frame {frame_id}."
                )
            frame_track_pairs.add(pair)
            track_ids.add(track_id)
            surface_ids.add(surface_id)

            bbox = panel.get("bbox", [])
            if len(bbox) != 4:
                raise ValueError(
                    f"bbox non valida al frame {frame_id}, track {track_id}."
                )
            x1, y1, x2, y2 = map(float, bbox)
            if not (
                0.0 <= x1 < x2 <= width
                and 0.0 <= y1 < y2 <= height
            ):
                raise ValueError(
                    f"bbox fuori frame al frame {frame_id}, track {track_id}."
                )
            quad = panel.get("quad", [])
            if not panel.get("quad_valid") or len(quad) != 4:
                raise ValueError(
                    f"quad non valida al frame {frame_id}, track {track_id}."
                )

            relative_mask_path = str(panel.get("mask_path", ""))
            if not relative_mask_path:
                raise ValueError(
                    f"mask_path assente al frame {frame_id}, track {track_id}."
                )
            if relative_mask_path in referenced_masks:
                raise ValueError(
                    f"Maschera referenziata due volte: {relative_mask_path}"
                )
            referenced_masks.add(relative_mask_path)
            mask_path = resolve_mask_path(root, relative_mask_path)
            if not mask_path.is_file():
                raise ValueError(f"Maschera mancante: {mask_path}")
            mask_width, mask_height = read_png_size(mask_path)
            if (mask_width, mask_height) != (width, height):
                raise ValueError(
                    f"Dimensione maschera errata: {mask_path}, "
                    f"{mask_width}x{mask_height}, atteso {width}x{height}."
                )

    actual_masks = {
        str(path.relative_to(root)).replace("\\", "/")
        for path in mask_directory.glob("*.png")
    }
    unreferenced = actual_masks - referenced_masks
    if unreferenced:
        issues.append(
            f"{len(unreferenced)} maschere PNG non referenziate dal JSONL."
        )
    if int(info.get("saved_masks", len(referenced_masks))) != len(
        referenced_masks
    ):
        raise ValueError(
            f"saved_masks incoerente in {root}: manifest "
            f"{info.get('saved_masks')}, riferimenti {len(referenced_masks)}."
        )

    if source_video is not None:
        source_video = source_video.resolve()
        if not source_video.is_file():
            raise ValueError(f"Video sorgente inesistente: {source_video}")

    return SegmentData(
        index=index,
        root=root,
        source_video=source_video,
        info=info,
        rows=rows,
        track_ids=track_ids,
        surface_ids=surface_ids,
        mask_count=len(referenced_masks),
        issues=issues,
    )


def assert_compatible_segments(segments: list[SegmentData]) -> None:
    if len(segments) < 2:
        raise ValueError("Servono almeno due segmenti da consolidare.")
    reference = segments[0].info
    for segment in segments[1:]:
        for key in ("width", "height", "bbox_format", "quad_order"):
            if segment.info.get(key) != reference.get(key):
                raise ValueError(
                    f"Segmenti incompatibili per {key}: "
                    f"{reference.get(key)} != {segment.info.get(key)}."
                )
        if abs(float(segment.info["fps"]) - float(reference["fps"])) > 1e-6:
            raise ValueError("I segmenti hanno FPS differenti.")


def bbox_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def median_box(boxes: list[list[float]]) -> list[float]:
    ordered_coordinates = [
        sorted(float(box[index]) for box in boxes)
        for index in range(4)
    ]
    medians: list[float] = []
    for values in ordered_coordinates:
        middle = len(values) // 2
        if len(values) % 2:
            medians.append(values[middle])
        else:
            medians.append((values[middle - 1] + values[middle]) / 2.0)
    return medians


def union_boxes(boxes: list[list[float]]) -> list[float]:
    return [
        min(float(box[0]) for box in boxes),
        min(float(box[1]) for box in boxes),
        max(float(box[2]) for box in boxes),
        max(float(box[3]) for box in boxes),
    ]


def boundary_representatives(
    rows: list[dict[str, Any]],
    id_key: str,
    boundary_frames: int,
    from_end: bool,
) -> dict[int, list[float]]:
    selected_rows = (
        rows[-boundary_frames:] if from_end else rows[:boundary_frames]
    )
    boxes_per_id_per_frame: dict[int, list[list[float]]] = defaultdict(list)
    for row in selected_rows:
        frame_boxes: dict[int, list[list[float]]] = defaultdict(list)
        for panel in row["panels"]:
            frame_boxes[int(panel[id_key])].append(panel["bbox"])
        for object_id, boxes in frame_boxes.items():
            boxes_per_id_per_frame[object_id].append(union_boxes(boxes))
    return {
        object_id: median_box(boxes)
        for object_id, boxes in boxes_per_id_per_frame.items()
        if boxes
    }


def greedy_boundary_matches(
    previous_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    id_key: str,
    boundary_frames: int,
    minimum_iou: float,
) -> list[dict[str, Any]]:
    previous_boxes = boundary_representatives(
        previous_rows,
        id_key,
        boundary_frames,
        from_end=True,
    )
    current_boxes = boundary_representatives(
        current_rows,
        id_key,
        boundary_frames,
        from_end=False,
    )
    candidates: list[tuple[float, int, int]] = []
    for previous_id, previous_box in previous_boxes.items():
        for current_id, current_box in current_boxes.items():
            iou = bbox_iou(previous_box, current_box)
            if iou >= minimum_iou:
                candidates.append((iou, previous_id, current_id))
    candidates.sort(reverse=True)

    used_previous: set[int] = set()
    used_current: set[int] = set()
    matches: list[dict[str, Any]] = []
    for iou, previous_id, current_id in candidates:
        if previous_id in used_previous or current_id in used_current:
            continue
        used_previous.add(previous_id)
        used_current.add(current_id)
        matches.append(
            {
                "previous_global_id": previous_id,
                "current_local_id": current_id,
                "iou": round(float(iou), 6),
            }
        )
    matches.sort(key=lambda item: int(item["current_local_id"]))
    return matches


def allocate_id_map(
    local_ids: set[int],
    matches: list[dict[str, Any]],
    next_global_id: int,
) -> tuple[dict[int, int], int]:
    id_map = {
        int(match["current_local_id"]): int(
            match["previous_global_id"]
        )
        for match in matches
    }
    for local_id in sorted(local_ids):
        if local_id in id_map:
            continue
        id_map[local_id] = next_global_id
        next_global_id += 1
    return id_map, next_global_id


def copy_and_remap_segment(
    segment: SegmentData,
    temporary_root: Path,
    frame_offset: int,
    window_offset: int,
    shot_offset: int,
    track_map: dict[int, int],
    surface_map: dict[int, int],
    output_stream: Any,
) -> tuple[list[dict[str, Any]], int]:
    output_masks = temporary_root / "masks"
    remapped_rows: list[dict[str, Any]] = []
    copied_masks = 0
    fps = float(segment.info["fps"])

    for source_row in segment.rows:
        row = copy.deepcopy(source_row)
        source_frame_id = int(source_row["frame_id"])
        global_frame_id = frame_offset + source_frame_id
        row["source_segment_index"] = segment.index
        row["source_frame_id"] = source_frame_id
        row["source_timestamp_seconds"] = source_row.get(
            "timestamp_seconds"
        )
        row["frame_id"] = global_frame_id
        row["timestamp_seconds"] = round(global_frame_id / fps, 6)
        row["window_index"] = (
            window_offset + int(source_row["window_index"])
        )
        row["shot_index"] = shot_offset + int(source_row["shot_index"])
        row["anchor_frame_id"] = (
            frame_offset + int(source_row["anchor_frame_id"])
        )

        for panel in row["panels"]:
            source_track_id = int(panel["track_id"])
            source_surface_id = int(panel["surface_track_id"])
            global_track_id = track_map[source_track_id]
            global_surface_id = surface_map[source_surface_id]
            source_mask_relative = str(panel["mask_path"])
            source_mask_path = resolve_mask_path(
                segment.root,
                source_mask_relative,
            )
            target_mask_name = (
                f"frame_{global_frame_id:06d}_"
                f"track_{global_track_id:06d}.png"
            )
            target_mask_path = output_masks / target_mask_name
            if target_mask_path.exists():
                raise ValueError(
                    f"Collisione maschera consolidata: {target_mask_path}"
                )
            shutil.copy2(source_mask_path, target_mask_path)
            copied_masks += 1

            panel["source_track_id"] = source_track_id
            panel["source_surface_track_id"] = source_surface_id
            panel["source_mask_path"] = source_mask_relative
            panel["track_id"] = global_track_id
            panel["surface_track_id"] = global_surface_id
            panel["mask_path"] = f"masks/{target_mask_name}"

        output_stream.write(
            json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            + "\n"
        )
        remapped_rows.append(row)

    return remapped_rows, copied_masks


def concat_videos(
    source_videos: list[Path],
    destination: Path,
    working_directory: Path,
) -> None:
    concat_file = working_directory / "ffmpeg_concat.txt"
    concat_lines: list[str] = []
    for video in source_videos:
        posix_path = video.resolve().as_posix()
        if "'" in posix_path:
            raise ValueError(
                "Il percorso video contiene un apostrofo non supportato: "
                f"{video}"
            )
        concat_lines.append(f"file '{posix_path}'")
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        "-y",
        str(destination),
    ]
    try:
        try:
            subprocess.run(command, check=True)
        except FileNotFoundError as exc:
            raise ValueError(
                "ffmpeg non trovato: usare --skip-video oppure installarlo."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise ValueError("Concatenazione video fallita.") from exc
    finally:
        concat_file.unlink(missing_ok=True)


def ffprobe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_frames,duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"ffprobe fallito per {path}") from exc
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise ValueError(f"Nessuno stream video in {path}")
    return streams[0]


def prepare_output_directory(
    output_root: Path,
    input_roots: list[Path],
    overwrite: bool,
) -> Path:
    output_root = output_root.resolve()
    input_resolved = {path.resolve() for path in input_roots}
    if output_root in input_resolved:
        raise ValueError(
            "La destinazione non può coincidere con un export sorgente."
        )
    if output_root.exists():
        if not overwrite:
            raise ValueError(
                f"La destinazione esiste già: {output_root}. "
                "Usare --overwrite per sostituirla."
            )
        if not output_root.is_dir():
            raise ValueError(
                f"La destinazione esiste e non è una cartella: {output_root}"
            )
        shutil.rmtree(output_root)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}_building_",
            dir=output_root.parent,
        )
    )
    (temporary_root / "masks").mkdir()
    return temporary_root


def consolidate(args: argparse.Namespace) -> dict[str, Any]:
    segment_roots = [path.resolve() for path in args.segment]
    source_videos: list[Path | None]
    if args.video:
        source_videos = [path.resolve() for path in args.video]
    else:
        source_videos = [None] * len(segment_roots)

    segments = [
        validate_segment(index, root, source_videos[index])
        for index, root in enumerate(segment_roots)
    ]
    assert_compatible_segments(segments)

    output_root = args.output.resolve()
    temporary_root = prepare_output_directory(
        output_root,
        segment_roots,
        args.overwrite,
    )
    completed = False
    try:
        fps = float(segments[0].info["fps"])
        width = int(segments[0].info["width"])
        height = int(segments[0].info["height"])
        frame_offset = 0
        next_track_id = 1
        next_surface_id = 1
        previous_global_rows: list[dict[str, Any]] | None = None
        previous_max_window = -1
        previous_max_shot = -1
        total_masks = 0
        segment_manifests: list[dict[str, Any]] = []
        id_mappings: list[dict[str, Any]] = []

        detections_path = temporary_root / "detections.jsonl"
        with detections_path.open("w", encoding="utf-8") as output_stream:
            for segment in segments:
                if segment.index == 0:
                    track_map, next_track_id = allocate_id_map(
                        segment.track_ids,
                        [],
                        next_track_id,
                    )
                    surface_map, next_surface_id = allocate_id_map(
                        segment.surface_ids,
                        [],
                        next_surface_id,
                    )
                    track_matches: list[dict[str, Any]] = []
                    surface_matches: list[dict[str, Any]] = []
                    boundary_continuous = False
                    window_offset = 0
                    shot_offset = 0
                else:
                    if previous_global_rows is None:
                        raise RuntimeError("Stato consolidatore incoerente.")
                    track_matches = greedy_boundary_matches(
                        previous_global_rows,
                        segment.rows,
                        "track_id",
                        args.boundary_frames,
                        args.track_iou,
                    )
                    surface_matches = greedy_boundary_matches(
                        previous_global_rows,
                        segment.rows,
                        "surface_track_id",
                        args.boundary_frames,
                        args.surface_iou,
                    )
                    track_map, next_track_id = allocate_id_map(
                        segment.track_ids,
                        track_matches,
                        next_track_id,
                    )
                    surface_map, next_surface_id = allocate_id_map(
                        segment.surface_ids,
                        surface_matches,
                        next_surface_id,
                    )
                    boundary_continuous = bool(
                        track_matches or surface_matches
                    )
                    current_min_window = min(
                        int(row["window_index"]) for row in segment.rows
                    )
                    current_min_shot = min(
                        int(row["shot_index"]) for row in segment.rows
                    )
                    window_offset = (
                        previous_max_window + 1 - current_min_window
                    )
                    shot_offset = (
                        previous_max_shot
                        if boundary_continuous
                        else previous_max_shot + 1
                    ) - current_min_shot

                remapped_rows, copied_masks = copy_and_remap_segment(
                    segment=segment,
                    temporary_root=temporary_root,
                    frame_offset=frame_offset,
                    window_offset=window_offset,
                    shot_offset=shot_offset,
                    track_map=track_map,
                    surface_map=surface_map,
                    output_stream=output_stream,
                )
                total_masks += copied_masks
                previous_global_rows = remapped_rows
                previous_max_window = max(
                    int(row["window_index"]) for row in remapped_rows
                )
                previous_max_shot = max(
                    int(row["shot_index"]) for row in remapped_rows
                )
                segment_frame_count = len(segment.rows)
                segment_manifests.append(
                    {
                        "segment_index": segment.index,
                        "export_root": str(segment.root),
                        "source_video": (
                            str(segment.source_video)
                            if segment.source_video is not None
                            else None
                        ),
                        "source_schema_version": segment.info.get(
                            "schema_version"
                        ),
                        "source_frames": segment_frame_count,
                        "global_frame_start": frame_offset,
                        "global_frame_end": (
                            frame_offset + segment_frame_count - 1
                        ),
                        "global_timestamp_start": round(
                            frame_offset / fps,
                            6,
                        ),
                        "global_timestamp_end": round(
                            (
                                frame_offset
                                + segment_frame_count
                                - 1
                            )
                            / fps,
                            6,
                        ),
                        "window_offset": window_offset,
                        "shot_offset": shot_offset,
                        "boundary_continuous": boundary_continuous,
                        "panel_masks": segment.mask_count,
                        "validation_warnings": segment.issues,
                    }
                )
                id_mappings.append(
                    {
                        "segment_index": segment.index,
                        "track_matches_at_boundary": track_matches,
                        "surface_matches_at_boundary": surface_matches,
                        "track_id_map": {
                            str(key): value
                            for key, value in sorted(track_map.items())
                        },
                        "surface_track_id_map": {
                            str(key): value
                            for key, value in sorted(surface_map.items())
                        },
                    }
                )
                frame_offset += segment_frame_count

        total_frames = frame_offset
        merged_video_path: Path | None = None
        merged_video_probe: dict[str, Any] | None = None
        available_videos = [
            segment.source_video
            for segment in segments
            if segment.source_video is not None
        ]
        if not args.skip_video and len(available_videos) == len(segments):
            merged_video_path = temporary_root / "video_inferenza_full.mp4"
            concat_videos(
                [path for path in available_videos if path is not None],
                merged_video_path,
                temporary_root,
            )
            merged_video_probe = ffprobe_video(merged_video_path)
            probed_frames = int(merged_video_probe.get("nb_frames", -1))
            if probed_frames != total_frames:
                raise ValueError(
                    f"Video consolidato con {probed_frames} frame, "
                    f"attesi {total_frames}."
                )

        all_rows = load_jsonl(detections_path)
        if len(all_rows) != total_frames:
            raise ValueError(
                f"JSONL consolidato con {len(all_rows)} record, "
                f"attesi {total_frames}."
            )
        panel_count = sum(len(row["panels"]) for row in all_rows)
        if panel_count != total_masks:
            raise ValueError(
                f"Pannelli {panel_count} != maschere copiate {total_masks}."
            )
        duplicate_frame_tracks = sum(
            count - 1
            for count in Counter(
                (int(row["frame_id"]), int(panel["track_id"]))
                for row in all_rows
                for panel in row["panels"]
            ).values()
            if count > 1
        )
        if duplicate_frame_tracks:
            raise ValueError(
                f"{duplicate_frame_tracks} track duplicati dopo il merge."
            )

        manifest = {
            "schema_version": CONSOLIDATED_SCHEMA_VERSION,
            "source_video": (
                "video_inferenza_full.mp4"
                if merged_video_path is not None
                else None
            ),
            "fps": fps,
            "width": width,
            "height": height,
            "declared_total_frames": total_frames,
            "processed_frames": total_frames,
            "duration_seconds": round(total_frames / fps, 6),
            "frame_index_base": 0,
            "bbox_format": segments[0].info["bbox_format"],
            "quad_order": segments[0].info["quad_order"],
            "saved_masks": total_masks,
            "unique_track_ids": len(
                {
                    int(panel["track_id"])
                    for row in all_rows
                    for panel in row["panels"]
                }
            ),
            "unique_surface_track_ids": len(
                {
                    int(panel["surface_track_id"])
                    for row in all_rows
                    for panel in row["panels"]
                }
            ),
            "tracking": {
                "render_key": "track_id",
                "recommendation_key": "surface_track_id",
                "boundary_track_iou": args.track_iou,
                "boundary_surface_iou": args.surface_iou,
                "boundary_frames": args.boundary_frames,
            },
            "segments": segment_manifests,
        }
        (temporary_root / "video_info.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (temporary_root / "id_mapping.json").write_text(
            json.dumps(
                {
                    "schema_version": "sii-id-mapping-1.0",
                    "segments": id_mappings,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        validation_report = {
            "status": "valid",
            "frames": total_frames,
            "duration_seconds": round(total_frames / fps, 6),
            "panels": panel_count,
            "mask_files": len(
                list((temporary_root / "masks").glob("*.png"))
            ),
            "nonempty_frames": sum(bool(row["panels"]) for row in all_rows),
            "empty_frames": sum(not row["panels"] for row in all_rows),
            "duplicate_frame_track_pairs": duplicate_frame_tracks,
            "merged_video": (
                merged_video_probe
                if merged_video_probe is not None
                else "skipped"
            ),
            "segment_validation": [
                {
                    "segment_index": segment.index,
                    "issues": segment.issues,
                }
                for segment in segments
            ],
            "boundary_reconciliation": [
                {
                    "segment_index": mapping["segment_index"],
                    "track_matches": mapping[
                        "track_matches_at_boundary"
                    ],
                    "surface_matches": mapping[
                        "surface_matches_at_boundary"
                    ],
                }
                for mapping in id_mappings[1:]
            ],
        }
        (temporary_root / "validation_report.json").write_text(
            json.dumps(
                validation_report,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        temporary_root.replace(output_root)
        completed = True
        return {
            "output_root": str(output_root),
            **validation_report,
            "unique_track_ids": manifest["unique_track_ids"],
            "unique_surface_track_ids": manifest[
                "unique_surface_track_ids"
            ],
        }
    finally:
        if not completed and temporary_root.exists():
            shutil.rmtree(temporary_root)


def main() -> None:
    args = parse_args()
    result = consolidate(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
