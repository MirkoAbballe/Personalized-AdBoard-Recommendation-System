from __future__ import annotations

import tempfile
import unittest
from unittest import mock
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from sii_pipeline.advertising import (
    CREATIVE_SIZE,
    DEFAULT_DATASET_ROOT,
    SurfaceObservation,
    SurfacePhaseLock,
    _surface_strip_edges,
    adapt_creative_to_aspect,
    composite_surface_phase_locked,
    create_product_creative,
    quad_dimensions,
    select_creative_for_aspect,
    select_ad_items,
    surface_observations,
)


class AdvertisingPipelineTest(unittest.TestCase):
    def test_strip_edges_follow_a_corner_without_following_an_occluder(self):
        mask = np.zeros((200, 420), dtype=np.uint8)
        expected = 30 + np.maximum(0, np.arange(420) - 120) * 0.3
        for x in range(20, 401):
            y = int(expected[x])
            mask[y:y + 40, x] = 255
        # Un giocatore nasconde il bordo inferiore, non cambia il piano LED.
        mask[85:140, 250:265] = 0
        edges = _surface_strip_edges(mask, 10)
        self.assertIsNotNone(edges)
        for x in (50, 100, 180, 257, 340, 385):
            self.assertAlmostEqual(float(edges[0, x]), expected[x] + 10, delta=3)
            self.assertAlmostEqual(float(edges[1, x]), expected[x] + 49, delta=3)

    def test_strip_render_keeps_text_centered_despite_wrong_quad_angle(self):
        mask = np.zeros((220, 420), dtype=np.uint8)
        top = 30 + np.maximum(0, np.arange(420) - 120) * 0.3
        for x in range(20, 401):
            y = int(top[x])
            mask[y:y + 40, x] = 255
        mask[85:140, 250:265] = 0
        observation = SurfaceObservation(
            projection_id=1, surface_id=1,
            quad=np.asarray([[20, 10], [400, 180], [400, 210], [20, 40]], dtype=np.float32),
            roi=(0, 0, 420, 220), mask=mask, confidence=1,
            visible_area=int(np.count_nonzero(mask)), quality_score=1,
            strip_edges=_surface_strip_edges(mask, 0),
        )
        creative = np.zeros((100, 1200, 3), dtype=np.uint8)
        creative[40:60] = 255
        frame = np.zeros((220, 420, 3), dtype=np.uint8)
        tracker = SurfacePhaseLock(420, 220)
        tracker.start_frame(frame[:, :, 0], shot_id=0, frame_index=0)
        state = tracker.update(observation, creative)
        composite_surface_phase_locked(frame, observation, creative, state, tracker)
        for x in (55, 100, 180, 310, 370):
            visible_text = np.flatnonzero(frame[:, x, 0] > 150)
            self.assertGreater(len(visible_text), 2)
            self.assertAlmostEqual(float(visible_text.mean()), top[x] + 19.5, delta=3)
        self.assertEqual(int(frame[95:110, 254:261].max()), 0)
        self.assertEqual(int(frame[200, 50].max()), 0)

    def test_strip_geometry_rejects_empty_or_vertical_masks(self):
        self.assertIsNone(_surface_strip_edges(np.zeros((100, 200), dtype=np.uint8), 0))
        self.assertIsNone(_surface_strip_edges(np.full((200, 40), 255, dtype=np.uint8), 0))

    def test_strip_edges_bridge_a_wide_gap_without_extrapolated_crossing(self):
        mask = np.zeros((240, 1000), dtype=np.uint8)
        for x in range(1000):
            if 480 <= x < 740:
                continue
            top = int(20 + 0.15 * x)
            mask[top:top + 40, x] = 255
        edges = _surface_strip_edges(mask, 0)
        self.assertIsNotNone(edges)
        self.assertTrue(np.all(edges[1] - edges[0] > 35))
        self.assertAlmostEqual(float(edges[0, 600]), 110, delta=2)

    def test_aspect_padding_does_not_repeat_letters_or_cta(self):
        creative = np.full((100, 400, 3), 40, dtype=np.uint8)
        creative[20:80, 4:15] = 255
        creative[20:80, 385:396] = 255
        wide = adapt_creative_to_aspect(creative, 8, canvas_height=100)
        self.assertEqual(int(wide[:, :200].max()), 40)
        self.assertEqual(int(wide[:, 600:].max()), 40)
        self.assertEqual(int(wide[:, 200:600].max()), 255)
        creative[4:15, 20:380] = 255
        creative[85:96, 20:380] = 255
        tall = adapt_creative_to_aspect(creative, 2, canvas_height=100)
        self.assertEqual(int(tall[:25].max()), 40)
        self.assertEqual(int(tall[75:].max()), 40)

    def test_default_dl_dataset_uses_the_ingestion_area(self) -> None:
        self.assertEqual(
            DEFAULT_DATASET_ROOT.parts[-4:],
            ("data", "ingestion", "dl", "consolidated"),
        )

    def test_ad_selection_keeps_top_item_and_adds_category_diversity(self):
        ranked = [
            {
                "item_id": "a",
                "category": "technology",
                "recommendation_score": 0.91,
            },
            {
                "item_id": "b",
                "category": "technology",
                "recommendation_score": 0.89,
            },
            {
                "item_id": "c",
                "category": "sport",
                "recommendation_score": 0.83,
            },
            {
                "item_id": "d",
                "category": "food",
                "recommendation_score": 0.59,
            },
        ]

        selected = select_ad_items(
            ranked,
            max_creatives=3,
            min_score=0.60,
        )

        self.assertEqual(
            [item["item_id"] for item in selected],
            ["a", "c", "b"],
        )
        self.assertEqual(selected[0]["ad_rank"], 1)
        self.assertEqual(selected[1]["ad_rank"], 3)

    def test_creative_is_single_and_extended_to_target_aspect(self) -> None:
        creative = np.zeros((100, 400, 3), dtype=np.uint8)
        cv2.circle(creative, (200, 50), 28, (0, 0, 255), -1)

        adapted = adapt_creative_to_aspect(
            creative,
            20.0,
            canvas_height=100,
        )

        self.assertEqual(adapted.shape[:2], (100, 2000))
        red = (
            (adapted[:, :, 2] > 200)
            & (adapted[:, :, 1] < 30)
            & (adapted[:, :, 0] < 30)
        ).astype(np.uint8)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(
            red
        )
        components = [
            row for row in stats[1:] if int(row[cv2.CC_STAT_AREA]) > 100
        ]
        self.assertEqual(component_count - 1, 1)
        self.assertEqual(len(components), 1)
        for component in components:
            width = int(component[cv2.CC_STAT_WIDTH])
            height = int(component[cv2.CC_STAT_HEIGHT])
            self.assertLess(width, height * 2)
            self.assertGreater(height, width // 2)

    def test_soft_anchor_corrects_drift_and_rejects_geometry_jump(self) -> None:
        initial_quad = np.asarray(
            [[20, 40], [220, 40], [220, 70], [20, 70]],
            dtype=np.float32,
        )
        drifted_quad = initial_quad + np.asarray([5, 0], dtype=np.float32)
        tracker = SurfacePhaseLock(640, 360)
        corrected = tracker._anchor_translation(
            drifted_quad,
            initial_quad,
        )
        self.assertLess(float(corrected[:, 0].mean()), 125.0)
        self.assertGreater(float(corrected[:, 0].mean()), 120.0)

        implausible_measurement = np.asarray(
            [[90, 10], [120, 10], [120, 110], [90, 110]],
            dtype=np.float32,
        )
        rejected = tracker._anchor_translation(
            drifted_quad,
            implausible_measurement,
        )
        np.testing.assert_allclose(rejected, drifted_quad)

    def test_anchor_does_not_slide_along_panel_cut_by_frame_border(self) -> None:
        # Pannello che esce dal frame: il centro della quad SAM3 non e' il
        # centro fisico, quindi lungo l'asse non si deve correggere nulla.
        tracker = SurfacePhaseLock(640, 360)
        predicted = np.asarray(
            [[-300, 200], [500, 200], [500, 230], [-300, 230]],
            dtype=np.float32,
        )
        clipped_measurement = np.asarray(
            [[0, 201], [500, 201], [500, 231], [0, 231]],
            dtype=np.float32,
        )
        anchored = tracker._anchor_translation(predicted, clipped_measurement)
        np.testing.assert_allclose(anchored[:, 0], predicted[:, 0], atol=1e-4)

    def test_strip_phase_follows_camera_motion(self) -> None:
        tracker = SurfacePhaseLock(640, 360)
        texture = np.zeros((160, 1600, 3), dtype=np.uint8)
        edges = np.stack(
            (np.full(400, 100.0), np.full(400, 140.0))
        ).astype(np.float32)
        quad = np.asarray(
            [[50, 100], [350, 100], [350, 140], [50, 140]], dtype=np.float32
        )
        phase, density = tracker._track_strip_phase(
            None, edges, 0, quad, texture, None
        )
        self.assertIsNotNone(phase)
        state = mock.Mock(
            strip_phase=phase,
            phase_density=density,
            strip_x0=0,
            texture=texture,
        )
        motion = np.asarray(
            [[1, 0, 7.0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
        )
        moved, _ = tracker._track_strip_phase(
            state, edges, 7, quad, texture, motion
        )
        # La stessa colonna fisica (x -> x + 7) mantiene la stessa fase U.
        np.testing.assert_allclose(moved[:300], phase[:300], atol=1e-3)

    def test_wide_surface_filter_reduces_mask_jitter(self) -> None:
        previous = np.asarray(
            [[20, 40], [1020, 30], [1010, 90], [25, 100]],
            dtype=np.float32,
        )
        measurement = previous + np.asarray([20, 4], dtype=np.float32)

        smoothed = SurfacePhaseLock._smooth_screen_surface(
            previous,
            measurement,
            alpha=0.25,
        )

        raw_shift = np.mean(measurement - previous, axis=0)
        filtered_shift = np.mean(smoothed - previous, axis=0)
        self.assertLess(
            float(np.linalg.norm(filtered_shift)),
            float(np.linalg.norm(raw_shift)),
        )
        np.testing.assert_allclose(
            filtered_shift,
            raw_shift * 0.25,
            atol=0.05,
        )

    def test_creative_has_expected_billboard_ratio_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "creative.png"
            create_product_creative(
                {
                    "item_id": "demo",
                    "title": "Prodotto dimostrativo",
                    "category": "sport",
                    "price": 24.99,
                    "image_url": "",
                },
                output,
            )

            self.assertTrue(output.exists())
            with Image.open(output) as image:
                self.assertEqual(image.size, CREATIVE_SIZE)
                self.assertEqual(image.mode, "RGB")

    def test_product_image_is_visible_and_layout_depends_on_aspect(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "creative.png"
            product_image = Image.new("RGB", (200, 200), (220, 20, 20))
            create_product_creative(
                {
                    "item_id": "demo",
                    "title": "Prodotto dimostrativo",
                    "category": "technology",
                    "price": 24.99,
                    "recommendation_score": 0.85,
                },
                output,
                product_image=product_image,
                download_product_image=False,
            )
            with Image.open(output) as image:
                red, green, blue = image.getpixel((214, 200))
                self.assertGreater(red, 180)
                self.assertLess(green, 60)
                self.assertLess(blue, 60)

        bundle = {
            "product": np.zeros((40, 160, 3), dtype=np.uint8),
            "compact": np.zeros((40, 320, 3), dtype=np.uint8),
            "category": np.zeros((40, 600, 3), dtype=np.uint8),
        }
        self.assertEqual(select_creative_for_aspect(bundle, 4.0)[0], "compact")
        self.assertEqual(select_creative_for_aspect(bundle, 10.0)[0], "compact")
        self.assertEqual(select_creative_for_aspect(bundle, 24.0)[0], "category")

    def test_stadium_variants_do_not_have_a_mostly_black_background(self):
        with tempfile.TemporaryDirectory() as temporary:
            for variant in ("compact", "category"):
                output = Path(temporary) / f"{variant}.png"
                create_product_creative(
                    {
                        "item_id": "demo",
                        "title": "Cuffie wireless ad alta definizione",
                        "category": "technology",
                        "price": 49.99,
                        "recommendation_score": 0.88,
                    },
                    output,
                    variant=variant,
                    download_product_image=False,
                )
                image = cv2.imread(str(output), cv2.IMREAD_COLOR)
                self.assertIsNotNone(image)
                luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                dark_fraction = float(np.mean(luminance < 35))
                self.assertLess(dark_fraction, 0.05)
                self.assertGreater(float(np.mean(luminance)), 75.0)

    def test_product_image_is_visible_in_stadium_variants(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            product_image = Image.new("RGB", (220, 220), (220, 20, 20))
            sample_points = {
                "compact": (2050, 120),
                "category": (2824, 84),
            }
            for variant, sample_point in sample_points.items():
                output = Path(temporary) / f"{variant}.png"
                create_product_creative(
                    {
                        "item_id": "demo",
                        "title": "Cuffie wireless consigliate",
                        "category": "technology",
                        "price": 49.99,
                        "recommendation_score": 0.88,
                    },
                    output,
                    variant=variant,
                    product_image=product_image,
                    download_product_image=False,
                )
                with Image.open(output) as image:
                    red, green, blue = image.getpixel(sample_point)
                    self.assertGreater(red, 180)
                    self.assertLess(green, 60)
                    self.assertLess(blue, 60)

    def test_ultrawide_creative_is_extended_without_squashing_content(self) -> None:
        creative = np.zeros((100, 1000, 3), dtype=np.uint8)
        cv2.circle(creative, (500, 50), 22, (0, 0, 255), -1)

        adapted = adapt_creative_to_aspect(
            creative,
            35.0,
            canvas_height=100,
        )

        red = (
            (adapted[:, :, 2] > 200)
            & (adapted[:, :, 1] < 30)
            & (adapted[:, :, 0] < 30)
        ).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(red)
        components = [
            row for row in stats[1:] if int(row[cv2.CC_STAT_AREA]) > 100
        ]
        self.assertEqual(len(components), 1)
        for component in components:
            width = int(component[cv2.CC_STAT_WIDTH])
            height = int(component[cv2.CC_STAT_HEIGHT])
            self.assertLess(width, height * 2)
            self.assertGreater(height, width // 2)

    def test_new_creative_fully_covers_original_advertisement(self) -> None:
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        frame[20:60, 10:190] = (0, 0, 255)
        frame[20:60, 10:190:8] = (0, 255, 255)
        mask = np.full((40, 180), 255, dtype=np.uint8)
        quad = np.asarray(
            [[10, 20], [190, 20], [190, 60], [10, 60]],
            dtype=np.float32,
        )
        observation = SurfaceObservation(
            projection_id=1,
            surface_id=1,
            quad=quad,
            roi=(10, 20, 190, 60),
            mask=mask,
            confidence=1.0,
            visible_area=int(mask.size),
            quality_score=float(mask.size),
        )
        creative = np.full((40, 160, 3), (255, 0, 0), dtype=np.uint8)
        tracker = SurfacePhaseLock(200, 80)
        tracker.start_frame(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            shot_id=0,
            frame_index=0,
        )
        state = tracker.update(observation, creative)
        self.assertIsNotNone(state)
        composite_surface_phase_locked(
            frame,
            observation,
            creative,
            state,
            tracker,
        )

        center = frame[25:55, 20:180]
        self.assertGreater(float(center[:, :, 0].mean()), 220.0)
        self.assertLess(float(center[:, :, 2].mean()), 2.0)

    def test_single_banner_has_no_black_area_outside_frozen_quad(self) -> None:
        frame = np.zeros((80, 500, 3), dtype=np.uint8)
        frame[20:40, 10:490] = (0, 0, 255)
        mask = np.full((20, 480), 255, dtype=np.uint8)
        quad = np.asarray(
            [[10, 20], [490, 20], [490, 40], [10, 40]],
            dtype=np.float32,
        )
        observation = SurfaceObservation(
            projection_id=1,
            surface_id=1,
            quad=quad,
            roi=(10, 20, 490, 40),
            mask=mask,
            confidence=1.0,
            visible_area=int(mask.size),
            quality_score=float(mask.size),
        )
        creative = np.full((100, 1000, 3), (220, 80, 20), dtype=np.uint8)
        tracker = SurfacePhaseLock(500, 80)
        tracker.start_frame(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            shot_id=0,
            frame_index=0,
        )
        state = tracker.update(observation, creative)
        self.assertIsNotNone(state)
        # Simula il normale ritardo del filtro geometrico rispetto alla nuova
        # estensione della maschera: prima produceva due bande nere laterali.
        state.render_quad = np.asarray(
            [[100, 20], [400, 20], [400, 40], [100, 40]],
            dtype=np.float32,
        )
        composite_surface_phase_locked(
            frame,
            observation,
            creative,
            state,
            tracker,
        )

        left_extension = frame[24:36, 20:80]
        right_extension = frame[24:36, 420:480]
        for extension in (left_extension, right_extension):
            self.assertGreater(float(extension[:, :, 0].mean()), 140.0)
            self.assertLess(float(extension[:, :, 2].mean()), 40.0)

    def test_surface_switches_to_ultra_strip_after_wide_reacquisition(self) -> None:
        tracker = SurfacePhaseLock(500, 80)
        bundles = {
            "product": np.full((100, 400, 3), 80, dtype=np.uint8),
            "compact": np.full((100, 800, 3), 120, dtype=np.uint8),
            "category": np.full((100, 1000, 3), 180, dtype=np.uint8),
        }

        def observation(
            frame_index: int,
            quad: np.ndarray,
        ) -> SurfaceObservation:
            del frame_index
            x0 = max(0, int(np.floor(quad[:, 0].min())))
            x1 = min(500, int(np.ceil(quad[:, 0].max())))
            mask = np.full((20, x1 - x0), 255, dtype=np.uint8)
            return SurfaceObservation(
                projection_id=1,
                surface_id=1,
                quad=quad,
                roi=(x0, 20, x1, 40),
                mask=mask,
                confidence=1.0,
                visible_area=int(mask.size),
                quality_score=float(mask.size),
            )

        first_quad = np.asarray(
            [[100, 20], [280, 20], [280, 40], [100, 40]],
            dtype=np.float32,
        )
        tracker.start_frame(
            np.zeros((80, 500), dtype=np.uint8),
            shot_id=0,
            frame_index=0,
        )
        first_state = tracker.update(observation(0, first_quad), bundles)
        self.assertIsNotNone(first_state)
        self.assertEqual(first_state.creative_variant, "compact")
        self.assertTrue(first_state.screen_locked)
        tracker.finish_frame()

        second_quad = np.asarray(
            [[0, 20], [500, 20], [500, 40], [0, 40]],
            dtype=np.float32,
        )
        tracker.start_frame(
            np.zeros((80, 500), dtype=np.uint8),
            shot_id=0,
            frame_index=1,
        )
        second_state = tracker.update(observation(1, second_quad), bundles)
        self.assertIsNotNone(second_state)
        self.assertEqual(second_state.creative_variant, "category")
        self.assertTrue(second_state.screen_locked)
        self.assertFalse(np.array_equal(second_state.texture, first_state.texture))
        first_width = quad_dimensions(first_state.render_quad)[0]
        second_width = quad_dimensions(second_state.render_quad)[0]
        self.assertGreater(second_width, first_width)
        self.assertGreaterEqual(second_width, 499.0)

    def test_filtered_quad_is_expanded_to_cover_the_visible_surface(self) -> None:
        filtered = np.asarray(
            [[100, 20], [400, 20], [400, 40], [100, 40]],
            dtype=np.float32,
        )
        measured = np.asarray(
            [[20, 14], [480, 14], [480, 46], [20, 46]],
            dtype=np.float32,
        )

        covered = SurfacePhaseLock._expand_to_cover_observation(
            filtered,
            measured,
        )

        self.assertLessEqual(float(covered[:, 0].min()), 20.1)
        self.assertGreaterEqual(float(covered[:, 0].max()), 479.9)
        self.assertLessEqual(float(covered[:, 1].min()), 14.1)
        self.assertGreaterEqual(float(covered[:, 1].max()), 45.9)

    def test_surface_relocks_after_a_large_geometry_reacquisition(self) -> None:
        tracker = SurfacePhaseLock(2560, 1440)
        predicted = np.asarray(
            [[1500, 400], [1900, 180], [1940, 230], [1540, 455]],
            dtype=np.float32,
        )
        reacquired = np.asarray(
            [[1120, 300], [2550, 660], [2540, 700], [1100, 350]],
            dtype=np.float32,
        )
        tiny_dropout = np.asarray(
            [[1700, 330], [1740, 325], [1742, 350], [1702, 355]],
            dtype=np.float32,
        )
        ordinary_jitter = predicted + np.asarray([3, -2], dtype=np.float32)

        self.assertTrue(
            tracker._measurement_requires_relock(predicted, reacquired)
        )
        self.assertFalse(
            tracker._measurement_requires_relock(predicted, tiny_dropout)
        )
        self.assertFalse(
            tracker._measurement_requires_relock(predicted, ordinary_jitter)
        )

    def test_single_banner_follows_camera_without_following_sam3_jitter(self) -> None:
        tracker = SurfacePhaseLock(500, 80)
        creative = np.full((100, 1000, 3), 180, dtype=np.uint8)

        def make_observation(shift: float) -> SurfaceObservation:
            quad = np.asarray(
                [
                    [10 + shift, 20],
                    [490 + shift, 20],
                    [490 + shift, 40],
                    [10 + shift, 40],
                ],
                dtype=np.float32,
            )
            return SurfaceObservation(
                projection_id=1,
                surface_id=1,
                quad=quad,
                roi=(0, 20, 500, 40),
                mask=np.full((20, 500), 255, dtype=np.uint8),
                confidence=1.0,
                visible_area=10000,
                quality_score=10000.0,
            )

        gray = np.zeros((80, 500), dtype=np.uint8)
        tracker.start_frame(gray, shot_id=0, frame_index=0)
        first = tracker.update(make_observation(0.0), creative)
        self.assertIsNotNone(first)
        self.assertTrue(first.screen_locked)
        tracker.finish_frame()

        tracker.start_frame(gray, shot_id=0, frame_index=1)
        tracker._global_motion = np.asarray(
            [[1, 0, -30], [0, 1, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        second = tracker.update(make_observation(-4.0), creative)
        self.assertIsNotNone(second)
        first_center = np.mean(first.render_quad, axis=0)
        second_center = np.mean(second.render_quad, axis=0)
        # Il moto camera (-30 px) prevale sulla misura SAM3 rumorosa (-4 px),
        # che può applicare soltanto una piccola correzione filtrata.
        self.assertLess(float(second_center[0] - first_center[0]), -24.0)
        self.assertGreater(float(second_center[0] - first_center[0]), -30.5)
        np.testing.assert_array_equal(second.texture, first.texture)

    def test_texture_phase_ignores_sam3_edge_jitter(self) -> None:
        tracker = SurfacePhaseLock(500, 80)
        creative = np.zeros((100, 1000, 3), dtype=np.uint8)
        cv2.circle(creative, (500, 50), 22, (0, 0, 255), -1)

        first_quad = np.asarray(
            [[10, 20], [490, 20], [490, 40], [10, 40]],
            dtype=np.float32,
        )
        jittered_quad = np.asarray(
            [[14, 20], [496, 20], [496, 40], [14, 40]],
            dtype=np.float32,
        )

        def make_observation(quad: np.ndarray) -> SurfaceObservation:
            return SurfaceObservation(
                projection_id=1,
                surface_id=1,
                quad=quad,
                roi=(0, 20, 500, 40),
                mask=np.full((20, 500), 255, dtype=np.uint8),
                confidence=1.0,
                visible_area=10000,
                quality_score=10000.0,
            )

        gray = np.zeros((80, 500), dtype=np.uint8)
        tracker.start_frame(gray, shot_id=0, frame_index=0)
        first = tracker.update(make_observation(first_quad), creative)
        self.assertIsNotNone(first)
        tracker.finish_frame()

        tracker.start_frame(gray, shot_id=0, frame_index=1)
        second = tracker.update(make_observation(jittered_quad), creative)
        self.assertIsNotNone(second)

        first_center = np.mean(first.render_quad, axis=0)
        second_center = np.mean(second.render_quad, axis=0)
        measured_center = np.mean(jittered_quad, axis=0)
        self.assertLess(float(np.linalg.norm(second_center - first_center)), 0.5)
        self.assertGreater(float(np.linalg.norm(measured_center - first_center)), 4.0)
        np.testing.assert_array_equal(second.texture, first.texture)

    def test_alpha_guard_closes_tiny_flicker_but_keeps_large_occlusion(self) -> None:
        tracker = SurfacePhaseLock(220, 100)
        creative = np.full((40, 160, 3), 180, dtype=np.uint8)
        quad = np.asarray(
            [[10, 30], [210, 30], [210, 70], [10, 70]],
            dtype=np.float32,
        )

        def make_observation(mask: np.ndarray) -> SurfaceObservation:
            return SurfaceObservation(
                projection_id=1,
                surface_id=1,
                quad=quad,
                roi=(10, 30, 210, 70),
                mask=mask,
                confidence=1.0,
                visible_area=int(np.count_nonzero(mask)),
                quality_score=float(np.count_nonzero(mask)),
            )

        gray = np.zeros((100, 220), dtype=np.uint8)
        full = np.full((40, 200), 255, dtype=np.uint8)
        tracker.start_frame(gray, shot_id=0, frame_index=0)
        tracker.update(make_observation(full), creative)
        tracker.finish_frame()

        interrupted = full.copy()
        interrupted[18:22, 98:102] = 0
        interrupted[10:30, 140:170] = 0
        tracker.start_frame(gray, shot_id=0, frame_index=1)
        state = tracker.update(make_observation(interrupted), creative)
        self.assertIsNotNone(state)

        self.assertGreater(int(state.alpha_mask[20, 100]), 235)
        self.assertLess(int(state.alpha_mask[20, 155]), 10)

    def test_fragments_of_same_surface_are_composited_as_one_surface(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            masks = root / "masks"
            masks.mkdir()
            shape = (80, 200)
            first = np.zeros(shape, dtype=np.uint8)
            second = np.zeros(shape, dtype=np.uint8)
            first[10:41, 10:91] = 255
            second[10:41, 110:191] = 255
            cv2.imwrite(str(masks / "first.png"), first)
            cv2.imwrite(str(masks / "second.png"), second)

            row = {
                "panels": [
                    {
                        "track_id": 1,
                        "surface_track_id": 7,
                        "bbox": [10, 10, 91, 41],
                        "quad": [[10, 10], [90, 10], [90, 40], [10, 40]],
                        "quad_valid": True,
                        "mask_path": "masks/first.png",
                    },
                    {
                        "track_id": 2,
                        "surface_track_id": 7,
                        "bbox": [110, 10, 191, 41],
                        "quad": [
                            [110, 10],
                            [190, 10],
                            [190, 40],
                            [110, 40],
                        ],
                        "quad_valid": True,
                        "mask_path": "masks/second.png",
                    },
                ]
            }

            observations = surface_observations(row, root, shape)
            self.assertEqual(len(observations), 1)
            observation = observations[0]
            self.assertEqual(observation.surface_id, 7)
            np.testing.assert_allclose(
                observation.quad,
                np.asarray(
                    [[10, 10], [190, 10], [190, 40], [10, 40]],
                    dtype=np.float32,
                ),
            )

            frame = np.zeros((80, 200, 3), dtype=np.uint8)
            creative = np.full((40, 160, 3), (0, 0, 255), dtype=np.uint8)
            tracker = SurfacePhaseLock(shape[1], shape[0])
            tracker.start_frame(
                np.zeros(shape, dtype=np.uint8),
                shot_id=0,
                frame_index=0,
            )
            state = tracker.update(observation, creative)
            self.assertIsNotNone(state)
            composite_surface_phase_locked(
                frame,
                observation,
                creative,
                state,
                tracker,
                opacity=1.0,
            )

            self.assertGreater(float(frame[20:30, 20:80, 2].mean()), 150)
            self.assertGreater(float(frame[20:30, 120:180, 2].mean()), 150)
            self.assertEqual(int(frame[60, 100].sum()), 0)


if __name__ == "__main__":
    unittest.main()
