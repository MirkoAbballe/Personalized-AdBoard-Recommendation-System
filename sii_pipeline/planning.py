"""Lettura delle superfici segmentate esportate dalla pipeline DL."""

from __future__ import annotations

import json
from pathlib import Path


def load_surface_ids(detections_path: Path) -> list[int]:
    surface_ids: set[int] = set()
    with detections_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(
                    f"Riga vuota in {detections_path}:{line_number}"
                )
            row = json.loads(line)
            for panel in row["panels"]:
                surface_ids.add(int(panel["surface_track_id"]))
    if not surface_ids:
        raise ValueError("Nessuna superficie nel dataset DL.")
    return sorted(surface_ids)
