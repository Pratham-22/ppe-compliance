#!/usr/bin/env python3
"""Run RF-DETR + ByteTrack + PPE compliance on a video; write annotated MP4 + JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import supervision as sv
from rfdetr import RFDETR

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ppe_compliance import (  # noqa: E402
    HELMET_CLASS,
    PERSON_CLASS,
    REQUIRED_PPE,
    VEST_CLASS,
    PPEStateMachine,
    associate_ppe_to_persons,
)


def class_id_for(name: str, class_names: list[str]) -> int:
    try:
        return class_names.index(name)
    except ValueError as exc:
        raise ValueError(f"Class {name!r} not in model class list") from exc


def compliance_color_index(compliant: dict[str, bool]) -> int:
    if all(compliant.get(ppe, False) for ppe in REQUIRED_PPE):
        return 0
    return 1


def violation_text(compliant: dict[str, bool]) -> str:
    missing = [ppe for ppe in REQUIRED_PPE if not compliant.get(ppe, False)]
    if not missing:
        return "compliant"
    return "missing: " + ", ".join(missing)


def run(
    video_path: Path,
    checkpoint_path: Path,
    output_video: Path,
    output_json: Path,
    threshold: float,
    window: int,
    min_ratio: float,
    device: str,
) -> None:
    model = RFDETR.from_checkpoint(str(checkpoint_path), device=device)
    class_names = model.class_names
    person_id = class_id_for(PERSON_CLASS, class_names)
    ppe_ids = [class_id_for(name, class_names) for name in REQUIRED_PPE]

    video_info = sv.VideoInfo.from_video_path(str(video_path))
    tracker = sv.ByteTrack(frame_rate=video_info.fps)
    state_machine = PPEStateMachine(window=window, min_ratio=min_ratio)

    palette = sv.ColorPalette([sv.Color.GREEN, sv.Color.RED])
    box_annotator = sv.BoxAnnotator(
        color=palette,
        thickness=2,
        color_lookup=sv.ColorLookup.INDEX,
    )
    label_annotator = sv.LabelAnnotator(
        color=palette,
        text_scale=0.5,
        text_thickness=1,
        color_lookup=sv.ColorLookup.INDEX,
    )

    frame_log: list[dict] = []
    output_video.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    with sv.VideoSink(str(output_video), video_info=video_info) as sink:
        for frame_idx, frame in enumerate(
            sv.get_video_frames_generator(str(video_path))
        ):
            detections = model.predict(frame, threshold=threshold)
            if len(detections) == 0:
                sink.write_frame(frame)
                continue

            class_ids = detections.class_id
            person_mask = class_ids == person_id
            persons = detections[person_mask]
            ppe_only = detections[np.isin(class_ids, ppe_ids)]

            if len(persons) == 0:
                sink.write_frame(frame)
                continue

            tracked = tracker.update_with_detections(persons)
            if tracked.tracker_id is None or len(tracked) == 0:
                sink.write_frame(frame)
                continue

            associations = associate_ppe_to_persons(tracked, ppe_only, class_names)
            frame_rows: list[dict] = []
            color_indices: list[int] = []
            labels: list[str] = []

            for idx, track_id in enumerate(tracked.tracker_id):
                assoc = associations.get(idx, {name: False for name in REQUIRED_PPE})
                status = state_machine.update(
                    int(track_id),
                    assoc.get(HELMET_CLASS, False),
                    assoc.get(VEST_CLASS, False),
                )
                compliant = {
                    HELMET_CLASS: bool(status[HELMET_CLASS]),
                    VEST_CLASS: bool(status[VEST_CLASS]),
                }
                color_indices.append(compliance_color_index(compliant))
                labels.append(
                    f"#{track_id} {violation_text(compliant)}"
                )
                frame_rows.append(
                    {
                        "track_id": int(track_id),
                        "frame": frame_idx,
                        "helmet_seen": assoc.get(HELMET_CLASS, False),
                        "vest_seen": assoc.get(VEST_CLASS, False),
                        "helmet_compliant": compliant[HELMET_CLASS],
                        "vest_compliant": compliant[VEST_CLASS],
                    }
                )

            frame_log.extend(frame_rows)
            lookup = np.array(color_indices, dtype=int)
            annotated = box_annotator.annotate(
                scene=frame.copy(),
                detections=tracked,
                custom_color_lookup=lookup,
            )
            annotated = label_annotator.annotate(
                scene=annotated,
                detections=tracked,
                labels=labels,
                custom_color_lookup=lookup,
            )
            sink.write_frame(annotated)

    workers = state_machine.snapshot()
    summary = {
        "total_workers": len(workers),
        "helmet_compliant_workers": sum(
            1 for w in workers.values() if w["helmet"]["compliant"]
        ),
        "vest_compliant_workers": sum(
            1 for w in workers.values() if w["safety-vest"]["compliant"]
        ),
        "fully_compliant_workers": sum(
            1
            for w in workers.values()
            if w["helmet"]["compliant"] and w["safety-vest"]["compliant"]
        ),
    }

    payload = {
        "video": str(video_path.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "fps": video_info.fps,
        "frame_count": video_info.total_frames,
        "classes": class_names,
        "required_ppe": list(REQUIRED_PPE),
        "settings": {
            "threshold": threshold,
            "window_frames": window,
            "min_compliance_ratio": min_ratio,
        },
        "summary": summary,
        "workers": workers,
        "timeline": frame_log,
    }
    output_json.write_text(json.dumps(payload, indent=2))
    print(f"video: {output_video.resolve()}")
    print(f"json:  {output_json.resolve()}")
    print(f"summary: {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/videos/factory_floor_demo.mp4"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/rfdetr_large/checkpoint_epoch44.pth"),
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=Path("outputs/inference/factory_floor_annotated.mp4"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/inference/factory_floor_analytics.json"),
    )
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--min-ratio", type=float, default=0.6)
    parser.add_argument(
        "--device",
        default="cuda",
        help="cuda or cpu (RF-DETR Large needs a GPU for practical runtime)",
    )
    args = parser.parse_args()

    run(
        video_path=args.video,
        checkpoint_path=args.checkpoint,
        output_video=args.output_video,
        output_json=args.output_json,
        threshold=args.threshold,
        window=args.window,
        min_ratio=args.min_ratio,
        device=args.device,
    )


if __name__ == "__main__":
    main()
