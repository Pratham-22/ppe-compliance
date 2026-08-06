"""PPE association and temporal compliance logic."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import supervision as sv

PERSON_CLASS = "person"
HELMET_CLASS = "helmet"
VEST_CLASS = "safety-vest"

REQUIRED_PPE = (HELMET_CLASS, VEST_CLASS)


def center_in_box(inner_xyxy: np.ndarray, outer_xyxy: np.ndarray) -> bool:
    cx = (inner_xyxy[0] + inner_xyxy[2]) / 2.0
    cy = (inner_xyxy[1] + inner_xyxy[3]) / 2.0
    return (
        outer_xyxy[0] <= cx <= outer_xyxy[2]
        and outer_xyxy[1] <= cy <= outer_xyxy[3]
    )


def associate_ppe_to_persons(
    persons: sv.Detections,
    ppe: sv.Detections,
    class_names: list[str],
    ppe_classes: tuple[str, ...] = REQUIRED_PPE,
) -> dict[int, dict[str, bool]]:
    """Map each person index to whether required PPE was detected inside their box."""
    name_to_id = {name: idx for idx, name in enumerate(class_names)}
    ppe_ids = {name: name_to_id[name] for name in ppe_classes if name in name_to_id}

    result: dict[int, dict[str, bool]] = {
        i: {name: False for name in ppe_classes} for i in range(len(persons))
    }
    if len(persons) == 0 or len(ppe) == 0:
        return result

    for ppe_name, class_id in ppe_ids.items():
        mask = ppe.class_id == class_id
        if not np.any(mask):
            continue
        ppe_boxes = ppe.xyxy[mask]
        for person_idx, person_box in enumerate(persons.xyxy):
            if any(center_in_box(box, person_box) for box in ppe_boxes):
                result[person_idx][ppe_name] = True
    return result


@dataclass
class TrackCompliance:
    helmet: deque[bool] = field(default_factory=lambda: deque(maxlen=15))
    safety_vest: deque[bool] = field(default_factory=lambda: deque(maxlen=15))

    def update(self, has_helmet: bool, has_vest: bool) -> None:
        self.helmet.append(has_helmet)
        self.safety_vest.append(has_vest)

    def ratio(self, ppe_name: str) -> float:
        history = self.helmet if ppe_name == HELMET_CLASS else self.safety_vest
        if not history:
            return 0.0
        return sum(history) / len(history)

    def is_compliant(self, ppe_name: str, min_ratio: float = 0.6) -> bool:
        return self.ratio(ppe_name) >= min_ratio


class PPEStateMachine:
    def __init__(self, window: int = 15, min_ratio: float = 0.6) -> None:
        self.window = window
        self.min_ratio = min_ratio
        self._tracks: dict[int, TrackCompliance] = {}

    def update(
        self,
        track_id: int,
        has_helmet: bool,
        has_vest: bool,
    ) -> dict[str, bool | float]:
        if track_id not in self._tracks:
            self._tracks[track_id] = TrackCompliance(
                helmet=deque(maxlen=self.window),
                safety_vest=deque(maxlen=self.window),
            )
        state = self._tracks[track_id]
        state.update(has_helmet, has_vest)
        return {
            HELMET_CLASS: state.is_compliant(HELMET_CLASS, self.min_ratio),
            VEST_CLASS: state.is_compliant(VEST_CLASS, self.min_ratio),
            f"{HELMET_CLASS}_ratio": state.ratio(HELMET_CLASS),
            f"{VEST_CLASS}_ratio": state.ratio(VEST_CLASS),
        }

    def snapshot(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for track_id, state in self._tracks.items():
            out[str(track_id)] = {
                "helmet": {
                    "compliant": state.is_compliant(HELMET_CLASS, self.min_ratio),
                    "ratio": state.ratio(HELMET_CLASS),
                },
                "safety-vest": {
                    "compliant": state.is_compliant(VEST_CLASS, self.min_ratio),
                    "ratio": state.ratio(VEST_CLASS),
                },
            }
        return out
