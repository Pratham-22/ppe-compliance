"""Load and query precomputed PPE analytics JSON."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_ANALYTICS_PATH = (
    Path(__file__).resolve().parent.parent
    / "outputs/inference/factory_floor_analytics.json"
)

PPE_TYPES = ("helmet", "safety-vest")
WORKER_SORT_FIELDS = (
    "helmet_ratio",
    "vest_ratio",
    "time_on_site_s",
    "frames_present",
    "track_id",
    "violation_score",
)


class AnalyticsStore:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._data: dict[str, Any] | None = None

    @classmethod
    def from_env(cls) -> AnalyticsStore:
        raw = os.environ.get("PPE_ANALYTICS_JSON", "")
        path = Path(raw) if raw else DEFAULT_ANALYTICS_PATH
        return cls(path)

    def load(self) -> dict[str, Any]:
        if self._data is None:
            if not self.path.is_file():
                raise FileNotFoundError(f"Analytics file not found: {self.path}")
            self._data = json.loads(self.path.read_text())
        return self._data

    def reload(self) -> dict[str, Any]:
        self._data = None
        return self.load()

    @property
    def fps(self) -> float:
        return float(self.load().get("fps", 1.0))

    def frame_to_seconds(self, frame: int) -> float:
        if self.fps <= 0:
            return 0.0
        return frame / self.fps

    def _timeline_for_worker(self, track_id: int) -> list[dict[str, Any]]:
        rows = [
            row
            for row in self.load().get("timeline", [])
            if int(row.get("track_id", -1)) == track_id
        ]
        rows.sort(key=lambda row: int(row["frame"]))
        return rows

    def _worker_frame_span(self, track_id: int) -> tuple[int | None, int | None, int]:
        rows = self._timeline_for_worker(track_id)
        if not rows:
            return None, None, 0
        frames = [int(row["frame"]) for row in rows]
        return min(frames), max(frames), len(set(frames))

    def seconds_to_frame(self, seconds: float) -> int:
        return int(seconds * self.fps)

    def _validate_ppe_type(self, ppe_type: str | None) -> None:
        if ppe_type is not None and ppe_type not in PPE_TYPES:
            raise ValueError(f"ppe_type must be one of {PPE_TYPES}")

    def _worker_stats(self, track_id: int) -> dict[str, Any]:
        data = self.load()
        workers = data.get("workers", {})
        key = str(track_id)
        if key not in workers:
            raise KeyError(f"Worker track_id {track_id} not found")

        worker = workers[key]
        first_frame, last_frame, frames_present = self._worker_frame_span(track_id)
        helmet_ratio = float(worker.get("helmet", {}).get("ratio", 0.0))
        vest_ratio = float(worker.get("safety-vest", {}).get("ratio", 0.0))
        violations = [
            ppe
            for ppe in PPE_TYPES
            if not worker.get(ppe, {}).get("compliant", False)
        ]
        violation_score = round(
            ((1.0 - helmet_ratio) + (1.0 - vest_ratio)) / 2.0 * frames_present,
            2,
        )
        return {
            "track_id": track_id,
            "helmet_ratio": helmet_ratio,
            "vest_ratio": vest_ratio,
            "helmet_compliant": worker.get("helmet", {}).get("compliant", False),
            "vest_compliant": worker.get("safety-vest", {}).get("compliant", False),
            "fully_compliant": len(violations) == 0,
            "violations": violations,
            "first_frame": first_frame,
            "last_frame": last_frame,
            "first_seen_s": round(self.frame_to_seconds(first_frame), 2)
            if first_frame is not None
            else None,
            "last_seen_s": round(self.frame_to_seconds(last_frame), 2)
            if last_frame is not None
            else None,
            "frames_present": frames_present,
            "time_on_site_s": round(frames_present / self.fps, 2) if self.fps else None,
            "violation_score": violation_score,
        }

    def _violation_streaks(
        self,
        rows: list[dict[str, Any]],
        field: str,
    ) -> list[dict[str, Any]]:
        streaks: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        for row in rows:
            frame = int(row["frame"])
            violating = not bool(row.get(field, False))
            if violating:
                if current is None:
                    current = {"start_frame": frame, "end_frame": frame, "frames": 1}
                else:
                    current["end_frame"] = frame
                    current["frames"] += 1
            elif current is not None:
                streaks.append(current)
                current = None
        if current is not None:
            streaks.append(current)

        for streak in streaks:
            start = int(streak["start_frame"])
            end = int(streak["end_frame"])
            streak["start_s"] = round(self.frame_to_seconds(start), 2)
            streak["end_s"] = round(self.frame_to_seconds(end), 2)
            streak["duration_s"] = round(streak["frames"] / self.fps, 2) if self.fps else 0.0
        return streaks

    def get_site_summary(self) -> dict[str, Any]:
        data = self.load()
        summary = dict(data.get("summary", {}))
        frame_count = int(data.get("frame_count", 0))
        fps = self.fps
        total = int(summary.get("total_workers", 0))
        fully = int(summary.get("fully_compliant_workers", 0))
        return {
            "video": data.get("video"),
            "analytics_file": str(self.path),
            "fps": fps,
            "frame_count": frame_count,
            "duration_s": round(frame_count / fps, 2) if fps else None,
            "required_ppe": data.get("required_ppe", list(PPE_TYPES)),
            "settings": data.get("settings", {}),
            "total_workers": total,
            "helmet_compliant_workers": summary.get("helmet_compliant_workers", 0),
            "vest_compliant_workers": summary.get("vest_compliant_workers", 0),
            "fully_compliant_workers": fully,
            "compliance_rate": round(fully / total, 4) if total else 0.0,
        }

    def get_worker(self, track_id: int) -> dict[str, Any]:
        data = self.load()
        workers = data.get("workers", {})
        key = str(track_id)
        if key not in workers:
            raise KeyError(f"Worker track_id {track_id} not found")

        worker = workers[key]
        first_frame, last_frame, frames_present = self._worker_frame_span(track_id)
        violations = [
            ppe
            for ppe in PPE_TYPES
            if not worker.get(ppe, {}).get("compliant", False)
        ]
        return {
            "track_id": track_id,
            "helmet": worker.get("helmet", {}),
            "safety-vest": worker.get("safety-vest", {}),
            "fully_compliant": len(violations) == 0,
            "violations": violations,
            "first_frame": first_frame,
            "last_frame": last_frame,
            "first_seen_s": round(self.frame_to_seconds(first_frame), 2)
            if first_frame is not None
            else None,
            "last_seen_s": round(self.frame_to_seconds(last_frame), 2)
            if last_frame is not None
            else None,
            "frames_present": frames_present,
            "time_on_site_s": round(frames_present / self.fps, 2) if self.fps else None,
        }

    def list_violations(
        self,
        ppe_type: str | None = None,
        min_frames: int = 1,
    ) -> dict[str, Any]:
        if ppe_type is not None and ppe_type not in PPE_TYPES:
            raise ValueError(f"ppe_type must be one of {PPE_TYPES}")

        data = self.load()
        workers = data.get("workers", {})
        results: list[dict[str, Any]] = []

        for track_id_str, worker in workers.items():
            track_id = int(track_id_str)
            _, _, frames_present = self._worker_frame_span(track_id)
            if frames_present < min_frames:
                continue

            missing = [
                ppe
                for ppe in PPE_TYPES
                if (ppe_type is None or ppe == ppe_type)
                and not worker.get(ppe, {}).get("compliant", False)
            ]
            if not missing:
                continue

            results.append(
                {
                    "track_id": track_id,
                    "violations": missing,
                    "helmet_ratio": worker.get("helmet", {}).get("ratio", 0.0),
                    "vest_ratio": worker.get("safety-vest", {}).get("ratio", 0.0),
                    "frames_present": frames_present,
                }
            )

        results.sort(key=lambda row: row["track_id"])
        return {
            "ppe_filter": ppe_type,
            "min_frames": min_frames,
            "count": len(results),
            "workers": results,
        }

    def get_timeline(
        self,
        track_id: int | None = None,
        start_frame: int | None = None,
        end_frame: int | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        rows = list(self.load().get("timeline", []))

        if track_id is not None:
            rows = [row for row in rows if int(row.get("track_id", -1)) == track_id]
        if start_frame is not None:
            rows = [row for row in rows if int(row["frame"]) >= start_frame]
        if end_frame is not None:
            rows = [row for row in rows if int(row["frame"]) <= end_frame]

        rows.sort(key=lambda row: (int(row["frame"]), int(row.get("track_id", 0))))
        truncated = len(rows) > limit
        if truncated:
            rows = rows[:limit]

        enriched = []
        for row in rows:
            frame = int(row["frame"])
            enriched.append(
                {
                    **row,
                    "time_s": round(self.frame_to_seconds(frame), 2),
                }
            )

        return {
            "track_id": track_id,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "fps": self.fps,
            "returned": len(enriched),
            "truncated": truncated,
            "events": enriched,
        }

    def get_worst_offenders(
        self,
        n: int = 5,
        ppe_type: str | None = None,
        min_frames: int = 1,
    ) -> dict[str, Any]:
        self._validate_ppe_type(ppe_type)

        data = self.load()
        ranked: list[dict[str, Any]] = []
        for track_id_str in data.get("workers", {}):
            track_id = int(track_id_str)
            stats = self._worker_stats(track_id)
            if stats["frames_present"] < min_frames:
                continue

            if ppe_type == "helmet":
                severity = (1.0 - stats["helmet_ratio"]) * stats["frames_present"]
                active_violation = not stats["helmet_compliant"]
            elif ppe_type == "safety-vest":
                severity = (1.0 - stats["vest_ratio"]) * stats["frames_present"]
                active_violation = not stats["vest_compliant"]
            else:
                severity = stats["violation_score"]
                active_violation = not stats["fully_compliant"]

            if not active_violation:
                continue

            ranked.append(
                {
                    **stats,
                    "severity_score": round(severity, 2),
                }
            )

        ranked.sort(
            key=lambda row: (row["severity_score"], row["frames_present"]),
            reverse=True,
        )
        top = ranked[: max(n, 0)]
        return {
            "ppe_filter": ppe_type,
            "min_frames": min_frames,
            "count": len(top),
            "workers": top,
        }

    def get_violations_in_window(
        self,
        start_s: float,
        end_s: float,
        min_frames: int = 1,
    ) -> dict[str, Any]:
        if end_s < start_s:
            raise ValueError("end_s must be >= start_s")

        start_frame = self.seconds_to_frame(start_s)
        end_frame = self.seconds_to_frame(end_s)
        rows = [
            row
            for row in self.load().get("timeline", [])
            if start_frame <= int(row["frame"]) <= end_frame
        ]

        by_track: dict[int, dict[str, Any]] = {}
        for row in rows:
            track_id = int(row.get("track_id", -1))
            bucket = by_track.setdefault(
                track_id,
                {
                    "track_id": track_id,
                    "events": 0,
                    "helmet_violation_frames": 0,
                    "vest_violation_frames": 0,
                    "fully_compliant_frames": 0,
                },
            )
            bucket["events"] += 1
            helmet_ok = bool(row.get("helmet_compliant", False))
            vest_ok = bool(row.get("vest_compliant", False))
            if not helmet_ok:
                bucket["helmet_violation_frames"] += 1
            if not vest_ok:
                bucket["vest_violation_frames"] += 1
            if helmet_ok and vest_ok:
                bucket["fully_compliant_frames"] += 1

        workers = [
            worker
            for worker in by_track.values()
            if worker["events"] >= min_frames
            and (
                worker["helmet_violation_frames"] > 0
                or worker["vest_violation_frames"] > 0
            )
        ]
        workers.sort(
            key=lambda row: (
                row["helmet_violation_frames"] + row["vest_violation_frames"],
                row["events"],
            ),
            reverse=True,
        )

        return {
            "start_s": start_s,
            "end_s": end_s,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "min_frames": min_frames,
            "count": len(workers),
            "workers": workers,
        }

    def get_compliance_trend(self, bucket_s: float = 2.0) -> dict[str, Any]:
        if bucket_s <= 0:
            raise ValueError("bucket_s must be > 0")

        data = self.load()
        frame_count = int(data.get("frame_count", 0))
        duration_s = frame_count / self.fps if self.fps else 0.0
        bucket_count = max(1, int(duration_s / bucket_s) + (1 if duration_s % bucket_s else 0))

        buckets: list[dict[str, Any]] = []
        for idx in range(bucket_count):
            start_s = idx * bucket_s
            end_s = min((idx + 1) * bucket_s, duration_s)
            start_frame = self.seconds_to_frame(start_s)
            end_frame = self.seconds_to_frame(end_s)

            events = 0
            compliant_events = 0
            active_tracks: set[int] = set()
            for row in data.get("timeline", []):
                frame = int(row["frame"])
                if start_frame <= frame <= end_frame:
                    events += 1
                    active_tracks.add(int(row.get("track_id", -1)))
                    if row.get("helmet_compliant") and row.get("vest_compliant"):
                        compliant_events += 1

            buckets.append(
                {
                    "bucket_index": idx,
                    "start_s": round(start_s, 2),
                    "end_s": round(end_s, 2),
                    "active_workers": len(active_tracks),
                    "events": events,
                    "compliant_events": compliant_events,
                    "compliance_rate": round(compliant_events / events, 4)
                    if events
                    else 0.0,
                }
            )

        return {
            "bucket_s": bucket_s,
            "duration_s": round(duration_s, 2),
            "buckets": buckets,
        }

    def get_flickering_tracks(self, max_frames: int = 5) -> dict[str, Any]:
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")

        data = self.load()
        tracks: list[dict[str, Any]] = []
        for track_id_str in data.get("workers", {}):
            track_id = int(track_id_str)
            stats = self._worker_stats(track_id)
            if stats["frames_present"] <= max_frames:
                tracks.append(stats)

        tracks.sort(key=lambda row: (row["frames_present"], row["track_id"]))
        return {
            "max_frames": max_frames,
            "count": len(tracks),
            "workers": tracks,
        }

    def get_worker_summary_ranked(
        self,
        sort_by: str = "violation_score",
        descending: bool = True,
        min_frames: int = 1,
    ) -> dict[str, Any]:
        if sort_by not in WORKER_SORT_FIELDS:
            raise ValueError(f"sort_by must be one of {WORKER_SORT_FIELDS}")

        workers = [
            self._worker_stats(int(track_id_str))
            for track_id_str in self.load().get("workers", {})
        ]
        workers = [worker for worker in workers if worker["frames_present"] >= min_frames]
        workers.sort(key=lambda row: row[sort_by], reverse=descending)

        return {
            "sort_by": sort_by,
            "descending": descending,
            "min_frames": min_frames,
            "count": len(workers),
            "workers": workers,
        }

    def explain_worker(self, track_id: int) -> dict[str, Any]:
        stats = self._worker_stats(track_id)
        rows = self._timeline_for_worker(track_id)
        helmet_streaks = self._violation_streaks(rows, "helmet_compliant")
        vest_streaks = self._violation_streaks(rows, "vest_compliant")

        helmet_seen_frames = sum(1 for row in rows if row.get("helmet_seen"))
        vest_seen_frames = sum(1 for row in rows if row.get("vest_seen"))

        longest_helmet = max(helmet_streaks, key=lambda s: s["frames"], default=None)
        longest_vest = max(vest_streaks, key=lambda s: s["frames"], default=None)

        parts = [
            f"Worker #{track_id} appears in {stats['frames_present']} frames "
            f"({stats['time_on_site_s']}s) from {stats['first_seen_s']}s to "
            f"{stats['last_seen_s']}s.",
        ]
        if stats["fully_compliant"]:
            parts.append("Final status: fully compliant for required PPE.")
        else:
            parts.append(
                "Final status: violations for "
                + ", ".join(stats["violations"])
                + f" (helmet ratio {stats['helmet_ratio']:.2f}, "
                f"vest ratio {stats['vest_ratio']:.2f})."
            )
        if helmet_seen_frames:
            parts.append(
                f"Helmet detected in {helmet_seen_frames} frames "
                f"({round(helmet_seen_frames / max(len(rows), 1) * 100, 1)}% of appearances)."
            )
        else:
            parts.append("Helmet was never detected on this worker.")
        if vest_seen_frames:
            parts.append(
                f"Safety vest detected in {vest_seen_frames} frames "
                f"({round(vest_seen_frames / max(len(rows), 1) * 100, 1)}% of appearances)."
            )
        else:
            parts.append("Safety vest was never detected on this worker.")
        if longest_helmet:
            parts.append(
                "Longest helmet violation streak: "
                f"{longest_helmet['duration_s']}s "
                f"(frames {longest_helmet['start_frame']}-{longest_helmet['end_frame']})."
            )
        if longest_vest:
            parts.append(
                "Longest vest violation streak: "
                f"{longest_vest['duration_s']}s "
                f"(frames {longest_vest['start_frame']}-{longest_vest['end_frame']})."
            )

        return {
            **stats,
            "helmet_seen_frames": helmet_seen_frames,
            "vest_seen_frames": vest_seen_frames,
            "helmet_violation_streaks": helmet_streaks,
            "vest_violation_streaks": vest_streaks,
            "longest_helmet_violation_s": longest_helmet["duration_s"]
            if longest_helmet
            else 0.0,
            "longest_vest_violation_s": longest_vest["duration_s"] if longest_vest else 0.0,
            "narrative": " ".join(parts),
        }
