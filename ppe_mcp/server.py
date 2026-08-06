#!/usr/bin/env python3
"""MCP server that queries precomputed PPE analytics JSON."""

from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from ppe_mcp.store import AnalyticsStore, PPE_TYPES, WORKER_SORT_FIELDS

mcp = FastMCP(
    "PPE Compliance",
    instructions=(
        "Query precomputed PPE compliance analytics from a factory safety video. "
        "Use get_site_summary for rollups, get_worker or explain_worker for one "
        "tracked person, list_violations and get_worst_offenders for offenders, "
        "get_violations_in_window and get_compliance_trend for time-based analysis, "
        "get_flickering_tracks for short/noisy tracks, and get_worker_summary_ranked "
        "to sort all workers. Times are in seconds; frames convert via fps from summary."
    ),
)

store = AnalyticsStore.from_env()


@mcp.tool()
def get_site_summary() -> dict:
    """Site-wide PPE compliance summary for the analyzed video."""
    return store.get_site_summary()


@mcp.tool()
def get_worker(track_id: int) -> dict:
    """Final compliance status and presence stats for one tracked worker ID."""
    try:
        return store.get_worker(track_id)
    except KeyError as exc:
        return {"error": str(exc), "track_id": track_id}


@mcp.tool()
def list_violations(
    ppe_type: str | None = None,
    min_frames: int = 1,
) -> dict:
    """List workers with PPE violations. Optionally filter by helmet or safety-vest."""
    try:
        return store.list_violations(ppe_type=ppe_type, min_frames=min_frames)
    except ValueError as exc:
        return {"error": str(exc), "allowed_ppe_types": list(PPE_TYPES)}


@mcp.tool()
def get_timeline(
    track_id: int | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
    limit: int = 200,
) -> dict:
    """Frame-by-frame compliance events, optionally filtered by worker or frame range."""
    return store.get_timeline(
        track_id=track_id,
        start_frame=start_frame,
        end_frame=end_frame,
        limit=limit,
    )


@mcp.tool()
def reload_analytics() -> dict:
    """Reload analytics JSON from disk after a new inference run."""
    store.reload()
    return {
        "reloaded": True,
        "analytics_file": str(store.path),
        "summary": store.get_site_summary(),
    }


@mcp.tool()
def get_worst_offenders(
    n: int = 5,
    ppe_type: str | None = None,
    min_frames: int = 1,
) -> dict:
    """Top N workers with the worst PPE violations by severity score."""
    try:
        return store.get_worst_offenders(n=n, ppe_type=ppe_type, min_frames=min_frames)
    except ValueError as exc:
        return {"error": str(exc), "allowed_ppe_types": list(PPE_TYPES)}


@mcp.tool()
def get_violations_in_window(
    start_s: float,
    end_s: float,
    min_frames: int = 1,
) -> dict:
    """Workers with PPE violations between start_s and end_s (seconds)."""
    try:
        return store.get_violations_in_window(
            start_s=start_s,
            end_s=end_s,
            min_frames=min_frames,
        )
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_compliance_trend(bucket_s: float = 2.0) -> dict:
    """Site compliance rate over time buckets (default 2 second windows)."""
    try:
        return store.get_compliance_trend(bucket_s=bucket_s)
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_flickering_tracks(max_frames: int = 5) -> dict:
    """Short-lived tracker IDs that may be noise (seen in at most max_frames)."""
    try:
        return store.get_flickering_tracks(max_frames=max_frames)
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool()
def get_worker_summary_ranked(
    sort_by: str = "violation_score",
    descending: bool = True,
    min_frames: int = 1,
) -> dict:
    """All workers ranked by helmet_ratio, vest_ratio, time_on_site_s, etc."""
    try:
        return store.get_worker_summary_ranked(
            sort_by=sort_by,
            descending=descending,
            min_frames=min_frames,
        )
    except ValueError as exc:
        return {"error": str(exc), "allowed_sort_fields": list(WORKER_SORT_FIELDS)}


@mcp.tool()
def explain_worker(track_id: int) -> dict:
    """Human-readable compliance narrative plus streak stats for one worker."""
    try:
        return store.explain_worker(track_id)
    except KeyError as exc:
        return {"error": str(exc), "track_id": track_id}


@mcp.resource("ppe://analytics/summary")
def summary_resource() -> str:
    """JSON site summary resource."""
    return json.dumps(store.get_site_summary(), indent=2)


@mcp.resource("ppe://analytics/workers")
def workers_resource() -> str:
    """JSON per-worker compliance resource."""
    return json.dumps(store.load().get("workers", {}), indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
