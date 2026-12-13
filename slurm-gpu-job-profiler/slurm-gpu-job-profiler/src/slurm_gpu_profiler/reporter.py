"""Render analysis results as plain-text tables, CSV or JSON."""

from __future__ import annotations

import csv
import io
import json
from typing import Dict, List, Optional, Sequence

from .analyzer import GroupResult, JobResult, Thresholds, totals

JOB_COLUMNS = [
    ("job_id", "JOBID"),
    ("user", "USER"),
    ("partition", "PARTITION"),
    ("state", "STATE"),
    ("gpus", "GPUS"),
    ("elapsed_hours", "ELAPSED_H"),
    ("allocated_gpu_hours", "ALLOC_GPU_H"),
    ("avg_sm_util", "SM_UTIL%"),
    ("avg_mem_util", "MEM_UTIL%"),
    ("avg_power_w", "POWER_W"),
    ("effective_gpu_hours", "EFF_GPU_H"),
    ("wasted_gpu_hours", "WASTED_GPU_H"),
    ("flags", "FLAGS"),
]

GROUP_COLUMNS = [
    ("group", "GROUP"),
    ("jobs", "JOBS"),
    ("allocated_gpu_hours", "ALLOC_GPU_H"),
    ("profiled_gpu_hours", "PROFILED_GPU_H"),
    ("effective_gpu_hours", "EFF_GPU_H"),
    ("wasted_gpu_hours", "WASTED_GPU_H"),
    ("weighted_sm_util", "W_SM_UTIL%"),
    ("weighted_mem_util", "W_MEM_UTIL%"),
    ("flagged_jobs", "FLAGGED"),
    ("idle_jobs", "IDLE"),
]

_LEFT_ALIGNED = {"job_id", "user", "partition", "state", "flags", "group", "job_name"}


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, list):
        return ",".join(value) if value else "ok"
    return str(value)


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, list):
        return ";".join(value)
    return str(value)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]], left: Sequence[bool]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def line(cells: Sequence[str]) -> str:
        out = []
        for i, cell in enumerate(cells):
            out.append(cell.ljust(widths[i]) if left[i] else cell.rjust(widths[i]))
        return "  ".join(out).rstrip()

    lines = [line(headers), "  ".join("-" * w for w in widths)]
    lines.extend(line(r) for r in rows)
    return "\n".join(lines)


def _job_dicts(results: Sequence[JobResult]) -> List[Dict[str, object]]:
    return [r.to_dict() for r in results]


def _group_dicts(groups: Sequence[GroupResult]) -> List[Dict[str, object]]:
    return [g.to_dict() for g in groups]


def _csv(columns, dicts: List[Dict[str, object]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([key for key, _ in columns])
    for d in dicts:
        writer.writerow([_csv_value(d.get(key)) for key, _ in columns])
    return buf.getvalue().rstrip("\n")


def _summary_lines(results: Sequence[JobResult], thresholds: Thresholds) -> List[str]:
    t = totals(results)
    pct = t["wasted_pct_of_profiled"]
    pct_text = "-" if pct is None else f"{pct:.2f}%"
    return [
        "",
        "Summary",
        f"  jobs analyzed:          {t['jobs']}",
        f"  allocated GPU-hours:    {t['allocated_gpu_hours']:.2f}",
        f"  profiled GPU-hours:     {t['profiled_gpu_hours']:.2f}",
        f"  effective GPU-hours:    {t['effective_gpu_hours']:.2f}",
        f"  wasted GPU-hours:       {t['wasted_gpu_hours']:.2f} ({pct_text} of profiled)",
        f"  flagged jobs:           {t['flagged_jobs']}",
        f"  idle jobs:              {t['idle_jobs']}",
        f"  jobs without telemetry: {t['jobs_without_telemetry']}",
        (
            f"  thresholds:             min SM util {thresholds.min_sm_util:g}%, "
            f"min mem util {thresholds.min_mem_util:g}%, idle below {thresholds.idle_sm_util:g}% SM"
        ),
    ]


def render(
    results: Sequence[JobResult],
    fmt: str = "table",
    group_by: str = "job",
    thresholds: Optional[Thresholds] = None,
    groups: Optional[Sequence[GroupResult]] = None,
    flagged_only: bool = False,
) -> str:
    thresholds = thresholds or Thresholds()
    if flagged_only:
        results = [r for r in results if r.flagged]

    if group_by == "job":
        columns = JOB_COLUMNS
        dicts = _job_dicts(results)
    else:
        if groups is None:
            raise ValueError("groups are required when group_by is not 'job'")
        columns = [(k, "USER" if (k == "group" and group_by == "user") else
                    "PARTITION" if k == "group" else h) for k, h in GROUP_COLUMNS]
        dicts = _group_dicts(groups)

    if fmt == "json":
        payload: Dict[str, object] = {
            "group_by": group_by,
            "thresholds": {
                "min_sm_util": thresholds.min_sm_util,
                "min_mem_util": thresholds.min_mem_util,
                "idle_sm_util": thresholds.idle_sm_util,
            },
            "summary": totals(results),
        }
        payload["rows"] = dicts
        return json.dumps(payload, indent=2)

    if fmt == "csv":
        return _csv(columns, dicts)

    if fmt != "table":
        raise ValueError(f"unsupported format: {fmt}")

    headers = [h for _, h in columns]
    left = [key in _LEFT_ALIGNED for key, _ in columns]
    rows = [[_fmt(d.get(key)) for key, _ in columns] for d in dicts]
    table = render_table(headers, rows, left) if rows else "(no jobs to show)"
    return table + "\n" + "\n".join(_summary_lines(results, thresholds))
