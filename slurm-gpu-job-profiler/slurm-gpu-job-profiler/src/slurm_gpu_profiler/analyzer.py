"""Join sacct job records with DCGM telemetry and flag wasteful GPU allocations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from .parser import SacctJob, Telemetry, TelemetrySample

FLAG_IDLE = "idle"
FLAG_LOW_SM = "low_sm_util"
FLAG_LOW_MEM = "low_mem_util"
FLAG_NO_TELEMETRY = "no_telemetry"


@dataclass
class Thresholds:
    min_sm_util: float = 25.0
    min_mem_util: float = 20.0
    idle_sm_util: float = 5.0


@dataclass
class JobResult:
    job_id: str
    job_name: str
    user: str
    partition: str
    state: str
    gpus: int
    elapsed_seconds: float
    allocated_gpu_hours: float
    avg_sm_util: Optional[float]
    avg_mem_util: Optional[float]
    avg_power_w: Optional[float]
    effective_gpu_hours: Optional[float]
    wasted_gpu_hours: Optional[float]
    samples: int
    nodes: int
    flags: List[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return bool(self.flags)

    def to_dict(self) -> Dict[str, object]:
        return {
            "job_id": self.job_id,
            "job_name": self.job_name,
            "user": self.user,
            "partition": self.partition,
            "state": self.state,
            "gpus": self.gpus,
            "elapsed_hours": round(self.elapsed_seconds / 3600.0, 4),
            "allocated_gpu_hours": _r(self.allocated_gpu_hours),
            "avg_sm_util": _r(self.avg_sm_util),
            "avg_mem_util": _r(self.avg_mem_util),
            "avg_power_w": _r(self.avg_power_w),
            "effective_gpu_hours": _r(self.effective_gpu_hours),
            "wasted_gpu_hours": _r(self.wasted_gpu_hours),
            "samples": self.samples,
            "nodes": self.nodes,
            "flags": list(self.flags),
        }


@dataclass
class GroupResult:
    group: str
    jobs: int
    gpus_allocated_total: int
    allocated_gpu_hours: float
    profiled_gpu_hours: float
    effective_gpu_hours: float
    wasted_gpu_hours: float
    weighted_sm_util: Optional[float]
    weighted_mem_util: Optional[float]
    flagged_jobs: int
    idle_jobs: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "group": self.group,
            "jobs": self.jobs,
            "allocated_gpu_hours": _r(self.allocated_gpu_hours),
            "profiled_gpu_hours": _r(self.profiled_gpu_hours),
            "effective_gpu_hours": _r(self.effective_gpu_hours),
            "wasted_gpu_hours": _r(self.wasted_gpu_hours),
            "weighted_sm_util": _r(self.weighted_sm_util),
            "weighted_mem_util": _r(self.weighted_mem_util),
            "flagged_jobs": self.flagged_jobs,
            "idle_jobs": self.idle_jobs,
        }


def _r(value: Optional[float], digits: int = 2) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def analyze_job(job: SacctJob, samples: Sequence[TelemetrySample], thresholds: Thresholds) -> JobResult:
    """Compute GPU-hour metrics and flags for one job.

    allocated GPU-hours = GPUs * elapsed hours
    effective GPU-hours = allocated GPU-hours * average SM utilization / 100
    wasted GPU-hours    = allocated - effective

    SM utilization is used as the activity signal because it reflects whether
    the SMs were doing work, which is what an idle or CPU-bound GPU job lacks.
    """
    allocated = job.gpus * job.elapsed_seconds / 3600.0
    avg_sm = _mean(s.sm_util for s in samples)
    avg_mem = _mean(s.mem_util for s in samples)
    avg_power = _mean(s.power_w for s in samples)
    nodes = len({s.node for s in samples if s.node})

    flags: List[str] = []
    effective: Optional[float] = None
    wasted: Optional[float] = None

    if not samples or (avg_sm is None and avg_mem is None):
        flags.append(FLAG_NO_TELEMETRY)
    else:
        if avg_sm is not None:
            effective = allocated * max(0.0, min(avg_sm, 100.0)) / 100.0
            wasted = allocated - effective
            if avg_sm < thresholds.idle_sm_util:
                flags.append(FLAG_IDLE)
            elif avg_sm < thresholds.min_sm_util:
                flags.append(FLAG_LOW_SM)
        if avg_mem is not None and avg_mem < thresholds.min_mem_util:
            flags.append(FLAG_LOW_MEM)

    return JobResult(
        job_id=job.job_id,
        job_name=job.job_name,
        user=job.user,
        partition=job.partition,
        state=job.state,
        gpus=job.gpus,
        elapsed_seconds=job.elapsed_seconds,
        allocated_gpu_hours=allocated,
        avg_sm_util=avg_sm,
        avg_mem_util=avg_mem,
        avg_power_w=avg_power,
        effective_gpu_hours=effective,
        wasted_gpu_hours=wasted,
        samples=len(samples),
        nodes=nodes,
        flags=flags,
    )


def analyze(
    jobs: Sequence[SacctJob],
    telemetry: Telemetry,
    thresholds: Optional[Thresholds] = None,
    gpu_only: bool = True,
) -> List[JobResult]:
    """Join jobs with telemetry by job id and analyze each job.

    Array jobs keep their full id (for example 1234_7). If telemetry only has
    the base array id, the base id is tried as a fallback.
    """
    thresholds = thresholds or Thresholds()
    by_job = telemetry.by_job()
    results: List[JobResult] = []
    for job in jobs:
        if gpu_only and job.gpus <= 0:
            continue
        samples = by_job.get(job.job_id)
        if samples is None and "_" in job.job_id:
            samples = by_job.get(job.job_id.split("_", 1)[0])
        results.append(analyze_job(job, samples or [], thresholds))
    return results


def aggregate(results: Sequence[JobResult], group_by: str) -> List[GroupResult]:
    """Aggregate job results by 'user' or 'partition'.

    Utilization averages are weighted by each job's allocated GPU-hours so a
    long multi-GPU job counts more than a short single-GPU job.
    """
    if group_by not in ("user", "partition"):
        raise ValueError(f"unsupported group_by: {group_by}")

    buckets: Dict[str, List[JobResult]] = {}
    for r in results:
        key = getattr(r, group_by) or "(unknown)"
        buckets.setdefault(key, []).append(r)

    groups: List[GroupResult] = []
    for key in sorted(buckets):
        rows = buckets[key]
        profiled = [r for r in rows if r.effective_gpu_hours is not None]

        def weighted(attr: str) -> Optional[float]:
            num = 0.0
            den = 0.0
            for r in rows:
                v = getattr(r, attr)
                if v is None:
                    continue
                w = r.allocated_gpu_hours if r.allocated_gpu_hours > 0 else 0.0
                num += v * w
                den += w
            if den == 0:
                vals = [getattr(r, attr) for r in rows if getattr(r, attr) is not None]
                return sum(vals) / len(vals) if vals else None
            return num / den

        groups.append(
            GroupResult(
                group=key,
                jobs=len(rows),
                gpus_allocated_total=sum(r.gpus for r in rows),
                allocated_gpu_hours=sum(r.allocated_gpu_hours for r in rows),
                profiled_gpu_hours=sum(r.allocated_gpu_hours for r in profiled),
                effective_gpu_hours=sum(r.effective_gpu_hours or 0.0 for r in profiled),
                wasted_gpu_hours=sum(r.wasted_gpu_hours or 0.0 for r in profiled),
                weighted_sm_util=weighted("avg_sm_util"),
                weighted_mem_util=weighted("avg_mem_util"),
                flagged_jobs=sum(1 for r in rows if r.flagged),
                idle_jobs=sum(1 for r in rows if FLAG_IDLE in r.flags),
            )
        )
    return groups


def totals(results: Sequence[JobResult]) -> Dict[str, object]:
    """Overall summary across all analyzed jobs."""
    profiled = [r for r in results if r.effective_gpu_hours is not None]
    allocated = sum(r.allocated_gpu_hours for r in results)
    wasted = sum(r.wasted_gpu_hours or 0.0 for r in profiled)
    profiled_alloc = sum(r.allocated_gpu_hours for r in profiled)
    return {
        "jobs": len(results),
        "allocated_gpu_hours": _r(allocated),
        "profiled_gpu_hours": _r(profiled_alloc),
        "effective_gpu_hours": _r(sum(r.effective_gpu_hours or 0.0 for r in profiled)),
        "wasted_gpu_hours": _r(wasted),
        "wasted_pct_of_profiled": _r(100.0 * wasted / profiled_alloc) if profiled_alloc else None,
        "flagged_jobs": sum(1 for r in results if r.flagged),
        "idle_jobs": sum(1 for r in results if FLAG_IDLE in r.flags),
        "jobs_without_telemetry": sum(1 for r in results if FLAG_NO_TELEMETRY in r.flags),
    }
