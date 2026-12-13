"""Parsers for pipe-delimited sacct exports and DCGM telemetry CSV files."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional


class ParseError(ValueError):
    """Raised when an input file cannot be parsed."""


@dataclass
class SacctJob:
    job_id: str
    job_name: str
    user: str
    partition: str
    state: str
    elapsed_seconds: float
    gpus: int
    alloc_tres: str
    account: str = ""


@dataclass
class TelemetrySample:
    job_id: str
    node: str
    gpu: str
    sm_util: Optional[float] = None
    mem_util: Optional[float] = None
    power_w: Optional[float] = None


@dataclass
class Telemetry:
    samples: List[TelemetrySample] = field(default_factory=list)

    def by_job(self) -> Dict[str, List[TelemetrySample]]:
        out: Dict[str, List[TelemetrySample]] = {}
        for s in self.samples:
            out.setdefault(s.job_id, []).append(s)
        return out


# ---------------------------------------------------------------------------
# Slurm helpers
# ---------------------------------------------------------------------------

_GPU_TRES_RE = re.compile(r"^gres/gpu(?::(?P<type>[^=:]+))?(?::(?P<idx>[^=:]+))?=(?P<count>\d+)$")


def parse_elapsed(value: str) -> float:
    """Convert a Slurm elapsed time string to seconds.

    Accepted forms (Slurm sacct output):
      MM:SS[.mmm]
      HH:MM:SS[.mmm]
      D-HH:MM:SS[.mmm]
      D-HH
    Also accepts a bare number of seconds and "INVALID"/"Unknown"/"" as 0.
    """
    text = (value or "").strip()
    if not text or text.lower() in ("unknown", "invalid", "n/a", "none"):
        return 0.0

    days = 0
    if "-" in text:
        day_part, _, text = text.partition("-")
        try:
            days = int(day_part)
        except ValueError:
            raise ParseError(f"bad elapsed time: {value!r}")

    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise ParseError(f"bad elapsed time: {value!r}")

    if len(nums) == 1:
        # "D-HH" means days and hours, a bare number is seconds.
        seconds = nums[0] * 3600 if days else nums[0]
    elif len(nums) == 2:
        if days:
            # D-HH:MM
            seconds = nums[0] * 3600 + nums[1] * 60
        else:
            # MM:SS
            seconds = nums[0] * 60 + nums[1]
    elif len(nums) == 3:
        seconds = nums[0] * 3600 + nums[1] * 60 + nums[2]
    else:
        raise ParseError(f"bad elapsed time: {value!r}")

    return days * 86400 + seconds


def parse_gpu_count(alloc_tres: str) -> int:
    """Return the number of GPUs in an AllocTRES string.

    Examples:
      "cpu=8,mem=64G,node=1,billing=8,gres/gpu=4"        -> 4
      "cpu=4,mem=32G,node=1,billing=4,gres/gpu:a100=2"   -> 2
      "cpu=8,gres/gpu:a100=4,gres/gpu:v100=2"            -> 6
      "cpu=4,mem=8G,node=1"                             -> 0

    When the generic gres/gpu entry is present it is used, since Slurm
    reports it as the total across GPU types. Otherwise the per-type
    gres/gpu:<type> entries are summed.
    """
    text = (alloc_tres or "").strip()
    if not text:
        return 0

    generic: Optional[int] = None
    typed_total = 0
    for item in text.split(","):
        item = item.strip().lower()
        m = _GPU_TRES_RE.match(item)
        if not m:
            continue
        count = int(m.group("count"))
        if m.group("type") is None:
            generic = count if generic is None else generic + count
        else:
            typed_total += count

    if generic is not None:
        return generic
    return typed_total


def _norm_header(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").strip().lower())


_SACCT_ALIASES = {
    "jobid": "job_id",
    "jobidraw": "job_id",
    "jobname": "job_name",
    "user": "user",
    "username": "user",
    "partition": "partition",
    "state": "state",
    "jobstate": "state",
    "elapsed": "elapsed",
    "alloctres": "alloc_tres",
    "account": "account",
}

_STEP_SUFFIX_RE = re.compile(r"\.(batch|extern|\d+)$")


def is_job_step(job_id: str) -> bool:
    """True for sacct step rows such as 123.batch, 123.extern or 123.0."""
    return bool(_STEP_SUFFIX_RE.search((job_id or "").strip()))


def parse_sacct(lines: Iterable[str], include_steps: bool = False) -> List[SacctJob]:
    """Parse a pipe-delimited sacct export.

    The header row decides the column order, so any column order works as
    long as JobID, Elapsed and AllocTRES are present. Lines starting with
    '#' and blank lines are ignored. Job step rows are dropped unless
    include_steps is True.
    """
    header: Optional[Dict[str, int]] = None
    jobs: List[SacctJob] = []

    for lineno, raw in enumerate(lines, start=1):
        line = raw.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = [c.strip() for c in line.split("|")]
        # sacct -P sometimes leaves a trailing delimiter.
        if cols and cols[-1] == "":
            cols = cols[:-1]

        if header is None:
            header = {}
            for idx, col in enumerate(cols):
                key = _SACCT_ALIASES.get(_norm_header(col))
                if key and key not in header:
                    header[key] = idx
            missing = [k for k in ("job_id", "elapsed", "alloc_tres") if k not in header]
            if missing:
                raise ParseError(
                    "sacct header is missing required column(s): " + ", ".join(missing)
                )
            continue

        def get(key: str) -> str:
            idx = header.get(key)  # type: ignore[union-attr]
            if idx is None or idx >= len(cols):
                return ""
            return cols[idx]

        job_id = get("job_id")
        if not job_id:
            continue
        if not include_steps and is_job_step(job_id):
            continue

        try:
            elapsed = parse_elapsed(get("elapsed"))
        except ParseError as exc:
            raise ParseError(f"line {lineno}: {exc}")

        alloc_tres = get("alloc_tres")
        jobs.append(
            SacctJob(
                job_id=job_id,
                job_name=get("job_name"),
                user=get("user"),
                partition=get("partition"),
                state=get("state"),
                elapsed_seconds=elapsed,
                gpus=parse_gpu_count(alloc_tres),
                alloc_tres=alloc_tres,
                account=get("account"),
            )
        )

    if header is None:
        raise ParseError("sacct input has no header row")
    return jobs


def read_sacct(path: str, include_steps: bool = False) -> List[SacctJob]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return parse_sacct(fh, include_steps=include_steps)


# ---------------------------------------------------------------------------
# DCGM telemetry
# ---------------------------------------------------------------------------

_DCGM_ALIASES = {
    "jobid": "job_id",
    "job": "job_id",
    "slurmjobid": "job_id",
    "node": "node",
    "hostname": "node",
    "host": "node",
    "gpu": "gpu",
    "gpuid": "gpu",
    "device": "gpu",
    "smutil": "sm_util",
    "smactivity": "sm_util",
    "gpuutil": "sm_util",
    "dcgmfiprofgrengineactive": "sm_util",
    "dcgmfigpuutil": "sm_util",
    "memutil": "mem_util",
    "memoryutil": "mem_util",
    "gpumemoryutil": "mem_util",
    "dcgmfidevmemcopyutil": "mem_util",
    "power": "power_w",
    "powerw": "power_w",
    "powerdraw": "power_w",
    "powerusage": "power_w",
    "dcgmfidevpowerusage": "power_w",
}


def _to_float(value: str) -> Optional[float]:
    text = (value or "").strip()
    if not text or text.lower() in ("n/a", "na", "nan", "none", "-"):
        return None
    if text.endswith("%"):
        text = text[:-1].strip()
    try:
        return float(text)
    except ValueError:
        return None


def parse_dcgm(lines: Iterable[str], fractional: bool = False) -> Telemetry:
    """Parse a DCGM telemetry CSV.

    Required columns: job_id (or job) and at least one of sm_util, mem_util.
    Optional: node/hostname, gpu/gpu_id, power_w.
    If fractional is True, utilization values are treated as 0-1 ratios and
    multiplied by 100.
    """
    reader = csv.reader(lines)
    header: Optional[Dict[str, int]] = None
    samples: List[TelemetrySample] = []

    for row in reader:
        if not row or not any(c.strip() for c in row):
            continue
        if row[0].lstrip().startswith("#"):
            continue
        if header is None:
            header = {}
            for idx, col in enumerate(row):
                key = _DCGM_ALIASES.get(_norm_header(col))
                if key and key not in header:
                    header[key] = idx
            if "job_id" not in header:
                raise ParseError("DCGM header is missing a job_id column")
            if "sm_util" not in header and "mem_util" not in header:
                raise ParseError("DCGM header needs an sm_util or mem_util column")
            continue

        def get(key: str) -> str:
            idx = header.get(key)  # type: ignore[union-attr]
            if idx is None or idx >= len(row):
                return ""
            return row[idx].strip()

        job_id = get("job_id")
        if not job_id:
            continue

        sm = _to_float(get("sm_util"))
        mem = _to_float(get("mem_util"))
        if fractional:
            sm = None if sm is None else sm * 100.0
            mem = None if mem is None else mem * 100.0

        samples.append(
            TelemetrySample(
                job_id=job_id,
                node=get("node"),
                gpu=get("gpu"),
                sm_util=sm,
                mem_util=mem,
                power_w=_to_float(get("power_w")),
            )
        )

    if header is None:
        raise ParseError("DCGM input has no header row")
    return Telemetry(samples=samples)


def read_dcgm(path: str, fractional: bool = False) -> Telemetry:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return parse_dcgm(fh, fractional=fractional)
