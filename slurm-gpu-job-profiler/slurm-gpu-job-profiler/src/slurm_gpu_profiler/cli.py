"""Command line interface for slurm-gpu-profiler."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from .analyzer import Thresholds, aggregate, analyze
from .parser import ParseError, read_dcgm, read_sacct
from .reporter import render


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slurm-gpu-profiler",
        description="Profile Slurm GPU jobs using sacct accounting and DCGM telemetry.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    analyze_p = sub.add_parser(
        "analyze",
        help="join sacct and DCGM data, compute GPU-hours and flag underused allocations",
    )
    analyze_p.add_argument("--sacct", required=True, help="pipe-delimited sacct export (sacct -P)")
    analyze_p.add_argument("--dcgm", required=True, help="DCGM telemetry CSV with a job_id column")
    analyze_p.add_argument(
        "--format", choices=("table", "json", "csv"), default="table", help="output format (default: table)"
    )
    analyze_p.add_argument(
        "--min-sm-util",
        type=float,
        default=25.0,
        metavar="PCT",
        help="flag jobs whose average SM utilization is below this percent (default: 25)",
    )
    analyze_p.add_argument(
        "--min-mem-util",
        type=float,
        default=20.0,
        metavar="PCT",
        help="flag jobs whose average GPU memory utilization is below this percent (default: 20)",
    )
    analyze_p.add_argument(
        "--idle-sm-util",
        type=float,
        default=5.0,
        metavar="PCT",
        help="treat jobs with average SM utilization below this percent as idle (default: 5)",
    )
    analyze_p.add_argument(
        "--group-by", choices=("job", "user", "partition"), default="job", help="report rows (default: job)"
    )
    analyze_p.add_argument(
        "--flagged-only", action="store_true", help="only show jobs that have at least one flag"
    )
    analyze_p.add_argument(
        "--include-cpu-jobs", action="store_true", help="also include jobs that allocated no GPUs"
    )
    analyze_p.add_argument(
        "--include-steps", action="store_true", help="keep sacct step rows such as 123.batch"
    )
    analyze_p.add_argument(
        "--fractional-util",
        action="store_true",
        help="DCGM utilization values are 0-1 ratios (for example DCGM profiling fields); scale them to percent",
    )
    analyze_p.add_argument("-o", "--output", help="write output to this file instead of stdout")
    return parser


def _check_pct(parser: argparse.ArgumentParser, name: str, value: float) -> None:
    if not 0.0 <= value <= 100.0:
        parser.error(f"{name} must be between 0 and 100")


def run_analyze(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    _check_pct(parser, "--min-sm-util", args.min_sm_util)
    _check_pct(parser, "--min-mem-util", args.min_mem_util)
    _check_pct(parser, "--idle-sm-util", args.idle_sm_util)

    jobs = read_sacct(args.sacct, include_steps=args.include_steps)
    telemetry = read_dcgm(args.dcgm, fractional=args.fractional_util)
    thresholds = Thresholds(
        min_sm_util=args.min_sm_util,
        min_mem_util=args.min_mem_util,
        idle_sm_util=args.idle_sm_util,
    )
    results = analyze(jobs, telemetry, thresholds, gpu_only=not args.include_cpu_jobs)
    if args.flagged_only:
        results = [r for r in results if r.flagged]

    groups = None
    if args.group_by != "job":
        groups = aggregate(results, args.group_by)

    return render(
        results,
        fmt=args.format,
        group_by=args.group_by,
        thresholds=thresholds,
        groups=groups,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2

    try:
        output = run_analyze(args, parser)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
        return 1
    except ParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(output + "\n")
    else:
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
