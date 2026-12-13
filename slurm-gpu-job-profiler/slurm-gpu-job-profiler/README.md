# slurm-gpu-job-profiler

A small command line tool that joins Slurm accounting data (`sacct`) with
NVIDIA DCGM telemetry and shows which GPU jobs left their allocated GPUs idle
or underused. It is written in pure Python with no runtime dependencies, so it
runs on a login node with a stock Python 3.9 or newer.

## What it does

- Parses pipe-delimited `sacct -P` exports. The header row sets the column
  order, and job step rows (`.batch`, `.extern`, `.0`) are dropped by default.
- Reads GPU counts from `AllocTRES`, including the generic form
  (`gres/gpu=8`) and per-type forms (`gres/gpu:a100=4`, `gres/gpu:h100=8`).
  When both are present the generic total is used so GPUs are not counted twice.
- Parses Slurm elapsed times in `HH:MM:SS`, `MM:SS`, `D-HH:MM:SS` and
  fractional-second formats.
- Reads DCGM telemetry CSV files with one row per job, node and GPU (SM
  utilization, memory utilization, power draw) and averages the samples per job.
- Joins the two sources by job id and computes, for each GPU job:
  - allocated GPU-hours = GPUs x elapsed hours
  - effective GPU-hours = allocated GPU-hours x average SM utilization / 100
  - wasted GPU-hours = allocated GPU-hours - effective GPU-hours
- Flags jobs that fall under the utilization thresholds (see below).
- Reports per job, or aggregated per user or per partition, as an aligned
  text table, CSV or JSON.

Jobs that allocated no GPUs are skipped unless `--include-cpu-jobs` is given.

## Install

```bash
pip install -e .
```

If you cannot install packages on the cluster, run it straight from the source
tree instead:

```bash
PYTHONPATH=src python3 -m slurm_gpu_profiler analyze --sacct ... --dcgm ...
```

## Collecting input

Export the accounting data with parseable output:

```bash
sacct -P -X -S 2026-01-01 -E 2026-01-08 \
  --format=JobID,JobName,User,Account,Partition,State,Elapsed,AllocTRES \
  > sacct.txt
```

The DCGM file needs a `job_id` column plus `sm_util` and/or `mem_util`.
`node`, `gpu` and `power_w` are optional. A few common header spellings are
accepted, for example `hostname` for the node and `gpu_util` for SM
utilization. If your utilization values are 0-1 ratios (as with the DCGM
profiling fields) pass `--fractional-util` to scale them to percent.

```text
job_id,node,gpu,sm_util,mem_util,power_w
10421,gpu-a100-01,0,82.4,41.0,312.5
```

## Usage

```bash
# Per-job table with the default thresholds
slurm-gpu-profiler analyze --sacct examples/sample_sacct.txt --dcgm examples/sample_dcgm.csv

# Only jobs that were flagged
slurm-gpu-profiler analyze --sacct sacct.txt --dcgm dcgm.csv --flagged-only

# Custom thresholds
slurm-gpu-profiler analyze --sacct sacct.txt --dcgm dcgm.csv --min-sm-util 30 --min-mem-util 15

# Totals per user as JSON
slurm-gpu-profiler analyze --sacct sacct.txt --dcgm dcgm.csv --group-by user --format json

# Totals per partition as CSV, written to a file
slurm-gpu-profiler analyze --sacct sacct.txt --dcgm dcgm.csv --group-by partition --format csv -o by_partition.csv
```

Options for `analyze`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--sacct PATH` | required | pipe-delimited sacct export |
| `--dcgm PATH` | required | DCGM telemetry CSV |
| `--format {table,json,csv}` | `table` | output format |
| `--group-by {job,user,partition}` | `job` | one row per job, user or partition |
| `--min-sm-util PCT` | `25` | flag jobs with average SM utilization below this |
| `--min-mem-util PCT` | `20` | flag jobs with average GPU memory utilization below this |
| `--idle-sm-util PCT` | `5` | average SM utilization below this counts as idle |
| `--flagged-only` | off | hide jobs with no flags |
| `--include-cpu-jobs` | off | keep jobs that allocated no GPUs |
| `--include-steps` | off | keep sacct step rows |
| `--fractional-util` | off | DCGM utilization values are 0-1 ratios |
| `-o, --output PATH` | stdout | write the report to a file |

## Flagging thresholds

Each job with telemetry can get these flags:

- `idle`: average SM utilization is below `--idle-sm-util` (default 5%). The
  GPUs were allocated but barely used.
- `low_sm_util`: average SM utilization is at or above the idle cutoff but
  below `--min-sm-util` (default 25%).
- `low_mem_util`: average GPU memory utilization is below `--min-mem-util`
  (default 20%). This can show up together with the SM flags.
- `no_telemetry`: the job allocated GPUs but no matching DCGM rows were found.
  Effective and wasted GPU-hours are left blank for these jobs and they are
  left out of the profiled totals.

Jobs with no flags show `ok` in the table.

Grouped reports (`--group-by user` or `--group-by partition`) sum GPU-hours
and weight the average utilization of each job by its allocated GPU-hours, so
a long multi-GPU job counts more than a short single-GPU one.

## Example output

Running the default command on the synthetic files in `examples/`:

```text
JOBID  USER   PARTITION  STATE              GPUS  ELAPSED_H  ALLOC_GPU_H  SM_UTIL%  MEM_UTIL%  POWER_W  EFF_GPU_H  WASTED_GPU_H  FLAGS
-----  -----  ---------  -----------------  ----  ---------  -----------  --------  ---------  -------  ---------  ------------  ------------------------
10421  alice  gpu-a100   COMPLETED             2       4.50         9.00     81.10      40.30   308.80       7.30          1.70  ok
10422  bob    gpu-a100   TIMEOUT               1      26.25        26.25      1.20       3.50    61.00       0.32         25.93  idle,low_mem_util
...
```

The files in `examples/` are small made-up inputs for trying the CLI. They are
not measurements from a real cluster.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The suite covers AllocTRES and elapsed time parsing, sacct and DCGM parsing,
idle and underutilized flagging, per-user and per-partition aggregation, and
end-to-end CLI runs in table, JSON and CSV formats.

## Limitations

- Utilization is averaged over all samples for a job. Short bursts of activity
  inside a mostly idle job will raise the average.
- Effective GPU-hours use SM utilization as the activity signal. A job that is
  memory bound can look worse than it really is, which is why memory
  utilization is reported and flagged separately.
- Telemetry is matched on the job id string. Array tasks fall back to the base
  array id if only that is present in the DCGM file.

## License

MIT. See [LICENSE](LICENSE).
