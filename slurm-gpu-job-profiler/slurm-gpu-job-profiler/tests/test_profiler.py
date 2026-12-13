import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from slurm_gpu_profiler.analyzer import (  # noqa: E402
    FLAG_IDLE,
    FLAG_LOW_MEM,
    FLAG_LOW_SM,
    FLAG_NO_TELEMETRY,
    Thresholds,
    aggregate,
    analyze,
    totals,
)
from slurm_gpu_profiler.cli import main  # noqa: E402
from slurm_gpu_profiler.parser import (  # noqa: E402
    ParseError,
    is_job_step,
    parse_dcgm,
    parse_elapsed,
    parse_gpu_count,
    parse_sacct,
    read_dcgm,
    read_sacct,
)

EX_SACCT = os.path.join(ROOT, "examples", "sample_sacct.txt")
EX_DCGM = os.path.join(ROOT, "examples", "sample_dcgm.csv")

SACCT_HEADER = "JobID|JobName|User|Partition|State|Elapsed|AllocTRES"


def run_cli(args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(args)
    return code, out.getvalue(), err.getvalue()


class ElapsedParsingTests(unittest.TestCase):
    def test_hh_mm_ss(self):
        self.assertEqual(parse_elapsed("04:30:00"), 4 * 3600 + 30 * 60)
        self.assertEqual(parse_elapsed("00:00:45"), 45)

    def test_days(self):
        self.assertEqual(parse_elapsed("1-02:15:00"), 26 * 3600 + 15 * 60)
        self.assertEqual(parse_elapsed("2-00:00:00"), 2 * 86400)

    def test_minutes_seconds(self):
        self.assertEqual(parse_elapsed("12:30"), 12 * 60 + 30)

    def test_fractional_seconds(self):
        self.assertAlmostEqual(parse_elapsed("00:01:02.500"), 62.5)

    def test_unknown_and_empty(self):
        self.assertEqual(parse_elapsed(""), 0.0)
        self.assertEqual(parse_elapsed("Unknown"), 0.0)
        self.assertEqual(parse_elapsed("INVALID"), 0.0)

    def test_bad_value(self):
        with self.assertRaises(ParseError):
            parse_elapsed("abc")


class AllocTresTests(unittest.TestCase):
    def test_generic_gpu(self):
        self.assertEqual(parse_gpu_count("cpu=16,mem=128G,node=1,billing=16,gres/gpu=8"), 8)

    def test_typed_gpu(self):
        self.assertEqual(parse_gpu_count("cpu=4,mem=32G,node=1,billing=4,gres/gpu:a100=4"), 4)

    def test_generic_preferred_over_typed(self):
        self.assertEqual(parse_gpu_count("cpu=8,gres/gpu=4,gres/gpu:a100=4"), 4)

    def test_multiple_types_summed(self):
        self.assertEqual(parse_gpu_count("cpu=8,gres/gpu:a100=4,gres/gpu:v100=2"), 6)

    def test_no_gpu(self):
        self.assertEqual(parse_gpu_count("cpu=32,mem=128G,node=1,billing=32"), 0)
        self.assertEqual(parse_gpu_count(""), 0)

    def test_does_not_confuse_other_gres(self):
        self.assertEqual(parse_gpu_count("cpu=4,gres/gpumem=16,gres/gpu=2"), 2)


class SacctParsingTests(unittest.TestCase):
    def test_steps_detected(self):
        self.assertTrue(is_job_step("10421.batch"))
        self.assertTrue(is_job_step("10421.extern"))
        self.assertTrue(is_job_step("10421.0"))
        self.assertFalse(is_job_step("10421"))
        self.assertFalse(is_job_step("10421_3"))

    def test_example_file_skips_steps_and_comments(self):
        jobs = read_sacct(EX_SACCT)
        ids = [j.job_id for j in jobs]
        self.assertEqual(len(jobs), 9)
        self.assertNotIn("10421.batch", ids)
        self.assertNotIn("10421.extern", ids)

    def test_include_steps(self):
        jobs = read_sacct(EX_SACCT, include_steps=True)
        self.assertEqual(len(jobs), 11)

    def test_column_order_does_not_matter(self):
        lines = [
            "User|AllocTRES|Elapsed|JobID|Partition|State",
            "alice|gres/gpu:a100=2|01:00:00|77|gpu|COMPLETED",
        ]
        jobs = parse_sacct(lines)
        self.assertEqual(len(jobs), 1)
        job = jobs[0]
        self.assertEqual(job.job_id, "77")
        self.assertEqual(job.user, "alice")
        self.assertEqual(job.gpus, 2)
        self.assertEqual(job.elapsed_seconds, 3600)

    def test_missing_required_column(self):
        with self.assertRaises(ParseError):
            parse_sacct(["JobID|User|Elapsed", "1|alice|01:00:00"])

    def test_empty_input(self):
        with self.assertRaises(ParseError):
            parse_sacct([])


class DcgmParsingTests(unittest.TestCase):
    def test_example_file(self):
        tel = read_dcgm(EX_DCGM)
        self.assertEqual(len(tel.samples), 16)
        by_job = tel.by_job()
        self.assertEqual(len(by_job["10423"]), 8)
        self.assertAlmostEqual(by_job["10422"][0].sm_util, 1.2)

    def test_alternate_headers(self):
        lines = ["JobID,Hostname,GPU ID,GPU Util,Memory Util,Power Draw", "5,n1,0,50%,25%,200"]
        tel = parse_dcgm(lines)
        s = tel.samples[0]
        self.assertEqual((s.job_id, s.node, s.gpu), ("5", "n1", "0"))
        self.assertEqual((s.sm_util, s.mem_util, s.power_w), (50.0, 25.0, 200.0))

    def test_fractional(self):
        tel = parse_dcgm(["job_id,sm_util,mem_util", "5,0.42,0.10"], fractional=True)
        self.assertAlmostEqual(tel.samples[0].sm_util, 42.0)
        self.assertAlmostEqual(tel.samples[0].mem_util, 10.0)

    def test_missing_values(self):
        tel = parse_dcgm(["job_id,sm_util,mem_util,power_w", "5,N/A,10,"])
        s = tel.samples[0]
        self.assertIsNone(s.sm_util)
        self.assertEqual(s.mem_util, 10.0)
        self.assertIsNone(s.power_w)

    def test_missing_job_column(self):
        with self.assertRaises(ParseError):
            parse_dcgm(["node,sm_util", "n1,10"])


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.jobs = read_sacct(EX_SACCT)
        self.tel = read_dcgm(EX_DCGM)
        self.results = analyze(self.jobs, self.tel)
        self.by_id = {r.job_id: r for r in self.results}

    def test_cpu_jobs_skipped(self):
        self.assertNotIn("10428", self.by_id)
        self.assertEqual(len(self.results), 8)
        all_jobs = analyze(self.jobs, self.tel, gpu_only=False)
        self.assertEqual(len(all_jobs), 9)

    def test_allocated_gpu_hours(self):
        # 2 GPUs x 4.5 h
        self.assertAlmostEqual(self.by_id["10421"].allocated_gpu_hours, 9.0)
        # 1 GPU x 26.25 h
        self.assertAlmostEqual(self.by_id["10422"].allocated_gpu_hours, 26.25)
        # 8 GPUs x 12 h
        self.assertAlmostEqual(self.by_id["10423"].allocated_gpu_hours, 96.0)

    def test_effective_and_wasted(self):
        r = self.by_id["10421"]
        avg_sm = (82.4 + 79.8) / 2
        self.assertAlmostEqual(r.avg_sm_util, avg_sm)
        self.assertAlmostEqual(r.effective_gpu_hours, 9.0 * avg_sm / 100)
        self.assertAlmostEqual(r.wasted_gpu_hours, 9.0 - 9.0 * avg_sm / 100)
        self.assertEqual(r.flags, [])
        self.assertEqual(r.nodes, 1)
        self.assertEqual(self.by_id["10423"].nodes, 2)

    def test_idle_flag(self):
        self.assertIn(FLAG_IDLE, self.by_id["10422"].flags)
        self.assertIn(FLAG_LOW_MEM, self.by_id["10422"].flags)
        self.assertNotIn(FLAG_LOW_SM, self.by_id["10422"].flags)
        self.assertIn(FLAG_IDLE, self.by_id["10426"].flags)

    def test_low_sm_flag(self):
        r = self.by_id["10424"]
        self.assertEqual(r.flags, [FLAG_LOW_SM])

    def test_low_mem_flag(self):
        r = self.by_id["10427"]
        self.assertEqual(r.flags, [FLAG_LOW_MEM])

    def test_low_sm_and_low_mem(self):
        r = self.by_id["10425"]
        self.assertIn(FLAG_LOW_SM, r.flags)
        self.assertIn(FLAG_LOW_MEM, r.flags)

    def test_no_telemetry(self):
        r = self.by_id["10429"]
        self.assertEqual(r.flags, [FLAG_NO_TELEMETRY])
        self.assertIsNone(r.effective_gpu_hours)
        self.assertIsNone(r.wasted_gpu_hours)

    def test_custom_thresholds(self):
        results = analyze(self.jobs, self.tel, Thresholds(min_sm_util=10, min_mem_util=5))
        by_id = {r.job_id: r for r in results}
        self.assertEqual(by_id["10425"].flags, [])
        self.assertEqual(by_id["10427"].flags, [])
        self.assertEqual(by_id["10424"].flags, [])

    def test_idle_threshold(self):
        results = analyze(self.jobs, self.tel, Thresholds(idle_sm_util=0.3))
        by_id = {r.job_id: r for r in results}
        # 10426 averages 0.3 SM, which is not below 0.3, so it is low but not idle.
        self.assertNotIn(FLAG_IDLE, by_id["10426"].flags)
        self.assertIn(FLAG_LOW_SM, by_id["10426"].flags)

    def test_array_job_fallback(self):
        jobs = parse_sacct([SACCT_HEADER, "500_3|a|u|p|COMPLETED|01:00:00|gres/gpu=1"])
        tel = parse_dcgm(["job_id,sm_util,mem_util", "500,60,30"])
        r = analyze(jobs, tel)[0]
        self.assertEqual(r.flags, [])
        self.assertAlmostEqual(r.avg_sm_util, 60.0)


class AggregationTests(unittest.TestCase):
    def setUp(self):
        jobs = read_sacct(EX_SACCT)
        tel = read_dcgm(EX_DCGM)
        self.results = analyze(jobs, tel)

    def test_group_by_user(self):
        groups = {g.group: g for g in aggregate(self.results, "user")}
        self.assertEqual(sorted(groups), ["alice", "bob", "carol", "dave", "erin"])
        alice = groups["alice"]
        self.assertEqual(alice.jobs, 2)
        self.assertAlmostEqual(alice.allocated_gpu_hours, 9.0 + (45 * 60 + 30) / 3600)
        self.assertEqual(alice.flagged_jobs, 1)
        bob = groups["bob"]
        self.assertEqual(bob.jobs, 2)
        self.assertEqual(bob.idle_jobs, 2)
        self.assertAlmostEqual(bob.allocated_gpu_hours, 26.25 + 2 * (80 / 60))

    def test_group_by_partition(self):
        groups = {g.group: g for g in aggregate(self.results, "partition")}
        self.assertEqual(sorted(groups), ["gpu-a100", "gpu-h100"])
        self.assertEqual(groups["gpu-a100"].jobs, 5)
        self.assertEqual(groups["gpu-h100"].jobs, 3)

    def test_weighted_utilization(self):
        groups = {g.group: g for g in aggregate(self.results, "user")}
        bob = groups["bob"]
        a = 26.25
        b = 2 * (80 / 60)
        expected = (1.2 * a + 0.3 * b) / (a + b)
        self.assertAlmostEqual(bob.weighted_sm_util, expected)

    def test_unprofiled_excluded_from_effective(self):
        groups = {g.group: g for g in aggregate(self.results, "user")}
        erin = groups["erin"]
        self.assertAlmostEqual(erin.allocated_gpu_hours, 0.25)
        self.assertEqual(erin.profiled_gpu_hours, 0.0)
        self.assertEqual(erin.effective_gpu_hours, 0.0)

    def test_bad_group(self):
        with self.assertRaises(ValueError):
            aggregate(self.results, "node")

    def test_totals(self):
        t = totals(self.results)
        self.assertEqual(t["jobs"], 8)
        self.assertEqual(t["idle_jobs"], 2)
        self.assertEqual(t["jobs_without_telemetry"], 1)
        self.assertEqual(t["flagged_jobs"], 6)


class CliTests(unittest.TestCase):
    base = ["analyze", "--sacct", EX_SACCT, "--dcgm", EX_DCGM]

    def test_table_default(self):
        code, out, err = run_cli(self.base)
        self.assertEqual(code, 0, err)
        self.assertIn("JOBID", out)
        self.assertIn("WASTED_GPU_H", out)
        self.assertIn("10422", out)
        self.assertIn(FLAG_IDLE, out)
        self.assertIn("Summary", out)
        self.assertNotIn("10428", out)
        out.encode("ascii")

    def test_json(self):
        code, out, err = run_cli(self.base + ["--format", "json"])
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["group_by"], "job")
        self.assertEqual(len(data["rows"]), 8)
        row = {r["job_id"]: r for r in data["rows"]}
        self.assertIn(FLAG_IDLE, row["10422"]["flags"])
        self.assertEqual(data["summary"]["jobs"], 8)

    def test_csv(self):
        code, out, err = run_cli(self.base + ["--format", "csv"])
        self.assertEqual(code, 0, err)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 8)
        self.assertIn("wasted_gpu_hours", rows[0])
        by_id = {r["job_id"]: r for r in rows}
        self.assertEqual(by_id["10429"]["flags"], FLAG_NO_TELEMETRY)
        self.assertEqual(by_id["10429"]["wasted_gpu_hours"], "")

    def test_group_by_user_formats(self):
        code, out, _ = run_cli(self.base + ["--group-by", "user"])
        self.assertEqual(code, 0)
        self.assertIn("USER", out.splitlines()[0])
        self.assertIn("alice", out)

        code, out, _ = run_cli(self.base + ["--group-by", "user", "--format", "json"])
        data = json.loads(out)
        self.assertEqual(data["group_by"], "user")
        self.assertEqual(len(data["rows"]), 5)

        code, out, _ = run_cli(self.base + ["--group-by", "partition", "--format", "csv"])
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual({r["group"] for r in rows}, {"gpu-a100", "gpu-h100"})

    def test_thresholds_flags(self):
        code, out, _ = run_cli(self.base + ["--format", "json", "--min-sm-util", "10", "--min-mem-util", "5"])
        self.assertEqual(code, 0)
        rows = {r["job_id"]: r for r in json.loads(out)["rows"]}
        self.assertEqual(rows["10424"]["flags"], [])
        self.assertEqual(rows["10425"]["flags"], [])

    def test_flagged_only(self):
        code, out, _ = run_cli(self.base + ["--format", "csv", "--flagged-only"])
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 6)
        self.assertNotIn("10421", {r["job_id"] for r in rows})

    def test_output_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "report.csv")
            code, out, _ = run_cli(self.base + ["--format", "csv", "-o", path])
            self.assertEqual(code, 0)
            self.assertEqual(out, "")
            with open(path, encoding="utf-8") as fh:
                self.assertIn("job_id", fh.readline())

    def test_missing_file(self):
        code, out, err = run_cli(["analyze", "--sacct", "does-not-exist.txt", "--dcgm", EX_DCGM])
        self.assertEqual(code, 1)
        self.assertIn("file not found", err)

    def test_bad_threshold(self):
        with self.assertRaises(SystemExit):
            run_cli(self.base + ["--min-sm-util", "150"])

    def test_no_command_shows_help(self):
        code, out, err = run_cli([])
        self.assertEqual(code, 2)
        self.assertIn("usage", out)


if __name__ == "__main__":
    unittest.main()
