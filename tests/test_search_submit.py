"""Tests for runs/experiments/search_2026_11_27/submit.sh, by dry run only.

Every test runs the script with DRY_RUN=1 in a temporary folder that holds
only `model/train/strips.py`, so nothing touches the repository. A fake
`sbatch` stands first on the PATH. It writes a marker file and fails, so a
test fails if the script ever calls `sbatch`.
"""

import importlib.util
import json
import os
import re
import stat
import subprocess
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
SEARCH_DIR = os.path.join(ROOT, "runs", "experiments", "search_2026_11_27")
SUBMIT = os.path.join(SEARCH_DIR, "submit.sh")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


select_best = _load("_submit_select_best",
                    "runs/experiments/search_2026_11_27/select_best.py")

# The longest run of each dataset in the grid of 2026-10-30, in hours. The
# README of the search explains how they were measured. The time limit of
# a job must be at least twice this value, and the gpu partition allows 48.
LONGEST_HOURS = {"se": 6.18, "havid": 5.77, "vidvrd": 6.77, "kit3d": 18.93}
GPU_LIMIT_HOURS = 48

TAGS = {"se": "official", "havid": "official", "vidvrd": "official",
        "kit3d": "fold-s4"}


def _hours(limit):
    """Hours in a Slurm time limit, 'D-HH:MM:SS' or 'HH:MM:SS'."""
    days = 0
    if "-" in limit:
        days, limit = limit.split("-")
        days = int(days)
    h, m, s = (int(x) for x in limit.split(":"))
    return days * 24 + h + m / 60.0 + s / 3600.0


def _parse_jobs(text):
    """The sbatch lines of a dry run, as a list of dicts."""
    jobs = []
    for line in text.splitlines():
        match = re.match(r'sbatch --job-name=(\S+) --export="(.*)" '
                         r'workbench/scripts/train/train_rung\.sh$', line)
        if not match:
            continue
        env = {}
        for item in match.group(2).split(","):
            key, _, value = item.partition("=")
            env[key] = value
        jobs.append({"name": match.group(1), "env": env})
    return jobs


class SubmitDryRun(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = os.path.join(self.tmp.name, "root")
        os.makedirs(os.path.join(self.cwd, "model", "train"))
        open(os.path.join(self.cwd, "model", "train", "strips.py"), "w").close()
        self.bin = os.path.join(self.tmp.name, "bin")
        os.makedirs(self.bin)
        self.marker = os.path.join(self.tmp.name, "sbatch-was-called")
        fake = os.path.join(self.bin, "sbatch")
        with open(fake, "w") as f:
            f.write('#!/bin/sh\necho called >> "%s"\nexit 1\n' % self.marker)
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        self.log = os.path.join(self.tmp.name, "dry.log")

    def _run(self, stage="1", **extra):
        env = dict(os.environ)
        for key in ("LOG", "STAGE", "ROOT", "CONFIGS_JSON", "DRY_RUN"):
            env.pop(key, None)
        env["PATH"] = self.bin + os.pathsep + env["PATH"]
        env["DRY_RUN"] = "1"
        if stage is not None:
            env["STAGE"] = stage
        env.update(extra)
        return subprocess.run(["bash", SUBMIT], cwd=self.cwd, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True)

    def _fill_first_stage(self, values_by_dataset):
        """Stage-1 best_epoch.json files in the default folder."""
        root = os.path.join(self.cwd, "out", "search-2026-11-27")
        for dataset, values in values_by_dataset.items():
            for index, value in enumerate(values):
                run = select_best.run_root(root, dataset, TAGS[dataset], index)
                folder = os.path.join(run, "rep1", "video", "vidvrd", "x")
                os.makedirs(folder)
                with open(os.path.join(folder, "best_epoch.json"), "w") as f:
                    json.dump({"best_val_BCE": value}, f)

    def assertNoSbatch(self):
        self.assertFalse(os.path.exists(self.marker),
                         "submit.sh called the real sbatch")

    # ---- stage 1 ----

    def test_stage_one_prints_forty_eight_jobs_and_calls_no_sbatch(self):
        done = self._run(LOG=self.log)
        self.assertEqual(done.returncode, 0, done.stderr)
        jobs = _parse_jobs(done.stderr)
        self.assertEqual(len(jobs), 48)
        for dataset in TAGS:
            self.assertEqual(
                sum(1 for j in jobs if j["env"]["DATASET"] == dataset), 12)
        self.assertNoSbatch()

    def test_stage_one_is_the_default_stage(self):
        done = self._run(stage=None, LOG=self.log)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(_parse_jobs(done.stderr)), 48)

    def test_each_run_gets_its_configuration_index_as_the_seed(self):
        jobs = _parse_jobs(self._run(LOG=self.log).stderr)
        for job in jobs:
            index = re.search(r"-cfg(\d+)$", job["name"]).group(1)
            self.assertIn(" SEED=%s" % index, " " + job["env"]["ARM_ARGS"])
            self.assertTrue(job["env"]["ARM_ARGS"].startswith(
                "KEEP_BEST=1 A=2 DROPOUT=0 NOISE=0 "))
            self.assertEqual(job["env"]["REPEATS"], "1")
            self.assertEqual(job["env"]["EPOCH"], "3000")
            self.assertEqual(job["env"]["SPLIT"], "clip")

    def test_the_time_limit_is_twice_the_longest_run_at_least(self):
        jobs = _parse_jobs(self._run(LOG=self.log).stderr)
        for job in jobs:
            dataset = job["env"]["DATASET"]
            hours = _hours(job["env"]["TIME"])
            self.assertGreaterEqual(hours, 2 * LONGEST_HOURS[dataset], dataset)
            self.assertLessEqual(hours, GPU_LIMIT_HOURS, dataset)
        kit = [j for j in jobs if j["env"]["DATASET"] == "kit3d"]
        self.assertEqual({j["env"]["TIME"] for j in kit}, {"2-00:00:00"})

    def test_the_big_datasets_ask_for_96g_and_four_cpus(self):
        jobs = _parse_jobs(self._run(LOG=self.log).stderr)
        for job in jobs:
            big = job["env"]["DATASET"] in ("vidvrd", "kit3d")
            self.assertEqual("MEM=96G CPUS=4" in job["env"]["ARM_ARGS"], big)

    def test_the_folders_of_the_runs_match_select_best(self):
        jobs = _parse_jobs(self._run(LOG=self.log).stderr)
        for job in jobs:
            dataset = job["env"]["DATASET"]
            index = int(re.search(r"-cfg(\d+)$", job["name"]).group(1))
            expected = select_best.run_root("out/search-2026-11-27", dataset,
                                            TAGS[dataset], index)
            self.assertEqual(job["env"]["RUNS_ROOT"], expected)

    def test_kit_runs_use_fold_s4_with_val_s3(self):
        jobs = _parse_jobs(self._run(LOG=self.log).stderr)
        kit = [j for j in jobs if j["env"]["DATASET"] == "kit3d"]
        for job in kit:
            self.assertEqual(job["env"]["SPLIT_VAL"], "s3")
            self.assertEqual(job["env"]["SPLIT_TEST"], "s4")

    def test_the_log_starts_with_a_header_of_date_and_git_head(self):
        self._run(LOG=self.log)
        with open(self.log) as f:
            lines = f.read().splitlines()
        head = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
            universal_newlines=True).strip()
        self.assertRegex(lines[0], r"^== \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ")
        self.assertIn("stage 1", lines[0])
        self.assertIn("DRY RUN", lines[0])
        self.assertIn(head, lines[0])
        self.assertEqual(len(lines), 1 + 48)

    def test_a_dry_run_without_log_writes_no_default_log(self):
        done = self._run()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.cwd, "workbench")))

    # ---- failures ----

    def test_a_stage_that_is_not_one_or_two_stops_with_status_two(self):
        done = self._run(stage="3", LOG=self.log)
        self.assertEqual(done.returncode, 2)
        self.assertEqual(_parse_jobs(done.stderr), [])

    def test_a_missing_configs_file_stops_with_status_two(self):
        done = self._run(LOG=self.log,
                         CONFIGS_JSON=os.path.join(self.tmp.name, "none.json"))
        self.assertEqual(done.returncode, 2)

    def test_a_configs_reader_that_fails_stops_with_status_one(self):
        bad = os.path.join(self.tmp.name, "bad.json")
        with open(bad, "w") as f:
            f.write("{this is not json")
        done = self._run(LOG=self.log, CONFIGS_JSON=bad)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(_parse_jobs(done.stderr), [])
        self.assertNoSbatch()

    # ---- stage 2 ----

    def test_stage_two_reruns_the_two_best_of_each_dataset_with_two_seeds(self):
        values = {}
        for dataset in TAGS:
            row = [0.5 + i / 100 for i in range(12)]
            row[3], row[8] = 0.2, 0.25
            values[dataset] = row
        self._fill_first_stage(values)
        done = self._run(stage="2", LOG=self.log)
        self.assertEqual(done.returncode, 0, done.stderr)
        jobs = _parse_jobs(done.stderr)
        self.assertEqual(len(jobs), 16)
        seen = set()
        for job in jobs:
            dataset = job["env"]["DATASET"]
            match = re.match(r"s2-%s-cfg(\d+)-seed(\d+)$" % dataset, job["name"])
            self.assertIsNotNone(match, job["name"])
            index, seed = int(match.group(1)), int(match.group(2))
            seen.add((dataset, index, seed))
            self.assertIn(" SEED=%d" % seed, " " + job["env"]["ARM_ARGS"])
            self.assertEqual(job["env"]["RUNS_ROOT"], select_best.run_root(
                "out/search-2026-11-27", dataset, TAGS[dataset], index, seed))
            self.assertGreaterEqual(_hours(job["env"]["TIME"]),
                                    2 * LONGEST_HOURS[dataset])
        expected = set((d, i, s) for d in TAGS for i in (3, 8) for s in (100, 101))
        self.assertEqual(seen, expected)
        self.assertNoSbatch()

    def test_stage_two_arm_args_are_those_of_the_chosen_configuration(self):
        values = dict((d, [0.5 + i / 100 for i in range(12)]) for d in TAGS)
        self._fill_first_stage(values)
        jobs = _parse_jobs(self._run(stage="2", LOG=self.log).stderr)
        with open(os.path.join(SEARCH_DIR, "configs.json")) as f:
            configs = json.load(f)["configs"]
        for job in jobs:
            index = int(re.search(r"-cfg(\d+)-seed", job["name"]).group(1))
            config = configs[index]
            self.assertIn("P=%d U=%d " % (config["P"], config["U"]),
                          job["env"]["ARM_ARGS"])

    def test_stage_two_stops_with_status_one_when_stage_one_is_not_done(self):
        done = self._run(stage="2", LOG=self.log)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(_parse_jobs(done.stderr), [])
        self.assertNoSbatch()


if __name__ == "__main__":
    unittest.main()
