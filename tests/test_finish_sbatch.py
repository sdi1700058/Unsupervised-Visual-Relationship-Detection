"""Tests of runs/eval/finish.sbatch by a dry run.

Each test runs the script in a temporary folder with a stub python. The stub
appends its arguments to a file, so that no plan is checked and no job is
submitted. The stub exists as `.venv-local/bin/python` only. A call of
another python makes the run fail.
"""

import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "runs", "eval", "finish.sbatch")

FOLDER = os.path.join("out", "se", "plans")
NAMES = ("plans_se_learned_test.json", "plans_se_learned_testval.json",
         "plans_se_learned_val.json")


class DryRunTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = d.name
        os.makedirs(os.path.join(self.root, "planner"))
        open(os.path.join(self.root, "planner", "plan_check.py"), "w").close()
        os.makedirs(os.path.join(self.root, ".venv-local", "bin"))
        self.log = os.path.join(self.root, "calls.log")
        stub = os.path.join(self.root, ".venv-local", "bin", "python")
        with open(stub, "w") as f:
            f.write('#!/usr/bin/env bash\necho "$*" >> "%s"\n' % self.log)
        os.chmod(stub, 0o755)
        os.makedirs(os.path.join(self.root, ".claude", "tmp"))
        ds = os.path.join(self.root, "out", "se")
        with open(os.path.join(ds, "runs.txt") if os.path.isdir(ds) else
                  self._make(ds), "w") as f:
            f.write("run1\nrun2\nrun3\n")
        for source in ("rep1", "oracle", "gt_values"):
            folder = os.path.join(self.root, FOLDER, source, "setup_blind_r")
            os.makedirs(folder)
            for name in NAMES:
                name = name.replace("learned", source)
                open(os.path.join(folder, name), "w").close()

    def _make(self, ds):
        os.makedirs(ds)
        return os.path.join(ds, "runs.txt")

    def dry_run(self, **extra):
        env = dict((k, v) for k, v in os.environ.items()
                   if k not in ("CLIPS", "PLANS", "TABLES", "SOURCES_LIST"))
        env.update({"SLURM_SUBMIT_DIR": self.root, "OUT": "out",
                    "TABLES": "0", "SOURCES_LIST": "rep1"})
        env.update(extra)
        return subprocess.run(["bash", SCRIPT], env=env, cwd=self.root,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=60)

    def calls(self):
        with open(self.log) as f:
            return f.read().split("\n")[:-1]

    def test_without_clips_the_job_takes_the_test_plans_only(self):
        done = self.dry_run(PLANS="plans")
        self.assertEqual(done.returncode, 0, done.stderr)
        checks = [c for c in self.calls() if "plan_check check" in c]
        self.assertEqual(len(checks), 1)
        self.assertIn("plans_se_rep1_test.json", checks[0])
        for other in ("_testval.json", "_val.json"):
            self.assertNotIn(other, " ".join(self.calls()))

    def test_clips_val_takes_the_val_plans_only(self):
        done = self.dry_run(CLIPS="val", PLANS="plans")
        self.assertEqual(done.returncode, 0, done.stderr)
        checks = [c for c in self.calls() if "plan_check check" in c]
        self.assertEqual(len(checks), 1)
        self.assertIn("plans_se_rep1_val.json", checks[0])
        text = " ".join(self.calls())
        self.assertNotIn("_test.json", text)
        self.assertNotIn("_testval.json", text)
        # The checked plans and the oracle plans of the table are val plans.
        table = [c for c in self.calls() if "plan_check table" in c][0]
        self.assertIn("rep1=out/se/plans/rep1/setup_blind_r/"
                      "plans_se_rep1_val_checked.json", table)
        self.assertIn("oracle=out/se/plans/oracle/setup_blind_r/"
                      "plans_se_oracle_val.json", table)
        self.assertIn("gt_values=out/se/plans/gt_values/setup_blind_r/"
                      "plans_se_gt_values_val.json", table)
        self.assertNotIn("_test", table)

    def test_clips_testval_takes_the_testval_plans_only(self):
        done = self.dry_run(CLIPS="testval", PLANS="plans")
        self.assertEqual(done.returncode, 0, done.stderr)
        text = " ".join(self.calls())
        self.assertIn("_testval.json", text)
        self.assertNotIn("_test.json", text)
        self.assertNotIn("_val.json", text)

    def test_an_unknown_clip_set_stops_the_job(self):
        done = self.dry_run(CLIPS="train", PLANS="plans")
        self.assertEqual(done.returncode, 2)
        self.assertIn("CLIPS", done.stderr)
        self.assertFalse(os.path.exists(self.log))

    def test_the_table_of_a_val_run_has_its_own_name(self):
        # plan_table.json of a test run is the table that the ledger reads.
        self.dry_run(PLANS="plans")
        table = [c for c in self.calls() if "plan_check table" in c][0]
        self.assertIn("/plans/plan_table rep1=", table)
        os.remove(self.log)
        self.dry_run(CLIPS="val", PLANS="plans")
        table = [c for c in self.calls() if "plan_check table" in c][0]
        self.assertIn("/plans/plan_table_val rep1=", table)

    def test_every_python_call_uses_the_local_environment(self):
        # The stub is the only python of the folder. A call of venv/bin/python
        # fails, and the job counts it as a failed check.
        done = self.dry_run(PLANS="plans")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("FAILED", done.stdout)


if __name__ == "__main__":
    unittest.main()
