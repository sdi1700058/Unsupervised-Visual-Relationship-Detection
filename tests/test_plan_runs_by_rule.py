"""Tests of runs/eval/plan_runs_by_rule.sbatch by a dry run.

Each test runs the script in a temporary folder with a stub python. The stub
writes its arguments to a file, so that no planner runs and no job is
submitted.
"""

import os
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "runs", "eval", "plan_runs_by_rule.sbatch")


class DryRunTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = d.name
        os.makedirs(os.path.join(self.root, "planner"))
        open(os.path.join(self.root, "planner", "plan_eval.py"), "w").close()
        os.makedirs(os.path.join(self.root, ".venv-local", "bin"))
        self.log = os.path.join(self.root, "args.log")
        stub = os.path.join(self.root, ".venv-local", "bin", "python")
        with open(stub, "w") as f:
            f.write('#!/usr/bin/env bash\nprintf "%%s\\n" "$@" > "%s"\n'
                    % self.log)
        os.chmod(stub, 0o755)
        os.makedirs(os.path.join(self.root, ".claude", "tmp"))
        os.makedirs(os.path.join(self.root, "out", "se"))
        with open(os.path.join(self.root, "out", "se", "runs.txt"), "w") as f:
            f.write("run1\nrun2\nrun3\n")

    def dry_run(self, **extra):
        env = dict((k, v) for k, v in os.environ.items()
                   if k not in ("CLIPS", "TASKS", "PER_RULE"))
        env.update({"SLURM_SUBMIT_DIR": self.root, "SLURM_ARRAY_TASK_ID": "0",
                    "DS": "se", "OUT": "out", "RULES": "general_k2"})
        env.update(extra)
        done = subprocess.run(["bash", SCRIPT], env=env, cwd=self.root,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=60)
        return done

    def args(self):
        with open(self.log) as f:
            return f.read().split("\n")[:-1]

    def value_of(self, option):
        args = self.args()
        return args[args.index(option) + 1]

    def test_without_clips_the_job_plans_the_test_clips(self):
        done = self.dry_run()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.value_of("--clips"), "test")

    def test_clips_val_goes_to_plan_eval(self):
        done = self.dry_run(CLIPS="val")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.value_of("--clips"), "val")

    def test_clips_testval_goes_to_plan_eval(self):
        done = self.dry_run(CLIPS="testval")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.value_of("--clips"), "testval")

    def test_the_other_arguments_do_not_change_with_clips(self):
        self.dry_run()
        old = [a for a in self.args() if a not in ("--clips", "test")]
        self.dry_run(CLIPS="val")
        new = [a for a in self.args() if a not in ("--clips", "val")]
        self.assertEqual(old, new)
        self.assertIn("--rules", old)

    def test_clips_val_goes_with_a_task_file(self):
        done = self.dry_run(CLIPS="val", TASKS="tasks_val.json")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.value_of("--tasks"), "tasks_val.json")
        self.assertEqual(self.value_of("--clips"), "val")

    def test_an_unknown_clip_set_stops_the_job_before_plan_eval(self):
        done = self.dry_run(CLIPS="train")
        self.assertEqual(done.returncode, 2)
        self.assertIn("CLIPS", done.stderr)
        self.assertFalse(os.path.exists(self.log))


if __name__ == "__main__":
    unittest.main()
