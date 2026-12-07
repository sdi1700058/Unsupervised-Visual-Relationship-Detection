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
        done = self.dry_run(CLIPS="val", PLANS="plans_val_10m")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.value_of("--clips"), "val")

    def test_clips_testval_goes_to_plan_eval(self):
        done = self.dry_run(CLIPS="testval", PLANS="plans_testval_10m")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.value_of("--clips"), "testval")

    def test_the_other_arguments_do_not_change_with_clips(self):
        self.dry_run(PLANS="plans_x")
        old = [a for a in self.args() if a not in ("--clips", "test")]
        self.dry_run(CLIPS="val", PLANS="plans_x")
        new = [a for a in self.args() if a not in ("--clips", "val")]
        self.assertEqual(old, new)
        self.assertIn("--rules", old)

    def test_clips_val_goes_with_a_task_file(self):
        done = self.dry_run(CLIPS="val", TASKS="tasks_val.json",
                            PLANS="plans_val_10m")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.value_of("--tasks"), "tasks_val.json")
        self.assertEqual(self.value_of("--clips"), "val")

    def test_clips_other_than_test_need_their_own_plans_folder(self):
        # The work files of a test run and a val run would meet in one
        # folder, and parallel jobs would delete each other's task.sas.
        for clips in ("val", "testval"):
            done = self.dry_run(CLIPS=clips)
            self.assertEqual(done.returncode, 2, clips)
            self.assertIn("PLANS", done.stderr)
            self.assertIn("plans_val_10m", done.stderr)
            self.assertFalse(os.path.exists(self.log), clips)

    def test_clips_val_with_its_own_plans_folder_writes_there(self):
        self.dry_run(CLIPS="val", PLANS="plans_val_10m")
        self.assertIn("/plans_val_10m/", self.value_of("--out"))

    def test_clips_test_keeps_the_old_default_folder(self):
        done = self.dry_run()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("/plans_10m/", self.value_of("--out"))

    def test_clips_val_stops_on_a_setup_that_learns_from_all_clips(self):
        for setup in ("weakest_all", "ama1_all"):
            done = self.dry_run(CLIPS="val", PLANS="plans_val_10m",
                                SETUP=setup)
            self.assertEqual(done.returncode, 2, setup)
            self.assertIn("SETUP", done.stderr)
            self.assertFalse(os.path.exists(self.log), setup)

    def test_clips_val_takes_a_train_setup(self):
        for setup in ("weakest_train", "ama1_train"):
            done = self.dry_run(CLIPS="val", PLANS="plans_val_10m",
                                SETUP=setup)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(self.value_of("--setups"), setup)

    def test_clips_test_takes_an_all_setup(self):
        done = self.dry_run(SETUP="ama1_all")
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_an_unknown_clip_set_stops_the_job_before_plan_eval(self):
        done = self.dry_run(CLIPS="train")
        self.assertEqual(done.returncode, 2)
        self.assertIn("CLIPS", done.stderr)
        self.assertFalse(os.path.exists(self.log))


if __name__ == "__main__":
    unittest.main()
