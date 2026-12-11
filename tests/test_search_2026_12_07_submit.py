"""Tests for submit.sh and chain.sh of the search of 2026-12-07.

Every test runs in a temporary root that holds only `model/train/strips.py`.
A fake launcher stands in for train_rung.sh. It writes its environment to a
record file and prints "Submitted batch job N", as sweep_lib.sh does. A
fake `sbatch` stands first on the PATH. It records its arguments and
prints an id. No real job goes out: the real launcher is not in the
temporary root, and the real sbatch is behind the fake one.
"""

import glob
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
HERE = os.path.join(ROOT, "runs", "experiments", "search_2026_12_07")
SUBMIT = os.path.join(HERE, "submit.sh")
CHAIN = os.path.join(HERE, "chain.sh")
with open(os.path.join(HERE, "configs.json")) as _f:
    CONFIGS = json.load(_f)["configs"]

LAUNCHER = r"""#!/bin/bash
n=$(( $(cat "$REC/launch.n" 2>/dev/null || echo 0) + 1 )); echo $n > "$REC/launch.n"
env | sort > "$REC/launch.$n.env"
echo "[submit] OUT_DIR  : x"
echo "Submitted batch job $((5000 + n))"
"""
SBATCH = r"""#!/bin/bash
n=$(( $(cat "$REC/sbatch.n" 2>/dev/null || echo 0) + 1 )); echo $n > "$REC/sbatch.n"
printf '%s\n' "$@" > "$REC/sbatch.$n.args"
echo "$((9000 + n))"
"""
EXPORT = r"""#!/bin/bash
while read -r run; do touch "$run/planner_export.npz"; done < "$LIST"
"""
TIME_SHORT = {"se": "5:00:00", "havid": "4:00:00", "vidvrd": "5:00:00",
              "kit3d": "13:00:00"}
BIG = "GPU_SKU:P100_PCIE|GPU_SKU:V100_PCIE|GPU_SKU:V100_SXM2|GPU_SKU:V100S_PCIE"
DEFAULT = "GPU_GEN:PSC|GPU_GEN:VLT|GPU_GEN:TUR"


def _exe(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def _env_of(path):
    env = {}
    with open(path) as f:
        for line in f:
            key, _, value = line.rstrip("\n").partition("=")
            env[key] = value
    return env


def _dry_launches(stderr):
    jobs = []
    for line in stderr.splitlines():
        if line.startswith("launch\t"):
            jobs.append(dict(item.split("=", 1) for item in line.split("\t")[1:]))
    return jobs


class Base(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = os.path.join(tmp.name, "root")
        os.makedirs(os.path.join(self.cwd, "model", "train"))
        open(os.path.join(self.cwd, "model", "train", "strips.py"), "w").close()
        self.rec = os.path.join(tmp.name, "rec")
        os.makedirs(self.rec)
        self.bin = os.path.join(tmp.name, "bin")
        os.makedirs(self.bin)
        _exe(os.path.join(self.bin, "sbatch"), SBATCH)
        self.launcher = os.path.join(tmp.name, "launcher.sh")
        _exe(self.launcher, LAUNCHER)
        self.export = os.path.join(tmp.name, "export.sh")
        _exe(self.export, EXPORT)
        self.ids = os.path.join(self.cwd, "ids")
        self.out = os.path.join(self.cwd, "out", "search-2026-12-07")

    def env(self, **extra):
        env = dict(os.environ)
        for key in ("STAGE", "DS", "DRY_RUN", "ROOT", "LOG", "IDS_DIR", "CHAIN",
                    "ALLOW_MISSING", "SLURM_SUBMIT_DIR"):
            env.pop(key, None)
        env.update(PATH=self.bin + os.pathsep + env["PATH"], REC=self.rec,
                   TRAIN_RUNG=self.launcher, IDS_DIR=self.ids)
        env.update(extra)
        return env

    def run_script(self, args, **extra):
        return subprocess.run(["bash"] + args, cwd=self.cwd, env=self.env(**extra),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True)

    def launches(self):
        paths = glob.glob(os.path.join(self.rec, "launch.*.env"))
        paths.sort(key=lambda p: int(p.split(".")[-2]))
        return [_env_of(p) for p in paths]

    def sbatches(self):
        paths = glob.glob(os.path.join(self.rec, "sbatch.*.args"))
        paths.sort(key=lambda p: int(p.split(".")[-2]))
        out = []
        for p in paths:
            with open(p) as f:
                out.append(f.read().splitlines())
        return out

    def fill(self, stage, ds, values, seeds=(None,)):
        tag = "fold-s4" if ds == "kit3d" else "official"
        for index, value in values.items():
            for seed in seeds:
                name = "cfg%d" % index if seed is None else "cfg%d-seed%d" % (index, seed)
                folder = os.path.join(self.out, stage, ds, tag, name, "rep1",
                                      "video", "vidvrd", "FirstOrderSAE_x")
                os.makedirs(folder)
                with open(os.path.join(folder, "best_epoch.json"), "w") as f:
                    json.dump({"best_val_BCE": value}, f)
                with open(os.path.join(folder, "test_metrics.json"), "w") as f:
                    f.write("{not json")


class DryRun(Base):

    def test_rung_one_has_eighty_four_runs_kit_first_and_calls_nothing(self):
        done = self.run_script([SUBMIT], DRY_RUN="1")
        self.assertEqual(done.returncode, 0, done.stderr)
        jobs = _dry_launches(done.stderr)
        self.assertEqual(len(jobs), 84)
        self.assertEqual([j["DATASET"] for j in jobs[:12]], ["kit3d"] * 12)
        for ds in ("se", "havid", "vidvrd"):
            self.assertEqual(sum(1 for j in jobs if j["DATASET"] == ds), 24)
        self.assertEqual(self.launches(), [])
        self.assertEqual(self.sbatches(), [])
        self.assertEqual(done.stderr.count("chain.sh next"), 4)

    def test_seed_time_epoch_folder_and_constraint_of_each_run(self):
        jobs = _dry_launches(self.run_script([SUBMIT], DRY_RUN="1").stderr)
        for job in jobs:
            ds = job["DATASET"]
            index = int(re.search(r"/cfg(\d+)$", job["RUNS_ROOT"]).group(1))
            words = job["ARM_ARGS"].split()
            self.assertIn("SEED=%d" % index, words)
            self.assertIn("U=%d" % CONFIGS[index]["U"], words)
            self.assertEqual(job["TIME"], TIME_SHORT[ds])
            self.assertEqual(job["EPOCH"], "1000")
            self.assertEqual(job["REPEATS"], "1")
            tag = "fold-s4" if ds == "kit3d" else "official"
            self.assertEqual(job["RUNS_ROOT"], "out/search-2026-12-07/rung1/%s/%s/cfg%d"
                             % (ds, tag, index))
            self.assertEqual(job["GPU_CONSTRAINT"],
                             BIG if CONFIGS[index]["U"] == 80 else DEFAULT)
            if CONFIGS[index]["zerosuppress"] > 0:
                self.assertIn("KEEP_BEST_FROM=333", words)
        kit = [j for j in jobs if j["DATASET"] == "kit3d"]
        self.assertEqual(sorted(int(re.search(r"cfg(\d+)$", j["RUNS_ROOT"]).group(1))
                                for j in kit), list(range(12)))
        self.assertEqual({(j["SPLIT_VAL"], j["SPLIT_TEST"]) for j in kit}, {("s3", "s4")})

    def test_a_bad_stage_or_dataset_stops_with_status_two(self):
        self.assertEqual(self.run_script([SUBMIT], DRY_RUN="1", STAGE="3").returncode, 2)
        self.assertEqual(self.run_script([SUBMIT], DRY_RUN="1", DS="x").returncode, 2)
        self.assertEqual(self.run_script([SUBMIT], DRY_RUN="1", STAGE="2").returncode, 2)
        self.assertEqual(self.run_script([SUBMIT], DRY_RUN="1", STAGE="long",
                                         DS="kit3d").returncode, 2)


class RealIds(Base):

    def test_the_next_job_waits_on_the_ids_of_the_launcher(self):
        done = self.run_script([SUBMIT], DS="se")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(self.launches()), 24)
        calls = self.sbatches()
        self.assertEqual(len(calls), 1)
        dep = [a for a in calls[0] if a.startswith("--dependency=")][0]
        ids = ["%d" % (5000 + n) for n in range(1, 25)]
        self.assertEqual(dep, "--dependency=afterany:" + ":".join(ids))
        self.assertEqual(calls[0][-3:], [CHAIN, "next", "se"])
        with open(os.path.join(self.ids, "ids_rung1_se.txt")) as f:
            self.assertEqual([l.split()[0] for l in f], ids)

    def test_a_launcher_without_an_id_stops_the_script(self):
        _exe(self.launcher, "#!/bin/bash\necho SKIP\n")
        done = self.run_script([SUBMIT], DS="havid")
        self.assertEqual(done.returncode, 1)
        self.assertEqual(self.sbatches(), [])


class Chain(Base):

    def setUp(self):
        super().setUp()
        tasks = os.path.join(self.cwd, "tasks")
        os.makedirs(os.path.join(tasks, "se"))
        with open(os.path.join(tasks, "se", "tasks_se_val.json"), "w") as f:
            json.dump({"tasks": {"S1_action": [1], "S4_relation": [],
                                 "general_k2": [1]}}, f)
        self.extra = dict(TASKS_DIR=tasks, EXPORT_RUNS=self.export,
                          SEARCH_DIR=HERE, SLURM_SUBMIT_DIR=self.cwd)

    def test_next_submits_rung_two_then_the_validation_plans(self):
        values = dict((i, 0.5 + i / 100.0) for i in range(24))
        values[7], values[9], values[13] = 0.1, 0.2, 0.3
        del values[20]  # a failed run
        self.fill("rung1", "se", values)
        done = self.run_script([CHAIN, "next", "se"], **self.extra)
        self.assertEqual(done.returncode, 0, done.stderr)
        with open(os.path.join(self.ids, "top_se.json")) as f:
            top = json.load(f)
        self.assertEqual(top["picks"], [7, 9, 13, 0])
        self.assertEqual(top["missing"], [20])
        seeds = sorted((int(re.search(r"cfg(\d+)-seed", e["RUNS_ROOT"]).group(1)),
                        [w for w in e["ARM_ARGS"].split() if w.startswith("SEED=")][0])
                       for e in self.launches())
        self.assertEqual(seeds, sorted((i, "SEED=%d" % s) for i in (7, 9, 13, 0)
                                       for s in (100, 101)))
        calls = self.sbatches()
        after2 = calls[0]
        self.assertEqual(after2[-2:], ["after2", "se"])
        dep = [a for a in after2 if a.startswith("--dependency=")][0]
        self.assertEqual(dep, "--dependency=afterany:" +
                         ":".join("%d" % (5000 + n) for n in range(1, 9)))
        plans = calls[1:]
        self.assertEqual(len(plans), 23)
        for args in plans:
            export = [a for a in args if a.startswith("--export=")][0]
            for word in ("DS=se", "SOURCES_LIST=rep1", "CLIPS=val",
                         "PLANS=plans_val_60s_shared", "TIME_LIMIT=60s",
                         "MEMORY_LIMIT=4G", "RULES=S1_action general_k2"):
                self.assertIn(word, export.split(","))
            self.assertFalse([a for a in args if a.startswith("--array")])
            wrap = [a for a in args if a.startswith("--wrap=")][0]
            self.assertIn("$(seq 0 1)", wrap)
            self.assertIn("SLURM_ARRAY_TASK_ID=$k bash runs/eval/plan_runs_by_rule.sbatch", wrap)
        runs = os.path.join(self.out, "val-plans", "se", "cfg7", "se", "runs.txt")
        with open(runs) as f:
            self.assertIn("rung1/se/official/cfg7/rep1/video/vidvrd/FirstOrderSAE_x",
                          f.read())

    def test_after2_writes_the_winner_and_submits_the_long_run(self):
        values = dict((i, 0.5 + i / 100.0) for i in range(24))
        values[7], values[9], values[13] = 0.1, 0.2, 0.3
        self.fill("rung1", "se", values)
        self.fill("rung2", "se", {7: 0.4, 9: 0.3, 13: 0.5, 0: 0.6}, seeds=(100, 101))
        done = self.run_script([CHAIN, "after2", "se"], **self.extra)
        self.assertEqual(done.returncode, 0, done.stderr)
        with open(os.path.join(self.ids, "winner_se.json")) as f:
            self.assertEqual(json.load(f)["winner"], 9)
        launches = self.launches()
        self.assertEqual(len(launches), 1)
        self.assertEqual(launches[0]["EPOCH"], "3000")
        self.assertEqual(launches[0]["TIME"], "14:00:00")
        self.assertTrue(launches[0]["RUNS_ROOT"].endswith("long/se/official/cfg9-seed200"))
        self.assertIn("SEED=200", launches[0]["ARM_ARGS"].split())
        exports = glob.glob(os.path.join(self.out, "rung2", "se", "official", "*", "rep1",
                                         "video", "vidvrd", "*", "planner_export.npz"))
        self.assertEqual(len(exports), 8)


FINAL = os.path.join(HERE, "final_eval.sh")


class FinalEval(Base):

    def setUp(self):
        super().setUp()
        self.main = os.path.join(self.cwd, "main")
        self.runs = {}
        for ds, name in (("se", "se"), ("kit3d", "kit")):
            os.makedirs(os.path.join(self.main, name))
            with open(os.path.join(self.main, name, "tasks_%s.json" % name), "w") as f:
                json.dump({"tasks": {"S1_action": [1], "S3_action": [1],
                                     "general_k2": [1], "general_k4": []}}, f)
            runs = []
            for k in range(3):
                run = os.path.join(self.cwd, "out", ds, "run%d" % k)
                os.makedirs(run)
                if ds == "se":
                    open(os.path.join(run, "planner_export.npz"), "w").close()
                runs.append(run)
            self.runs[ds] = runs
            os.makedirs(self.ids, exist_ok=True)
            with open(os.path.join(self.ids, "winner_%s.json" % ds), "w") as f:
                json.dump({"winner": 4, "winner_runs": runs}, f)
        self.extra = dict(DATASETS="kit3d se", OUT_MAIN=self.main,
                          OUT=os.path.join(self.cwd, "tuned"))

    def test_the_jobs_and_their_dependencies(self):
        done = self.run_script([FINAL], **self.extra)
        self.assertEqual(done.returncode, 0, done.stderr)
        calls = self.sbatches()
        names = [[a for a in c if a.startswith("--job-name=")][0][11:] for c in calls]
        self.assertEqual(names, ["tuned-export-kit", "tuned-eval-kit", "tuned-plan-kit",
                                 "tuned-score-kit", "tuned-eval-se", "tuned-plan-se",
                                 "tuned-score-se", "tuned-finish"])

        def dep(i):
            return [a for a in calls[i] if a.startswith("--dependency=")][0]
        self.assertEqual(dep(1), "--dependency=afterok:9001")
        self.assertEqual(dep(2), "--dependency=afterok:9002")
        self.assertEqual(dep(3), "--dependency=afterok:9002")
        self.assertNotIn("--dependency", " ".join(calls[4]))
        self.assertEqual(dep(7), "--dependency=afterany:9003:9006")
        plan_kit = [a for a in calls[2] if a.startswith("--export=")][0].split(",")
        for word in ("DS=kit", "SOURCES_LIST=rep1 rep2 rep3", "PLANS=plans_10m_shared",
                     "RULES=S3_action general_k2",
                     "TASKS=%s/kit/tasks_kit.json" % self.main):
            self.assertIn(word, plan_kit)
        self.assertIn("--array=0-5", calls[2])
        self.assertIn("SCORING=0", " ".join(calls[1]))
        finish = [a for a in calls[7] if a.startswith("--export=")][0].split(",")
        self.assertIn("CLIPS=test", finish)
        self.assertIn("TABLES=0", finish)
        with open(os.path.join(self.cwd, "tuned", "kit", "runs.txt")) as f:
            self.assertEqual(f.read().split(), self.runs["kit3d"])

    def test_a_second_call_stops_before_any_job(self):
        self.assertEqual(self.run_script([FINAL], **self.extra).returncode, 0)
        n = len(self.sbatches())
        done = self.run_script([FINAL], **self.extra)
        self.assertEqual(done.returncode, 2)
        self.assertEqual(len(self.sbatches()), n)

    def test_a_dry_run_submits_and_writes_nothing(self):
        done = self.run_script([FINAL], DRY_RUN="1", **self.extra)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.sbatches(), [])
        self.assertEqual(done.stderr.count("sbatch --parsable"), 8)
        self.assertFalse(os.path.exists(os.path.join(self.cwd, "tuned", "kit")))


if __name__ == "__main__":
    unittest.main()
