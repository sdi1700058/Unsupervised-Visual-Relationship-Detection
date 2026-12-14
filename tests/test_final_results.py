"""Tests for tools/analysis/final_results.py.

The unit tests use small fake folders. The integration tests compare the
numbers with the checked tables of workbench commit f8bca14 and with
`workbench/eval/results/2026-12-08/tables.json`. They skip when the
pipeline folder is not on disk.
"""

import builtins
import csv
import importlib.util
import io
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    os.pardir))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, ".claude", "tmp", "mpl"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fr = _load("_final_results", "tools/analysis/final_results.py")

PIPELINE = os.path.join(ROOT, "workbench", "eval", "pipeline", "2026-11-01")
TABLES_JSON = os.path.join(ROOT, "workbench", "eval", "results", "2026-12-08", "tables.json")


def _write(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        if isinstance(doc, str):
            f.write(doc)
        else:
            json.dump(doc, f)


def _metrics(m1_cv, perfect=None, fact=None, bcubed=None):
    rows = [{"predictor": "m1_cv", "clips": "test", "official": m1_cv},
            {"predictor": "m1_cv", "clips": "val", "official": {"mAP": 0.9}}]
    if perfect:
        rows.append({"predictor": "perfect", "clips": "test", "official": perfect})
    doc = {"rows": rows, "name_free": {"bcubed": {"f1": bcubed}}}
    if fact:
        doc["fact"] = {"test": {"official": fact}}
    return doc


def _ivt(pooled, perfect=None, fact=None):
    rows = [{"predictor": "fosae_any", "clips": "test",
             "pooled": {"package": {"it": {"mAP": pooled}}}}]
    if perfect is not None:
        rows.append({"predictor": "perfect", "clips": "test",
                     "pooled": {"package": {"it": {"mAP": perfect}}}})
    doc = {"rows": rows}
    if fact is not None:
        doc["fact"] = {"test": {"pooled": {"own": {"it": {"mAP": fact}}}}}
    return doc


def _rec(found, reason="found", valid=None, mse=None):
    r = {"rule": "general_k2", "found": found, "reason": reason}
    if valid is not None:
        r["valid"] = valid
    if mse is not None:
        r["steps"] = {"mse": mse}
    return r


def _fake_pipeline(root):
    tri = os.path.join(root, "se", "triplet")
    off = {"mAP": 0.1, "R@50": 0.2, "R@100": 0.3, "P@1": 0.4}
    _write(os.path.join(tri, "rep1", "metrics_se.json"),
           _metrics(off, perfect={"mAP": 1.0, "R@50": 1.0, "R@100": 1.0, "P@1": 1.0},
                    bcubed=0.05))
    _write(os.path.join(tri, "rep1", "ivt_se.json"), _ivt(0.5, perfect=1.0))
    _write(os.path.join(tri, "rep2", "metrics_se.json"),
           _metrics({"mAP": 0.3, "R@50": 0.2, "R@100": 0.3, "P@1": 0.4}, bcubed=0.07))
    _write(os.path.join(tri, "rep2", "ivt_se.json"), _ivt(0.7))
    _write(os.path.join(tri, "random", "metrics_se.json"),
           _metrics({"mAP": 0.0, "R@50": 0.0, "R@100": 0.0, "P@1": 0.0}, bcubed=0.02))
    # the name_free block of a ground-truth source is a copy of rep1: never read
    _write(os.path.join(tri, "gt_values_seed0", "metrics_se.json"),
           _metrics({"mAP": 0.9}, fact={"mAP": 0.25, "R@50": 0.5, "R@100": 0.5, "P@1": 0.5},
                    bcubed=0.05))
    _write(os.path.join(tri, "gt_values_seed0", "ivt_se.json"), _ivt(0.9, fact=0.6))
    plans = os.path.join(root, "se", "plans_10m_shared")
    _write(os.path.join(plans, "rep1", "weakest_train_blind_general_k2",
                        "plans_se_learned_test_checked.json"),
           {"records": [_rec(True, valid=True, mse=10.0), _rec(True, valid=False, mse=30.0),
                        _rec(True, "start_is_goal", valid=True), _rec(False, "out_of_time",
                                                                       valid=False)]})
    _write(os.path.join(plans, "rep1", "weakest_train_blind_general_k2",
                        "plans_se_learned_test.json"), "not json")
    _write(os.path.join(plans, "oracle", "weakest_train_blind_general_k2",
                        "plans_se_oracle_test.json"),
           {"records": [_rec(True), _rec(True), _rec(False, "exhausted"), _rec(True)]})
    succ = {"rows": [
        {"source": "learned", "repeat_or_seed": 1, "unit": "segment", "rule": "safe",
         "result": {"model": {"bit_error": {"micro": 0.2}}}},
        {"source": "learned", "repeat_or_seed": 2, "unit": "segment", "rule": "safe",
         "result": {"model": {"bit_error": {"micro": 0.4}}}},
        {"source": "learned", "repeat_or_seed": 1, "unit": "neighbour", "rule": "safe",
         "result": {"model": {"bit_error": {"micro": 0.9}}}},
        {"source": "oracle", "repeat_or_seed": 1, "unit": "segment", "rule": "union",
         "result": {"model": {"bit_error": {"micro": 0.01}}}}]}
    _write(os.path.join(root, "se", "successor", "successor_se.json"), succ)


class NumberTest(unittest.TestCase):
    def test_sample_std_uses_ddof_1(self):
        self.assertAlmostEqual(fr.sample_std([1.0, 2.0, 3.0, 4.0]),
                               statistics.stdev([1.0, 2.0, 3.0, 4.0]), places=12)
        self.assertIsNone(fr.sample_std([5.0]))
        self.assertIsNone(fr.sample_std([]))

    def test_format(self):
        self.assertEqual(fr.fmt_cell([0.5], 100.0, 2), "50.00")
        self.assertEqual(fr.fmt_cell([], 100.0, 2), "–")
        self.assertEqual(fr.fmt_cell(None, 100.0, 2), "–")
        self.assertEqual(fr.fmt_cell([0.1, 0.2], 100.0, 2), "15.00 ± 7.07")
        self.assertEqual(fr.fmt_cell([100.4, 200.8], 1.0, 0), "151 ± 71")
        self.assertEqual(fr.fmt_cell([0.5], 100.0, 2, bold=True), "**50.00**")

    def test_bold_rule(self):
        cells = {"a": [0.10], "b": [0.20], "c": None}
        self.assertEqual(fr.best_models(cells, True, 100.0, 2), {"b"})
        self.assertEqual(fr.best_models(cells, False, 100.0, 2), {"a"})
        # the same displayed value: both bold
        self.assertEqual(fr.best_models({"a": [0.12341], "b": [0.12339], "c": [0.0]},
                                        True, 100.0, 2), {"a", "b"})
        # every value the same: no bold
        self.assertEqual(fr.best_models({"a": [0.0], "b": [0.0, 0.0]}, True, 100.0, 2), set())
        self.assertEqual(fr.best_models({"a": [0.3], "b": None}, True, 100.0, 2), set())


class FakeFolderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        _fake_pipeline(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_reads_the_fake_folder(self):
        data = fr.collect(self.tmp)["se"]
        self.assertEqual(data["fosae"]["mAP"], [0.1, 0.3])
        self.assertEqual(data["fosae"]["pair"], [0.5, 0.7])
        self.assertEqual(data["fosae"]["bcubed"], [0.05, 0.07])
        self.assertEqual(data["random"]["mAP"], [0.0])
        self.assertEqual(data["random"]["bcubed"], [0.02])
        self.assertEqual(data["gt_values"]["mAP"], [0.25])
        self.assertEqual(data["gt_values"]["pair"], [0.6])
        self.assertEqual(data["gt_values"]["bcubed"], [])
        self.assertEqual(data["oracle"]["mAP"], [1.0])
        self.assertEqual(data["oracle"]["pair"], [1.0])
        self.assertEqual(data["oracle"]["bcubed"], [1.0])
        # 2 of 4 tasks found: the start_is_goal task is in the total only
        self.assertEqual(data["fosae"]["found"], [0.5])
        self.assertEqual(data["fosae"]["valid"], [0.25])
        self.assertEqual(data["fosae"]["step"], [20.0])
        self.assertEqual(data["oracle"]["found"], [0.75])
        self.assertEqual(data["oracle"]["valid"], [])
        self.assertEqual(data["oracle"]["step"], [])
        self.assertEqual(data["fosae"]["bit_safe"], [0.2, 0.4])
        self.assertEqual(data["fosae"]["bit_union"], [])
        self.assertEqual(data["oracle"]["bit_union"], [0.01])
        self.assertEqual(data["random"]["found"], [])

    def test_no_model_folder_reads_fosae_from_the_pipeline(self):
        for model in (None, os.path.join(self.tmp, "absent")):
            data = fr.collect(self.tmp, model)
            self.assertEqual(data["se"]["fosae"]["mAP"], [0.1, 0.3])
            self.assertNotIn("FOSAE (tuned)", fr.main_table_md(data))

    def test_model_folder_gives_fosae_and_random(self):
        model = os.path.join(self.tmp, "model")
        _fake_pipeline(model)
        tri = os.path.join(model, "se", "triplet")
        _write(os.path.join(tri, "rep1", "metrics_se.json"),
               _metrics({"mAP": 0.9, "R@50": 0.2, "R@100": 0.3, "P@1": 0.4}, bcubed=0.05))
        _write(os.path.join(tri, "random", "metrics_se.json"),
               _metrics({"mAP": 0.5, "R@50": 0.0, "R@100": 0.0, "P@1": 0.0}, bcubed=0.02))
        _write(os.path.join(tri, "gt_values_seed0", "metrics_se.json"),
               _metrics({"mAP": 0.9}, fact={"mAP": 0.75, "R@50": 0.5, "R@100": 0.5, "P@1": 0.5}))
        _write(os.path.join(model, "se", "runs.txt"), "run\n")
        data = fr.collect(self.tmp, model)["se"]
        self.assertEqual(data["fosae"]["mAP"], [0.9, 0.3])  # from the model folder
        self.assertEqual(data["random"]["mAP"], [0.5])  # from the model folder
        self.assertEqual(data["gt_values"]["mAP"], [0.25])  # from the pipeline folder

    def test_table_layout(self):
        text = fr.main_table_md(fr.collect(self.tmp))
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Main results, test clips, default setting")
        rows = [l for l in lines if l.startswith("| SE ") or l.startswith("|  |")]
        self.assertTrue(rows[0].startswith("| SE | FOSAE |"))
        self.assertIn("| 20.00 ± 14.14 |", rows[0])

    def test_main_writes_the_files(self):
        out = os.path.join(self.tmp, "out")
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            fr.main(["--pipeline", self.tmp, "--out", out])
        names = set(os.listdir(out))
        for name in ("main_table.md", "main_table.csv", "fig_main.png", "fig_main.pdf",
                     "README.md"):
            self.assertIn(name, names)
        with open(os.path.join(out, "main_table.csv")) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0].keys()),
                         ["dataset", "model", "metric", "n", "mean", "std", "values"])
        self.assertIn("table_main.png", names)
        # no runs.txt in the fake folder, so no best run table
        self.assertNotIn("best_run_table.md", names)

    def _runs(self, bces):
        """A runs.txt with one run folder and `best_epoch.json` for each BCE."""
        runs = []
        for k, bce in enumerate(bces):
            run = os.path.join(self.tmp, "runs", "rep%d" % (k + 1))
            _write(os.path.join(run, "best_epoch.json"), {"best_val_BCE": bce})
            runs.append(run)
        _write(os.path.join(self.tmp, "se", "runs.txt"), "\n".join(runs) + "\n")

    def test_best_run_is_the_lowest_validation_loss(self):
        self._runs([0.5, 0.4, 0.6])
        self.assertEqual(fr.best_rep(self.tmp, "se"), ("rep2", 0.4))
        data, chosen = fr.collect_best(self.tmp)
        self.assertEqual(chosen["se"], ("rep2", 0.4))
        self.assertEqual(data["se"]["fosae"]["mAP"], [0.3])
        self.assertEqual(data["se"]["fosae"]["bit_safe"], [0.4])
        self.assertEqual(data["se"]["random"]["mAP"], [0.0])  # not a FOSAE row: unchanged
        self.assertEqual(fr.fig_table(data, self.tmp, "table_best_run", fr.BEST_KEY),
                         ["table_best_run.png", "table_best_run.pdf"])
        text = fr.best_run_md(data, chosen)
        self.assertIn("SE: rep2 (best validation BCE 0.40000)", text)

    def test_counts_list_the_cells_with_fewer_values(self):
        data = {"se": {"fosae": dict((k, [0.1, 0.2, 0.3]) for k, _t, _h, _s, _n in fr.METRICS)},
                "havid": {"fosae": dict((k, [0.1, 0.2, 0.3]) for k, _t, _h, _s, _n in fr.METRICS)}}
        data["havid"]["fosae"]["bcubed"] = [0.1, 0.2]
        lines, fewer = fr.counts_lines(data)
        self.assertEqual(fewer, ["HA-ViD, FOSAE, B-cubed F1: 2 of 3"])
        self.assertIn("| FOSAE | 3 | 3 | 3 | 3 | 3 | 2 to 3 |", lines[2])
        text = fr.main_table_md(data)
        for title in ("### Why a ± after a value", "### Why percentages",
                      "### Why the mean and not the best run"):
            self.assertIn(title, text)


class SearchTest(unittest.TestCase):
    def test_search_figure_never_opens_test_metrics(self):
        tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        try:
            for stage, cfg, bce in (("rung1", "cfg0", 0.4), ("rung1", "cfg1", 0.3),
                                    ("rung1", "cfg2", 0.35), ("rung2", "cfg2-seed100", 0.31),
                                    ("rung2", "cfg1-seed100", 0.33)):
                run = os.path.join(tmp, stage, "se", "official", cfg, "rep1", "video",
                                   "vidvrd", "FirstOrderSAE_x")
                _write(os.path.join(run, "best_epoch.json"), {"best_val_BCE": bce})
                _write(os.path.join(run, "test_metrics.json"), "{not json")
            real_open = builtins.open

            def guarded(path, *args, **kwargs):
                if str(path).endswith("test_metrics.json"):
                    raise AssertionError("opened %s" % path)
                return real_open(path, *args, **kwargs)
            with mock.patch("builtins.open", guarded):
                got = fr.search_values(tmp)
                self.assertTrue(fr.fig_search(got, tmp))
            self.assertEqual(got["se"]["values"], {0: 0.4, 1: 0.3, 2: 0.35})
            self.assertEqual(got["se"]["winner"], 2)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "fig_search_val.png")))
        finally:
            shutil.rmtree(tmp)


def _git_show(rel):
    try:
        return subprocess.check_output(["git", "-C", os.path.join(ROOT, "workbench"), "show",
                                        "f8bca14:" + rel], stderr=subprocess.DEVNULL
                                       ).decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return None


LABEL_KEY = {"FOSAE (default)": "fosae", "Random": "random", "GT values": "gt_values",
             "GT objects": "gt_objects", "Oracle": "oracle"}
DS_KEY = {"SE": "se", "HA-ViD": "havid", "KIT": "kit", "VidVRD": "vidvrd"}


@unittest.skipUnless(os.path.isdir(PIPELINE), "the pipeline folder is not on disk")
class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fr.collect(PIPELINE)

    def _same(self, got, want, where):
        self.assertEqual(len(got), len(want), where)
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=1e-9, msg=where)

    def _compare(self, rel, column_key):
        text = _git_show(rel)
        if text is None:
            self.skipTest("no workbench commit f8bca14")
        count = 0
        for row in csv.DictReader(io.StringIO(text)):
            model = LABEL_KEY.get(row["method"])
            if model is None:
                continue
            metric = column_key[row["column"]]
            got = self.data[DS_KEY[row["dataset"]]][model][metric]
            self._same(got, json.loads(row["values"]), (row["dataset"], model, metric))
            count += 1
        return count

    def test_relations_match_table2(self):
        n = self._compare("final-results/tables/table2_relations.csv",
                          {"mAP": "mAP", "R@50": "R@50", "R@100": "R@100", "P@1": "P@1",
                           "pair": "pair"})
        self.assertEqual(n, 100)

    def test_planning_matches_table3(self):
        n = self._compare("final-results/tables/table3_planning.csv",
                          {"found": "found", "valid": "valid", "step": "step",
                           "bit": "bit_safe"})
        self.assertEqual(n, 80)

    def test_validation_matches_table4(self):
        text = _git_show("final-results/tables/table4_validation.csv")
        if text is None:
            self.skipTest("no workbench commit f8bca14")
        folder = {"blind A*, 10 min / 8 GB, shared tasks, weakest_train": "plans_10m_shared",
                  "LM-Cut, 10 min / 8 GB, shared tasks, weakest_train": "plans_10m_shared_lmcut",
                  "blind A*, 60 s / 4 GB, shared tasks, weakest_train": "plans_60s_shared",
                  "blind A*, 10 min / 8 GB, per-source tasks, weakest_train": "plans_10m"}
        count = 0
        for row in csv.DictReader(io.StringIO(text)):
            if row["source"] != "fosae" or row["setting"] not in folder:
                continue
            values = fr.val_found(PIPELINE, DS_KEY[row["dataset"]], folder[row["setting"]])
            self.assertEqual(len(values), int(row["n"]))
            mean = 100.0 * sum(values) / len(values)
            self.assertAlmostEqual(mean, float(row["mean_found_percent"]), delta=1e-9)
            self.assertAlmostEqual(100.0 * fr.sample_std(values), float(row["sd_percent"]),
                                   delta=1e-9)
            count += 1
        # Merge-and-Shrink is out: the old plans had the size limit 1 (Fast Downward
        # 24.06.0, issue1173), and they are in the attic since 2026-12-14.
        self.assertEqual(count, 16)

    @unittest.skipUnless(os.path.isfile(TABLES_JSON), "no tables.json of 2026-12-08")
    def test_bcubed_and_union_match_tables_json(self):
        with open(TABLES_JSON) as f:
            tables = json.load(f)["tables"]
        count = 0
        for key, metric in (("bcubed", "bcubed"), ("bit_union", "bit_union")):
            for ds, block in tables[key].items():
                for model in ("fosae", "random"):
                    want = (block.get(model) or {}).get("values") or []
                    self._same(self.data[ds][model][metric], want, (key, ds, model))
                    count += 1
        self.assertEqual(count, 16)


if __name__ == "__main__":
    unittest.main()
