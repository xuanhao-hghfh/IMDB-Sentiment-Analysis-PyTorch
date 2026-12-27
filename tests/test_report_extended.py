"""用临时的合成指标验证报告读取逻辑，不训练模型，也不读取任何影评。"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import course_report as report


class ReportChecks(unittest.TestCase):
    def write(self, rel, obj):
        path = self.result / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding="utf-8")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.result = Path(tmp.name)
        self.models = ["lr_p2", "textcnn_w2v_tuned", "bilstm_random"]
        self.write("deep/manifest.json", {"signature": "fixture"})
        self.write("deep/selection.json", {"models": self.models})
        for name in report.REPEATED:
            self.write(f"deep/{name}/done.json", {"signature": "fixture", "best_epoch": 3, "seconds": 4.0})
            self.write(f"deep/{name}/metrics.json", {"accuracy": .8, "macro_f1": .8, "roc_auc": .9,
                                                     "confusion_matrix": [[4, 1], [1, 4]]})
        self.stats = {"accuracy_mean": .8, "accuracy_std": 0, "macro_f1_mean": .8, "macro_f1_std": .01,
                      "roc_auc_mean": .9, "roc_auc_std": 0, "values": [.8, .81, .79, .79, .81]}
        self.analysis = {
            "base_signature": "fixture", "seeds": list(report.SEEDS), "n": 10,
            "stats": {name: self.stats for name in report.REPEATED},
            "fusion": {name: {"accuracy": .8, "macro_f1": .8, "roc_auc": .9, "fixed": 0, "new_errors": 0}
                       for name in report.FUSION},
            "winner": "cnn_double",
        }
        self.analysis["fusion"]["cnn_double"].update(accuracy=.9, macro_f1=.89, fixed=1)
        self.choice = {"name": "ensemble", "formula": "cnn_double", "base_signature": "fixture"}
        self.write("extended/selection.json", self.choice)
        self.write("extended/analysis.json", self.analysis)

    def final_fixture(self, extended, frozen=None):
        names = self.models + (["ensemble"] if extended else [])
        lock = {"models": names, "signature": "fixture", "n": 25000}
        if extended:
            lock["ensemble"] = self.choice
        if frozen:
            names.extend(["ensemble_b", "ensemble_c"])
            lock["frozen_fusion"] = frozen
        self.write("final/complete.json", lock)
        for name in names:
            self.write(f"final/{name}/metrics.json",
                       {"accuracy": .8, "macro_f1": .8, "roc_auc": .9,
                        "confusion_matrix": [[10000, 2500], [2500, 10000]]})

    def frozen_fixture(self):
        from frozen_fusion import RATIOS, weights_for_group

        self.write("extended/status.json", {"state": "complete"})
        self.analysis.update(signature="multi", winner="cnn_bilstm")
        self.analysis["fusion"]["cnn_bilstm"].update(accuracy=.9, macro_f1=.9, fixed=1)
        self.choice.update(signature="multi", formula="cnn_bilstm", weights=weights_for_group("A"))
        self.write("extended/analysis.json", self.analysis)
        self.write("extended/selection.json", self.choice)
        groups = {
            "A": dict(self.analysis["fusion"]["cnn_bilstm"], errors=1, fixed=0),
            "B": dict(accuracy=.8, macro_f1=.8, roc_auc=.9, errors=2, fixed=0, new_errors=1),
            "C": dict(accuracy=1., macro_f1=1., roc_auc=1., errors=0, fixed=1, new_errors=0),
        }
        common = dict(extended_signature="multi", threshold=.5, seeds=report.SEEDS)
        self.write("frozen_fusion/analysis.json",
                   dict(common, n=10, split="validation", ratios=RATIOS, groups=groups))
        digest = hashlib.sha256((self.result / "frozen_fusion/analysis.json").read_bytes()).hexdigest()
        lock = dict(common, analysis_sha256=digest, groups={g: weights_for_group(g) for g in RATIOS})
        self.write("frozen_fusion/selection.json", lock)
        self.final_fixture(True, lock)
        return lock

    def test_incomplete_does_not_read_analysis(self):
        self.write("extended/status.json", {"state": "running"})
        self.write("extended/analysis.json", None)
        self.final_fixture(False)
        runs, final = report.read_results(self.result, 10)
        self.assertIsNone(report.read_extended(self.result, runs, final, 10))
        self.assertEqual(list(final), self.models)

    def test_completed_ensemble_and_original_models(self):
        self.write("extended/status.json", {"state": "complete"})
        self.final_fixture(True)
        runs, final = report.read_results(self.result, 10)
        self.assertEqual(report.selected_names(self.result / "deep", runs, final), self.models[1:])
        data = report.read_extended(self.result, runs, final, 10)
        doc = report.Report("临时测试")
        report.extended_validation(doc, data, runs)
        report.final_evaluation(doc, self.result, final, runs, {"macro_f1": .8}, data)
        self.assertEqual(len(doc.doc.tables[-2].rows), 5)
        self.assertEqual(doc.doc.tables[-2].rows[-1].cells[-1].text, "-0.09000")
        self.assertEqual(len(doc.doc.tables[-1].rows), 9)
        self.choice["formula"] = "lr_cnn"
        self.write("extended/selection.json", self.choice)
        with self.assertRaisesRegex(ValueError, "融合方案"):
            report.read_results(self.result, 10)

    def test_inconsistent_statistics(self):
        self.write("extended/status.json", {"state": "complete"})
        runs, final = report.read_results(self.result, 10)
        self.stats["macro_f1_std"] = .02
        self.write("extended/analysis.json", self.analysis)
        with self.assertRaisesRegex(ValueError, "统计值"):
            report.read_extended(self.result, runs, final, 10)
        self.stats["macro_f1_std"] = .01
        self.analysis["fusion"]["cnn_double"]["fixed"] = 0
        self.write("extended/analysis.json", self.analysis)
        with self.assertRaisesRegex(ValueError, "判对变化"):
            report.read_extended(self.result, runs, final, 10)

    def test_six_group_report_with_separate_validation_scores(self):
        self.frozen_fixture()
        self.write("final/ensemble_b/metrics.json",
                   dict(accuracy=.81, macro_f1=.81, roc_auc=.9,
                        confusion_matrix=[[10125, 2375], [2375, 10125]]))
        runs, final = report.read_results(self.result, 10)
        data = report.read_extended(self.result, runs, final, 10)
        doc = report.Report("临时测试")
        p2 = {"macro_f1": .8}
        split = dict(random_seed=42, unique_samples=50, overlap_count=0, train_size=40, val_size=10,
                     train_distribution=dict(negative=20, positive=20),
                     val_distribution=dict(negative=5, positive=5))
        report.introduction(doc, split, p2, runs, final, data)
        report.extended_validation(doc, data, runs)
        report.final_evaluation(doc, self.result, final, runs, p2, data)
        report.closing(doc, self.result, runs, final, 9, data)
        path = self.result / "fixture.docx"
        doc.save(path)
        saved = report.Document(path)
        validation, results, classes = saved.tables[-4:-1]
        self.assertEqual([len(t.rows) for t in (validation, results, classes)], [4, 7, 13])
        self.assertEqual([r.cells[-1].text for r in results.rows[-3:]],
                         ["-0.10000", "+0.01000", "-0.20000"])
        text = " ".join(p.text for p in saved.paragraphs)
        self.assertIn("B 组的 Macro-F1 变化 +1.000 个百分点，判对总数变化 +250 条", text)
        self.assertIn("保留 A 组作为主方案", text)

    def test_reject_wrong_group_or_changed_frozen_files(self):
        self.frozen_fixture()
        lock = report.read_json(self.result / "final/complete.json")
        self.write("final/complete.json", dict(lock, models=lock["models"][:-1]))
        with self.assertRaisesRegex(ValueError, "正式实验不匹配"):
            report.read_results(self.result, 10)
        self.write("final/complete.json", lock)
        runs, final = report.read_results(self.result, 10)
        self.write("frozen_fusion/analysis.json", {})
        with self.assertRaisesRegex(ValueError, "验证记录已变更"):
            report.read_extended(self.result, runs, final, 10)
        self.write("frozen_fusion/selection.json", {})
        with self.assertRaisesRegex(ValueError, "冻结对照方案"):
            report.read_results(self.result, 10)

    def test_reject_weight_drift_even_if_locks_match(self):
        lock = self.frozen_fixture()
        lock["groups"]["B"] = lock["groups"]["A"]
        self.write("frozen_fusion/selection.json", lock)
        self.final_fixture(True, lock)
        runs, final = report.read_results(self.result, 10)
        with self.assertRaisesRegex(ValueError, "权重"):
            report.read_extended(self.result, runs, final, 10)
