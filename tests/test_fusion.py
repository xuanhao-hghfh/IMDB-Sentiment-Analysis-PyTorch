"""验证融合数学、ID 对齐、断点恢复、兼容性与五种子锁。只使用合成输入。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import extended as ex
import deep_runner as base
from deep_core import load_json, write_json
from fusion import (CNN, RNN, LR, MODELS, FORMULAS, SEEDS, alias, weights_for, blend, describe,
                    read_predictions, write_rows)


class FusionChecks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_weights_and_probabilities(self):
        weights = weights_for("cnn_double", SEEDS)
        self.assertEqual(len(weights), 11)
        self.assertAlmostEqual(weights[LR], .25)
        self.assertAlmostEqual(weights[CNN], .1)
        self.assertAlmostEqual(weights[alias(RNN, 7)], .05)
        for key in FORMULAS:
            self.assertAlmostEqual(sum(weights_for(key, SEEDS).values()), 1)
        p = {name: [.2, .7] for name in weights}
        p[LR] = [1, .1]
        np.testing.assert_allclose(blend(p, weights), [.4, .55])
        for bad in ({"missing": 1}, {LR: .95}, {LR: 1.2, CNN: -.2}):
            with self.assertRaises(ValueError):
                blend(p, bad)
        with self.assertRaises(ValueError):
            blend({LR: [float("nan")]}, {LR: 1})

    def test_order_and_labels(self):
        path = self.root / "pred.csv"
        rows = [dict(id="b", label=1, pred=1, prob_positive=.7),
                dict(id="a", label=0, pred=0, prob_positive=.1)]
        write_rows(path, rows)
        np.testing.assert_allclose(read_predictions(path, ["a", "b"], [0, 1]), [.1, .7])
        with self.assertRaises(ValueError):
            read_predictions(path, ["a", "b"], [0, 0])
        write_rows(path, rows + rows[:1])
        with self.assertRaises(ValueError):
            read_predictions(path, ["a", "b"], [0, 1])

    def test_sample_std(self):
        rows = [dict(accuracy=x, macro_f1=x, roc_auc=x) for x in [.1, .2, .3]]
        self.assertAlmostEqual(describe(rows)["macro_f1_std"], .1)
        with self.assertRaises(ValueError):
            describe(rows[:1])

    def test_fallback_batch(self):
        batch = [([2, 3], 0), ([7] * 520, 1), ([2], 1)]
        expected = base.dataset.collate_fn(batch)
        with patch.object(base.dataset, "collate_fn", side_effect=TypeError("not a sequence")):
            actual = ex.safe_collate(batch)
        for a, b in zip(expected, actual):
            self.assertTrue(torch.equal(a, b))
        with patch.object(base.dataset, "collate_fn", side_effect=TypeError("other error")):
            with self.assertRaisesRegex(TypeError, "other error"):
                ex.safe_collate(batch)

    def test_comment_migration_is_narrow(self):
        changes = load_json(base.ROOT / "config/annotation_compat.json")["files"]
        old = {p: pair[0] for p, pair in changes.items()}
        new = {p: pair[1] for p, pair in changes.items()}
        old["data/processed/val.jsonl"] = new["data/processed/val.jsonl"] = "same"
        self.assertTrue(base.compatible_inputs(dict(files=old), dict(files=new)))
        for key in new:
            self.assertFalse(base.compatible_inputs(dict(files=old), dict(files={**new, key: "changed"})))
        self.assertFalse(base.compatible_inputs(dict(files=old, smoke=True), dict(files=new, smoke=False)))

    def test_full_protocol_without_real_training(self):
        """模拟 16 个新任务。中断一次再恢复，验收汇总与模型锁，绝不写正式目录。"""
        folder = self.root / "result/extended"
        lock = {"signature": "base"}
        ids = [str(i) for i in range(4981)]
        labels = np.arange(len(ids)) % 2
        p = np.where(labels, .8, .2)
        info = {"smoke": False, "base_signature": lock["signature"]}
        sig = base.signature(info)
        configs = base.experiment_configs()
        def done(cfg):
            return dict(signature=sig, config=cfg, accuracy=1., macro_f1=1., roc_auc=1.,
                        best_epoch=1, epochs=1, seconds=1.)
        def original():
            return (lock, ids, labels, {n: p for n in (LR, *MODELS)},
                    {n: done(configs[n]) for n in MODELS})

        trained = []
        def synthetic_fit(path, cfg, *args):
            key = (cfg["seed"], cfg["name"])
            if key == (7, RNN) and len(trained) == 3:
                trained.append("interrupted")
                raise KeyboardInterrupt
            trained.append(key)
            path.mkdir(exist_ok=True, parents=True)
            for f in ex.ARTIFACTS:
                (path / f).write_bytes(b"synthetic")
            write_json(path / "done.json", done(cfg))

        vocab = {"a": 2}
        write_json(self.root / "result/deep/vocab.json", vocab)
        self.enterContext(patch.multiple(ex, ROOT=self.root, DEEP=self.root / "result/deep",
                                         original=original, plan=lambda *a: info,
                                         read_predictions=lambda *a: p,
                                         fit=synthetic_fit, export_metrics=lambda *a: None))
        self.enterContext(patch.multiple(base, verify_selection=lambda s: None,
                                         load_verified_data=lambda *a: ([], [], vocab, ids),
                                         make_loaders=lambda *a: (type("L", (), {})(), type("L", (), {})()),
                                         prepare_vectors=lambda *a: True))
        self.enterContext(patch.multiple(torch.cuda, is_available=lambda: True,
                                         get_device_name=lambda: "mock", empty_cache=lambda: None))
        self.enterContext(patch.object(ex.gc, "collect"))
        silent = lambda msg: None
        with self.assertRaises(KeyboardInterrupt):
            ex.run(folder, False, silent)
        self.assertEqual(load_json(folder / "status.json")["state"], "interrupted")
        ex.run(folder, False, silent)
        ex.run(folder, False, silent)
        self.assertEqual(len(trained), 17)
        self.assertEqual(len(set(trained)), 17)
        self.assertEqual(len(load_json(folder / "status.json")["completed"]), 16)
        result = ex.verify_extended(self.root, lock)
        self.assertEqual(result["formula"], "cnn_mean")
        self.assertEqual(len(result["members"]), 4)
        member = next(iter(result["members"].values()))
        (self.root / member["path"]).write_bytes(b"altered")
        with self.assertRaises(ValueError):
            ex.verify_extended(self.root, lock)


if __name__ == "__main__":
    unittest.main()
