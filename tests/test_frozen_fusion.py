"""只用合成概率检验冻结词向量补充实验，不读取已有影评或模型。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frozen_fusion import FROZEN, evaluate_groups, weights_for_group
from fusion import CNN, RNN, SEEDS, alias


class FrozenFusionTests(unittest.TestCase):
    def test_weights_per_seed(self):
        self.assertEqual(tuple(SEEDS), (42, 7, 123, 2024, 2026))
        self.assertEqual(FROZEN, "textcnn_w2v_frozen")
        for group, shares in {
            "A": {CNN: .10, RNN: .10},
            "B": {FROZEN: .10, RNN: .10},
            "C": {FROZEN: .05, CNN: .05, RNN: .10},
        }.items():
            with self.subTest(group=group):
                weights = weights_for_group(group)
                expected = {alias(model, seed): weight
                            for model, weight in shares.items() for seed in SEEDS}
                self.assertEqual(set(weights), set(expected))
                for name, value in expected.items():
                    self.assertAlmostEqual(weights[name], value)
                self.assertAlmostEqual(sum(weights.values()), 1.)

    def test_hand_calculation_and_error_changes(self):
        y = np.array([1, 0, 1, 0, 1, 0])
        means = {
            CNN: [.125, .625, .75, .25, .9375, .875],
            FROZEN: [.75, .125, .0625, .375, .875, .3125],
            RNN: [.5] * 6,
        }
        probs = {alias(model, seed): np.array(values)
                 for model, values in means.items() for seed in SEEDS}
        # 让种子 42 的 CNN 独自判对第 2 条，但五种子对照 A 判错。统计必须以 A 为准。
        probs[alias(CNN, 42)][1] -= .25
        probs[alias(CNN, 7)][1] += .25
        table, predictions = evaluate_groups(y, probs)
        self.assertEqual(set(table), {"A", "B", "C"})
        self.assertEqual(set(predictions), set(table))
        expected = {
            "A": ([.3125, .5625, .625, .375, .71875, .6875], 3/6, 17/35, 5/9, 0, 0),
            "B": ([.625, .3125, .28125, .4375, .6875, .40625], 5/6, 29/35, 6/9, 3, 1),
            "C": ([.46875, .4375, .453125, .40625, .703125, .546875], 3/6, 17/35, 7/9, 1, 1),
        }
        for group, (prob, acc, f1, auc, fixed, new) in expected.items():
            with self.subTest(group=group):
                np.testing.assert_allclose(predictions[group], prob, rtol=0, atol=1e-12)
                result = table[group]
                self.assertAlmostEqual(result["accuracy"], acc)
                self.assertAlmostEqual(result["macro_f1"], f1)
                self.assertAlmostEqual(result["roc_auc"], auc)
                self.assertEqual(result["fixed"], fixed)
                self.assertEqual(result["new_errors"], new)
                self.assertEqual(result["net_correct"], fixed - new)

    def test_threshold_and_missing_member(self):
        # 只有严格大于 0.5 才判正面。
        labels = np.array([0, 1, 0])
        probs = {alias(model, seed): np.array([.5, .5001, .4999])
                 for model in (CNN, FROZEN, RNN) for seed in SEEDS}
        table, _ = evaluate_groups(labels, probs)
        for group in ("A", "B", "C"):
            self.assertEqual(table[group]["accuracy"], 1., group)
        for model in (FROZEN, CNN, RNN):
            incomplete = probs.copy()
            del incomplete[alias(model, SEEDS[-1])]
            with self.subTest(model=model), self.assertRaises((ValueError, KeyError)):
                evaluate_groups(labels, incomplete)


if __name__ == "__main__":
    unittest.main()
