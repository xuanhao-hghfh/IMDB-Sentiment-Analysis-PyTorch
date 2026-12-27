"""只用临时目录内的合成文本和小型权重检查最终评估。不读取项目语料。"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import deep_runner
import final_eval as fe
import final_plan
from deep_core import load_json, write_json
from frozen_fusion import FROZEN, RATIOS, weights_for_group
from fusion import CNN, RNN, SEEDS, alias


class FinalEvaluationChecks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        deep = self.root / "result/deep"
        self.out = self.root / "result/final"
        self.enterContext(patch.multiple(fe, ROOT=self.root, DEEP=deep, FINAL=self.out,
                                         PER_CLASS=2, CHUNK=2))
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        self.enterContext(patch.object(deep_runner, "verify_selection"))
        self.export = self.enterContext(patch.object(fe, "export_metrics"))
        self.preprocess = self.enterContext(patch.object(fe, "preprocess", wraps=fe.preprocess))
        self.collate = self.enterContext(patch.object(fe, "collate_fn", wraps=fe.collate_fn))
        for category in ("neg", "pos"):
            folder = self.root / "data/raw/aclImdb/test" / category
            folder.mkdir(parents=True)
            for i in range(2):
                (folder / f"{i}.txt").write_text("Good film." if i else "Bad.", encoding="utf8")
        write_json(deep / "vocab.json", {"<PAD>": 0, "<UNK>": 1, "good": 2, "bad": 3})
        lr = self.root / "checkpoints/baseline/tfidf_lr_P2.joblib"
        lr.parent.mkdir(parents=True)
        lr.write_bytes(b"synthetic")
        fake_lr = dict(config=fe.P2, vectorizer=SimpleNamespace(transform=list),
                       model=SimpleNamespace(classes_=[0, 1], predict_proba=lambda texts:
                                             np.tile([0.75, 0.25], (len(texts), 1))))
        self.enterContext(patch.object(fe.joblib, "load", return_value=fake_lr))
        cnn, lstm = "textcnn_w2v_tuned", "bilstm_random"
        self.names = ["lr_p2", cnn, lstm]
        hashes = {"lr_p2": deep_runner.sha256(lr)}
        for name in (cnn, lstm):
            hashes[name] = self._network(deep / name, name, 42, "original", 0.3)
        write_json(deep / "selection.json", dict(models=self.names, signature="original",
                   hashes=hashes, vocab_sha256=deep_runner.sha256(deep / "vocab.json")))
        extra = self.root / "result/extended/seed_7" / cnn
        digest = self._network(extra, cnn, 7, "extra", 0.9)
        self.member = dict(path=(extra / "best.pt").relative_to(self.root).as_posix(),
                           seed=7, model=cnn, sha256=digest, signature="extra")
        alias = cnn + "_s7"
        self.lock = dict(name="ensemble", base_signature="original", formula="example",
                         weights={"lr_p2": 0.2, cnn: 0.3, alias: 0.5}, members={alias: self.member})
        fake = SimpleNamespace(verify_extended=lambda root, selection: self.lock)
        self.enterContext(patch.dict(sys.modules, {"extended": fake}))

    def _network(self, folder, name, seed, signature, positive):
        # 只设置输出层的偏置，产生可手算的固定概率，无须训练。
        cfg = dict(name=name, seed=seed, model=name.split("_")[0], channels=2,
                   kernels=[2], dim=2, hidden=2,
                   embedding="frozen" if name == FROZEN else "random", dropout=0)
        model = fe.build_model(cfg, 4)
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([1 - positive, positive]).log())
        write_json(folder / "done.json", dict(config=cfg, signature=signature, best_epoch=1))
        path = folder / "best.pt"
        torch.save(dict(config=cfg, signature=signature, epoch=1, model=model.state_dict()), path)
        return deep_runner.sha256(path)

    def _abc(self):
        """用 15 个小网络模拟五种子实验。微调 CNN 和 BiLSTM 均给 0.3，冻结 CNN 给 0.9。"""
        folder = self.root / "result/frozen_fusion"
        self.lock.update(weights=weights_for_group("A"), formula="cnn_bilstm", signature="extra", members={})
        probs = {}
        for seed in SEEDS:
            origin = self.root / "result" / ("deep" if seed == 42 else f"extended/seed_{seed}")
            for name in (CNN, RNN, FROZEN):
                key = alias(name, seed)
                p = .9 if name == FROZEN else .3
                probs[key] = np.full(4981, p)
                if seed == 42 and name != FROZEN:
                    continue
                digest = self._network(origin / name, name, seed, "original" if seed == 42 else "extra", p)
                if name != FROZEN:
                    path = (origin / name / "best.pt").relative_to(self.root).as_posix()
                    self.lock["members"][key] = dict(model=name, seed=seed, signature="extra",
                                                      sha256=digest, path=path)
        cfg = load_json(self.root / "result/deep" / FROZEN / "done.json")["config"]
        self.enterContext(patch.object(final_plan, "experiment_configs", return_value={FROZEN: cfg}))
        ids = [str(i) for i in range(4981)]
        labels = np.arange(4981) % 2
        self.enterContext(patch.object(final_plan, "load_inputs", return_value=(
            ids, labels, probs, np.full(4981, .3), "extra")))
        groups = {}
        for group, p in zip("ABC", (.3, .6, .45)):
            groups[group] = fe.scores(labels, np.full(4981, p))
            directory = folder / group
            directory.mkdir(parents=True)
            with (directory / "predictions.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "label", "pred", "prob_positive"])
                writer.writerows((i, y, int(p > .5), p) for i, y in zip(ids, labels))
        write_json(folder / "analysis.json", dict(split="validation", n=4981, seeds=list(SEEDS), threshold=.5,
                   ratios=RATIOS, extended_signature="extra", groups=groups))
        return folder

    def test_six_groups_preflight_and_resume(self):
        folder = self._abc()
        with patch.object(fe, "_manifest", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "--frozen"):
                fe._run(extended=True)
            fe._run(frozen=True, check=True)
        self.assertFalse(self.out.exists())
        lock = load_json(folder / "selection.json")
        self.assertEqual(len(lock["members"]), 5)
        self.assertEqual(lock["members"][FROZEN]["signature"], "original")
        self.assertEqual(lock["members"][FROZEN + "_s7"]["signature"], "extra")
        predict = fe._predict

        def interrupted(chunk, *args):
            if chunk[0][2] == 1:
                raise KeyboardInterrupt
            return predict(chunk, *args)

        with patch.object(fe, "infer", wraps=fe.infer) as infer:
            with patch.object(fe, "_predict", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
                fe._run(frozen=True)
            fe._run(frozen=True)
            self.assertEqual(infer.call_count, 2 * 15)
        self.assertEqual(self.preprocess.call_count, 4)
        self.assertEqual(self.collate.call_count, 2)
        record = load_json(self.out / "complete.json")
        self.assertEqual(record["models"], self.names + ["ensemble", "ensemble_b", "ensemble_c"])
        self.assertEqual(record["frozen_fusion"], lock)
        self.assertEqual(load_json(self.out / "_progress/manifest.json")["frozen_fusion"], lock)
        self.assertEqual(self.export.call_count, 6)
        for arg, p in zip(self.export.call_args_list[-3:], (.3, .6, .45)):
            np.testing.assert_allclose(arg.args[3], [p] * 4, atol=1e-6)
        with (self.out / "summary.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["model"] for r in rows], record["models"])
        self.assertEqual([r["group"] for r in rows], ["", "", "", "A", "B", "C"])
        self.assertEqual(rows[4]["fixed_vs_a"], "2")
        self.assertEqual(rows[4]["new_errors_vs_a"], "2")
        with patch.object(fe, "_manifest", side_effect=AssertionError):
            fe._run(frozen=True)

    def test_reject_changed_frozen_setup_before_data(self):
        folder = self._abc()
        with patch.object(fe, "_manifest", side_effect=AssertionError):
            fe._run(frozen=True, check=True)
            path = folder / "selection.json"
            lock = load_json(path)
            write_json(path, dict(lock, groups=dict(lock["groups"], B=lock["groups"]["A"])))
            with self.assertRaisesRegex(ValueError, "发生变化"):
                fe._run(frozen=True)
            write_json(path, lock)
            (self.root / lock["members"][FROZEN]["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "发生变化"):
                fe._run(frozen=True)
        self.assertFalse(self.out.exists())

    def test_reject_inconsistent_c_checkpoint(self):
        self._abc()
        with patch.object(fe, "export_metrics", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            fe._run(frozen=True)
        path = self.out / "_progress/00000.json"
        row = load_json(path)
        row["ensemble_c"][0] = .2
        write_json(path, row)
        with self.assertRaisesRegex(ValueError, "C 组概率"):
            fe._run(frozen=True)
        self.assertFalse((self.out / "complete.json").exists())

    def test_bad_chunk_never_saved(self):
        with patch.object(fe, "_predict", return_value={k: [1.01, .1] for k in self.names}):
            with self.assertRaisesRegex(ValueError, "概率异常"):
                fe._run()
        self.assertFalse((self.out / "_progress/00000.json").exists())

    def test_original_and_completed_guard(self):
        fe._run()
        record = load_json(self.out / "complete.json")
        self.assertEqual(record["models"], self.names)
        self.assertNotIn("ensemble", record)
        with patch.object(fe, "_manifest", side_effect=AssertionError):
            fe._run()
        self.assertEqual(self.preprocess.call_count, 4)

    def test_reject_omitted_or_changed_member_before_data(self):
        write_json(self.root / "result/extended/status.json", {"state": "running"})
        with patch.object(fe, "_manifest", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "--extended"):
                fe._run()
            self.member["seed"] = 9
            with self.assertRaisesRegex(ValueError, "最佳权重"):
                fe._run(extended=True)
            self.member["sha256"] = "obsolete"
            with self.assertRaisesRegex(ValueError, "已变更"):
                fe._run(extended=True)

    def test_blend_once_and_resume(self):
        predict = fe._predict

        def interrupted(chunk, *args):
            if chunk[0][2] == 1:
                raise KeyboardInterrupt
            return predict(chunk, *args)

        with patch.object(fe, "_predict", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                fe._run(extended=True)
        self.assertEqual(self.preprocess.call_count, 2)
        progress = self.out / "_progress"
        self.assertEqual(load_json(progress / "manifest.json")["ensemble"], self.lock)
        self.lock["formula"] = "changed"
        with self.assertRaisesRegex(ValueError, "混用结果"):
            fe._run(extended=True)
        self.lock["formula"] = "example"
        fe._run(extended=True)
        self.assertEqual(self.preprocess.call_count, 4)
        self.assertEqual(self.collate.call_count, 2)  # 两个分块各生成一次批次
        record = load_json(self.out / "complete.json")
        self.assertEqual(record["models"], self.names + ["ensemble"])
        self.assertEqual(record["ensemble"], self.lock)
        self.assertEqual(self.export.call_count, 4)
        result = self.export.call_args.args
        self.assertEqual(result[0], self.out / "ensemble")
        # 加权概率为 0.25×0.2 + 0.3×0.3 + 0.9×0.5 = 0.59。
        np.testing.assert_allclose(result[3], [0.59] * 4, atol=1e-6)
        self.assertEqual(set(load_json(progress / "00000.json")), set(record["models"]))


if __name__ == "__main__":
    unittest.main()
