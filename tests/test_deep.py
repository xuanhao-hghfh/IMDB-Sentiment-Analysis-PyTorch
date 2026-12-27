"""用合成影评在 CPU 上复核关键约束，不读 IMDB，不写入正式实验目录。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import deep_runner as runner
from dataset import IMDBDataset, collate_fn
from deep_core import fit, load_state
from deep_runner import experiment_configs
from metrics_deep import scores
from models import build_model
from word_vectors import _centers, _training_stream, WINDOW


class DeepChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.configs = experiment_configs(smoke=True)
        self.samples = IMDBDataset([[2], [3, 4], [4, 2, 3], [4, 3, 2, 2, 3, 2]], [0, 1, 1, 0])

    def test_cache_receipt(self):
        # 在临时目录模拟输入变化。只有完整核验成功后才能复用编码。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache.json"
            files = [cache, *(root / n for n in ("train.jsonl", "val.jsonl", "preprocess.py",
                                                 "vocab.py", "dataset.py"))]
            for path in files:
                path.write_bytes(b"initial")
            loader = DataLoader(self.samples)
            with (patch.multiple(runner, ROOT=root, SOURCE=root),
                  patch.multiple(runner.dataset, OUTPUT_DIR=root, CACHE_PATH=cache),
                  patch.object(runner.dataset, "create_dataloaders", return_value=(loader, loader, {})),
                  patch.object(runner, "verify_data", return_value=["val"]) as verify):
                def check():
                    runner.load_verified_data(2, 42, lambda _: None)
                    return verify.call_args.kwargs["check_tokens"]

                self.assertTrue(check())
                self.assertFalse(check())
                for path in files:
                    path.write_bytes(b"changed")
                    self.assertTrue(check())
                    self.assertFalse(check())
                cache.write_bytes(b"new data")
                verify.side_effect = SystemError("simulated failure")
                with self.assertRaises(SystemError):
                    check()
                verify.side_effect = None
                self.assertTrue(check())
                self.assertFalse(check())
                cache.with_suffix(".verified.json").write_bytes(b"{")
                self.assertTrue(check())

    def test_padding_invariance(self):
        for name in ("textcnn_random", "bilstm_random"):
            with self.subTest(model=name), torch.no_grad():
                model = build_model(self.configs[name], 5).eval()
                ids, lengths, _ = collate_fn(list(self.samples))
                batched = model(ids, lengths)
                self.assertEqual(batched.shape, (4, 2))
                for i, sample in enumerate(self.samples):
                    one, length, _ = collate_fn([sample])
                    torch.testing.assert_close(batched[i], model(one, length)[0])

    def test_embeddings(self):
        for name in ("textcnn_w2v_frozen", "textcnn_w2v_tuned"):
            with self.subTest(model=name):
                cfg = self.configs[name]
                vectors = torch.randn(5, cfg["dim"])
                model = build_model(cfg, 5, vectors)
                ids, lengths, _ = collate_fn(list(self.samples))
                model(ids, lengths).sum().backward()
                w = model.embedding.weight
                self.assertEqual(w[0].count_nonzero(), 0)
                self.assertEqual(w.grad is None, cfg["embedding"] == "frozen")
                if w.grad is not None:
                    self.assertEqual(w.grad[0].count_nonzero(), 0)
                    self.assertGreater(w.grad[2:].count_nonzero().item(), 0)

    def test_review_boundaries(self):
        ids, _, _ = _training_stream([[2, 3, 2], [4, 5], [6]], 7)
        windows = ids.unfold(0, 2 * WINDOW + 1, 1)[_centers(ids)]
        self.assertEqual(len(windows), 5)  # 单词 6 没有同条影评内的上下文
        for window in windows.tolist():
            self.assertIn(set(window) - {0}, [{2, 3}, {4, 5}])

    def test_metrics(self):
        m = scores([0, 1, 0, 1], [0.5, 0.6, 0.1, 0.4])
        self.assertEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["macro_f1"], (0.8 + 2 / 3) / 2)
        self.assertEqual(m["roc_auc"], 0.75)
        with self.assertRaises(ValueError):
            scores([0, 1], [0.3, float("nan")])

    def test_resume(self):
        # 只比较数值和训练状态，耗时会变化。
        cfg = dict(self.configs["textcnn_random"], dim=8, channels=4)

        def stop_after_checkpoint(line):
            if "01/2" in line:
                raise KeyboardInterrupt()

        def run(folder, logger=lambda line: None):
            loaders = [DataLoader(self.samples, batch_size=2, shuffle=shuffled,
                                  collate_fn=collate_fn, generator=torch.Generator().manual_seed(42))
                       for shuffled in (True, False)]
            fit(folder, cfg, *loaders, 5, list("abcd"), torch.device("cpu"), None, logger, "test")
            return load_state(folder / "last.pt")

        with tempfile.TemporaryDirectory() as tmp:
            resumed = Path(tmp) / "resume"
            with self.assertRaises(KeyboardInterrupt):
                run(resumed, stop_after_checkpoint)
            self.assertEqual(len(load_state(resumed / "last.pt")["history"]), 1)
            messages = []
            a = run(resumed, messages.append)
            b = run(Path(tmp) / "uninterrupted")
            self.assertIn("已恢复第 1 轮", messages[0])
            torch.testing.assert_close(a["model"], b["model"], rtol=0, atol=0)
            self.assertEqual(a["scheduler"], b["scheduler"])


if __name__ == "__main__":
    unittest.main()
