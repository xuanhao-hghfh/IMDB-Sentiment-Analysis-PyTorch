"""训练循环、评估和断点续训。这里只接收已划分的训练集和验证集。"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from metrics_deep import scores, export_metrics
from models import build_model
from utils import set_seed


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load_json(path):
    return json.loads(read_json(path))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def save_state(path, state):
    """临时文件写完后再替换，防止断电或中断时损坏上一个有效断点。"""
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def rng_snapshot(train, val):
    # 用 Python 原生列表保存 NumPy 状态，兼容 torch.load(weights_only=True)。
    algo, keys, pos, gaussian, cached = np.random.get_state()
    return dict(train=train.generator.get_state(), val=val.generator.get_state(),
                python=random.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                numpy=(algo, keys.tolist(), pos, gaussian, cached))


def restore_rng(state, train, val):
    train.generator.set_state(state["train"])
    val.generator.set_state(state["val"])
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    np.random.set_state(state["numpy"])


def train_epoch(model, loader, optimizer, device, clip, progress):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total = 0
    losses, correct = [], []
    for step, (ids, lengths, labels) in enumerate(loader, 1):
        ids, labels = ids.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        # 直接把两个类别的 logits 交给交叉熵，内部已包含 log-softmax。
        logits = model(ids, lengths)
        loss = loss_fn(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()

        losses.append(loss.detach() * labels.numel())
        correct.append((logits.detach().argmax(1) == labels).sum())
        total += labels.numel()
        if step % 100 == 0:
            progress(f"  已训练 {step}/{len(loader)} 批，当前批损失 {loss.item():.4f}")
    return torch.stack(losses).sum().item() / total, torch.stack(correct).sum().item() / total


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    losses, labels, positive = [], [], []
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    for x, lengths, y in loader:
        logits = model(x.to(device), lengths)
        losses.append(loss_fn(logits, y.to(device)))
        labels.append(y)
        positive.append(logits.softmax(dim=1)[:, 1])
    truth = torch.cat(labels).cpu().numpy()
    prob = torch.cat(positive).cpu().numpy()
    return torch.stack(losses).sum().item() / len(truth), truth, prob


def fit(folder, cfg, train, val, vocab_size, val_ids, device, vectors, log, signature):
    """每轮保存 last.pt。best.pt 只供推理，最佳权重同时随最近断点一起保存。"""
    folder.mkdir(parents=True, exist_ok=True)
    last_file = folder / "last.pt"
    best_file = folder / "best.pt"
    set_seed(cfg["seed"])
    model = build_model(cfg, vocab_size, vectors).to(device)
    optimizer = torch.optim.AdamW((w for w in model.parameters() if w.requires_grad),
                                  lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg["lr_factor"], patience=cfg["lr_patience"],
        threshold=0.0, threshold_mode="abs")
    history, best, best_f1, best_epoch = [], None, -1.0, 0
    if last_file.exists():
        state = load_state(last_file)
        if state["config"] != cfg or state["signature"] != signature:
            raise ValueError("续训的配置或数据已变更，请使用独立的实验目录。")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best = state["history"], state["best"]
        best_epoch, best_f1 = best["epoch"], best["macro_f1"]
        restore_rng(state["rng"], train, val)
        del state
        log(f"已恢复第 {len(history)} 轮，当前最佳 Macro-F1 为 {best_f1:.5f}")

    epochs = cfg["max_epochs"]
    while len(history) < epochs and len(history) - best_epoch < cfg["early_stop"]:
        epoch = len(history) + 1
        started = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, acc = train_epoch(model, train, optimizer, device, cfg["clip_norm"], log)
        val_loss, y, p = infer(model, val, device)
        metrics = scores(y, p)
        f1 = metrics["macro_f1"]
        if not all(map(math.isfinite, (train_loss, val_loss, f1))):
            raise FloatingPointError("检测到非有限值，中止本组，保留上一轮断点。")
        scheduler.step(f1)
        seconds = time.perf_counter() - started
        history.append(dict(epoch=epoch, lr=lr, train_loss=train_loss, train_accuracy=acc,
                            val_loss=val_loss, val_accuracy=metrics["accuracy"], val_macro_f1=f1,
                            val_roc_auc=metrics["roc_auc"], seconds=seconds))
        if f1 > best_f1:
            best_epoch, best_f1 = epoch, f1
            # 保存独立副本，避免后续训练继续修改最佳权重。
            best = dict(config=cfg, signature=signature, epoch=epoch, macro_f1=f1,
                        model={k: t.detach().cpu().clone() for k,t in model.state_dict().items()})
            save_state(best_file, best)
        save_state(last_file, dict(config=cfg, signature=signature, history=history,
                                   model=model.state_dict(), optimizer=optimizer.state_dict(),
                                   scheduler=scheduler.state_dict(), best=best,
                                   rng=rng_snapshot(train, val)))
        write_json(folder / "history.json", history)
        log(f"{cfg['name']}  第 {epoch:02}/{epochs} 轮  lr={lr:.6g}  "
            f"训练 loss={train_loss:.4f} acc={acc:.4f}  验证 loss={val_loss:.4f} "
            f"acc={metrics['accuracy']:.4f} F1={f1:.5f} AUC={metrics['roc_auc']:.5f}  "
            f"最佳第 {best_epoch} 轮  {seconds:.1f} 秒")

    # 即使上一次在导出图表期间中断，也能直接从最后的断点重新导出。
    write_json(folder / "history.json", history)
    save_state(best_file, best)
    model.load_state_dict(load_state(best_file)["model"])
    val_loss, y, p = infer(model, val, device)
    if abs(scores(y, p)["macro_f1"] - best_f1) > 1e-6:
        raise RuntimeError("重新加载最佳模型后验证分数不一致")
    result = export_metrics(folder, history, y, p, val_ids, cfg["name"] + " (validation)")
    done = dict(config=cfg, signature=signature, best_epoch=best_epoch, epochs=len(history),
                seconds=sum(h["seconds"] for h in history), val_loss=val_loss,
                parameters=sum(w.numel() for w in model.parameters()),
                trainable=sum(w.numel() for w in model.parameters() if w.requires_grad),
                accuracy=result["accuracy"], macro_f1=best_f1, roc_auc=result["roc_auc"])
    write_json(folder / "done.json", done)
    return done
