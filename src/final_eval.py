"""指定 --frozen 同时评估三个基础模型和 A、B、C 三种融合。

--check 只核对验证记录与模型并保存补充方案，不接触官方测试集。
--confirm 执行一次正式评估。中断后用同一命令恢复，已经写完的分块不再推理。
"""

import argparse
import hashlib
import re
from datetime import datetime

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import IMDBDataset, prepare_sequences
from deep_core import ROOT, infer, load_json, load_state, write_json
from extended import safe_collate as collate_fn
from final_plan import OUTPUTS, frozen_plan
from frozen_fusion import group_summary
from fusion import blend, write_rows
from metrics_deep import export_metrics, scores
from models import build_model
from preprocess import preprocess
from utils import set_seed
from vocab import MAX_LENGTH, MIN_FREQ, PREPROCESS_CONFIG

DEEP = ROOT / "result/deep"
FINAL = ROOT / "result/final"
PER_CLASS = 12_500
CHUNK = 1_024
P2 = {"expand": True, "delStopWords": False}


def _load_network(path, name, digest, signature, vocab_size, device, seed=None):
    """核对来源、训练参数和最佳轮次。多种子模型额外检查其随机种子。"""
    from deep_runner import sha256

    if sha256(path) != digest:
        raise ValueError(f"模型文件已变更 {name}")
    done = load_json(path.parent / "done.json")
    state = load_state(path)
    cfg = state["config"]
    if (state["signature"] != signature or done["signature"] != signature
            or cfg != done["config"] or cfg["name"] != name or cfg["model"] != name.split("_")[0]
            or state["epoch"] != done["best_epoch"] or state.get("macro_f1") != done.get("macro_f1")
            or (seed is not None and cfg["seed"] != seed)):
        raise ValueError(f"训练记录和最佳权重不一致 {name}")
    model = build_model(cfg, vocab_size)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def _load_locked(selection, device, ensemble=None, frozen=None):
    """先核对训练签名、预处理设置、词表和所有模型，再访问测试语料。"""
    from deep_runner import sha256, verify_selection

    verify_selection(selection)
    names = selection["models"]
    if (len(names) != 3 or "lr_p2" not in names
            or not all(re.fullmatch(r"[a-z0-9_]+", n) for n in names)
            or {n.split("_")[0] for n in names} != {"lr", "textcnn", "bilstm"}):
        raise ValueError("最终评估需锁定 LR P2、TextCNN 和 BiLSTM 各一组")
    if PREPROCESS_CONFIG != P2 or MAX_LENGTH != 512 or MIN_FREQ != 2:
        raise ValueError("预处理配置、最低词频或最大长度与正式训练不符")
    vocab_path = DEEP / "vocab.json"
    if sha256(vocab_path) != selection["vocab_sha256"]:
        raise ValueError("正式训练词表已变更")
    vocab = load_json(vocab_path)
    if vocab["<PAD>"] != 0 or vocab["<UNK>"] != 1:
        raise ValueError("词表的特殊词元编号不匹配")

    path = ROOT / "checkpoints/baseline/tfidf_lr_P2.joblib"
    if sha256(path) != selection["hashes"]["lr_p2"]:
        raise ValueError("模型文件已变更 lr_p2")
    baseline = joblib.load(path)
    if (any(baseline["config"][k] != v for k, v in P2.items())
            or list(baseline["model"].classes_) != [0, 1]):
        raise ValueError("基线配置或类别顺序异常")

    neural = {}
    for name in names:
        if name != "lr_p2":
            neural[name] = _load_network(DEEP / name / "best.pt", name, selection["hashes"][name],
                                         selection["signature"], len(vocab), device)
    if ensemble is not None:
        members = ensemble["members"]
        weights = ensemble["weights"]
        if (ensemble["name"] != "ensemble" or ensemble["base_signature"] != selection["signature"]
                or set(members) & (set(names) | {"ensemble"})
                or set(weights) - set(names) != set(members)):
            raise ValueError("融合方案与锁定的基础模型或额外权重不一致")
        for alias, info in members.items():
            path = (ROOT / info["path"]).resolve()
            if path.name != "best.pt" or not path.is_relative_to((ROOT / "result/extended").resolve()):
                raise ValueError(f"融合成员的权重路径不正确 {alias}")
            neural[alias] = _load_network(path, info["model"], info["sha256"], info["signature"],
                                          len(vocab), device, seed=info["seed"])
    if frozen is not None:
        # 路径、模型名和种子由 frozen_plan 按固定目录重建，拒绝从其他实验加载权重。
        for alias, info in frozen["members"].items():
            if alias in neural:
                raise ValueError(f"重复的融合成员 {alias}")
            neural[alias] = _load_network(ROOT / info["path"], info["model"], info["sha256"],
                                          info["signature"], len(vocab), device, seed=info["seed"])
        if set(neural) != set(frozen["groups"]["C"]):
            raise ValueError("已加载的网络与 A、B、C 所需成员不一致")
    return baseline, neural, vocab


def _manifest(selection, ensemble=None, frozen=None):
    """固定文件顺序。断点重启时用文件元数据检查样本集，避免重复读取原文。"""
    path = FINAL / "_progress" / "manifest.json"
    if not path.exists() and any(path.parent.glob("*.json")):
        raise ValueError("分块缺少终评清单，无法确认来源，停止恢复")
    base = ROOT / "data/raw/aclImdb/test"
    rows = []
    digest = hashlib.sha256()
    for label, category in enumerate(("neg", "pos")):
        files = sorted((base / category).glob("*.txt"))
        if len(files) != PER_CLASS:
            raise ValueError(f"测试集 {category} 应有 {PER_CLASS} 条，实际有 {len(files)} 条")
        for review in files:
            ident = review.relative_to(base).as_posix()
            stat = review.stat()
            digest.update(f"{ident}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
            rows.append((review, ident, label))
    key = dict(selection=selection, source_metadata=digest.hexdigest(), chunk_size=CHUNK)
    if ensemble is not None:
        key["ensemble"] = ensemble
    if frozen is not None:
        key["frozen_fusion"] = frozen
    if path.exists():
        if load_json(path) != key:
            raise ValueError("最终评估中断后模型或数据有变更，已停止，避免混用结果")
    else:
        write_json(path, key)
    return rows


def _predict(chunk, baseline, neural, vocab, device):
    # 保留原始词项给 TF-IDF。稀有词只在深度模型的编号序列中映射到 <UNK>。
    tokens = [preprocess(path.read_text(encoding="utf-8"), **P2) for path, _, _ in chunk]
    tfidf = baseline["vectorizer"].transform(" ".join(words) for words in tokens)
    prob = {"lr_p2": baseline["model"].predict_proba(tfidf)[:, 1].tolist()}
    seqs = prepare_sequences(tokens, vocab)
    dataset = IMDBDataset([s or [vocab["<UNK>"]] for s in seqs], [r[2] for r in chunk])
    # 一个分块只补齐并转成张量一次，所有种子复用同一组 CPU 批次。
    batches = list(DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_fn))
    for name, model in neural.items():
        _, truth, probabilities = infer(model, batches, device)
        if not np.array_equal(truth, dataset.labels):
            raise RuntimeError("测试样本顺序异常")
        prob[name] = probabilities.tolist()
    return prob


def _summary(predictions, labels, frozen):
    """始终按事先确定的顺序输出，不按测试分数重新选模型。"""
    rows = []
    groups = {name: group for group, name in OUTPUTS.items()} if frozen else {}
    paired = {}
    if groups:
        paired = group_summary(labels, {g: np.asarray(predictions[n]) for n, g in groups.items()})
    for name, prob in predictions.items():
        group = groups.get(name, "")
        stats = paired.get(group, {})
        errors = int(np.count_nonzero((np.asarray(prob) > .5) != np.asarray(labels)))
        row = dict(model=name, group=group, **scores(labels, prob), errors=errors)
        for field in ("fixed", "new_errors", "net_correct", "delta_f1_pp", "mcnemar_p"):
            row[field + "_vs_a"] = stats.get(field, "")
        rows.append(row)
        print(f"{name:<22} Accuracy {row['accuracy']:.5f}   Macro-F1 {row['macro_f1']:.5f}"
              f"   ROC-AUC {row['roc_auc']:.5f}   误判 {errors}")
    write_rows(FINAL / "summary.csv", rows)


def _run(extended=False, frozen=False, check=False):
    complete = FINAL / "complete.json"
    if complete.exists():
        print("已完成最终评估，本次不再读取测试集。")
        return
    folder = ROOT / "result/frozen_fusion"
    extended = extended or frozen
    if folder.exists() and not frozen:
        raise ValueError("检测到冻结词向量补充实验。请使用 --frozen 一次评估全部六组。")
    if not extended and (ROOT / "result/extended/status.json").is_file():
        raise ValueError("检测到多种子实验。请先完成扩展训练，再加 --extended 统一评估融合模型。")
    selection = load_json(DEEP / "selection.json")
    ensemble = None
    if extended:
        from extended import verify_extended
        ensemble = verify_extended(ROOT, selection)
        if not ensemble:
            raise ValueError("扩展训练尚未锁定融合方案，不能开始最终评估。")
    supplement = None
    weights = {}
    lock = folder / "selection.json"
    if frozen:
        if not lock.exists() and (FINAL / "_progress").exists():
            raise ValueError("终评已有进度，不能追加方案或重建缺失的冻结实验锁。")
        supplement = frozen_plan(ROOT, ensemble)
        weights = {name: supplement["groups"][group] for group, name in OUTPUTS.items()}
    elif ensemble is not None:
        weights["ensemble"] = ensemble["weights"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    baseline, neural, vocab = _load_locked(selection, device, ensemble, supplement)
    if supplement is not None and not lock.exists():
        write_json(lock, supplement)
    predictions = {name: [] for name in [*selection["models"], *weights]}
    print(f"核验通过。设备 {device}，逻辑回归与 {len(neural)} 个神经网络。")
    print("评估名单", " / ".join(predictions), flush=True)
    if check:
        print("仅预检，未读取官方测试集。")
        return
    rows = _manifest(selection, ensemble, supplement)
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start:start + CHUNK]
        saved = FINAL / "_progress" / f"{start:05}.json"
        cached = saved.exists()
        if cached:
            part = load_json(saved)
        else:
            # 一次预处理后让所有模型按同一顺序预测。只对正面概率做加权，
            # 逐条融合后才按 0.5 阈值判别，不能先对各模型的类别编号取平均。
            prob = _predict(chunk, baseline, neural, vocab, device)
            part = {name: prob[name] for name in selection["models"]}
            # 三组使用同一份逐模型概率，每个网络在每个批次只推理一次。
            for name, ratios in weights.items():
                part[name] = blend(prob, ratios).tolist()
        if set(part) != set(predictions):
            raise ValueError(f"分块结果与当前锁定的评估组不一致 {saved.name}")
        for name, values in part.items():
            p = np.asarray(values, dtype=float)
            if p.shape != (len(chunk),) or not ((p >= 0) & (p <= 1)).all():
                raise ValueError(f"分块结果长度或概率异常 {saved.name} / {name}")
        if frozen and not np.allclose(part["ensemble_c"],
                                      np.mean([part["ensemble"], part["ensemble_b"]], axis=0),
                                      rtol=0, atol=1e-12):
            raise ValueError(f"分块中 C 组概率与 A、B 两组均值不符 {saved.name}")
        # 检查通过后再原子写入，避免一份无效结果阻断后续恢复。
        if not cached:
            write_json(saved, part)
        for name, values in predictions.items():
            values.extend(part[name])
        print(f"最终评估进度 {start + len(chunk)}/{len(rows)}", flush=True)

    ids = [r[1] for r in rows]
    labels = [r[2] for r in rows]
    for name, prob in predictions.items():
        export_metrics(FINAL / name, [], labels, prob, ids, name + " (test)")
    _summary(predictions, labels, frozen)
    record = dict(models=list(predictions), n=len(rows), signature=selection["signature"],
                  device=str(device), completed_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    if ensemble is not None:
        record["ensemble"] = ensemble
    if supplement is not None:
        record["frozen_fusion"] = supplement
    write_json(complete, record)
    print(f"最终评估完成，结果保存在 {FINAL}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--confirm", action="store_true", help="确认参数已锁定，使用官方测试集一次")
    mode.add_argument("--check", action="store_true", help="只核验配置与权重，不读取官方测试集")
    parser.add_argument("--extended", action="store_true", help="按已锁定的多种子融合方案统一评估")
    parser.add_argument("--frozen", action="store_true", help="含多种子主方案 A 和两个补充对照 B、C")
    args = parser.parse_args()
    from deep_runner import run_lock
    with run_lock():
        _run(extended=args.extended, frozen=args.frozen, check=args.check)


if __name__ == "__main__":
    main()
