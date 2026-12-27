"""从逐条正类概率做软投票。所有分数都在同一批、同一顺序的影评上比较。"""
import csv
import math
from pathlib import Path

import numpy as np

from metrics_deep import scores

LR = "lr_p2"
CNN = "textcnn_w2v_tuned"
RNN = "bilstm_random"
MODELS = ("textcnn_random", "textcnn_w2v_frozen", CNN, RNN)
SEEDS = (42, 7, 123, 2024, 2026)
METRICS = ("accuracy", "macro_f1", "roc_auc")
# 先固定参与模型和比例，再比较验证分数。三列分别为 P2、微调 CNN、BiLSTM。
FORMULAS = {
    "cnn_mean": (0, 1, 0),
    "bilstm_mean": (0, 0, 1),
    "lr_cnn": (1, 1, 0),
    "cnn_bilstm": (0, 1, 1),
    "all_equal": (1, 1, 1),
    "cnn_double": (1, 2, 1),
}


def alias(model, seed):
    return model if seed == SEEDS[0] else f"{model}_s{seed}"


def weights_for(formula, seeds):
    """先对同一网络的种子取均值，再按方案分配各类模型的总权重。"""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("随机种子不能为空或重复")
    ratio = FORMULAS[formula]
    weights = {}
    for model, share in zip((LR, CNN, RNN), ratio):
        if share:
            members = [LR] if model == LR else [alias(model, seed) for seed in seeds]
            for member in members:
                weights[member] = share / sum(ratio) / len(members)
    return weights


def blend(probabilities, weights):
    """融合概率而非类别，避免把 0.51 和 0.99 当成同等确定的正评。"""
    if not weights or not set(weights).issubset(probabilities):
        raise ValueError("融合模型缺失或权重为空")
    values = np.array(list(weights.values()), dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError("融合权重必须非负且和为 1")
    matrix = np.stack([np.asarray(probabilities[name], dtype=np.float64) for name in weights])
    if (matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all()
            or (matrix < 0).any() or (matrix > 1).any()):
        raise ValueError("模型概率必须为等长非空一维数组，数值应在 [0,1] 内")
    return np.average(matrix, axis=0, weights=values).clip(0, 1)


def read_predictions(path, ids, labels, baseline=False):
    """以 ID 重新对齐，拒绝重复、遗漏、标签错位和异常概率。"""
    id_key, label_key, pred_key, prob_key = (
        ("review_id", "true_label", "P2_pred", "P2_prob_positive") if baseline else
        ("id", "label", "pred", "prob_positive"))
    observed = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row[id_key]
            if not key or key in observed:
                raise ValueError(f"{path} 中存在空白或重复 ID {key}")
            prob = float(row[prob_key])
            if not (0 <= prob <= 1) or int(row[pred_key]) != int(prob > 0.5):
                raise ValueError(f"{path} 概率或类别异常 {key}")
            observed[key] = (int(row[label_key]), prob)
    if len(set(ids)) != len(ids) or set(observed) != set(ids):
        raise ValueError(f"{path} 的影评 ID 与验证集不匹配")
    if not np.array_equal([observed[key][0] for key in ids], labels):
        raise ValueError(f"{path} 标签与验证集不匹配")
    return np.array([observed[key][1] for key in ids])


def check_scores(labels, prob, recorded):
    actual = scores(labels, prob)
    if any(not math.isclose(actual[k], float(recorded[k]), abs_tol=1e-10) for k in METRICS):
        raise ValueError("从预测重算的指标与实验记录不符")
    return actual


def describe(values):
    """按种子计算样本标准差，分母为 n-1。这里衡量固定划分下训练的随机波动。"""
    if len(values) < 2:
        raise ValueError("至少需要两个不同种子的记录")
    row = {"values": [v["macro_f1"] for v in values]}
    for field in METRICS:
        col = np.array([r[field] for r in values], dtype=float)
        if not np.isfinite(col).all() or (col < 0).any() or (col > 1).any():
            raise ValueError("种子实验分数异常")
        row[field + "_mean"] = float(col.mean())
        row[field + "_std"] = float(col.std(ddof=1))
    return row


def compare(labels, prob, reference):
    # 对照组始终是种子 42 的微调 CNN，避免在不同候选之间变换参照。
    labels = np.asarray(labels)
    before = (reference > 0.5) == labels
    after = (prob > 0.5) == labels
    return dict(scores(labels, prob), fixed=int((after & ~before).sum()),
                new_errors=int((~after & before).sum()))


def evaluate(labels, probabilities, seeds):
    predictions, table = {}, {}
    for formula in FORMULAS:
        p = blend(probabilities, weights_for(formula, seeds))
        predictions[formula] = p
        table[formula] = compare(labels, p, probabilities[CNN])
    winner = max(table, key=lambda name: table[name]["macro_f1"])
    return table, winner, predictions[winner]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
