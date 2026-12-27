"""验证集补充实验。读取已经导出的正类概率，不训练模型，也不改变原来的终评方案。"""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from fusion import CNN, RNN, SEEDS, alias, blend, check_scores, compare, read_predictions, write_rows
from metrics_deep import export_metrics, scores

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "textcnn_w2v_frozen"
FAMILIES = (FROZEN, CNN, RNN)
# 三列依次为冻结 TextCNN、微调 TextCNN 和 BiLSTM。固定 BiLSTM 的权重为一半。
RATIOS = {"A": (0, .50, .50), "B": (.50, 0, .50), "C": (.25, .25, .50)}
NAMES = {"A": "Tuned CNN + BiLSTM", "B": "Frozen CNN + BiLSTM",
         "C": "Frozen CNN + Tuned CNN + BiLSTM"}


def weights_for_group(group):
    """同一类别内五个种子平分权重。例如 C 组每个 CNN 占 5%，每个 BiLSTM 占 10%。"""
    return {alias(model, seed): fraction / len(SEEDS)
            for model, fraction in zip(FAMILIES, RATIOS[group]) if fraction
            for seed in SEEDS}


def evaluate_groups(labels, probabilities):
    # 先融合概率，再按 p > 0.5 判正。原实验的 A 组是三组共同的参照。
    predictions = {group: blend(probabilities, weights_for_group(group)) for group in RATIOS}
    return group_summary(labels, predictions), predictions


def group_summary(labels, predictions):
    """验证和终评共用同一套逐条比较规则，统计前先收齐所有分块。"""
    control_f1 = scores(labels, predictions["A"])["macro_f1"]
    table = {}
    for group, p in predictions.items():
        row = compare(labels, p, predictions["A"])
        fixed, new = row["fixed"], row["new_errors"]
        row["net_correct"] = fixed - new
        row["errors"] = int(np.count_nonzero((p > .5) != np.asarray(labels)))
        row["delta_f1_pp"] = 100 * (row["macro_f1"] - control_f1)
        # 精确 McNemar 检验只比较两组的逐条对错，不能作为 Macro-F1 的显著性检验。
        row["mcnemar_p"] = float(binomtest(fixed, fixed + new).pvalue) if fixed + new else 1.0
        table[group] = row
    return table


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_inputs(root):
    """只从 result 目录读取已完成实验。逐条核对 ID 和标签，避免文件顺序不同引起错配。"""
    deep = root / "result/deep"
    ext = root / "result/extended"
    status = read_json(ext / "status.json")
    analysis = read_json(ext / "analysis.json")
    lock = read_json(ext / "selection.json")
    if (status["state"] != "complete" or status.get("smoke") or analysis.get("smoke")
            or analysis["seeds"] != list(SEEDS) or analysis["n"] != 4981
            or not (status["signature"] == analysis["signature"] == lock["signature"])
            or analysis["base_signature"] != lock["base_signature"]
            or lock["formula"] != "cnn_bilstm" or lock["weights"] != weights_for_group("A")):
        raise ValueError("需要已完成的五种子正式实验，且原入选方案应与 A 组一致。")
    ref_path = ext / "ensemble/predictions.csv"
    with ref_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    if len(ids) != analysis["n"] or set(y) != {0, 1}:
        raise ValueError("原验证集的样本数量或标签异常")
    reference = read_predictions(ref_path, ids, y)
    check_scores(y, reference, analysis["fusion"]["cnn_bilstm"])
    probabilities = {}
    for i, seed in enumerate(SEEDS):
        # 种子 42 来自首轮训练。其余四个种子各有独立目录。
        folder = deep if seed == 42 else ext / f"seed_{seed}"
        expected = analysis["base_signature"] if seed == 42 else analysis["signature"]
        for model in FAMILIES:
            done = read_json(folder / model / "done.json")
            if (done["signature"] != expected or done["config"]["seed"] != seed
                    or done["config"]["name"] != model):
                raise ValueError(f"模型配置与实验记录不一致 {model} / {seed}")
            p = read_predictions(folder / model / "predictions.csv", ids, y)
            actual = check_scores(y, p, done)
            if abs(actual["macro_f1"] - analysis["stats"][model]["values"][i]) > 1e-10:
                raise ValueError(f"预测结果与五种子汇总不一致 {model} / {seed}")
            probabilities[alias(model, seed)] = p
    return ids, y, probabilities, reference, analysis["signature"]


def family_comparison(y, probabilities):
    """单独观察五个冻结 CNN 的均值表现，以及各类 CNN 与 BiLSTM 共同判错多少条。"""
    means = {model: np.mean([probabilities[alias(model, s)] for s in SEEDS], axis=0)
             for model in FAMILIES}
    rnn_wrong = (means[RNN] > .5) != y
    rows = []
    for name, p in means.items():
        wrong = (p > .5) != y
        row = dict(model=name, **scores(y, p), errors=int(wrong.sum()))
        row["both_wrong_with_bilstm"] = int((wrong & rnn_wrong).sum()) if name != RNN else None
        row["disagree_with_bilstm"] = int((wrong ^ rnn_wrong).sum()) if name != RNN else None
        rows.append(row)
    return rows


def report(table, families):
    best = max(r["macro_f1"] for r in table.values())
    leaders = "、".join(k for k, r in table.items() if abs(r["macro_f1"] - best) < 1e-12)
    lines = [
        "# 冻结词向量对模型融合的影响",
        "",
        f"按验证集 Macro-F1 比较，最高为 {leaders} 组（{best:.5f}）。这是补充分析，原终评方案保持不变。",
        "",
        "固定 BiLSTM 的总权重为 50%。每种网络先对五个种子的正类概率取均值，融合后大于 0.5 才判为正面。",
        "",
        "| 组别 | 冻结 / 微调 / BiLSTM | Accuracy | Macro-F1 | ROC-AUC | F1 差值（百分点） | 误判 | 纠正 | 新增误判 | 净多判对 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, row in table.items():
        ratio = " / ".join(f"{x:.0%}" for x in RATIOS[group])
        lines.append(f"| {group} | {ratio} | {row['accuracy']:.2%} | {row['macro_f1']:.5f} | "
                     f"{row['roc_auc']:.5f} | {row['delta_f1_pp']:+.3f} | {row['errors']} | "
                     f"{row['fixed']} | {row['new_errors']} | {row['net_correct']:+d} |")
    lines += [
        "",
        "所有差值均相对 A 组。B 与 A 比较的是冻结和微调的差异。C 同时使用两类 CNN，"
        "共需 15 个模型，A 和 B 各需 10 个模型。解读 C 组时也要考虑模型数量和推理成本。",
        "",
        "## 两类 CNN 与 BiLSTM 的互补性",
        "",
        "下表先平均同一模型的五份预测，再计算指标。共同误判指该类 CNN 与 BiLSTM 都判错的影评。",
        "",
        "| 五种子均值 | Macro-F1 | 误判总数 | 与 BiLSTM 共同误判 | 与 BiLSTM 判断不同 |",
        "|---|---:|---:|---:|---:|",
    ]
    for title, row in zip(("冻结 CNN", "微调 CNN", "BiLSTM"), families):
        both, diff = row["both_wrong_with_bilstm"], row["disagree_with_bilstm"]
        lines.append(f"| {title} | {row['macro_f1']:.5f} | {row['errors']} | "
                     f"{both if both is not None else '—'} | {diff if diff is not None else '—'} |")
    lines += [
        "",
        "两类网络都判错时，概率加权无法纠正这条影评。两者意见不同时，融合结果取决于概率与权重。",
        "",
        "这项补充实验是在查看前一轮验证结果后提出的。沿用同一验证集，只能作探索性比较。"
        "汇总表中的精确 McNemar 双侧 p 值用于比较逐条分类对错，未经多重比较校正。",
    ]
    return "\n".join(lines) + "\n"


def run(root):
    folder = root / "result/frozen_fusion"
    if (folder / "selection.json").exists():
        # 重新生成会改变 analysis.json 的时间戳，破坏终评所依据的验证记录。
        print("A、B、C 组已锁定。保留原验证记录，汇总见", folder / "summary.csv")
        return read_json(folder / "analysis.json")["groups"]
    ids, y, probabilities, reference, signature = load_inputs(root)
    # 独立复算 A 组，逐条检查，指标相同也不足以证明两份概率完全对齐。
    control = blend(probabilities, weights_for_group("A"))
    if not np.allclose(control, reference, rtol=0, atol=1e-12) or not np.array_equal(control > .5, reference > .5):
        raise ValueError("A 组与上一轮入选方案的逐条概率不一致，未写入结果。")
    print(f"核验通过。{len(ids):,} 条验证影评，{len(probabilities)} 份模型预测。")
    table, predictions = evaluate_groups(y, probabilities)
    families = family_comparison(y, probabilities)
    folder.mkdir(parents=True, exist_ok=True)
    print("组别    Accuracy    Macro-F1    ROC-AUC    误判    相对 A 净多判对")
    for group, row in table.items():
        print(f" {group}      {row['accuracy']:.2%}      {row['macro_f1']:.5f}     "
              f"{row['roc_auc']:.5f}     {row['errors']:4d}       {row['net_correct']:+d}")
        export_metrics(folder / group, [], y, predictions[group], ids, f"{group} | {NAMES[group]} (validation)")
    write_rows(folder / "summary.csv", [
        dict(group=g, frozen=w[0], tuned=w[1], bilstm=w[2], **table[g]) for g, w in RATIOS.items()])
    write_rows(folder / "components.csv", families)
    write_rows(folder / "weights.csv", [
        dict(group=g, model=key, weight=v) for g in RATIOS for key, v in weights_for_group(g).items()])
    notes = report(table, families)
    (folder / "report.md").write_text(notes, encoding="utf8")
    record = dict(created=datetime.now().astimezone().isoformat(timespec="seconds"), split="validation",
                  extended_signature=signature, seeds=list(SEEDS), n=len(ids), threshold=0.5,
                  ratios=RATIOS, groups=table, components=families)
    (folder / "analysis.json").write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2),
                                          encoding="utf8")
    print(notes.splitlines()[2])
    print("结果目录", folder)
    return table


if __name__ == "__main__":
    from deep_runner import run_lock
    with run_lock():
        run(ROOT)
