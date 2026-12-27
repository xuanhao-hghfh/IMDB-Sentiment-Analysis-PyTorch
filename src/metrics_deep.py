"""IMDB 二分类评估。输入为一整轮的真实标签和正类概率，按样本顺序一一对应。

先收齐整轮预测再计算 Macro-F1 和 AUC。逐批计算再取均值可能得到不同的结果。
本模块不读取语料，也不训练模型。调用者决定对哪一份数据进行评估。
"""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    roc_auc_score, roc_curve,
)


def _inputs(y_true, y_prob):
    truth = np.asarray(y_true)
    prob = np.asarray(y_prob, dtype=np.float64)
    if truth.ndim != 1 or truth.shape != prob.shape or not truth.size:
        raise ValueError("真实标签与正类概率必须是非空、等长的一维数组")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("标签仅允许 0（负面）和 1（正面）")
    if not (np.isfinite(prob) & (prob >= 0) & (prob <= 1)).all():
        raise ValueError("正类概率应在 [0, 1] 内，请检查 softmax 输出和训练稳定性")
    # 两类概率恰好相等时判为负面，阈值规则与导出的预测明细保持一致。
    return truth.astype(int), prob, (prob > 0.5).astype(int)


def scores(y_true, y_prob) -> dict:
    """返回整轮指标。单一类别无法定义 ROC-AUC，在 JSON 中记为 null。"""
    truth, prob, pred = _inputs(y_true, y_prob)
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=[0, 1], average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, prob)) if truth.min() != truth.max() else None,
    }


_BLUE, _RED, _TEAL, _INK = "#245E9E", "#B54B15", "#00746D", "#173249"


def _figure(name, columns):
    # 延迟导入并使用无窗口画布，夜间运行时无需图形桌面。
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 4.55) if columns == 3 else (10.4, 4.65), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(name, fontsize=15, color=_INK, fontweight="bold")
    axes = fig.subplots(1, columns)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=_INK)
        ax.grid(color="#DDE6EB", linewidth=0.7)
    return fig, axes


def _curves(path, history, name):
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = _figure(name, 3)
    epochs = [row["epoch"] for row in history]
    panels = [
        ("Cross-entropy loss", "train_loss", "val_loss"),
        ("Accuracy", "train_accuracy", "val_accuracy"),
        ("Macro-F1", None, "val_macro_f1"),
    ]
    for ax, (title, train, val) in zip(axes, panels):
        ax.set_title(title, color=_INK, pad=10)
        ax.set_xlabel("Epoch", color=_INK)
        if train:
            ax.plot(epochs, [r[train] for r in history], "o-", color=_BLUE, ms=5, lw=2, label="Train")
        ax.plot(epochs, [r[val] for r in history], "s--", color=_RED, ms=5, lw=2, label="Validation")
        if len(epochs) < 10:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        if val == "val_accuracy":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.margins(x=0.06, y=0.18)
        ax.legend(frameon=False, loc="best")
    fig.savefig(path, dpi=200)


def _diagnostics(path, truth, prob, metrics, name):
    from matplotlib.colors import LinearSegmentedColormap

    fig, (matrix_ax, roc_ax) = _figure(name, 2)
    # 行对应真实类别，列对应预测类别。缺失类别的行占比没有定义。
    matrix = np.asarray(metrics["confusion_matrix"])
    counts = matrix.sum(axis=1, keepdims=True)
    frac = matrix / counts.clip(min=1)
    matrix_ax.grid(False)
    palette = LinearSegmentedColormap.from_list("ratio", ["#F4F8FA", "#90C4D4", "#114B6C"])
    matrix_ax.imshow(frac, cmap=palette, vmin=0, vmax=1)
    matrix_ax.set_title("Confusion matrix", color=_INK, pad=10)
    matrix_ax.set_xlabel("Predicted label", color=_INK)
    matrix_ax.set_ylabel("True label", color=_INK)
    matrix_ax.set_xticks([0, 1], ["Negative", "Positive"])
    matrix_ax.set_yticks([0, 1], ["Negative", "Positive"])
    for i, j in np.ndindex(2, 2):
        color = "white" if frac[i, j] >= 0.70 else _INK
        pct = f"{frac[i,j]:.2%}" if counts[i, 0] else "N/A"
        matrix_ax.text(j, i - 0.09, f"{matrix[i,j]:,}", ha="center", va="center",
                       color=color, weight="bold", fontsize=16)
        matrix_ax.text(j, i + 0.13, pct, ha="center", va="center", color=color, fontsize=11)
    roc_ax.set_title("ROC curve", color=_INK, pad=10)
    roc_ax.set_xlabel("False positive rate", color=_INK)
    roc_ax.set_ylabel("True positive rate", color=_INK)
    roc_ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), aspect="equal")
    if metrics["roc_auc"] is None:
        roc_ax.text(0.5, 0.5, "AUC undefined\nOnly one true class", ha="center", va="center")
    else:
        fpr, tpr, _ = roc_curve(truth, prob)
        roc_ax.plot([0, 1], [0, 1], "--", color="#8E9EAF", lw=1.2)
        # 同分的正负样本会使横纵坐标同时变化，直线连接与 AUC 的梯形积分一致。
        roc_ax.plot(fpr, tpr, lw=2.1, color=_BLUE, label=f"AUC = {metrics['roc_auc']:.4f}")
        roc_ax.scatter(frac[0, 1], frac[1, 1], marker="o", color=_TEAL, edgecolors="white",
                       s=65, label="Threshold 0.5", zorder=3)
        roc_ax.legend(loc="lower right", frameon=False)
    fig.savefig(path, dpi=200)


def export_metrics(folder, history, y_true, y_prob, ids, name) -> dict:
    """导出一个模型的预测、分类报告与图表。没有训练历史时仅绘制诊断图。"""
    folder = Path(folder)
    truth, prob, pred = _inputs(y_true, y_prob)
    if len(ids) != len(truth):
        raise ValueError("影评 ID 数量与预测数量不一致")
    metrics = scores(truth, prob)
    metrics["classification_report"] = classification_report(
        truth, pred, labels=[0, 1], output_dict=True, zero_division=0
    )
    metrics["confusion_matrix"] = confusion_matrix(truth, pred, labels=[0, 1]).tolist()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "pred", "prob_positive"])
        writer.writerows(zip(ids, truth, pred, prob))
    with (folder / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, allow_nan=False)
    if history:
        _curves(folder / "curves.png", history, name)
    _diagnostics(folder / "diagnostics.png", truth, prob, metrics, name)
    return metrics
