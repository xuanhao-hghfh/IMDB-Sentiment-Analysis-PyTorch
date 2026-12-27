"""终评前复核冻结词向量实验。这里只读取训练权重和验证记录。"""
import numpy as np

from deep_core import load_json
from deep_runner import experiment_configs, sha256
from frozen_fusion import FROZEN, RATIOS, load_inputs, weights_for_group
from fusion import SEEDS, alias, blend, check_scores, read_predictions


# 保留 A 组原目录与原模型锁。B、C 只需再加入同一套五个冻结 CNN。
OUTPUTS = {"A": "ensemble", "B": "ensemble_b", "C": "ensemble_c"}


def frozen_plan(root, ensemble):
    folder = root / "result/frozen_fusion"
    analysis = load_json(folder / "analysis.json")
    groups = {key: weights_for_group(key) for key in OUTPUTS}
    if (ensemble["formula"] != "cnn_bilstm" or ensemble["weights"] != groups["A"]
            or analysis["split"] != "validation" or analysis["n"] != 4981
            or analysis["extended_signature"] != ensemble["signature"]
            or analysis["seeds"] != list(SEEDS) or analysis["threshold"] != .5
            or analysis["ratios"] != {k: list(v) for k, v in RATIOS.items()}
            or set(analysis["groups"]) != set(OUTPUTS)):
        raise ValueError("冻结实验的验证记录、种子、阈值或融合方案不匹配")

    # 验证记录中的 15 份概率要能逐条复现三个组，避免只看一个汇总分数。
    ids, y, probabilities, reference, signature = load_inputs(root)
    for group, weights in groups.items():
        prob = blend(probabilities, weights)
        saved = read_predictions(folder / group / "predictions.csv", ids, y)
        check_scores(y, prob, analysis["groups"][group])
        for expected in ([saved, reference] if group == "A" else [saved]):
            if (not np.allclose(prob, expected, rtol=0, atol=1e-12)
                    or not np.array_equal(prob > .5, expected > .5)):
                raise ValueError(f"{group} 组验证概率与锁定公式不一致")

    members = {}
    cfg = experiment_configs()[FROZEN]
    for seed in SEEDS:
        # 42 来自第一轮训练，使用基础训练签名。其他四份来自扩展训练。
        base = seed == SEEDS[0]
        parent = root / "result" / ("deep" if base else f"extended/seed_{seed}")
        path = parent / FROZEN / "best.pt"
        source = ensemble["base_signature"] if base else signature
        done = load_json(path.parent / "done.json")
        if done["signature"] != source or done["config"] != dict(cfg, seed=seed):
            raise ValueError(f"冻结 CNN 训练记录不一致，种子 {seed}")
        members[alias(FROZEN, seed)] = dict(
            path=path.relative_to(root).as_posix(), model=FROZEN, seed=seed,
            signature=source, sha256=sha256(path))

    plan = dict(extended_signature=signature, analysis_sha256=sha256(folder / "analysis.json"),
                seeds=list(SEEDS), threshold=.5, groups=groups, members=members)
    path = folder / "selection.json"
    if path.exists() and load_json(path) != plan:
        raise ValueError("冻结实验的权重文件、验证记录或已锁定的融合方案发生变化")
    return plan
