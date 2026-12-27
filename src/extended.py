"""固定同一划分，比较五个训练种子，并用验证集选择软投票方案。"""
import argparse
import csv
import gc
import json
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import deep_runner as base
from deep_core import ROOT, fit, load_json, write_json
from fusion import (CNN, RNN, LR, FORMULAS, MODELS, SEEDS, METRICS, alias, check_scores,
                    describe, evaluate, read_predictions, weights_for, write_rows)
from metrics_deep import export_metrics

DEEP = ROOT / "result/deep"
OUT = ROOT / "result/extended"
EVAL = ROOT / "result/evaluation"
LR_TABLE = EVAL / "tfidf_lr_val_predictions.csv"
LR_SUMMARY = EVAL / "tfidf_lr_val_summary.csv"
ARTIFACTS = ("best.pt", "predictions.csv", "history.json", "metrics.json",
             "curves.png", "diagnostics.png", "done.json")


def original():
    """只复用已完成的实验。按验证集 ID 对齐，避免把不同影评的概率混在一起。"""
    lock = load_json(DEEP / "selection.json")
    base.verify_selection(lock)
    if lock["models"] != [LR, CNN, RNN] or load_json(DEEP / "status.json")["state"] != "complete":
        raise ValueError("本扩展基于已完成的 P2、微调 TextCNN 和原学习率 BiLSTM")
    if base.sha256(DEEP / "vocab.json") != lock["vocab_sha256"]:
        raise ValueError("基础实验词表已变更")
    for name, digest in lock["hashes"].items():
        path = base.LR_FILE if name == LR else DEEP / name / "best.pt"
        if base.sha256(path) != digest:
            raise ValueError(f"基础权重已更改 {name}")
    with (ROOT / "data/processed/val.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    ids = [r["id"] for r in rows]
    y = np.array([r["label"] for r in rows])
    if len(y) != 4981:
        raise ValueError("验证集条数不符")
    probs = {LR: read_predictions(LR_TABLE, ids, y, baseline=True)}
    with LR_SUMMARY.open(encoding="utf-8-sig", newline="") as f:
        lr = next(row for row in csv.DictReader(f) if row["experiment"] == "P2")
    check_scores(y, probs[LR], dict(lr, accuracy=lr["val_accuracy"]))
    recorded = {}
    for name in MODELS:
        folder = DEEP / name
        done = load_json(folder / "done.json")
        if done["signature"] != lock["signature"] or done["config"] != base.experiment_configs()[name]:
            raise ValueError(f"原始配置或来源不一致 {name}")
        probs[name] = read_predictions(folder / "predictions.csv", ids, y)
        check_scores(y, probs[name], done)
        recorded[name] = done
    return lock, ids, y, probs, recorded


def plan(lock, seeds, smoke):
    # 扩展拥有自己的来源记录，禁止把短测或不同源文件的结果接入正式实验。
    files = [ROOT / "src/extended.py", ROOT / "src/fusion.py", LR_TABLE, LR_SUMMARY,
             DEEP / "selection.json"]
    files += [DEEP / name / item for name in MODELS for item in ("predictions.csv", "done.json")]
    return dict(smoke=smoke, seeds=list(seeds), models=list(MODELS),
                formulas={k: list(v) for k, v in FORMULAS.items()},
                base_signature=lock["signature"], inputs=base.signature_inputs(False),
                files={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files})


def export_comparison(folder, ids, y, probs, seeds, log):
    table, winner, pred = evaluate(y, probs, seeds)
    write_rows(folder / "fusion.csv", [dict(formula=k, **v) for k, v in table.items()])
    for name, result in table.items():
        log(f"{name:<13}  Macro-F1 {result['macro_f1']:.5f}  ROC-AUC {result['roc_auc']:.5f}"
            f"  纠正 {result['fixed']}，新增误判 {result['new_errors']}")
    log(f"本轮验证集最高 Macro-F1 方案为 {winner}")
    export_metrics(folder / "ensemble", [], y, pred, ids, winner + " (validation)")
    return table, winner


def preview():
    lock, ids, y, probs, _ = original()
    folder = ROOT / "result/fusion_seed42"
    print("只使用种子 42 的验证预测。此结果不用于锁定五种子融合方案。")
    table, winner = export_comparison(folder, ids, y, probs, SEEDS[:1], print)
    write_json(folder / "analysis.json", dict(seeds=[42], n=len(y), base_signature=lock["signature"],
               fusion=table, winner=winner, weights=weights_for(winner, SEEDS[:1])))
    print("结果目录", folder)


def safe_collate(batch):
    """正常路径保留原 collate_fn。若嵌套列表转换偶发失败，按相同规则复制到连续数组。"""
    try:
        return base.dataset.collate_fn(batch)
    except TypeError as exc:
        if str(exc) != "not a sequence":
            raise
        seqs, labels = zip(*batch)
        lengths = np.array([min(len(s), base.dataset.MAX_LENGTH) for s in seqs], dtype=np.int64)
        mat = np.zeros((len(seqs), int(lengths.max())), dtype=np.int64)
        for i, size in enumerate(lengths):
            mat[i, :size] = seqs[i][:size]
        return torch.from_numpy(mat), torch.from_numpy(lengths), torch.from_numpy(np.asarray(labels, dtype=np.int64))


def run_seed(folder, seed, train, val, vocab, ids, device, sig, smoke, log, progress):
    """同一 seed 的冻结和微调组从相同 CBOW 向量出发。每组都重置打乱顺序与初始参数。"""
    configs = base.experiment_configs(smoke)
    vectors = None
    for name in MODELS:
        cfg = dict(configs[name], seed=seed)
        target = folder / name
        progress(seed, name)
        if all((target / f).is_file() for f in ARTIFACTS):
            done = load_json(target / "done.json")
            if done["config"] != cfg or done["signature"] != sig:
                raise ValueError(f"不兼容的已完成实验 {target}")
            log("已有完整结果，跳过。")
            continue
        use_w2v = cfg["embedding"] != "random"
        if use_w2v and vectors is None:
            vectors = base.prepare_vectors(folder, cfg, train, len(vocab), device, log, sig, smoke)
        tr, va = base.make_loaders(train, val, cfg, smoke)
        tr.collate_fn = va.collate_fn = safe_collate
        fit(target, cfg, tr, va, len(vocab), ids, device, vectors if use_w2v else None, log, sig)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def collect(folder, seeds, ids, y, probs, recorded, sig, smoke):
    rows = []
    for seed in seeds:
        for name in MODELS:
            if seed == 42:
                done = recorded[name]
            else:
                target = folder / f"seed_{seed}" / name
                done = load_json(target / "done.json")
                if done["signature"] != sig or done["config"] != dict(base.experiment_configs(smoke)[name], seed=seed):
                    raise ValueError(f"组别、种子或签名不符 {target}")
                probs[alias(name, seed)] = read_predictions(target / "predictions.csv", ids, y)
            p = probs[alias(name, seed)]
            if smoke and seed == 42:
                from metrics_deep import scores
                measured = scores(y, p)
            else:
                measured = check_scores(y, p, done)
            rows.append(dict(model=name, seed=seed, **measured, best_epoch=done["best_epoch"],
                             epochs=done["epochs"], seconds=done["seconds"]))
    stats = {name: describe([r for r in rows if r["model"] == name]) for name in MODELS}
    write_rows(folder / "runs.csv", rows)
    write_rows(folder / "stability.csv", [
        dict(model=k, **{field: value for field, value in v.items() if field != "values"})
        for k, v in stats.items()])
    return stats


def make_lock(folder, analysis, sig):
    """仅把入选方案需要的额外权重交给最终评估，种子 42 的模型仍使用原锁。"""
    weights = weights_for(analysis["winner"], analysis["seeds"])
    members = {}
    for seed in analysis["seeds"][1:]:
        for name in (CNN, RNN):
            key = alias(name, seed)
            if key not in weights:
                continue
            model = folder / f"seed_{seed}" / name / "best.pt"
            members[key] = dict(path=model.relative_to(ROOT).as_posix(), sha256=base.sha256(model),
                               signature=sig, seed=seed, model=name)
    return dict(name="ensemble", formula=analysis["winner"], base_signature=analysis["base_signature"],
                signature=sig, weights=weights, members=members,
                analysis_sha256=base.sha256(folder / "analysis.json"))


def verify_extended(root, selection):
    """最终评估之前验证数据、程序、融合比例和参与权重。"""
    folder = Path(root) / "result/extended"
    status = load_json(folder / "status.json")
    if status["state"] != "complete":
        raise ValueError("多种子实验未完成，请先运行 train_extended.cmd")
    base.verify_selection(selection)
    info = plan(selection, SEEDS, False)
    sig = base.signature(info)
    if load_json(folder / "manifest.json") != info or status["signature"] != sig:
        raise ValueError("扩展实验的输入、方案或源代码发生了变化")
    analysis = load_json(folder / "analysis.json")
    if (analysis["base_signature"] != selection["signature"] or analysis["seeds"] != list(SEEDS)
            or analysis["signature"] != sig or analysis["n"] != 4981
            or analysis["winner"] != max(FORMULAS, key=lambda k: analysis["fusion"][k]["macro_f1"])):
        raise ValueError("扩展分析与本轮实验不一致")
    lock = load_json(folder / "selection.json")
    if lock != make_lock(folder, analysis, sig) or base.signature(lock) != status["lock_signature"]:
        raise ValueError("融合锁、权重文件或分析结果已变更")
    return lock

def run(folder, smoke, log):
    start = time.perf_counter()
    seeds = SEEDS[:2] if smoke else SEEDS
    lock, ids, y, probs, recorded = original()
    info = plan(lock, seeds, smoke)
    sig = base.signature(info)
    manifest, status = folder / "manifest.json", folder / "status.json"
    if manifest.exists() and load_json(manifest) != info:
        raise ValueError("本目录有不同方案的实验，拒绝混用断点。")
    if status.exists() and load_json(status)["state"] == "complete" and not smoke:
        verify_extended(ROOT, lock)
        log("五个种子与融合已完成，校验通过，无须重复训练。")
        return
    if not smoke and any((ROOT / p).exists() for p in ("result/final/_progress", "result/final/complete.json")):
        raise RuntimeError("官方最终评估已经启动，不能再重选模型。")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 GPU 环境。")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    write_json(manifest, info)
    state = dict(state="running", signature=sig, smoke=smoke, gpu=torch.cuda.get_device_name(),
                 torch=str(torch.__version__), started=base.now(), completed=[])
    write_json(status, state)

    def progress(seed, name):
        state.update(current=f"{seed}/{name}", updated=base.now())
        state["completed"] = [f"{s}/{n}" for s in seeds[1:] for n in MODELS
                              if (folder / f"seed_{s}" / n / "done.json").is_file()]
        write_json(status, state)
        log(f"种子 {seed} | {name} | 新增实验已完成 {len(state['completed'])}/{len(MODELS)*(len(seeds)-1)} 组")

    try:
        log(f"设备 {state['gpu']}。固定原划分，复用种子 42，对照种子 {list(seeds[1:])}。")
        train, val, vocab, checked_ids = base.load_verified_data(64, 42, log)
        if checked_ids != ids or vocab != load_json(DEEP / "vocab.json"):
            raise ValueError("验证顺序或词表与原实验不匹配")
        if smoke:
            ids, y = ids[:128], y[:128]
            probs = {name: values[:128] for name, values in probs.items()}
        for seed in seeds[1:]:
            run_seed(folder / f"seed_{seed}", seed, train, val, vocab, ids, device, sig, smoke, log, progress)
        stats = collect(folder, seeds, ids, y, probs, recorded, sig, smoke)
        for name, item in stats.items():
            log(f"{name} 验证 Macro-F1 均值 {item['macro_f1_mean']:.5f}"
                f"  样本标准差 {item['macro_f1_std']:.5f}")
        table, winner = export_comparison(folder, ids, y, probs, seeds, log)
        if plan(lock, seeds, smoke) != info:
            raise RuntimeError("扩展运行期间输入发生变化，停止锁定。")
        analysis = dict(base_signature=lock["signature"], signature=sig, seeds=list(seeds),
                        n=len(ids), stats=stats, fusion=table, winner=winner, smoke=smoke)
        write_json(folder / "analysis.json", analysis)
        if not smoke:
            extended_lock = make_lock(folder, analysis, sig)
            write_json(folder / "selection.json", extended_lock)
            state["lock_signature"] = base.signature(extended_lock)
        state.update(state="complete", current=None, updated=base.now(),
                     completed=[f"{s}/{n}" for s in seeds[1:] for n in MODELS],
                     elapsed_seconds=time.perf_counter()-start)
        write_json(status, state)
        log("本次运行已完成，未访问官方测试集。")
    except BaseException as exc:
        state.update(state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     updated=base.now(), message=str(exc))
        write_json(status, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="仅比较种子 42 的既有验证概率")
    mode.add_argument("--smoke", action="store_true", help="种子 7 的四组小样本回归测试")
    mode.add_argument("--train", action="store_true", help="新增四个种子，按断点自动续跑")
    args = parser.parse_args()
    with base.run_lock():
        if args.preview:
            preview()
            return
        if args.smoke:
            print("短测只验证流程，使用 512 条训练和 128 条验证样本。临时结果不会进入报告。")
            tmp = ROOT / "result/smoke"
            tmp.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=tmp) as temp:
                run(Path(temp), True, print)
            return
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "run.log").open("a", encoding="utf8") as stream:
            def log(message):
                line = f"[{base.now()}] {message}"
                print(line, flush=True)
                print(line, file=stream, flush=True)
            try:
                with base.keep_awake(log):
                    run(OUT, False, log)
            except BaseException:
                traceback.print_exc(file=stream)
                raise


if __name__ == "__main__":
    main()
