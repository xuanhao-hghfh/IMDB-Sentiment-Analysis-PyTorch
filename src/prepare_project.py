"""用原始训练语料在新目录中恢复运行前提。已有数据和模型保持不变。"""
import argparse

import baseline
import split_data as split
from deep_runner import run_lock, load_verified_data
from deep_core import load_json, write_json


def prepare_split():
    train_path = split.OUTPUT_DIR / "train.jsonl"
    val_path = split.OUTPUT_DIR / "val.jsonl"
    log_path = split.OUTPUT_LOG / "split_info.json"
    if train_path.exists() and val_path.exists() and log_path.exists():
        print("已存在训练集、验证集和划分记录，将核对编码。")
        return
    neg, pos = split.load_data()
    if len(neg) != 12500 or len(pos) != 12500:
        raise ValueError("请检查 data/raw/aclImdb/train 下的 neg 和 pos，每类应有 12,500 条影评。")
    split.log["original_samples"] = len(neg) + len(pos)
    train, val = split.split_data(split.remove_duplicates(neg + pos))
    overlap, _ = split.data_overflow(train, val)
    if overlap or (len(train), len(val)) != (19921, 4981):
        raise ValueError("原始数据与本实验不匹配，停止写入。")
    if log_path.exists() and load_json(log_path) != split.log:
        raise ValueError("已有划分记录与重新计算的划分不同。")
    for path, rows in ((train_path, train), (val_path, val)):
        if path.exists() and split.read_jsonl(path) != rows:
            raise ValueError(f"已有划分与原始数据不符，已保留 {path}")
    for path, rows in ((train_path, train), (val_path, val)):
        if not path.exists():
            tmp = path.with_suffix(".jsonl.tmp")
            split.save_jsonl(rows, tmp)
            tmp.replace(path)
    if not log_path.exists():
        write_json(log_path, split.log)


def ensure_baseline(name):
    # 用户原脚本使用模块级配置。在本进程中同步设置，保留原脚本默认选项。
    baseline.EXPERIMENT_NAME = name
    baseline.PREPROCESS_CONFIG = baseline.EXPERIMENTS[name].copy()
    baseline.MODEL_CONFIG = dict(C=baseline.C, max_iter=baseline.MAX_ITER, seed=baseline.SEED,
                                 **baseline.PREPROCESS_CONFIG)
    baseline.MODEL_PATH = baseline.MODEL_DIR / f"tfidf_lr_{name}.joblib"
    if baseline.MODEL_PATH.exists():
        baseline.load_model(baseline.MODEL_PATH)
        print(f"已核对 {name} 配置，跳过训练。")
        return
    # 与初次实验的原始日志分开，方便核对两次实验的结果。
    baseline.LOG_PATH = split.ROOT / "result" / "reproduced" / f"tfidf_lr_{name.lower()}.json"
    baseline.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    baseline.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", required=True, action="store_true", help="补齐数据、缓存和 P2")
    parser.add_argument("--all", action="store_true", help="同时补齐 P1、P3 和 P4")
    args = parser.parse_args()
    with run_lock():
        prepare_split()
        load_verified_data(batch_size=32, seed=split.SEED)
        for name in (baseline.EXPERIMENTS if args.all else ["P2"]):
            ensure_baseline(name)
        print("准备完成。正式训练请单独运行 train_night.cmd。")


if __name__ == "__main__":
    main()
