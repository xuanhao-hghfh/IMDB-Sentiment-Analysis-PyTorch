"""一键训练入口。正式训练、短测分目录运行。此程序绝不读取官方测试集。"""
import argparse
import contextlib
import csv
import ctypes
import gc
import hashlib
import json
import os
import platform
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

import dataset
from deep_core import ROOT, fit, load_json, load_state, save_state, write_json
from utils import set_seed
from word_vectors import train_vectors


DEEP = ROOT / "result" / "deep"
PLAN = ROOT / "config" / "experiments.json"
LR_FILE = ROOT / "checkpoints" / "baseline" / "tfidf_lr_P2.joblib"
SOURCE = ROOT / "src"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextlib.contextmanager
def run_lock():
    """Windows 进程退出后操作系统自动释放文件锁，避免重复双击造成并发写入。"""
    p = ROOT / "result" / ".imdb.lock"
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("训练或评估进程正在运行，请勿重复启动。") from exc
        yield


@contextlib.contextmanager
def keep_awake(log):
    """仅为当前进程请求保持系统运行，不改电源计划，屏幕仍可正常关闭。"""
    active = False
    if os.name == "nt":
        active = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        if not active:
            log("系统未接受保持唤醒请求，请手动确认不会自动睡眠。")
    try:
        yield
    finally:
        if active:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def experiment_configs(smoke=False):
    plan = load_json(PLAN)
    models = plan.pop("architectures")
    variants = plan.pop("experiments")
    if smoke:
        # 沿用真实网络和 64 条批次，只缩小训练样本数和轮数。
        plan.update(max_epochs=2, word_epochs=1)
    return {name: dict(plan, **models[item["model"]], **item, name=name)
            for name, item in variants.items()}


def signature_inputs(smoke):
    """锁住分词、编码、划分、模型和训练协议。修改报告或说明不会令断点失效。"""
    files = [dataset.OUTPUT_DIR / n for n in ("train.jsonl", "val.jsonl")]
    files += [dataset.CACHE_PATH, PLAN, LR_FILE]
    sources = ["dataset.py", "preprocess.py", "vocab.py", "utils.py", "models.py",
               "deep_core.py", "word_vectors.py", "deep_runner.py", "metrics_deep.py"]
    files += [SOURCE / n for n in sources]
    return {"smoke": smoke, "files": {f.relative_to(ROOT).as_posix(): sha256(f) for f in files}}


def signature(info):
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def compatible_inputs(old, current):
    """旧断点只接受此次核对过的源码版本对。数据、模型和配置仍需逐字节相同。"""
    if old == current:
        return True
    if not isinstance(old, dict) or not isinstance(old.get("files"), dict):
        return False
    if dict(old, files=None) != dict(current, files=None) or old["files"].keys() != current["files"].keys():
        return False
    changes = ROOT / "config" / "annotation_compat.json"
    if not changes.is_file():
        return False
    pairs = load_json(changes)["files"]
    allowed = {"src/" + name + ".py" for name in ("dataset", "preprocess", "vocab", "utils", "deep_runner")}
    for path, digest in current["files"].items():
        original = old["files"][path]
        if digest != original and (path not in allowed or pairs.get(path) != [original, digest]):
            return False
    return True


def manifest_signature(manifest, current):
    """保留历史训练签名，校验当前版本与该次运行的实际输入。"""
    original = {"smoke": manifest["smoke"], "files": manifest["files"]}
    if signature(original) != manifest["signature"] or not compatible_inputs(original, current):
        raise ValueError("当前代码、配置或数据与原训练记录不匹配。")
    return manifest["signature"]


def verify_selection(selection):
    recorded = manifest_signature(load_json(DEEP / "manifest.json"), signature_inputs(False))
    if selection["signature"] != recorded:
        raise ValueError("正式训练后数据、模型源码或配置发生变化，不能直接执行测试。")


def make_loaders(base_train, base_val, cfg, smoke):
    """沿用原 Dataset 和动态填充，保证每个对照组的打乱顺序相同。"""
    def loader(ds, training):
        if smoke:
            ds = Subset(ds, range(512 if training else 128))
        gen = torch.Generator().manual_seed(cfg["seed"])
        return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=training, generator=gen,
                          collate_fn=dataset.collate_fn, num_workers=0)
    return loader(base_train, True), loader(base_val, False)


def encoding_inputs():
    """只记录影响分词与编码的输入。更换学习率不需要再提取一次词干。"""
    import nltk
    files = [dataset.OUTPUT_DIR / name for name in ("train.jsonl", "val.jsonl")]
    files += [dataset.CACHE_PATH, SOURCE / "preprocess.py", SOURCE / "vocab.py",
              SOURCE / "dataset.py"]
    return dict(version=1, nltk=nltk.__version__, python=platform.python_version(),
                config=dataset.CACHE_CONFIG,
                files={p.relative_to(ROOT).as_posix(): sha256(p) for p in files})


def load_verified_data(batch_size, seed, log=print):
    """仅当同一份数据和缓存已通过逐行核验时，才复用编码检查结果。"""
    if dataset.FORCE_REBUILD:
        raise ValueError("请先把 dataset.py 的 FORCE_REBUILD 改回 False。")
    receipt = dataset.CACHE_PATH.with_suffix(".verified.json")
    before = encoding_inputs() if dataset.CACHE_PATH.is_file() else None
    train_loader, val_loader, vocab = dataset.create_dataloaders(batch_size, seed)
    train, val = train_loader.dataset, val_loader.dataset
    inputs = encoding_inputs()
    if before is not None and inputs != before:
        raise RuntimeError("加载过程中数据或代码已变更，请核对后重新启动。")
    try:
        previous = load_json(receipt)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeError):
        previous = None
    matched = before is not None and compatible_inputs(previous, inputs)
    if matched:
        log("缓存指纹一致，复用已核验的词干编码。正在检查标签、编号和重复文本…")
    else:
        log("首次校验或输入已变化，正在逐条核对分词、编码和词表…")
    ids = verify_data(train, val, vocab, check_tokens=not matched)
    if encoding_inputs() != inputs:
        raise RuntimeError("校验期间数据或代码已变更，未记录校验结果。")
    if not matched:
        write_json(receipt, inputs)
    log(f"校验通过，训练集 {len(train):,} 条，验证集 {len(val):,} 条，词表 {len(vocab):,} 项。")
    return train, val, vocab, ids


def verify_data(train, val, vocab, *, check_tokens=True):
    """每次检查划分、标签和序列。未经核验的输入还需逐条重新编码。"""
    if dataset.PREPROCESS_CONFIG != {"expand": True, "delStopWords": False}:
        raise ValueError("本实验使用 P2 配置，禁止混入其他预处理方式。")
    if dataset.MAX_LENGTH != 512 or dataset.MIN_FREQ != 2:
        raise ValueError("当前实验约定 MAX_LENGTH=512，MIN_FREQ=2")
    if (vocab["<PAD>"], vocab["<UNK>"]) != (0, 1) or sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("词表编号有误")
    from collections import Counter
    from preprocess import clean_text
    cleaned = set()
    counts = Counter()
    for name, ds, size in (("train", train, 19921), ("val", val, 4981)):
        if len(ds) != size:
            raise ValueError(f"{name} 样本数与已完成的基线实验不一致")
        ids = []
        with (dataset.OUTPUT_DIR / (name + ".jsonl")).open(encoding="utf8") as src:
            for i, line in enumerate(src):
                if i >= len(ds):
                    raise ValueError(f"{name} 数据行数多于缓存")
                row = json.loads(line)
                key = clean_text(row["text"])
                if key in cleaned:
                    raise ValueError(f"存在重复的清洗文本，请检查 {name} 第 {i+1} 行")
                cleaned.add(key)
                seq, label = ds[i]
                if label not in (0, 1) or label != row["label"]:
                    raise ValueError(f"{name} 第 {i+1} 行标签与缓存不一致")
                if not seq or min(seq) < 1 or max(seq) >= len(vocab):
                    raise ValueError(f"{name} 第 {i+1} 行的词元编号无效")
                if check_tokens:
                    tokens = dataset.preprocess(row["text"], **dataset.PREPROCESS_CONFIG)
                    if name == "train":
                        counts.update(tokens)
                    if seq != dataset.encode_text(tokens, vocab):
                        raise ValueError(f"{name} 第 {i+1} 行与缓存不一致，检查数据后重新构建缓存。")
                ids.append(row["id"])
        if len(ids) != len(ds):
            raise ValueError(f"{name} 数据行数与缓存不同")
    if check_tokens:
        words = sorted((w for w, n in counts.items() if n >= dataset.MIN_FREQ), key=lambda w: (-counts[w], w))
        if len(vocab) != 2 + len(words) or any(vocab.get(w) != i for i,w in enumerate(words, 2)):
            raise ValueError("词表与训练集不匹配")
    return ids  # 最后一个集合为验证集


def prepare_vectors(folder, cfg, train, size, device, log, sig, smoke):
    path = folder / "word2vec.pt"
    if path.exists():
        payload = load_state(path)
        if payload["signature"] != sig:
            raise ValueError("词向量的训练数据或配置发生变化")
    else:
        seqs = train.sequences[:512] if smoke else train.sequences
        vectors, stats = train_vectors(seqs, size, cfg["dim"], device, cfg["seed"],
                                       epochs=cfg["word_epochs"], log=log)
        payload = dict(signature=sig, vectors=vectors, stats=stats)
        save_state(path, payload)
    write_json(folder / "word2vec.json", payload["stats"])
    return payload["vectors"]


def summary(folder, results):
    fields = ["name", "best_epoch", "epochs", "accuracy", "macro_f1", "roc_auc",
              "val_loss", "parameters", "trainable", "seconds"]
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for name, row in results.items():
            writer.writerow(dict(row, name=name))


def select_models(folder, results, sig):
    # 同分保留预先排在前面的方案。官方测试仅在另一个命令中执行。
    models = ["lr_p2"]
    hashes = {"lr_p2": sha256(LR_FILE)}
    for family in ("textcnn", "bilstm"):
        names = [n for n, r in results.items() if r["config"]["model"] == family]
        best = max(names, key=lambda n: results[n]["macro_f1"])
        models.append(best)
        hashes[best] = sha256(folder / best / "best.pt")
    selection = dict(models=models, hashes=hashes, signature=sig,
                     vocab_sha256=sha256(folder / "vocab.json"), criterion="val_macro_f1")
    write_json(folder / "selection.json", selection)
    return models

def run(folder, device, smoke, log):
    started = time.perf_counter()
    cfgs = experiment_configs(smoke)
    base = next(iter(cfgs.values()))
    set_seed(base["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    env = dict(start=now(), torch=str(torch.__version__), python=platform.python_version(),
               cuda=torch.version.cuda, device=str(device),
               gpu=torch.cuda.get_device_name() if device.type == "cuda" else None)
    log(f"设备 {env['gpu'] or 'CPU'}，PyTorch {env['torch']}，输出 {folder}")
    train, val, vocab, ids = load_verified_data(base["batch_size"], base["seed"], log)
    info = signature_inputs(smoke)
    manifest = folder / "manifest.json"
    sig = manifest_signature(load_json(manifest), info) if manifest.exists() else signature(info)
    if smoke:
        ids = ids[:128]
    if not manifest.exists():
        write_json(manifest, dict(info, signature=sig, environment=env, jobs=cfgs))
    write_json(folder / "vocab.json", vocab)
    results, errors = {}, {}
    vectors = None
    for i, (name, cfg) in enumerate(cfgs.items(), 1):
        target = folder / name
        done_path = target / "done.json"
        log(f"[{i}/{len(cfgs)}] {name}")
        write_json(folder / "status.json", dict(state="running", current=name, updated=now(),
                                                completed=list(results), errors=errors))
        try:
            if done_path.exists() and all((target / path).exists() for path in
                ("best.pt", "metrics.json", "predictions.csv", "curves.png", "diagnostics.png", "history.json")):
                done = load_json(done_path)
                if done["signature"] != sig or done["config"] != cfg:
                    raise ValueError("已完成实验的配置不匹配")
                log("已有完整结果，直接跳过")
            else:
                pretrained = cfg["embedding"] != "random"
                if pretrained and vectors is None:
                    vectors = prepare_vectors(folder, cfg, train, len(vocab), device, log, sig, smoke)
                tr, va = make_loaders(train, val, cfg, smoke)
                done = fit(target, cfg, tr, va, len(vocab), ids, device,
                           vectors if pretrained else None, log, sig)
            results[name] = done
            summary(folder, results)
            log(f"{name} 已完成，最佳轮次 {done['best_epoch']}，验证 Macro-F1 {done['macro_f1']:.5f}")
        except Exception as exc:
            errors[name] = str(exc)
            log(f"{name} 失败，保留断点并继续其他实验。\n" + traceback.format_exc())
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not errors and not smoke:
        if info != signature_inputs(False):
            raise RuntimeError("运行期间数据或代码改变，暂不锁定模型。")
        selected = select_models(folder, results, sig)
        log("验证集选出的最终对照组 " + ", ".join(selected))
    status = dict(state="failed" if errors else "complete", completed=list(results), errors=errors,
                  elapsed_seconds=time.perf_counter() - started, updated=now(),
                  gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None)
    write_json(folder / "status.json", status)
    if errors:
        raise RuntimeError("以下实验未完成，请查看 run.log 并重启同一命令续跑 " + ", ".join(errors))
    log(f"全部完成，耗时 {status['elapsed_seconds']:.1f} 秒。未使用官方测试集。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="缩小数据，两轮验证，独立输出")
    mode.add_argument("--train", action="store_true", help="正式六组训练，自动恢复")
    parser.add_argument("--cpu", action="store_true", help="明确指定 CPU，速度较慢")
    args = parser.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA。请检查 PyTorch 和驱动，避免整夜意外使用 CPU。")
    device = torch.device("cpu" if args.cpu else "cuda")
    folder = DEEP if args.train else ROOT / "result" / "smoke" / datetime.now().strftime("%Y%m%d_%H%M%S")
    with run_lock():
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.log").open("a", encoding="utf8") as out:
            def log(msg):
                line = f"[{now()}] {msg}"
                print(line, flush=True)
                print(line, file=out, flush=True)
            try:
                log("正式训练" if args.train else "仅做小样本短测，不计入正式报告")
                with keep_awake(log):
                    run(folder, device, args.smoke, log)
            except BaseException as e:
                if any(folder.glob("*/last.pt")):
                    log("运行中止。再次启动时将尝试恢复已完成的轮次。")
                else:
                    log("运行中止。尚未保存任何完整轮次，排除错误后可直接重新启动。")
                # 未捕获的异常会由 Python 打印到控制台，文件中单独保留一份。
                traceback.print_exc(file=out)
                status_path = folder / "status.json"
                state = load_json(status_path) if status_path.exists() else {}
                state.update(state="interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
                             updated=now(), message=str(e))
                write_json(status_path, state)
                raise


if __name__ == "__main__":
    main()
