import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm
from split_data import read_jsonl
from preprocess import preprocess
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn
)

"""TF-IDF 特征提取"""
"""线性计算、sigmoid激活函数、二元交叉熵"""

# 四组共用同一份划分。比较 P1 和 P2 可单独考察缩写展开，比较 P2 和 P4 可单独考察停用词过滤。
EXPERIMENTS = {
    "P1": {"expand": False, "delStopWords": False},
    "P2": {"expand": True,  "delStopWords": False},
    "P3": {"expand": False, "delStopWords": True},
    "P4": {"expand": True,  "delStopWords": True}
}

EXPERIMENT_NAME = "P3"

MODEL_DIR = Path(__file__).resolve().parent.parent / "checkpoints/baseline"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / f"tfidf_lr_{EXPERIMENT_NAME}.joblib"
FORCE_TRAIN = False

LOG_DIR = Path(__file__).resolve().parent.parent / "result/logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = LOG_DIR / f"tfidf_lr_{EXPERIMENT_NAME.lower()}.json"

TEXT_DIR = Path(__file__).resolve().parent.parent / "data/processed"
SEED = 42
C=1.0
MAX_ITER=1000

PREPROCESS_CONFIG = EXPERIMENTS[EXPERIMENT_NAME].copy()

MODEL_CONFIG = {
    "C": C,
    "max_iter": MAX_ITER,
    "seed": SEED,
    **PREPROCESS_CONFIG
}

def prepare_texts(samples: list[dict], desc: str) -> list[str]:

    # 用空格连接分好的词，向量化时再用 str.split 还原，保留词内的撇号。
    return [" ".join(preprocess(sample["text"], **PREPROCESS_CONFIG))
            for sample in tqdm(samples, desc=desc, unit="条")]

def build_tfidf(train_texts, val_texts):
    print("[INFO] 正在提取TF-IDF特征...")
    vectorizer = TfidfVectorizer(tokenizer=str.split,
                                 token_pattern=None,
                                 lowercase=False)
    # 只在训练集学习词表和逆文档频率（IDF），验证集沿用同一套列和权重，避免数据泄漏。
    X_train = vectorizer.fit_transform(train_texts)
    # 稀疏矩阵的每一行对应一条影评，每一列对应一个词，未出现的词权重为 0。
    X_val = vectorizer.transform(val_texts)
    print("[INFO] TF-IDF特征提取完成")
    return vectorizer, X_train, X_val

#训练
def train_lr(X_train, y_train):
    # 逻辑回归对词项加权求和，再用 sigmoid 得到正类概率。C 越小，正则化越强。
    model = LogisticRegression(C=C,
                               max_iter=MAX_ITER,
                               solver='lbfgs',
                               random_state=SEED)
    with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            TimeElapsedColumn()
    ) as progress:
        progress.add_task("正在训练逻辑回归模型", total=None)
        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        end_time = time.perf_counter()

    print("训练完成")
    train_time = end_time - start_time

    return model, train_time

#保存模型
def save_model(model,vectorizer,train_time, file_path):
    # 分类器的每个系数都对应词表中的一列，必须一起保存向量化器，才能在预测时保持列顺序。
    checkpoint = {
        "model": model,
        "vectorizer": vectorizer,
        "train_time": train_time,
        "config": MODEL_CONFIG
    }
    joblib.dump(checkpoint, file_path)

#加载模型
def load_model(file_path):
    checkpoint = joblib.load(file_path)
    if checkpoint["config"] != MODEL_CONFIG:
        raise ValueError("当前实验配置与已保存模型配置不一致")
    else:
        model = checkpoint["model"]
        train_time = checkpoint["train_time"]
        vectorizer = checkpoint["vectorizer"]
        return model, train_time, vectorizer

# 每个实验组保存一份最新的评估结果，保留指标的完整精度。
def save_experiment_log(file_path: Path, model, train_time, X_train, X_val, metrics):
    log = {
        "experiment": EXPERIMENT_NAME,
        "model": "TF-IDF + Logistic Regression",
        "config": MODEL_CONFIG,
        "features": {
            "vocab_size": X_train.shape[1],
            "train_size": X_train.shape[0],
            "val_size": X_val.shape[0]
        },
        "training": {
            "iterations": int(model.n_iter_[0]),
            "train_time": float(train_time),
            "parameters": int(model.coef_.size + model.intercept_.size)
        },
        "metrics": metrics
    }
    file_path.write_text(json.dumps(log, ensure_ascii=False, indent=4), encoding="utf-8")
    print(f"[INFO] 实验日志已保存到 {file_path}")


def main():
    train_data = read_jsonl(TEXT_DIR / "train.jsonl")
    val_data = read_jsonl(TEXT_DIR / "val.jsonl")
    train_texts = prepare_texts(train_data, "训练集预处理")
    val_texts = prepare_texts(val_data, "验证集预处理")
    y_train = [sample["label"] for sample in train_data]
    y_val = [sample["label"] for sample in val_data]

    if MODEL_PATH.exists() and not FORCE_TRAIN:
        print("[INFO] 检测到已有模型，正在加载...")
        model, train_time, vectorizer = load_model(MODEL_PATH)
        X_train = vectorizer.transform(train_texts)
        X_val = vectorizer.transform(val_texts)

    else:
        vectorizer, X_train, X_val = build_tfidf(train_texts, val_texts)
        model, train_time = train_lr(X_train, y_train)
        save_model(model, vectorizer, train_time, MODEL_PATH)

    assert X_train.shape[0] == len(y_train)
    assert X_val.shape[0] == len(y_val)

    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)

    metrics = {
        "train_accuracy": float(accuracy_score(y_train, y_train_pred)),
        "val_accuracy": float(accuracy_score(y_val, y_val_pred)),
        # 先分别计算正负两类的 F1，再等权平均，避免只看总准确率而忽略某一类。
        "macro_f1": float(f1_score(y_val, y_val_pred, average="macro")),
        # 类别顺序为 [0, 1]，第二列是正类概率。ROC-AUC 用连续分数衡量排序能力。
        "roc_auc": float(roc_auc_score(y_val, y_val_proba[:, 1]))
    }
    save_experiment_log(LOG_PATH, model, train_time, X_train, X_val, metrics)

    print(f"========TF-IDF特征提取=========\n"
          f"训练集特征矩阵形状:{X_train.shape}\n"
          f"验证集特征矩阵形状:{X_val.shape}\n"
          f"词汇表大小:{len(vectorizer.get_feature_names_out())}\n"
          f"=====Logistic Regression=====\n"
          f"正则化参数：C={C}\n"
          f"最大迭代次数:{MAX_ITER}\n"
          f"实际迭代次数：{model.n_iter_[0]}\n"
          f"模型训练耗时：{train_time:.3f}s\n"
          f"==========训练集评估==========\n"
          f"Accuracy: {metrics['train_accuracy']:.3f}\n"
          f"==========验证集评估==========\n"
          f"Accuracy: {metrics['val_accuracy']:.3f}\n"
          f"Macro-F1: {metrics['macro_f1']:.3f}\n"
          f"ROC-AUC: {metrics['roc_auc']:.3f}\n"
          f"===========模型参数==========\n"
          f"权重：{model.coef_.shape}\n"
          f"偏置：{model.intercept_.shape}\n"
          f"模型参数总量:{model.coef_.size + model.intercept_.size}\n")


    # print(f"训练集特征矩阵形状:{X_train.shape}\n"
    #       f"验证集特征矩阵形状:{X_val.shape}\n"
    #       f"词汇表大小:{len(vectorizer.get_feature_names_out())}\n"
    #       f"训练集非零元素数量:{X_train.nnz}\n"
    #       f"验证集非零元素数量:{X_val.nnz}\n")
"""
训练集特征矩阵形状:(19921, 52276)
验证集特征矩阵形状:(4981, 52276)
词汇表大小:52276
训练集非零元素数量:1991509
验证集非零元素数量:493812"""

    # print(f"预处理结果:\n{X_train}\n"
    #       f"{X_val}\n"
    # texts = [
    #     "Good movie!",
    #     "Bad movie.",
    #     "Not good movie."
    # ]
    # new_texts = []
    # for text in texts:
    #     new_texts.append(" ".join(preprocess(text)))
    # print(f"预处理结果:\n{new_texts}")

    # vectorizer = TfidfVectorizer(tokenizer=str.split,
    #                              token_pattern=None,
    #                              lowercase=False)
    # train = vectorizer.fit_transform(new_texts)
    # print(f"词汇表:\n{vectorizer.get_feature_names_out()}")
    # print(f"IDF:\n{vectorizer.idf_}")
    # print(f"{train.shape}\n{train.toarray()}")

    # X_train = vectorizer.fit_transform(X_train)
    # X_val = vectorizer.transform(X_val)
    # print(f"词汇表:\n{vectorizer.get_feature_names_out()}")
    # print(f"IDF:\n{vectorizer.idf_}")
    # print(f"训练集特征矩阵形状:{X_train.shape}\n"
    #       f"验证集特征矩阵形状:{X_val.shape}\n"
    #       f"词汇表大小:{len(vectorizer.get_feature_names_out())}\n"
    #       f"训练集非零元素数量:{X_train.nnz}\n"
    #       f"验证集非零元素数量:{X_val.nnz}\n")
    # """
    # 训练集特征矩阵形状:(100, 3535)
    # 验证集特征矩阵形状:(20, 3535)
    # 词汇表大小:3535
    # 训练集非零元素数量:9459
    # 验证集非零元素数量:1738
    # """

if __name__ == "__main__":
    main()



