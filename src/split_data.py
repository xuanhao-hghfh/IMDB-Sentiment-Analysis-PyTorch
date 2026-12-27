import json
from collections import Counter
from pathlib import Path
from preprocess import preprocess,clean_text
from sklearn.model_selection import train_test_split
import re
from utils import SEED
"""数据划分"""

LABEL_MAP={
    "pos":1,
    "neg":0
}
DATASET_MAP = {
    "total_train": "完整数据集",
    "train": "训练集",
    "val": "验证集"
}
log = {
    "dataset": "IMDB",
    "random_seed": SEED,
    "original_samples": "",
    "unique_samples": "",
    "duplicate_samples": "",
    "train_size": "",
    "val_size": "",
    "train_distribution": {
        "negative": 0,
        "positive": 0
    },
    "val_distribution": {
      "negative": 0,
      "positive": 0
    },
    "overlap_count": "",
    "overlap_ids": []
}


ROOT = Path(__file__).resolve().parent.parent
neg = Path(ROOT / "data/raw/aclImdb/train/neg")
pos = Path(ROOT / "data/raw/aclImdb/train/pos")

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_LOG = Path(__file__).resolve().parent.parent / "result/logs"
OUTPUT_LOG.mkdir(parents=True, exist_ok=True)


#创建字典列表
def crate_dict(path) -> list[dict]:
    dictionary = []
    for txt in path:
        id = txt.name
        text = txt.read_text(encoding="utf-8")
        # 文件名中的评分仅作记录。模型只接收影评文本，避免从评分中直接推断标签。
        rating = re.search(r"(?<=_)\d+(?=\.txt$)", txt.name)
        rating = int(rating.group())
        label = LABEL_MAP[txt.parent.name]
        var = {"id": id, "text": text, "label": label, "rating": rating}
        dictionary.append(var)
    return dictionary

#加载数据
def load_data():
    print("加载数据...")
    # 先按文件名排序，避免文件系统的遍历顺序影响固定种子的划分结果。
    neg_txt = sorted(neg.glob("*.txt"))
    pos_txt = sorted(pos.glob("*.txt"))
    neg_dict = crate_dict(neg_txt)
    pos_dict = crate_dict(pos_txt)
    print("加载完成")
    return neg_dict,pos_dict


#检测并去重
def remove_duplicates(samples):
    print("检测与去重开始")
    seen = set()
    unique_samples = []
    for sample in samples:
        # 用清洗后的正文识别重复影评，忽略文件名、大小写和部分 HTML 标签的差异。
        key = clean_text(sample["text"])
        if key not in seen:
            seen.add(key)
            unique_samples.append(sample)
    log["unique_samples"] = len(unique_samples)
    log["duplicate_samples"] = len(samples) - len(unique_samples)
    return unique_samples

#分层划分训练集与验证集
def split_data(samples):
    print("划分训练集验证集开始")
    labels = [sample["label"] for sample in samples]
    # stratify 让训练集和验证集的正负样本比例接近原数据，固定种子便于各模型公平比较。
    train_data,val_data = train_test_split(
        samples, test_size=0.2, random_state=SEED, stratify=labels)
    print(f"类别数量：{len(set(labels))}")
    print(f"类别分布：{Counter(labels).most_common(10)}")

    log["train_size"] = len(train_data)
    log["val_size"] = len(val_data)

    train_count = Counter(sample["label"] for sample in train_data)
    val_count = Counter(sample["label"] for sample in val_data)

    log["train_distribution"]["negative"] = train_count[0]
    log["train_distribution"]["positive"] = train_count[1]
    log["val_distribution"]["negative"] = val_count[0]
    log["val_distribution"]["positive"] = val_count[1]

    return train_data, val_data

#测试数据泄露
def data_overflow(train_data, val_data):
    print("数据泄露测试开始")

    #集合遍历查重法
    train_texts = {clean_text(sample["text"]) for sample in train_data}
    # for sample in val_data:
    #     key = clean_text(sample["text"])
    #     if key in train_texts:
    #         overlap_ids.append(sample["id"])
    overlap_ids=[sample["id"] for sample in val_data
                       if clean_text(sample["text"]) in train_texts]
    log["overlap_ids"] = overlap_ids

    #集合交集查重法
    # train_texts = {clean_text(sample["text"]) for sample in train_data}
    val_texts = {clean_text(sample["text"]) for sample in val_data}
    # 交集统计重复的文本种类，overlap_ids 记录受影响的验证样本。多个文件可能对应同一种文本。
    overlap = train_texts & val_texts
    log["overlap_count"] = len(overlap)

    return len(overlap), overlap_ids

#保存为jsonl
def save_jsonl(samples: list[dict], file_path: Path):
    dataset_name = DATASET_MAP.get(file_path.stem, file_path.stem)
    print(f"正在保存{dataset_name}数据集,共计：{len(samples)}条数据")
    with open(file_path, "w", encoding="utf-8") as f:
        # JSONL 每行保存一条独立记录，后续可按行读取并用 id 追踪误判样本。
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"保存成功：{file_path.relative_to(ROOT)}")

#读取jsonl
def read_jsonl(file_path: Path) -> list[dict]:
    dataset_name = DATASET_MAP.get(file_path.stem, file_path.stem)
    print(f"正在读取{dataset_name}影评数据")
    with open(file_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]
    print(f"读取完成,共计：{len(samples)}条数据")
    return samples

def save_logs_jsonl(file_path: Path):
    print("正在保存数据日志")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(log, ensure_ascii=False, indent=4))
    print("保存数据日志完成")


def main():
    neg_dict, pos_dict = load_data()
    total_dict = neg_dict + pos_dict

    log["original_samples"] = len(total_dict)

    # 先去重再划分，避免同一影评的副本同时出现在训练集和验证集，导致指标偏高。
    total_dict = remove_duplicates(total_dict)
    train_data, val_data = split_data(total_dict)

    overlap_count, overlap_ids = data_overflow(train_data, val_data)
    assert overlap_count == 0, f"发现数据泄漏：{overlap_ids}"

    save_logs_jsonl(OUTPUT_LOG / "split_info.json")
    # save_jsonl(total_dict, OUTPUT_DIR / "total_train.jsonl")
    # save_jsonl(train_data, OUTPUT_DIR / "train.jsonl")
    # save_jsonl(val_data, OUTPUT_DIR / "val.jsonl")
    # read_jsonl(OUTPUT_DIR / "total_train.jsonl")




if __name__ == "__main__":
    main()



