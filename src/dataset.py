import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from utils import SEED
from vocab import pad_or_truncate, MAX_LENGTH, PREPROCESS_CONFIG, encode_text, build_vocab, MIN_FREQ
from preprocess import preprocess
from split_data import read_jsonl,OUTPUT_DIR
"""数据持久化"""

CACHE_DIR = Path(__file__).resolve().parent.parent / "data/cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = CACHE_DIR / "cache.json"
FORCE_REBUILD = False

CACHE_CONFIG = {
    "preprocess": PREPROCESS_CONFIG,
    "min_freq": MIN_FREQ,
    "version": 1
}

class IMDBDataset(Dataset):
    def __init__(self, sequences: list[list[int]], labels: list[int]):
        self.sequences = sequences
        self.labels = labels
        if len(sequences) != len(labels):
            raise ValueError("影评序列与标签数量不一致")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        # 一个索引同时取出词元序列和标签，即使打乱取样顺序，两者仍然一一对应。
        sequence = self.sequences[index]
        label = self.labels[index]
        return sequence, label

#批量文本预处理
def prepare_tokens(samples: list[dict]) -> list[list[str]]:
    return [preprocess(sample["text"], **PREPROCESS_CONFIG) for sample in samples ]

#批量文本编码
def prepare_sequences(tokens_list: list[list[str]], vocab: dict) -> list[list[int]]:
    return [encode_text(tokens,vocab) for tokens in tokens_list]

#动态填充
def collate_fn(batch):
    sequences, labels = zip(*batch)
    # lengths 记录截断后的有效长度，不含补齐位置。BiLSTM 和 TextCNN 都用它排除填充的影响。
    lengths = [min(len(sequence), MAX_LENGTH) for sequence in sequences]
    # 每批只补到本批最长的有效长度，减少短影评批次的无效计算。
    max_length = max(lengths)
    input_ids = [pad_or_truncate(sequence, max_length) for sequence in sequences]
    # B 是本批样本数，T 是补齐后的长度。词元编号形状为 [B, T]，长度和类别标签均为 [B]。
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    lengths = torch.tensor(lengths, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)

    return input_ids, lengths, labels

#保存cache
def save_cache(cache: dict, file_path: Path):
    print("正在保存缓存配置")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, separators=(",", ":"))
        #separators=(",", ":")用于去除 JSON 中分隔符后多余的空格。

#加载cache
def load_cache(file_path: Path) -> dict:
    print("正在加载缓存配置")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


#dataloaders封装
def create_dataloaders(batch_size: int = 32, seed: int = SEED):
    cache = None
    if CACHE_PATH.exists() and not FORCE_REBUILD:
        cache = load_cache(CACHE_PATH)
        # 缓存中的编号依赖预处理规则和词频阈值，配置不匹配时不能直接复用。
        if cache is not None and cache.get("config") == CACHE_CONFIG:
            vocab = cache["vocab"]
            train_sequences = cache["train"]["sequences"]
            train_labels = cache["train"]["labels"]
            val_sequences = cache["val"]["sequences"]
            val_labels = cache["val"]["labels"]
        else:
            raise ValueError("加载的缓存配置与已保存缓存配置不一致")

    else:
        train_samples = read_jsonl(OUTPUT_DIR / "train.jsonl")
        val_samples = read_jsonl(OUTPUT_DIR / "val.jsonl")

        train_tokens = prepare_tokens(train_samples)
        val_tokens = prepare_tokens(val_samples)
        # 只用训练集决定词表和编号，验证集直接查表，避免验证集的词频影响模型输入。
        vocab = build_vocab(train_tokens)

        train_sequences = prepare_sequences(train_tokens, vocab)
        val_sequences = prepare_sequences(val_tokens, vocab)

        train_labels = [train_data["label"] for train_data in train_samples]
        val_labels = [val_data["label"] for val_data in val_samples]

        # 缓存完整的变长序列，截断和填充推迟到组批时做，便于在不同批量大小下重复使用。
        cache = {
            "config": CACHE_CONFIG,
            "vocab": vocab,
            "train": {
                "sequences": train_sequences,
                "labels": train_labels
            },
            "val": {
                "sequences": val_sequences,
                "labels": val_labels
            }
        }
        save_cache(cache, CACHE_PATH)

    train_sampleset = IMDBDataset(train_sequences, train_labels)
    val_sampleset = IMDBDataset(val_sequences, val_labels)

    # 训练和验证使用独立的随机数生成器，避免遍历验证集改变后续训练批次的随机顺序。
    train_generator = torch.Generator().manual_seed(seed)
    val_generator = torch.Generator().manual_seed(seed)
    train_dataloader = DataLoader(train_sampleset,
                                  shuffle=True,
                                  batch_size=batch_size,
                                  collate_fn=collate_fn,
                                  generator=train_generator)
    # 验证集保持原顺序，预测结果才能逐条对应原始影评，便于跨模型比较误判。
    val_dataloader = DataLoader(val_sampleset,
                                shuffle=False,
                                batch_size=batch_size,
                                collate_fn=collate_fn,
                                generator=val_generator)


    return train_dataloader, val_dataloader, vocab


def main():
    train_loader, val_loader, vocab = create_dataloaders()

    print(f"词汇表大小：{len(vocab)}")
    print(f"训练集批次数：{len(train_loader)}")
    print(f"验证集批次数：{len(val_loader)}")
    print(train_loader)

    input_ids, lengths, labels = next(iter(train_loader))

    print(input_ids.shape)
    print(lengths.shape)
    print(labels.shape)

if __name__ == '__main__':
    main()