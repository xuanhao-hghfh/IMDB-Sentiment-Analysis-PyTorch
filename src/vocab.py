from collections import Counter

# 采用p2
PREPROCESS_CONFIG = {"expand": True,  "delStopWords": False}
MAX_LENGTH = 512
MIN_FREQ = 2

#创建词汇表
def build_vocab(train_tokens: list[list[str]], min_freq = MIN_FREQ ) -> dict:
    counter = Counter()
    # Counter.update 逐词累加，统计整个训练集里的出现次数，同一条影评中重复的词也会计数。
    for tokens in train_tokens:
        counter.update(tokens)
    # PAD 代表填充位置，UNK 代表实际出现但未收录的词。两者分开，模型才能正确识别有效长度。
    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }
    #按照词频降序、同频字典序升序排列
    sorted_words = sorted(counter.items(), key=lambda x: (-x[1], x[0]))

    # 仅保留达到最低词频的词，减小嵌入矩阵。同频词按字典序排列，使重新建表时编号稳定。
    words=[word for word, count in sorted_words if count >= min_freq and word not in vocab]
    words_dict = {key: value for value, key in enumerate(words, len(vocab))}
    vocab.update(words_dict)
    return vocab

#文本编码
def encode_text(tokens: list[str], vocab: dict) -> list[int]:
    # 训练集中的低频词和验证时遇到的新词都映射到 UNK，预测时不扩充词表。
    return [vocab.get(token,vocab["<UNK>"]) for token in tokens]

#截断与填充
def pad_or_truncate(ids: list[int], max_len: int, pad_id: int = 0) -> list[int]:
    if max_len <= 0:
        raise ValueError("max_len必须大于0")
    # 短序列在右侧补齐，长序列只保留前 max_len 个词元，因此长影评的末尾信息可能丢失。
    elif len(ids) < max_len:
        return ids + [pad_id]*(max_len - len(ids))
    elif len(ids) > max_len:
        return ids[:max_len]
    return ids

def main():
    train_tokens = [
        ["good", "movie", "good"],
        ["bad", "movie"],
        ["very", "good", "movie"]
    ]
    vocab = build_vocab(train_tokens)
    assert vocab["<PAD>"] == 0
    assert vocab["<UNK>"] == 1
    assert len(vocab) == len(set(vocab.values()))

    tokens = ["good", "excellent", "movie","a"]
    encoded = encode_text(tokens, vocab)
    assert len(encoded) == len(tokens)

    print(encoded)


if __name__ == "__main__":
    main()



