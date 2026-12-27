"""只用训练集的完整影评序列学习 Word2Vec。输入矩阵的行号与分类器词表一致。"""

import time

import torch
from torch import nn
from torch.nn import functional as F


PAD = 0
UNK = 1
WINDOW = 5
NEGATIVES = 5
EXPONENT = 0.75
SUBSAMPLE = 1e-3
BATCH_SIZE = 4096
LR_START = 0.01
LR_END = 0.001


def _training_stream(sequences, vocab_size):
    """每条影评之间固定插入一个窗口半径的空位，下采样时也保留这些边界。"""
    boundary = [PAD] * WINDOW
    flat = boundary.copy()
    for review in sequences:
        flat.extend(token for token in review if token != PAD)
        flat.extend(boundary)
    ids = torch.tensor(flat, dtype=torch.long)
    if ids.min() < 0 or ids.max() >= vocab_size:
        raise ValueError("训练序列中存在超出词表范围的编号")
    counts = torch.bincount(ids, minlength=vocab_size)
    counts[PAD] = 0
    total_tokens = int(counts.sum())
    counts[UNK] = 0
    if (counts > 0).sum() < 2:
        raise ValueError("负采样需要至少两种不同的有效训练词")
    return ids, counts, total_tokens


def _centers(stream):
    """只选择有真实上下文的中心词。下采样后，同一条影评内的有效词连续排列。"""
    if stream.numel() < 2 * WINDOW + 1:
        return stream.new_empty(0)
    windows = stream.unfold(0, 2 * WINDOW + 1, 1)
    valid = (windows[:, WINDOW] > UNK) & (
        (windows[:, WINDOW - 1] > UNK) | (windows[:, WINDOW + 1] > UNK)
    )
    return valid.nonzero().flatten()


def _negative_ids(target, cdf, rng):
    """按词频的 0.75 次幂抽取负词。跳过正词的概率区间，允许负词重复。"""
    left = cdf[target - 1, None]
    right = cdf[target, None]
    # 先在去掉正词区间的累积频率上均匀采样，再把空缺的区间补回去。
    u = torch.rand((target.numel(), NEGATIVES), generator=rng, device=target.device)
    draw = u * (left + (cdf[-1] - right))
    draw = torch.where(draw < left, draw, (draw - left) + right)
    return torch.searchsorted(cdf, draw, right=True)


def train_vectors(sequences, vocab_size, dim, device, seed, epochs=5, log=print):
    """训练 CBOW，返回 CPU 上的 float32 输入词向量和可序列化的统计记录。

    sequences 必须来自训练集，沿用词表编号，传入批内补齐和长度截断之前的序列。
    0 为填充，1 为未登录词。二者都不作中心词、上下文词或负样本。
    """
    if epochs < 1 or dim < 1 or vocab_size < 4:
        raise ValueError("轮数和向量维度必须为正数，词表需包含至少两个有效词及两个特殊词")
    start = time.perf_counter()
    device = torch.device(device)
    # 下采样、乱序和负采样只使用本地随机数生成器，不改变分类器的随机状态。
    rng = torch.Generator().manual_seed(seed)
    neg_rng = torch.Generator(device=device).manual_seed(seed + 1)
    ids, counts, total = _training_stream(sequences, vocab_size)
    freq = counts.float() / counts.sum()
    ratio = SUBSAMPLE / freq.clamp_min(1e-12)
    keep_prob = (ratio.sqrt() + ratio).clamp_max(1)
    keep_prob[PAD], keep_prob[UNK] = 1, 0
    # 分布使用下采样前的训练词频，零频词没有采样区间。
    cdf = counts.double().pow(EXPONENT).cumsum(0).to(device)
    weights = torch.empty(vocab_size, dim, dtype=torch.float32)
    weights.uniform_(-0.5 / dim, 0.5 / dim, generator=rng)
    weights[PAD].zero_()
    inputs = nn.Embedding.from_pretrained(weights.to(device), freeze=False, padding_idx=PAD)
    # 两个矩阵独立初始化，单批次的小样本也能在首次反向传播时更新输入词向量。
    out_weights = torch.empty_like(weights).uniform_(-0.5 / dim, 0.5 / dim, generator=rng)
    out_weights[PAD].zero_()
    outputs = nn.Embedding.from_pretrained(out_weights.to(device), freeze=False, padding_idx=PAD)
    optimizer = torch.optim.Adam([inputs.weight, outputs.weight], lr=LR_START)
    history = []
    covered = torch.zeros(vocab_size, dtype=torch.bool)
    log(f"Word2Vec CBOW | 训练词元 {total:,} | 维度 {dim} | 设备 {device}")
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        stream = ids[torch.rand(ids.size(), generator=rng) < keep_prob[ids]]
        centers = _centers(stream)
        # 极小语料可能恰好没有剩余的词对。此时仅本轮保留所有已知词。
        fallback = centers.numel() == 0
        if fallback:
            stream = ids[ids != UNK]
            centers = _centers(stream)
            if centers.numel() == 0:
                raise ValueError("每条训练影评都缺少有效的上下文词对")
        n = centers.numel()
        covered |= torch.bincount(stream[centers + WINDOW], minlength=vocab_size) > 0
        order = centers[torch.randperm(n, generator=rng)].to(device)
        # unfold 生成共享存储的滑动窗口视图，只为当前批次收集上下文。
        windows = stream.to(device).unfold(0, 2 * WINDOW + 1, 1)
        loss_total = torch.zeros((), device=device)
        steps = (n + BATCH_SIZE - 1) // BATCH_SIZE
        for step, locations in enumerate(order.split(BATCH_SIZE)):
            progress = (epoch + step / max(steps - 1, 1)) / epochs
            lr = LR_START + (LR_END - LR_START) * progress
            optimizer.param_groups[0]["lr"] = lr
            batch = windows[locations]
            target = batch[:, WINDOW]
            context = torch.cat((batch[:, :WINDOW], batch[:, WINDOW + 1:]), dim=1)
            # PAD 向量为零，分母只统计有效邻居，边界词也可以参加训练。
            hidden = inputs(context).sum(dim=1) / context.ne(PAD).sum(dim=1, keepdim=True)
            negatives = _negative_ids(target, cdf, neg_rng)
            candidates = torch.cat((target[:, None], negatives), dim=1)
            logits = (outputs(candidates) * hidden[:, None, :]).sum(dim=-1)
            # 第一列是真实中心词，其他列为负例。softplus 避免显式计算 log(sigmoid)。
            loss = (F.softplus(-logits[:, 0]) + F.softplus(logits[:, 1:]).sum(dim=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += loss.detach() * len(batch)
        if not torch.isfinite(loss_total).item():
            raise FloatingPointError("Word2Vec 训练损失出现非有限值")
        mean_loss = loss_total.item() / n
        elapsed = time.perf_counter() - epoch_start
        history.append(dict(epoch=epoch + 1, loss=mean_loss, seconds=elapsed, centers=n,
                            lr=lr, subsampling_fallback=fallback))
        log(f"Word2Vec {epoch+1}/{epochs} | 中心词 {n:,} | 损失 {mean_loss:.5f} | {elapsed:.1f} s")

    vectors = inputs.weight.detach().cpu()
    stats = dict(
        method="CBOW + negative sampling", dim=dim, epochs=epochs, seed=seed,
        window=WINDOW, negative_samples=NEGATIVES, negative_exponent=EXPONENT,
        subsample_t=SUBSAMPLE, optimizer="Adam", lr_start=LR_START, lr_end=LR_END,
        batch_size=BATCH_SIZE, vocab_size=vocab_size, total_tokens=total,
        covered_types=int(covered.sum()), coverage=int(covered.sum()) / (vocab_size - 2),
        token_coverage=int(counts[covered].sum()) / total,
        seconds=time.perf_counter() - start, history=history,
        loss_history=[item["loss"] for item in history],
    )
    return vectors, stats
