"""IMDB 二分类。统一接口 model(input_ids, lengths) -> [B, 2] 原始分数。"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TextCNN(nn.Module):
    """每个卷积核读取相邻的多个词，保留整条影评中最强的响应。"""

    def __init__(self, vocab_size, dim=128, channels=128, kernels=(3, 4, 5), dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(dim, channels, k) for k in kernels)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(kernels), 2)

    def forward(self, input_ids, lengths):
        # Conv1d 需要 [批量, 通道数, 时间步]。很短的句子也要容纳最大卷积核。
        width = max(conv.kernel_size[0] for conv in self.convs)
        if input_ids.size(1) < width:
            input_ids = F.pad(input_ids, (0, width - input_ids.size(1)))
        x = self.embedding(input_ids).transpose(1, 2)
        lengths = lengths.to(x.device)
        pooled = []
        for conv in self.convs:
            features = F.relu(conv(x))
            # 不能让 PAD 对应的窗口凭卷积偏置胜出。短于核宽时仅允许首个补齐窗口。
            valid = (lengths - conv.kernel_size[0] + 1).clamp(min=1)
            positions = torch.arange(features.size(2), device=x.device)
            invalid = positions[None, :] >= valid[:, None]
            features = features.masked_fill(invalid[:, None, :], -torch.inf)
            pooled.append(features.amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


class BiLSTM(nn.Module):
    """打包有效词序列，双向编码后拼接各时间步的均值和最大值。"""

    def __init__(self, vocab_size, dim=128, hidden=128, dropout=0.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(4 * hidden, 2)

    def forward(self, input_ids, lengths):
        x = self.embedding(input_ids)
        # lengths 留在 CPU，pack 会跳过填充位置。解包自动恢复原始样本顺序。
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        states, _ = pad_packed_sequence(h, batch_first=True)
        sizes = lengths.to(x.device)
        mask = torch.arange(states.size(1), device=x.device)[None, :] < sizes[:, None]
        mean = states.sum(dim=1) / sizes[:, None]  # 解包时填充值为 0
        peak = states.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        return self.classifier(self.dropout(torch.cat((mean, peak), dim=1)))


def build_model(config, vocab_size, vectors=None):
    if config["model"] == "textcnn":
        model = TextCNN(vocab_size, config["dim"], config["channels"],
                        config["kernels"], config["dropout"])
    elif config["model"] == "bilstm":
        model = BiLSTM(vocab_size, config["dim"], config["hidden"], config["dropout"])
    else:
        raise ValueError(config["model"])
    if vectors is not None:
        if vectors.shape != model.embedding.weight.shape or not torch.isfinite(vectors).all():
            raise ValueError("词向量尺寸或数值异常")
        with torch.no_grad():
            model.embedding.weight.copy_(vectors)
            model.embedding.weight[0].zero_()
    model.embedding.weight.requires_grad_(config["embedding"] != "frozen")
    return model
