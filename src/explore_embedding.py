import torch
import torch.nn as nn
from dataset import create_dataloaders
from utils import set_seed, SEED

EMBEDDING_DIM = 128

def main():
    set_seed(SEED)

    train_loader, val_loader, vocab = create_dataloaders()
    iterator = iter(train_loader)
    batch = next(iterator)
    input_ids, lengths ,labels = batch

    # 嵌入矩阵的每行对应一个词元，编号决定查哪一行，行内的 128 个数可由训练更新。
    embedding = nn.Embedding(num_embeddings=len(vocab),
                             embedding_dim=EMBEDDING_DIM,
                             padding_idx=vocab["<PAD>"])

    # 批量大小为 B，补齐后的序列长度为 T。查表把 [B, T] 的整数编号变为 [B, T, 128] 的向量。
    embedded = embedding(input_ids)
    # print(input_ids.shape)
    # print(embedding.weight.shape) 权重矩阵
    # print(embedded.shape)
    # print(embedding.weight.numel())
    # print(sum(p.numel() for p in embedding.parameters()))
    # print(input_ids[0, 0])
    # print(embedded[0, 0])
    # print(embedding.weight[0])
    #
    # print(torch.equal(
    #     embedded[0, 0],
    #     embedding.weight[input_ids[0, 0]]
    # ))

    print(embedding.weight.grad)
    # 这里用求和构造一个标量来验证反向传播。求和对每个输出元素的导数都是 1。
    loss = embedded.sum()
    loss.backward()
    print(embedding.weight.grad.shape)

    first_id = input_ids[0, 0]

    # 统计first_id在整个Batch中的出现次数
    count = (input_ids == first_id).sum().item()

    # 获取first_id对应的梯度
    grad = embedding.weight.grad[first_id]

    print(count)
    print(grad)
    # 同一编号的梯度会累加到同一行，因此普通词每一维的梯度都应等于它在本批的出现次数。
    print(torch.all(grad == count))

    # padding_idx 指定了补齐行，即使它在输入中多次出现，嵌入查表也不会给这行累积梯度。
    pad_id = vocab["<PAD>"]

    pad_count = (input_ids == pad_id).sum().item()
    pad_grad = embedding.weight.grad[pad_id]

    print(pad_count)
    print(pad_grad)
    print(torch.all(pad_grad == 0))

if __name__ == '__main__':
    main()