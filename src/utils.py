import random
import numpy as np
import torch

SEED = 42

def set_seed(seed: int = SEED):
    # 三个库各自维护随机状态。模型初始化前统一设种子，便于在相同环境下复现实验。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.backends.cudnn.deterministic = True  #	在相关 cuDNN 操作中使用确定性算法
    torch.backends.cudnn.benchmark = False     #    是否通过运行测试自动选择卷积算法


def main():
    set_seed(SEED)
    a = torch.randn(3, 4)

    # 重新设置相同种子会从同一起点生成随机数，因此这里的两个张量应逐项相等。
    set_seed(SEED)
    b = torch.randn(3, 4)

    print(a)
    print(b)
    print(torch.equal(a, b))

if __name__ == "__main__":
    main()