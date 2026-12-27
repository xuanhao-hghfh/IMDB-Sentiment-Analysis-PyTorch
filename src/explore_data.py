from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def get_text_lengths(file_path):
    eachLen = []
    for item in file_path:
        text = item.read_text(encoding="utf-8")
        # 按空白分隔，粗略估算原始影评长度。确定截断上限时还需统计预处理后的词元数。
        eachLen.append(len(text.split()))
    return eachLen

def analyze_lengths(eachLen):
    print(f"len: {len(eachLen)}"
          f"meanLen: {np.mean(eachLen)}\n"
          f"minLen: {np.min(eachLen)}\n"
          f"maxLen: {np.max(eachLen)}\n"
          f"medianLen: {np.median(eachLen)}\n"
          f"stdLen: {np.std(eachLen):.4f}\n"
          f"P90:{np.percentile(eachLen, 90):.2f}\n"
          f"P95:{np.percentile(eachLen, 95):.2f}\n"
          f"P99:{np.percentile(eachLen, 99):.3f}\n")

def plot_lengths_histogram(eachLen):
    fig, ax = plt.subplots(figsize=(10, 6))
    counts, bins, bars = ax.hist(eachLen, bins=500)
    ax.set_title("totalLength")
    ax.set_xlabel("Review Length(word)")
    ax.set_ylabel("Number of Reviews")
    # 少量超长影评会拉高均值。对照中位数和第 95 百分位数可观察分布的右尾。
    ax.axvline(np.mean(eachLen),
               color="y",
               linestyle="--",
               label=f"Mean: {np.mean(eachLen):.2f}")
    ax.axvline(np.median(eachLen),
               color="r",
               linestyle="--",
               label=f"Median: {np.median(eachLen):.2f}")
    ax.axvline(np.percentile(eachLen, 95),
               color="k",linestyle="--",
               label=f"P95: {np.percentile(eachLen,95):.2f}")
    # ax.bar_label(bars,label_type="edge")
    ax.legend()
    ax.grid()
    fig.tight_layout()
    fig.savefig(root / "result/figures/lengthHistogram_bins500.png")
    fig.show()

def plot_lengths_boxplot(negLen,posLen):
    # fig, ax = plt.subplots(1,2,figsize=(10, 6),sharey=True)
    # ax[0].boxplot(negLen,
    #               showmeans=True,
    #               showfliers=True,
    #               patch_artist=True,
    #               boxprops={"facecolor": "red"})
    # ax[1].boxplot(posLen,
    #               showmeans=True,
    #               showfliers=True,
    #               patch_artist=True,
    #               boxprops={"facecolor": "blue"})
    # ax[0].set_title("Negative Reviews")
    # ax[1].set_title("Positive Reviews")
    fig, ax = plt.subplots(figsize=(10, 6))
    flierprops = {
        "marker": "o",
        "markersize": 3,
        "markerfacecolor": "gray",
        "markeredgecolor": "gray",
        "alpha": 0.3
    }
    # 共用纵轴便于比较两类的中位数与离散程度，箱线图中的离群点也可能是正常的长影评。
    bp=ax.boxplot([negLen, posLen],
                  showfliers=True,
                  showmeans=True,
                  patch_artist=True,
                  tick_labels=["Negative", "Positive"],
                  flierprops=flierprops,
                  medianprops={"color": "black"},
                  meanprops={"color": "white"},)
    bp["boxes"][0].set_facecolor("yellow")
    bp["boxes"][1].set_facecolor("red")
    ax.set_title("Review Length Distribution by Sentiment")
    ax.set_ylabel("Review Length (Words)")
    fig.tight_layout()
    fig.savefig(root / "result/figures/length_boxplot.png",
                dpi=300, bbox_inches="tight")
    plt.show()

def plot_lengths_cdf(lengths):
    fig, ax = plt.subplots(figsize=(10, 6))
    lengths = np.sort(np.array(lengths))
    ax.set_title("Empirical CDF of IMDb Review Lengths")
    ax.set_xlabel("Review Length (Words)")
    ax.set_ylabel("Cumulative Proportion")
    ax.step(lengths, np.arange(1,len(lengths)+1) / len(lengths) , where="post")
    ax.axvline(256, linestyle="--", color="red",label=f"Review Length: 256")
    ax.axvline(512, linestyle="--", color="yellow",label=f"Review Length: 512")
    ax.axvline(768, linestyle="--", color="blue",label=f"Review Length: 764")
    arr = np.array(lengths)
    # 满足长度上限的样本记为 1，其余记为 0，平均值就是可完整保留的影评比例。
    x=[256,512,768];y=[np.mean(lengths <= i) for i in x]
    #np.mean(lengths <= i) for i in x 等价于 for i in x : np.mean(lengths <= i)
    ax.scatter(x,y)
    for xi, yi in zip(x, y):
        ax.annotate(f"{xi},{yi:.2f}", xy=(xi, yi), xytext=(10,-20), textcoords="offset points",)
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "result/figures/length_cdf.png",
                dpi=300, bbox_inches="tight")
    plt.show()


root = Path(__file__).resolve().parent.parent
# 仅用官方训练集探索长度分布，保留官方测试集用于最终评估。
neg = Path(root / "data/raw/aclImdb/train/neg")
pos = Path(root / "data/raw/aclImdb/train/pos")

neg_count = sum(1 for _ in neg.glob("*.txt"))
pos_count = sum(1 for _ in pos.glob("*.txt"))
total = neg_count + pos_count
print(f"消极：{neg_count}, 积极：{pos_count}, 总数：{total}")

neg_txt = list(neg.glob("*.txt"))
pos_txt = list(pos.glob("*.txt"))

neg1 = neg_txt[0]
neg1_text = neg1.read_text(encoding="utf-8")
pos1 = pos_txt[0]
pos1_text = pos1.read_text(encoding="utf-8")
# print("====消极====\n"
#       f"文件名：{neg1.name}\n"
#       f"评论内容：{neg1_text}\n"
#       f"字符数量：{len(neg1_text)}\n"
#       f"单词数量：{len(neg1_text.split())}\n"
#       f"====积极====\n"
#       f"文件名：{pos1.name}\n"
#       f"评论内容：{pos1_text}\n"
#       f"字符数量：{len(pos1_text)}\n"
#       f"单词数量：{len(pos1_text.split())}\n")

negEachLen = get_text_lengths(neg_txt)
posEachLen = get_text_lengths(pos_txt)

# print(len(negEachLen))
# print(len(posEachLen))
totalEachLen = negEachLen + posEachLen

# print("全部影评")
# analyze_lengths(totalEachLen)
#
# print("消极影评")
# analyze_lengths(negEachLen)
#
# print("积极影评")
# analyze_lengths(posEachLen)

"""
| 统计指标 | 全部影评 | 消极影评 | 积极影评 |
| 样本数量 | 25000 | 12500 | 12500 |
| 平均长度 | 233.79 | 230.87 | 236.71 |
| 最短长度 | 10 | 10 | 12 |
| 最长长度 | 2470 | 1522 | 2470 |
| 标准差 | 173.73 | 166.66 | 180.48 |
| P25 | 127 | 128 | 125 |
| P50（中位数） | 174 | 174 | 174 |
| P75 | 284 | 278 | 291 |
| P90 | 458 | 441 | 472 |
| P95 | 598 | 575 | 619.05 |
| P99 | 913 | 892.03 | 924 |

| 最大长度 | 完整保留的影评 | 被截断的影评 | 完整覆盖率 |
| 256 | 17708 | 7292 | 70.83% |
| 384 | 21386 | 3614 | 85.54% |
| 512 | 23097 | 1903 | 92.39% |
| 600 | 23761 | 1239 | 95.04% |
| 768 | 24455 | 545  | 97.82% |
"""

# plot_lengths_histogram(totalEachLen)
# plot_lengths_boxplot(negEachLen, posEachLen)
# plot_lengths_cdf(totalEachLen)

"""
当长度从256增加到512时，覆盖率提升明显；继续增加至768时，覆盖率提升幅度已经减小。
可以暂定512作为后续深度模型的初始候选长度，再通过实验验证。
不过目前使用的是空白字符分词，正式的Token长度还需要重新统计。
"""