# IMDB英文影评情感分类

用PyTorch实现TextCNN和BiLSTM，判断一条英文影评表达的是正面还是负面情感。我先用TF-IDF与逻辑回归建立基线，再比较冻结和微调词向量的效果，最后逐条检查模型融合纠正了哪些误判，又引入了哪些新错误。

在25,000条官方测试影评上，**冻结词向量的TextCNN与BiLSTM等权融合**取得了本次实验最高的准确率**91.024%**，Macro-F1为**0.91023**。相对微调词向量的融合方案，它纠正了442条误判，同时新增278条误判，净多判对164条。

[官方测试结果](docs/results/test.csv) · [验证集对照](docs/results/validation_abc.csv) · [数据下载](data/下载说明.md) · [实验配置](config/experiments.json) · [AI使用声明](AI_USE.md)

## 官方测试结果

前三行是单模型结果，其中两种神经网络使用种子42。A、B、C组先在每种网络内部对5个种子的正面概率取均值，再按表中权重融合。最终概率大于0.5时判为正面。

| 方案 | 模型与权重 | 准确率 | Macro-F1 | ROC-AUC | 误判数 |
|:---|:---|---:|---:|---:|---:|
| P2 | TF-IDF＋逻辑回归 | 88.168% | 0.88168 | 0.95107 | 2,958 |
| TextCNN | 微调Word2Vec词向量 | 89.124% | 0.89122 | 0.95721 | 2,719 |
| BiLSTM | 随机初始化词向量 | 87.292% | 0.87282 | 0.94537 | 3,177 |
| A | 50%微调TextCNN＋50%BiLSTM | 90.368% | 0.90364 | 0.96724 | 2,408 |
| **B** | **50%冻结TextCNN＋50%BiLSTM** | **91.024%** | **0.91023** | **0.96935** | **2,244** |
| C | 25%冻结TextCNN＋25%微调TextCNN＋50%BiLSTM | 90.928% | 0.90926 | 0.96905 | 2,268 |

A组由首轮融合实验按验证集Macro-F1选出，B、C组是正式测试前确定的补充对照。验证集上C组比B组少错2条，官方测试集上B组比C组少错24条。两组的排名发生了变化，仅凭这次结果还不能断言其中一组始终更好。

## 实验过程

1. **先去重，再划分。** 直接划分时，训练集与验证集有26种相同的清洗后文本。对官方训练集的25,000条影评去掉98条重复记录，再以种子42分层划分，得到19,921条训练样本和4,981条验证样本，清洗后文本交集为0。仅用训练集建词表和训练Word2Vec。[划分记录](result/logs/split_info.json)
2. **比较文本预处理。** 固定Porter词干提取，交叉比较是否展开缩写、是否过滤自定义停用词。P2展开缩写并保留停用词，在4组中验证集Macro-F1最高。与两项都关闭的P1相比，P2纠正16条、增加14条误判，净收益只有2条。[基线指标](result/evaluation/tfidf_lr_val_summary.csv) · [配对检验](result/evaluation/tfidf_lr_val_mcnemar.csv)
3. **比较词向量和网络结构。** 用CBOW和负采样训练128维词向量，在TextCNN中比较随机初始化、冻结、微调，并与BiLSTM及低学习率配置对照。种子42下微调TextCNN表现最好，换用5个种子后，冻结TextCNN的验证集Macro-F1均值为0.90281，高于微调TextCNN的0.89956。[基础实验](docs/results/validation_base.csv) · [逐次结果](docs/results/validation_seeds.csv) · [均值与样本标准差](docs/results/validation_stability.csv)
4. **固定划分，比较概率融合。** 训练种子为42、7、123、2024、2026。每次都按影评ID和真实标签对齐各模型的验证预测，先选融合方案，再比较冻结词向量的影响。所有方案确定后，统一评估官方测试集。[首轮融合](docs/results/validation_fusion.csv) · [A、B、C组验证结果](docs/results/validation_abc.csv)

<details>
<summary>为什么展开缩写后，基线仍会误判含有否定词的影评？</summary>

P2在验证集第4,698条影评上的正面概率只有12.21%，实际标签为正面。把`wasn't bad`展开为`was not bad`后，模型仍然分别给`not`和`bad`计分。两个词都拉低了正面分数，模型没有为`not bad`这个组合单独学习权重。

第478条影评恰好相反。作者肯定演员的表现，却不满意歌曲和喜剧效果。模型给出93.82%的正面概率，实际标签为负面。单词频率很难区分作者在称赞演员还是整部电影。

可以按`validation_line`在[逐条预测](result/evaluation/tfidf_lr_val_predictions.csv)中核对两例，也可以查看四组基线的[混淆矩阵](result/figures/tfidf_lr_val_confusion.png)和[ROC曲线](result/figures/tfidf_lr_val_roc.png)。

</details>

## 从零复现

实验环境为Windows、Python 3.12.10、PyTorch 2.11.0+cu128和RTX 4070 Laptop GPU。以下命令在项目根目录的同一个PowerShell窗口执行。只想查看结果时，直接打开[实验汇总表](docs/results/)即可。

### 1. 安装依赖并检查环境

```powershell
py -3.12 -m venv .venv
$env:NLP_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $env:NLP_PYTHON -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $env:NLP_PYTHON -m pip install -r requirements.txt
& $env:NLP_PYTHON -m nltk.downloader stopwords
& $env:NLP_PYTHON check_env.py
& $env:NLP_PYTHON -m unittest discover -s tests -v
```

`NLP_PYTHON`让4个启动脚本使用同一虚拟环境。重新打开PowerShell后，请重新执行设置该变量的命令。单元测试可以在下载IMDB之前运行。预处理模块导入时会读取NLTK停用词表，即使当前配置关闭过滤，也需要先下载`stopwords`。

### 2. 准备数据并短测

按[数据下载说明](data/下载说明.md)获取原始语料。解压后应能看到`data/raw/aclImdb/train/neg/`等目录，训练集和测试集的正负两类各有12,500个文本文件。

```powershell
& $env:NLP_PYTHON src/prepare_project.py --prepare
.\train_night.cmd --smoke
```

第一条命令完成去重、划分、词表与编号缓存，并补齐P2基线模型。想同时训练P1至P4时，在命令末尾追加`--all`。第二条命令使用512条训练样本和128条验证样本，每组训练2轮，输出单独存入`result/smoke/`。

只有CPU时，可以用`& $env:NLP_PYTHON src/deep_runner.py --smoke --cpu`替代GPU短测。下表中的正式训练脚本需要CUDA。

### 3. 完成训练并锁定方案

按顺序执行，每一步成功后再继续。训练中断时，重新运行对应命令可复用已完成的轮次。

| 命令 | 作用 | 主要输出 |
|---|---|---|
| `.\train_night.cmd` | 用种子42训练6组网络，按验证集Macro-F1选出每类网络的代表 | `result/deep/summary.csv` |
| `.\train_extended.cmd` | 复用4组基础结果，增加4个种子共16次训练，比较融合方案 | `result/extended/fusion.csv` |
| `.\run_frozen_fusion.cmd` | 用已保存的验证概率比较A、B、C组，无需重新训练 | `result/frozen_fusion/summary.csv` |
| `.\finalize.cmd --check` | 核对基线、15份神经网络权重和融合方案，首次通过后锁定方案，不读取测试集 | `result/frozen_fusion/selection.json` |

扩展实验依赖基础阶段选中P2、微调TextCNN和原学习率BiLSTM。补充实验还要求首轮融合选中A组。如果本地训练得到不同的验证排名，程序会停止。此时请先核对数据划分、依赖和实验配置，保留本次实际结果。

### 4. 统一评估官方测试集

全部方案确定且预检通过后，执行`.\finalize.cmd`，核对屏幕上的模型和权重后按`Y`确认。程序统一评估6组方案，写入`result/final/summary.csv`。官方测试集只用于终评。训练及评估脚本生成的可编辑报告保存在`result/report/`。

## 代码与结果文件

| 入口 | 内容 |
|---|---|
| [划分](src/split_data.py)、[预处理](src/preprocess.py)、[词表](src/vocab.py)、[批处理](src/dataset.py) | 清洗、分词、词干提取、按批填充，序列最长512个词元 |
| [基线](src/baseline.py)、[词向量](src/word_vectors.py)、[模型](src/models.py) | TF-IDF、逻辑回归、CBOW、TextCNN和BiLSTM |
| [训练](src/deep_runner.py)、[多种子实验](src/extended.py)、[融合](src/fusion.py)、[冻结对照](src/frozen_fusion.py) | 训练与恢复、验证集选优、概率融合 |
| [终评](src/final_eval.py)、[报告](src/course_report.py)、[测试](tests/) | 方案核验、指标计算、报告生成和自动化测试 |

[docs/results/](docs/results/)保存本次实验的6张汇总表，重新训练只会更新本地运行目录。`result/`随仓库保留划分记录、3张基线验证表和2张报告用图。其中[逐条验证预测](result/evaluation/tfidf_lr_val_predictions.csv)只含编号、标签、预处理标记和预测值，不含影评正文。扩展实验会读取其中的P2概率，按ID和标签核对后参与融合。重新训练基线的日志写入`result/reproduced/`，不会替换这张原始预测表。

原始影评、预处理文本、缓存、模型权重、断点、运行状态和个人课程报告均保留在本地。报告脚本提到的`EXPERIMENTS.md`是早期实验笔记，生成报告时无需读取该文件。
