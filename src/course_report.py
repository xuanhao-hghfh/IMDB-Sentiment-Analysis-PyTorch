"""从已落盘的 IMDB 实验记录生成课程报告。无需导入 torch，不启动训练或推理。

运行 python src/course_report.py [--output 路径.docx]。
仅纳入有 done.json 的单组验证、已完成的多种子与融合实验，以及有 complete.json
的锁定测试结果。未完成时保留已有结论。报告不会读取官方测试集文本。
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
# 顺序用于展示，不能用测试集重新选择模型。
PLAN = {
    "textcnn_random": ("TextCNN", "随机初始化", "0.002"),
    "textcnn_lr_low": ("TextCNN", "随机初始化", "0.001"),
    "textcnn_w2v_frozen": ("TextCNN", "词向量冻结", "0.002"),
    "textcnn_w2v_tuned": ("TextCNN", "词向量微调", "0.002"),
    "bilstm_random": ("BiLSTM", "随机初始化", "0.001"),
    "bilstm_lr_low": ("BiLSTM", "随机初始化", "0.0005"),
}
LABEL = {
    "lr_p2": "逻辑回归 P2",
    "textcnn_random": "TextCNN 随机",
    "textcnn_lr_low": "TextCNN 低学习率",
    "textcnn_w2v_frozen": "TextCNN 冻结",
    "textcnn_w2v_tuned": "TextCNN 微调",
    "bilstm_random": "BiLSTM 随机",
    "bilstm_lr_low": "BiLSTM 低学习率",
    "ensemble": "概率融合",
}
GROUPS = {"ensemble": "A", "ensemble_b": "B", "ensemble_c": "C"}
GROUP_LABELS = {"ensemble": "融合 A（微调）", "ensemble_b": "融合 B（冻结）",
                "ensemble_c": "融合 C（混合）"}
REPEATED = ("textcnn_random", "textcnn_w2v_frozen", "textcnn_w2v_tuned", "bilstm_random")
SEEDS = [42, 7, 123, 2024, 2026]
# 用 T 和 R 指代网络的预测概率，避免与后文的 A、B、C 组别混淆。
FUSION = {
    "cnn_mean": "卷积均值 T",
    "bilstm_mean": "循环均值 R",
    "lr_cnn": "(P + T) / 2",
    "cnn_bilstm": "(T + R) / 2",
    "all_equal": "(P + T + R) / 3",
    "cnn_double": "(P + 2T + R) / 4",
}


def read_json(path):
    with path.open(encoding="utf-8-sig") as f:
        return json.load(f)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def valid_metrics(m, n):
    """排除短测、残缺文件和不同划分下的分数。"""
    cm = m["confusion_matrix"]
    return (len(cm) == 2 and all(len(r) == 2 for r in cm)
            and sum(map(sum, cm)) == n
            and all(0 <= m[k] <= 1 for k in ("accuracy", "macro_f1", "roc_auc"))
            and math.isclose((cm[0][0] + cm[1][1]) / n, m["accuracy"], abs_tol=1e-5))


def read_results(result, val_n):
    runs, final = {}, {}
    manifest = result / "deep" / "manifest.json"
    info = read_json(manifest) if manifest.is_file() else {}
    if info.get("smoke"):
        return runs, final
    for name in PLAN:
        folder = result / "deep" / name
        if not (folder / "done.json").exists():
            continue
        done = read_json(folder / "done.json")
        if done.get("smoke") or done.get("config", {}).get("smoke"):
            continue
        if info.get("signature") and done.get("signature") != info["signature"]:
            raise ValueError(f"{name} 的数据或配置签名与正式训练清单不一致。")
        metrics = read_json(folder / "metrics.json")
        if not valid_metrics(metrics, val_n):
            print(f"略过验证集样本数或指标不符的实验 {name}")
            continue
        hist = folder / "history.json"
        runs[name] = {**metrics, "best": done["best_epoch"], "seconds": done["seconds"],
                      "trainable": done.get("trainable"),
                      "history": read_json(hist) if hist.is_file() else []}
    folder = result / "final"
    if (folder / "complete.json").is_file():
        lock = read_json(folder / "complete.json")
        names = lock["models"]
        selection = result / "deep" / "selection.json"
        if selection.is_file() and read_json(selection)["models"] != names[:3]:
            raise ValueError("最终评估的模型与训练结束时选定的模型不一致。")
        if info.get("signature") and lock.get("signature") != info["signature"]:
            raise ValueError("最终评估与训练记录的签名不一致。")
        if (lock.get("smoke") or lock["n"] != 25000 or len(names) < 3 or names[0] != "lr_p2"
                or names[3:] not in ([], ["ensemble"], list(GROUPS))
                or ("ensemble_b" in names) != ("frozen_fusion" in lock)
                or names[1] not in runs or names[2] not in runs
                or not names[1].startswith("textcnn_") or not names[2].startswith("bilstm_")):
            raise ValueError("最终评估与正式实验不匹配，请核对 complete.json 和验证日志。")
        if "ensemble" in names:
            path = result / "extended" / "selection.json"
            if not path.is_file() or lock.get("ensemble") != read_json(path):
                raise ValueError("最终评估的融合方案与验证阶段锁定的方案不一致。")
        if "ensemble_b" in names:
            path = result / "frozen_fusion" / "selection.json"
            if not path.is_file() or lock["frozen_fusion"] != read_json(path):
                raise ValueError("最终评估的冻结对照方案与验证阶段锁定的方案不一致。")
        for name in names:
            metrics = read_json(folder / name / "metrics.json")
            if not valid_metrics(metrics, lock["n"]):
                raise ValueError(f"官方测试集样本数或指标异常 {name}")
            final[name] = metrics
    return runs, final


def read_frozen_validation(result, data, choice):
    """按锁定的验证记录计算测试与验证差值，防止用其他实验的分数作参照。"""
    from frozen_fusion import RATIOS, weights_for_group

    folder = result / "frozen_fusion"
    lock = read_json(folder / "selection.json")
    raw = (folder / "analysis.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock["analysis_sha256"]:
        raise ValueError("冻结对照的验证记录已变更，无法核对测试与验证的差值。")
    info = json.loads(raw)
    if (info.get("smoke") or info["split"] != "validation" or info["n"] != data["n"]
            or not (info["seeds"] == lock["seeds"] == SEEDS)
            or not (info["threshold"] == lock["threshold"] == 0.5)
            or not (info["extended_signature"] == lock["extended_signature"] == data["signature"]
                    == choice["signature"])
            or data["winner"] != "cnn_bilstm" or choice["weights"] != lock["groups"]["A"]
            or info["ratios"] != {g: list(w) for g, w in RATIOS.items()}
            or lock["groups"] != {g: weights_for_group(g) for g in RATIOS}
            or set(info["groups"]) != set(RATIOS)):
        raise ValueError("冻结对照与原融合方案的签名、权重或验证设置不符。")
    metrics = ("accuracy", "macro_f1", "roc_auc")
    groups = info["groups"]
    if not all(math.isclose(groups["A"][k], data["fusion"]["cnn_bilstm"][k], abs_tol=1e-10)
               for k in metrics):
        raise ValueError("A 组与原融合方案的验证结果不符。")
    for g, m in groups.items():
        if (not all(0 <= m[k] <= 1 for k in metrics)
                or not math.isclose(m["accuracy"] * data["n"], data["n"] - m["errors"], abs_tol=1e-5)
                or m["fixed"] - m["new_errors"] != groups["A"]["errors"] - m["errors"]):
            raise ValueError(f"冻结对照 {g} 组的验证指标与误判计数不符。")
    return groups


def read_extended(result, runs, final, val_n):
    """仅使用已完成且能对应本次训练的数据，避免把短测或断点写入报告。"""
    folder = result / "extended"
    path = folder / "status.json"
    status = read_json(path) if path.is_file() else {}
    if status.get("state") != "complete" or status.get("smoke"):
        if "ensemble" in final:
            raise ValueError("缺少已完成的融合验证记录。")
        return None
    data = read_json(folder / "analysis.json")
    choice = read_json(folder / "selection.json")
    signature = read_json(result / "deep" / "manifest.json")["signature"]
    if (data.get("smoke") or data["n"] != val_n or data["seeds"] != SEEDS
            or data["base_signature"] != signature or choice["base_signature"] != signature
            or choice["name"] != "ensemble" or choice["formula"] != data["winner"]
            or not set(REPEATED).issubset(runs) or set(data["stats"]) != set(REPEATED)
            or set(data["fusion"]) != set(FUSION)):
        raise ValueError("扩展实验与本次划分、训练签名或锁定方案不符。")
    for name, stat in data["stats"].items():
        values = stat["values"]
        if (len(values) != len(SEEDS) or not all(0 <= v <= 1 for v in values)
                or not math.isclose(values[0], runs[name]["macro_f1"], abs_tol=1e-8)
                or not math.isclose(stat["macro_f1_mean"], statistics.mean(values), abs_tol=1e-8)
                or not math.isclose(stat["macro_f1_std"], statistics.stdev(values), abs_tol=1e-8)
                or not all(0 <= stat[key + suffix] <= 1 for key in ("accuracy", "roc_auc")
                           for suffix in ("_mean", "_std"))):
            raise ValueError(f"五次验证结果与统计值不符，请核对 {name}。")
    # 对同一批影评，净增正确数必须等于纠正数减去新增误判数。
    correct = round(runs["textcnn_w2v_tuned"]["accuracy"] * val_n)
    for name, m in data["fusion"].items():
        if (not all(0 <= m[k] <= 1 for k in ("accuracy", "macro_f1", "roc_auc"))
                or not 0 <= m["fixed"] <= val_n - correct or not 0 <= m["new_errors"] <= correct
                or not math.isclose(m["accuracy"] * val_n, correct + m["fixed"] - m["new_errors"],
                                    abs_tol=1e-5)):
            raise ValueError(f"融合指标与逐条判对变化不符，请核对 {name}。")
    if data["winner"] != max(FUSION, key=lambda key: data["fusion"][key]["macro_f1"]):
        raise ValueError("融合方案与验证集 Macro-F1 的选优规则不符。")
    if "ensemble_b" in final:
        data["frozen_fusion"] = read_frozen_validation(result, data, choice)
    return data


def xml(tag, **attrs):
    el = OxmlElement("w:" + tag)
    for key, value in attrs.items():
        el.set(qn("w:" + key), str(value))
    return el


class Report:
    """把排版、图片编号和原生 Word 脚注集中管理。"""

    def __init__(self, status):
        self.doc = Document()
        self.doc.core_properties.author = ""
        self.doc.core_properties.title = "IMDB 影评情感分类系统"
        self.doc.core_properties.subject = status
        section = self.doc.sections[0]
        section.page_width, section.page_height = Inches(8.5), Inches(11)
        section.left_margin = section.right_margin = Inches(1)
        section.top_margin = section.bottom_margin = Inches(1)
        for key, size in [("Normal", 12), ("Title", 18), ("Heading 1", 15),
                          ("Heading 2", 13), ("Caption", 10)]:
            st = self.doc.styles[key]
            st.font.name, st.font.size = "Times New Roman", Pt(size)
            st.font.color.rgb = RGBColor.from_string("000000")
            st.font.bold = key not in ("Normal", "Caption")
            st.font.italic = False
            fonts = st.element.get_or_add_rPr().rFonts
            for attr in list(fonts.attrib):
                if "theme" in attr.lower():
                    del fonts.attrib[attr]
            fonts.set(qn("w:eastAsia"), "Microsoft YaHei" if st.font.bold else "SimSun")
            for old in st.element.xpath("./w:pPr/w:pBdr|./w:rPr/w:spacing"):
                old.getparent().remove(old)
            fmt = st.paragraph_format
            fmt.space_before = Pt(5 if st.font.bold else 0)
            fmt.space_after = Pt(6)
            fmt.line_spacing = 1.1
            fmt.widow_control = True
        top = section.header.paragraphs[0]
        top.alignment = Align.RIGHT
        r = top.add_run("综合课程设计 II    自然语言处理方向    " + status)
        r.font.size, r.font.color.rgb = Pt(9), RGBColor.from_string("525252")
        bottom = section.footer.paragraphs[0]
        bottom.alignment = Align.CENTER
        bottom._p.append(xml("fldSimple", instr="PAGE"))
        self.figure_no = self.table_no = self.note_no = 0
        self.notes = xml("footnotes")
        for i, kind in ((-1, "separator"), (0, "continuationSeparator")):
            note = xml("footnote", id=i, type=kind)
            p, run = xml("p"), xml("r")
            run.append(xml(kind))
            p.append(run)
            note.append(p)
            self.notes.append(note)
        self.part = Part(PackURI("/word/footnotes.xml"),
                         "application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml",
                         package=self.doc.part.package)
        self.doc.part.relate_to(self.part, RT.FOOTNOTES)

    def cite(self, p, author, title, url, detail):
        self.note_no += 1
        r = p.add_run()
        r.font.superscript = True
        r._r.append(xml("footnoteReference", id=self.note_no))
        note = xml("footnote", id=self.note_no)
        para, props = xml("p"), xml("pPr")
        props.append(xml("spacing", before=0, after=20, line=240, lineRule="auto"))
        para.append(props)
        for text, parent in [(None, para), (" " + author + ", ", para), (title, xml("hyperlink")),
                             (detail, para)]:
            run, fmt = xml("r"), xml("rPr")
            fmt.append(xml("sz", val=19))
            if text is None:
                fmt.append(xml("vertAlign", val="superscript"))
            if parent is not para:
                parent.set(qn("r:id"), self.part.relate_to(url, RT.HYPERLINK, is_external=True))
                fmt.append(xml("u", val="single"))
                para.append(parent)
            run.append(fmt)
            t = xml("footnoteRef" if text is None else "t")
            if text is not None:
                t.set(qn("xml:space"), "preserve")
                t.text = text
            run.append(t)
            parent.append(run)
        note.append(para)
        self.notes.append(note)

    def title(self, text):
        p = self.doc.add_paragraph(text, "Title")
        p.alignment = Align.CENTER

    def h(self, text, page=False, level=1):
        p = self.doc.add_heading(text, level)
        p.paragraph_format.page_break_before = page

    def p(self, text, lead=""):
        p = self.doc.add_paragraph()
        if lead:
            p.add_run(lead + "　").bold = True
        p.add_run(text)
        return p

    def code(self, lines):
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(.13)
        p.paragraph_format.keep_together = True
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(lines)
        r.font.name, r.font.size = "Consolas", Pt(9.5)

    def caption(self, text, before=False):
        p = self.doc.add_paragraph(text, "Caption")
        p.alignment = Align.CENTER
        p.paragraph_format.keep_with_next = before
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(4)

    def table(self, title, headers, rows, widths, numeric=()):
        self.table_no += 1
        self.caption(f"表 {self.table_no}　{title}", before=True)
        table = self.doc.add_table(rows=0, cols=len(headers))
        table.autofit = False
        borders, margins = xml("tblBorders"), xml("tblCellMar")
        for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
            borders.append(xml(edge, val="single", sz=5, color="D9D9D9"))
            if not edge.startswith("inside"):
                margins.append(xml(edge, w=70, type="dxa"))
        table._tbl.tblPr.extend([borders, margins])
        for c, width in zip(table.columns, widths):
            c.width = Inches(6.5 * width / sum(widths))
        for i, data in enumerate([headers, *rows]):
            row = table.add_row()
            tr = row._tr.get_or_add_trPr()
            tr.append(xml("cantSplit"))
            if not i:
                tr.append(xml("tblHeader"))
            for j, (cell, item) in enumerate(zip(row.cells, data)):
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if i % 2 == 0:
                    fill = "E5E8EB" if not i else "F5F6F7"
                    cell._tc.get_or_add_tcPr().append(xml("shd", fill=fill))
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = not i
                p.alignment = Align.RIGHT if j in numeric else Align.LEFT
                run = p.add_run(str(item))
                run.font.size, run.bold = Pt(10.5), not i
        self.doc.add_paragraph().paragraph_format.line_spacing = Pt(1)

    def image(self, path, title, width=6):
        if not path.is_file():
            return
        p = self.doc.add_paragraph()
        p.alignment = Align.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        pic = p.add_run().add_picture(str(path), width=Inches(width))
        pic._inline.docPr.set("descr", title)
        self.figure_no += 1
        self.caption(f"图 {self.figure_no}　{title}")

    def save(self, path):
        self.part._blob = etree.tostring(self.notes, encoding="UTF-8", xml_declaration=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(path)


def introduction(r, split, p2, runs, final, extended=None):
    r.title("基于 PyTorch 的 IMDB 影评情感分类")
    if "ensemble_b" in final:
        summary = (f"官方测试集上，原定融合方案 A 的 Macro-F1 为 {final['ensemble']['macro_f1']:.4f}。"
                   "保持 BiLSTM 权重不变，改用冻结词向量的 B 组和混用两种词向量的 C 组分别得到 "
                   f"{final['ensemble_b']['macro_f1']:.4f} 和 {final['ensemble_c']['macro_f1']:.4f}。")
    elif final:
        summary = "官方测试集上，" + "，".join(
            f"{LABEL[k]} 的 Macro-F1 为 {m['macro_f1']:.4f}" for k, m in final.items()) + "。"
    elif extended:
        score = extended["fusion"][extended["winner"]]["macro_f1"]
        summary = (f"对四种配置分别以五个种子训练，并比较六种概率融合方案。"
                   f"选定方案的验证 Macro-F1 为 {score:.4f}。尚待官方测试集评估。")
    elif runs:
        top = max(runs, key=lambda k: runs[k]["macro_f1"])
        summary = (f"已完成 {len(runs)} 组深度模型验证，其中 {LABEL[top]} 的 Macro-F1 最高"
                   f"（{runs[top]['macro_f1']:.4f}）。正式测试结果尚未纳入。")
    else:
        summary = "目前仅报告基线实测结果。TextCNN、BiLSTM 和自训练词向量的效果有待正式实验验证。"
    r.p("本研究考察两个问题。展开英语缩写、过滤停用词能否改善情感分类？"
        "如果保留词序并利用上下文，模型能否减少否定和转折引发的误判？"
        f"四组逻辑回归的验证准确率相差不足 0.3 个百分点，P2 的 Macro-F1 为 {float(p2['macro_f1']):.4f}。"
        + summary, "摘要")
    r.h("1　任务与数据划分")
    p = r.p("任务以整篇英文影评为输入，预测负面（0）或正面（1）。"
            "IMDB 官方数据集收录倾向明确的影评，负评至多 4 分，正评至少 7 分。"
            "官方训练集、测试集各含 25,000 条有标签影评。")
    r.cite(p, "Andrew L. Maas et al.", "Large Movie Review Dataset",
           "https://ai.stanford.edu/~amaas/data/sentiment/", " (2011), Overview and dataset README.")
    r.p("只对官方训练集执行去重和分层划分。文件名含有评分，系统只用它定位样本，分类器只接收影评正文。"
        "验证集用于选配置、定轮次。全部方案锁定后统一评估官方测试集。")
    rows = []
    for key, label, task in (("train", "训练集", "拟合特征与参数"), ("val", "验证集", "调参与误差分析")):
        dist = split[key + "_distribution"]
        rows.append([label, f"{dist['negative']:,}", f"{dist['positive']:,}", f"{split[key + '_size']:,}", task])
    rows.append(["官方测试集", "12,500", "12,500", "25,000", "最终评估"])
    r.table("样本分布与用途（条）", ["集合", "负面", "正面", "合计", "用途"], rows,
            [23, 15, 15, 16, 31], (1, 2, 3))
    r.h("重复影评会怎样影响验证？", level=2)
    r.p("直接分层划分时，训练和验证两边共有 26 种相同的清洗后文本，涉及 28 条验证记录。"
        "同一种文本可能对应多个文件，因此重复文本种数和受影响的记录数不同。")
    r.p("按文件名排序读取，统一小写、撇号和空白，去掉 HTML 注释及常见标签。"
        "90 组文本各出现两次，4 组各出现三次，未发现同文异标。每组保留第一条，共剔除 98 条。")
    r.p(f"按标签分层，以种子 {split['random_seed']} 将剩余 {split['unique_samples']:,} 条记录按约 8∶2 划分。"
        f"复查得到训练与验证的清洗文本交集为 {split['overlap_count']}。"
        "这项检查无法排除近义改写、局部摘录或同片评论之间的相关性。"
        "划分记录见 result/logs/split_info.json。")


def baseline(r, result, records, pairs):
    r.h("2　预处理对逻辑回归的影响", page=True)
    r.p("实验保留词内撇号，移除引号等标点。缩写展开规则将 didn’t 规范为 did not，"
        "对 ’d、’s 等有多种含义的形式不作强制展开。自定义停用词表以 NLTK 英语表为基础，"
        "保留 not、but、very 等否定、转折或程度词。四组最后都用 Porter 算法提取词干。")
    r.p("例如 I didn’t like it. 在 P2 中得到 i、did、not、like、it，P4 过滤后仅余 not、like。"
        "各组独立用训练集拟合单词级 TF-IDF，验证集复用对应向量器。"
        "逻辑回归用 L-BFGS 优化，C 为 1，迭代上限为 1,000。")
    r.table("同一验证集上的四种预处理方案",
            ["方案", "展开缩写", "过滤停用词", "词项数", "准确率", "Macro-F1", "ROC-AUC"],
            [[rec["experiment"], "是" if rec["expand"] == "True" else "否",
              "是" if rec["delStopWords"] == "True" else "否", f"{int(rec['vocab_size']):,}",
              f"{float(rec['val_accuracy']):.2%}", f"{float(rec['macro_f1']):.5f}",
              f"{float(rec['roc_auc']):.5f}"] for rec in records],
            [10, 15, 18, 13, 14, 15, 15], (3, 4, 5, 6))
    r.p("准确率统计判对的比例。Macro-F1 分别计算两类精确率和召回率的调和平均，再取两类均值。"
        "ROC-AUC 则衡量正评得分排在负评之前的能力。P2 的准确率和 Macro-F1 最高，P3 的 AUC 最高。")
    r.h("总分几乎没变，判错的是否还是同一批影评？", level=2)
    r.table("单因素配对比较，准确率差按后组减前组计算",
            ["变化", "纠正数", "新增误判", "净增正确", "差值（百分点）", "双侧 p 值"],
            [[f"{s['before']} → {s['after']}", s["fixed"], s["new_errors"], f"{int(s['net_correct']):+d}",
              f"{float(s['delta_accuracy_pp']):+.3f}",
              f"{float(s['mcnemar_exact_two_sided_p']):.3f}"] for s in pairs],
            [17, 13, 16, 16, 22, 16], (1, 2, 3, 4, 5))
    r.p("P1 切换至 P2 时，30 条预测改变，净增 2 条正确。只看展开规则实际改变文本的 3,461 条，"
        "纠正和新增误判各 11 条。余下影评的分词即使不变，重新拟合的 IDF 和回归系数也可能改变预测。")
    r.p("P2 切换至 P4 时，191 条预测改变，净少判对 13 条。四次 McNemar 精确双侧检验均未达到 0.05 水平。"
        "检验针对同一批样本上的判对与判错，不能证明方案等效，也不能推断 AUC 差异。"
        "后续固定 P2，以保留较完整的句子和否定结构。")

    figs = result / "figures"
    r.h("3　基线模型的分类偏差", page=True)
    p2 = records[1]
    r.p(f"P2 在训练集上准确率为 {float(p2['logged_train_accuracy']):.2%}，验证集为 "
        f"{float(p2['val_accuracy']):.2%}。验证集错判 {p2['val_errors']} 条，其中 "
        f"{p2['fp']} 条负评被判为正面，{p2['fn']} 条正评被判为负面。")
    r.image(figs / "tfidf_lr_val_confusion.png", "四组验证集混淆矩阵", width=5.15)
    r.p("P3 比 P2 少漏掉 5 条正评，却多把 19 条负评判为正面。ROC 曲线反映各个阈值下的表现，"
        "AUC 较高的配置在默认阈值下也可能错得更多。")
    r.image(figs / "tfidf_lr_val_roc.png", "验证集 ROC 曲线及曲线下面积", width=5.15)


def methods(r):
    r.h("4　从影评到两类预测分数", page=True)
    r.p("训练集经 P2 处理后得到 4,692,374 个词元、52,354 种词项。词表按词频降序、同频按字典序排列，"
        "过滤仅出现一次的词项后共 31,486 个编号，含填充符 PAD（0）和未知词 UNK（1）。"
        "保留词项覆盖 99.56% 的训练词元。验证集只查询训练词表。")
    r.p("训练影评长度中位数为 176，第 90 和 95 百分位分别为 462、602。"
        "取前 512 个词元会截断 1,523 条训练记录（7.65%）。每批补齐至该批最长有效长度，"
        "并保存每条原始序列截断后的长度。词嵌入层将每个编号映射成 128 维向量。")
    r.h("TextCNN 如何找出局部短语", level=2)
    p = r.p("宽度为 3、4、5 的一维卷积核各有 128 个通道，分别扫描相邻词组。"
            "每个通道经 ReLU 后保留最强响应。拼接得到 384 维文档向量，经 0.5 的 Dropout 和线性层输出两类分数。")
    r.cite(p, "Yoon Kim", "Convolutional Neural Networks for Sentence Classification",
           "https://aclanthology.org/D14-1181/", ", EMNLP (2014), 1746–51, sec. 2.")
    r.code("valid = (lengths - conv.kernel_size[0] + 1).clamp(min=1)\n"
           "positions = torch.arange(features.size(2), device=x.device)\n"
           "invalid = positions[None, :] >= valid[:, None]\n"
           "features = features.masked_fill(invalid[:, None, :], -torch.inf)\n"
           "pooled.append(features.amax(dim=2))")
    r.p("例如长度 6 的句子只有 4 个完整的三词窗口。即使 PAD 向量为零，卷积偏置仍可能带来虚假的高响应。"
        "上述代码在取最大值前屏蔽无效窗口。句长小于核宽时保留第一个补齐窗口。")
    r.h("BiLSTM 如何汇总前后文", level=2)
    p = r.p("单层双向 LSTM 从两端读取影评，每个方向隐藏维度为 128。输入打包后跳过填充位置，"
            "每个有效词输出 256 维状态。均值池化汇总全篇，最大池化保留显著信号。")
    r.cite(p, "PyTorch", "LSTM", "https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html",
           ", Inputs and Outputs.")
    r.code("mean = states.sum(dim=1) / sizes[:, None]\n"
           "peak = states.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)\n"
           "return self.classifier(self.dropout(torch.cat((mean, peak), dim=1)))")
    r.p("解包时填充值为零，分母用真实长度。最大池化需要排除填充值，否则全为负数的通道会被零覆盖。"
        "两路结果拼成 512 维向量，经过 0.4 的 Dropout 再分类。以上片段均来自 src/models.py。")

    r.h("5　训练策略与词向量消融", page=True)
    r.p("两种网络共用 P2 输入、划分和词表，批量为 64，E1 至 E6 的种子为 42。交叉熵直接接收两类原始分数。"
        "训练使用 AdamW，权重衰减 0.01，梯度范数上限为 1。评估时关闭 Dropout，"
        "以正类概率大于 0.5 判正，保留概率用于绘制 ROC 曲线。")
    r.table("受控实验设计，低学习率组与同架构随机初始化组配对",
            ["实验", "网络", "词向量", "初始学习率", "目的"],
            [[f"E{i}", *cfg, purpose] for i, (cfg, purpose) in enumerate(zip(PLAN.values(),
                ["卷积参照", "学习率对照", "固定表示", "允许更新", "循环参照", "学习率对照"]), 1)],
            [12, 19, 26, 19, 24], (3,))
    r.h("模型选择与停止条件", level=2)
    r.p("每轮在验证集计算 Macro-F1，严格提升才替换 best.pt。ReduceLROnPlateau 的 patience 为 1，"
        "连续两轮不提升后将学习率减半。连续四轮不提升则停止，最多训练 16 轮。"
        "last.pt 保存优化器、调度器、随机状态和历史，便于从已完成的轮次继续训练。")
    r.h("Word2Vec 学到了哪些信息？", level=2)
    p = r.p("预训练只用训练集的全长词序列，不用标签。CBOW 取中心词左右各最多 5 个词，"
            "用有效上下文的平均向量预测中心词。相邻影评之间隔开，PAD 和 UNK 不参与训练。")
    r.cite(p, "Tomas Mikolov et al.", "Efficient Estimation of Word Representations in Vector Space",
           "https://arxiv.org/abs/1301.3781", " (2013), sec. 3.1.")
    p = r.p("每个中心词配 5 个负样本，按词频的 0.75 次幂构造抽样分布，对高频词下采样，阈值为 0.001。"
            "优化目标提高真实中心词与上下文的内积，降低负样本的内积。")
    r.cite(p, "Tomas Mikolov et al.", "Distributed Representations of Words and Phrases and their Compositionality",
           "https://arxiv.org/abs/1310.4546", " (2013), secs. 2.2–2.3.")
    r.p("预训练 5 轮，使用 Adam，批量为 4,096，学习率从 0.01 线性降至 0.001。"
        "E3 与 E4 使用相同初始向量，E3 冻结整张嵌入表，E4 用情感标签微调。"
        "E1 与 E4 都允许更新，比较它们可考察初始化方式的影响。")


def selected_names(deep, runs, final):
    """仅按验证结果选图和案例，优先尊重训练结束时记录的选择。"""
    if final:
        return list(final)[1:3]
    if (deep / "selection.json").exists():
        saved = read_json(deep / "selection.json")["models"][1:]
        if len(saved) == 2 and all(k in runs for k in saved):
            return saved
    best = []
    for family in ("textcnn", "bilstm"):
        names = [n for n in runs if n.startswith(family + "_")]
        if names:
            best.append(max(names, key=lambda n: runs[n]["macro_f1"]))
    return best


def validation(r, deep, runs, p2, selected):
    r.h("6　深度模型验证与消融结果", page=True)
    if len(runs) != len(PLAN):
        r.p(f"已完成 {len(runs)} 组，共计划 {len(PLAN)} 组。下表仅列出有完整验证记录的实验，"
            "各架构的最高分为阶段结果。")
    rows = []
    for name, m in runs.items():
        i = list(PLAN).index(name) + 1
        rows.append([f"E{i}  {LABEL[name]}", m["best"], f"{m['accuracy']:.2%}", f"{m['macro_f1']:.5f}",
                     f"{m['roc_auc']:.5f}", f"{m['seconds']:.1f}"])
    r.table("按验证集 Macro-F1 选出的各组最佳轮次",
            ["实验", "轮次", "准确率", "Macro-F1", "ROC-AUC", "耗时（秒）"],
            rows, [34, 9, 13, 14, 14, 16], (1, 2, 3, 4, 5))
    r.p("耗时为该组全部轮次的训练与验证用时，不含词向量预训练和最终绘图。"
        "两种架构分别在本组中选择验证 Macro-F1 最高的配置。")
    r.p("，".join(f"{LABEL[n]} 为 {runs[n]['macro_f1']:.5f}（差值 "
                 f"{runs[n]['macro_f1'] - float(p2['macro_f1']):+.5f}）" for n in selected)
        + "。深度模型采用最低词频和长度上限，基线使用全文，分数差异也可能受输入信息量影响。",
        "与 P2 的验证 Macro-F1 对照")
    r.h("降低初始学习率的影响", level=2)
    diffs = []
    for family in ("textcnn", "bilstm"):
        low, base = family + "_lr_low", family + "_random"
        if low in runs and base in runs:
            diffs.append(f"{PLAN[base][0]} 从 {PLAN[base][2]} 降至 {PLAN[low][2]} 后，"
                         f"Macro-F1 变化 {runs[low]['macro_f1'] - runs[base]['macro_f1']:+.5f}")
    r.p("。".join(diffs) + "。初始步长和后续调度共同决定实际更新幅度。"
        if diffs else "尚无同一架构下两种初始学习率的完整配对结果。")
    r.h("自训练词向量的收益与成本", level=2)
    path = deep / "word2vec.json"
    if path.is_file() and any("w2v" in k for k in runs):
        s = read_json(path)
        loss = s["loss_history"]
        if len(loss) == 5 and not s.get("smoke"):
            r.p(f"CBOW 预训练耗时 {s['seconds']:.1f} 秒，首轮与末轮平均负采样损失分别为 "
                f"{loss[0]:.4f}、{loss[-1]:.4f}。拥有有效上下文的词覆盖 {s['coverage']:.2%} 的非特殊词项，"
                f"按出现次数加权后覆盖 {s['token_coverage']:.2%} 的原始训练词元，后者分母包含 UNK。")
    a, b, c = "textcnn_random", "textcnn_w2v_frozen", "textcnn_w2v_tuned"
    if all(k in runs for k in (a, b, c)):
        base, frozen, tuned = (runs[k]["macro_f1"] for k in (a, b, c))
        initialization = "高于" if tuned > base else "低于" if tuned < base else "等于"
        r.p(f"相对 E1，冻结词向量的 E3 和微调词向量的 E4 的 Macro-F1 分别变化 "
            f"{frozen - base:+.5f}、{tuned - base:+.5f}。本轮微调结果{initialization}随机初始化结果。"
            f"在相同预训练起点上，允许嵌入表随分类目标更新的差值为 {tuned - frozen:+.5f}。"
            "预训练损失只衡量上下文预测，不能代替情感分类指标。")
        if runs[b]["trainable"] and runs[c]["trainable"]:
            r.p(f"冻结时需优化 {runs[b]['trainable']:,} 个参数，微调时需优化 {runs[c]['trainable']:,} 个。"
                "比较耗时时还应同时考虑各组的停止轮次。")
    else:
        r.p("三种初始化与更新方式的配对结果尚不完整，暂不判断预训练词向量的收益。")

    for name in selected:
        folder = deep / name
        m = runs[name]
        plots = (folder / "curves.png", folder / "diagnostics.png")
        if not (any(path.is_file() for path in plots) or m["history"]):
            continue
        r.h(LABEL[name] + "的训练过程与验证误差", page=any(p.is_file() for p in plots), level=2)
        hist = m["history"]
        if hist:
            best = next(h for h in hist if h["epoch"] == m["best"])
            rates = list(dict.fromkeys(h["lr"] for h in hist))
            end = hist[-1]
            if end["epoch"] == best["epoch"]:
                trend = "末轮恰好达到最佳验证分数。"
            elif end["val_loss"] > best["val_loss"] and end.get("train_loss", 0) < best.get("train_loss", 0):
                trend = "同期训练损失下降而验证损失上升，提示可能出现过拟合。"
            elif end["val_loss"] < best["val_loss"]:
                trend = "末轮损失更低却未刷新 Macro-F1，概率质量与固定阈值下的分类表现有差异。"
            else:
                trend = "继续训练未刷新验证 Macro-F1，评估采用最佳轮次的权重。"
            r.p(f"本组训练 {len(hist)} 轮，第 {m['best']} 轮达到最佳验证 Macro-F1。"
                f"当轮训练准确率为 {best['train_accuracy']:.2%}，验证准确率为 {best['val_accuracy']:.2%}。"
                f"最佳轮和末轮的验证损失分别为 {best['val_loss']:.4f} 和 {end['val_loss']:.4f}。{trend}"
                "各阶段实际学习率依次为 " + "、".join(f"{x:.6g}" for x in rates) + "。")
        r.image(plots[0], f"{LABEL[name]}，每轮训练与验证表现", width=6.25)
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        r.p(f"共错判 {fp + fn} 条，其中负评误判为正面 {fp} 条，正评误判为负面 {fn} 条。"
            f"负类召回率为 {tn / (tn + fp):.2%}，正类召回率为 {tp / (tp + fn):.2%}。")
        r.image(plots[1], f"{LABEL[name]}，最佳轮次的验证集混淆矩阵与 ROC 曲线", width=6.25)


def extended_validation(r, data, runs):
    """先汇总各次训练的指标，再比较对同一条影评的概率进行平均后的预测。"""
    seeds, stats = data["seeds"], data["stats"]
    r.h("6.1　随机种子对验证结果的影响", page=True, level=2)
    r.p("数据划分始终采用种子 42，训练集、验证集和词表保持一致。改变训练种子会影响参数初始化、"
        "批次顺序和 Dropout。以下四组沿用原超参数及早停规则，每次均按验证 Macro-F1 取最佳轮次。")
    r.p("种子 42 沿用首轮记录。其余四个种子各自训练 5 轮 CBOW，同一种子的冻结组与微调组共用"
        "一份初始词向量。因此两组的波动同时反映预训练与分类训练的随机性。")
    r.table("各训练种子对应的验证 Macro-F1，表头数字为训练种子",
            ["配置", *map(str, seeds)],
            [[LABEL[k], *(f"{score:.5f}" for score in stats[k]["values"])] for k in REPEATED],
            [30, 14, 14, 14, 14, 14], (1, 2, 3, 4, 5))
    columns = ("accuracy", "macro_f1", "roc_auc")
    rows = [[LABEL[k], *(f"{stats[k][metric + '_mean']:.4f} ± {stats[k][metric + '_std']:.4f}"
                          for metric in columns)] for k in REPEATED]
    r.table("五次验证的均值与样本标准差，各指标均按 0 至 1 计",
            ["配置", "准确率", "Macro-F1", "ROC-AUC"], rows, [25, 25, 25, 25], (1, 2, 3))
    top = max(REPEATED, key=lambda k: stats[k]["macro_f1_mean"])
    stable = min(REPEATED, key=lambda k: stats[k]["macro_f1_std"])
    r.p(f"按五次 Macro-F1 均值排序，{LABEL[top]} 最高（{stats[top]['macro_f1_mean']:.5f}）。"
        f"{LABEL[stable]} 的样本标准差最小（{stats[stable]['macro_f1_std']:.5f}）。"
        "样本标准差将离均差平方和除以 5 − 1 后开平方，数值越小，五次得分越集中。", "平均表现和波动")
    frozen, tuned = stats["textcnn_w2v_frozen"], stats["textcnn_w2v_tuned"]
    delta = [a - b for a, b in zip(tuned["values"], frozen["values"])]
    r.p(f"逐个种子比较，微调组在 {sum(d > 0 for d in delta)} 次训练中超过冻结组。"
        f"微调减冻结的 Macro-F1 平均差为 {statistics.mean(delta):+.5f}，"
        f"最小差为 {min(delta):+.5f}，最大差为 {max(delta):+.5f}。", "相同起点下的微调收益")
    r.p("五次训练共用同一批验证影评，因此只能衡量固定划分下的训练波动。"
        "若需考察样本构成变化对结论的影响，还需在多个独立划分上重新训练。")

    r.h("6.2　对同一条影评进行概率融合", page=True, level=2)
    r.p("将各模型对同一条影评给出的正类概率按权重相加，融合概率大于 0.5 时判为正面。"
        "先按影评编号对齐各次预测并核对真实标签，避免将不同影评的分数相加。")
    r.p("P 表示逻辑回归 P2 的正类概率。T 为五个种子的微调 TextCNN 概率均值，"
        "R 为五个种子的 BiLSTM 概率均值。两者均对每条影评先平均概率，再计算整体验证指标。")
    r.p("例如在卷积权重加倍的方案中，P 占 25%，五个 TextCNN 各占 10%，五个 BiLSTM 各占 5%。"
        "这样即使各类模型数量不同，也能单独控制每一类模型的总权重。")
    fusion = data["fusion"]
    rows = []
    for key, formula in FUSION.items():
        m = fusion[key]
        rows.append([formula, f"{m['accuracy']:.2%}", f"{m['macro_f1']:.5f}",
                     f"{m['roc_auc']:.5f}", m["fixed"], m["new_errors"]])
    r.table("验证集上的融合结果，误判变化相对种子 42 的微调 TextCNN（条）",
            ["融合方式", "准确率", "Macro-F1", "ROC-AUC", "纠正", "新增误判"],
            rows, [28, 13, 15, 15, 12, 17], (1, 2, 3, 4, 5))
    selected = data["winner"]
    best = fusion[selected]
    ref = runs["textcnn_w2v_tuned"]["macro_f1"]
    r.p(f"上述六种方案中验证 Macro-F1 最高的是 {FUSION[selected]}，得分 {best['macro_f1']:.5f}，"
        f"相对参照模型变化 {best['macro_f1'] - ref:+.5f}。该方案纠正 {best['fixed']} 条误判，"
        f"新增 {best['new_errors']} 条误判，判对总数变化 {best['fixed'] - best['new_errors']:+d} 条。",
        "方案选择")
    r.p(f"五个微调 TextCNN 分别评分后，Macro-F1 的均值为 {tuned['macro_f1_mean']:.5f}。"
        f"合并它们的预测概率再评分，Macro-F1 为 {fusion['cnn_mean']['macro_f1']:.5f}。"
        "前者描述训练一次通常能得到的分数，后者衡量同时使用五个模型做预测的效果。", "两种平均的区别")
    r.p("验证集同时用于早停和选择融合方案，分数存在选优偏差。"
        "测试时固定全部模型权重和分类阈值。")
    if "frozen_fusion" in data:
        groups = data["frozen_fusion"]
        r.h("6.3　冻结词向量对融合的影响", page=True, level=2)
        r.p("根据五次训练的结果，进一步考察冻结词向量能否改善融合表现。保留原定方案 A，"
            "在官方测试前增加 B、C 两组对照。三组均固定 BiLSTM 的总权重为 50%，"
            "同类网络的五个种子均分该类权重。")
        r.p("A 组把其余 50% 分给微调 TextCNN，B 组全部改用冻结 TextCNN。"
            "C 组将两类 TextCNN 各分配 25%，等价于将 A、B 两组的正类概率取算术平均。")
        rows = []
        for name, g in GROUPS.items():
            m = groups[g]
            rows.append([GROUP_LABELS[name], f"{m['accuracy']:.2%}", f"{m['macro_f1']:.5f}",
                         f"{m['roc_auc']:.5f}", m["errors"], m["fixed"], m["new_errors"]])
        r.table("词向量策略的验证结果，纠正和新增均以 A 组为参照（条）",
                ["方案", "准确率", "Macro-F1", "ROC-AUC", "误判", "纠正", "新增"],
                rows, [27, 13, 15, 15, 10, 10, 10], (1, 2, 3, 4, 5, 6))
        r.p("A、B 各用 10 个模型，便于比较冻结和微调。C 使用 15 个模型，"
            "比较时需同时考虑模型数量和推理成本。三组复用同一验证集，"
            "补充分析仅供探索，保留 A 组作为主方案。")


def final_evaluation(r, result, final, runs, p2, extended=None):
    r.h("7　锁定模型的官方测试结果", page=True)
    validation_scores = {"lr_p2": float(p2["macro_f1"]), **{k: m["macro_f1"] for k, m in runs.items()}}
    labels = LABEL
    if "ensemble_b" in final:
        labels = {**LABEL, **GROUP_LABELS}
        validation_scores.update({name: extended["frozen_fusion"][g]["macro_f1"]
                                  for name, g in GROUPS.items()})
        r.p("同一批 25,000 条官方测试影评用于评估 P2、两种单模型和三种融合方案。"
            "三组融合复用各模型对同一条影评的预测，测试结果不参与调参和模型选择。")
    elif "ensemble" in final:
        validation_scores["ensemble"] = extended["fusion"][extended["winner"]]["macro_f1"]
        r.p(f"在同一批 25,000 条官方测试影评上评估 P2、两种单模型及融合方案 "
            f"{FUSION[extended['winner']]}。所有配置均在读取测试集前锁定。")
    else:
        r.p("以下三组使用同一批 25,000 条官方测试影评。逻辑回归固定为 P2，另两组分别按各自架构的验证 "
            "Macro-F1 选定。测试结果只用于评价已锁定的配置。")
    rows, classes = [], []
    for name, m in final.items():
        val = validation_scores[name]
        rows.append([labels[name], f"{m['accuracy']:.2%}", f"{m['macro_f1']:.5f}",
                     f"{m['roc_auc']:.5f}", f"{m['macro_f1'] - val:+.5f}"])
        cm = m["confusion_matrix"]
        for i, label in enumerate(("负面", "正面")):
            tp, fp, fn = cm[i][i], cm[1-i][i], cm[i][1-i]
            classes.append([labels[name], label, f"{cm[i][0]:,}", f"{cm[i][1]:,}",
                            f"{tp / max(tp + fp, 1):.4f}", f"{tp / (tp + fn):.4f}",
                            f"{2*tp / (2*tp + fp + fn):.4f}"])
    r.table("官方测试指标及测试与验证的 Macro-F1 之差",
            ["模型", "准确率", "Macro-F1", "ROC-AUC", "相对验证差值"], rows,
            [32, 14, 17, 16, 21], (1, 2, 3, 4))
    r.table("测试集混淆计数（条）与逐类指标",
            ["模型", "真实", "判负", "判正", "精确率", "召回率", "F1"], classes,
            [30, 10, 12, 12, 13, 12, 11], (2, 3, 4, 5, 6))
    ref = final["lr_p2"]["macro_f1"]
    chosen = [name for name in final if name != "lr_p2" and name not in ("ensemble_b", "ensemble_c")]
    r.p("相对 P2，" + "，".join(f"{labels[k]} 的测试 Macro-F1 差值为 {final[k]['macro_f1'] - ref:+.5f}"
                                  for k in chosen) + "。验证与测试的差值同时受到样本构成和验证选优影响。")
    if "ensemble_b" in final:
        r.h("与原定融合方案的配对比较", level=2)
        control = final["ensemble"]
        changes = []
        for name in ("ensemble_b", "ensemble_c"):
            m = final[name]
            delta = (m["macro_f1"] - control["macro_f1"]) * 100
            net = sum(m["confusion_matrix"][i][i] - control["confusion_matrix"][i][i] for i in (0, 1))
            changes.append(f"{GROUPS[name]} 组的 Macro-F1 变化 {delta:+.3f} 个百分点，判对总数变化 {net:+d} 条")
        r.p("相对 A 组，" + "。".join(changes) + "。这些差值仅描述本次固定划分下的表现。")
        chart = "ensemble"
    else:
        chart = max(chosen, key=validation_scores.get)
    r.image(result / "final" / chart / "diagnostics.png",
            f"按验证分数选取的 {labels[chart]} 在官方测试集上的混淆矩阵与 ROC 曲线",
            4.8 if "ensemble" in final else 5.5)


def errors(r, result, selected, section):
    r.h(f"{section}　误判分析与改进方向", page=True)
    r.p("选择两条 P2 在验证集上较有把握却判断失误的影评，检查否定和评价对象的影响。"
        "逻辑回归中，词项对正类决策分数的贡献为该文档的 TF-IDF 值乘以回归系数。"
        "贡献可正可负，其单位为对数几率。数值与样本行号见项目实验记录 EXPERIMENTS.md。")
    r.h("案例一　局部称赞掩盖整体批评", level=2)
    r.p("第 478 条影评（4400_4.txt）实际为负面，P2 给出 93.82% 的正类概率。"
        "作者认可演员，却批评歌曲和喜剧效果。在 not his best 中，best 对全文正类分数的贡献为 +0.325，"
        "not 为 −0.111，全文的 great 还贡献了 +0.825。单词统计很难表达作者称赞的是演员还是整部电影。")
    r.h("案例二　否定贬义词传递温和肯定", level=2)
    r.p("第 4,698 条影评（2555_10.txt）实际为正面，P2 的正类概率只有 12.21%。"
        "作者指出影片的缺点后仍愿意给 7 至 8 分。wasn’t bad 展开后，not 和 bad 的全文贡献分别为 "
        "−0.492 和 −1.006。两项都拉低分数，单词模型缺少给 not bad 这个组合单独赋权的特征。")
    base_path = result / "evaluation" / "tfidf_lr_val_predictions.csv"
    if selected and base_path.exists():
        base = {s["review_id"]: s for s in read_csv(base_path)}
        rows = []
        for name in selected:
            path = result / "deep" / name / "predictions.csv"
            if not path.exists():
                continue
            pred = {s["id"]: s for s in read_csv(path)}
            if base.keys() != pred.keys() or any(base[k]["true_label"] != pred[k]["label"] for k in base):
                raise ValueError(f"验证集 ID 或标签未对齐，无法进行逐条比较 {name}")
            fixed = new = both = 0
            for key, s in pred.items():
                old_err = base[key]["P2_pred"] != s["label"]
                err = s["pred"] != s["label"]
                fixed += old_err and not err
                new += not old_err and err
                both += old_err and err
            rows.append([LABEL[name], *(f"{float(pred[k]['prob_positive']):.2%}" for k in
                        ("4400_4.txt", "2555_10.txt")), fixed, new, both])
        if rows:
            r.table("案例正类概率，以及与 P2 在全验证集上逐条比较的误差变化（条）",
                    ["模型", "案例一", "案例二", "纠正", "新增误判", "共同误判"],
                    rows, [33, 14, 14, 10, 15, 14], (1, 2, 3, 4, 5))
            r.p("案例一的正类概率不超过 50% 才是正确预测，案例二则需高于 50%。"
                "纠正数减新增误判数等于相对 P2 多判对的总数。个例只能提示机制，无法证明模型普遍理解否定。")
    r.h("下一轮实验如何验证解释", level=2)
    r.p("在相同划分和正则强度下，比较单词与单词加二元词组的 TF-IDF 模型。"
        "预先定义包含 not bad 等否定表达的子集，分别记录纠正和新增误判，并在全验证集复核。"
        "这可检验相邻词组特征的收益是否集中在否定表达上。")
    r.p("针对长影评，将保留前 512 词与首尾各保留 256 词进行配对比较，检查截断是否遗漏结尾的总评。"
        "随后换多个种子复现实验，报告均值与标准差。新的调参过程应另留独立评估数据。")


def closing(r, result, runs, final, section, extended=None):
    r.h(f"{section}　结论与复现说明", page=True)
    r.p("在本次固定划分中，展开缩写或过滤自定义停用词对逻辑回归整体准确率的影响有限。"
        "仅看总分会低估单条预测的变化。选择 P2 的依据是它在本次验证中取得最高的基线 Macro-F1，"
        "同时保留了较完整的词序，便于与局部卷积和双向序列编码比较。")
    if final:
        base = final["lr_p2"]["macro_f1"]
        num = sum(m["macro_f1"] > base for k, m in final.items() if k in PLAN)
        r.p(f"两组锁定的深度模型中，测试 Macro-F1 高于 P2 的有 {num} 组。"
            "各架构在候选数量、正则化强度和可见文本长度上存在差异。"
            "本轮只比较给定训练方案下的表现，尚不足以断定某一架构在其他数据上同样占优。")
        if "ensemble" in final:
            score = final["ensemble"]["macro_f1"]
            title = "原定融合方案 A" if "ensemble_b" in final else "融合方案"
            r.p(f"{title}的测试 Macro-F1 为 {score:.5f}，相对 P2 变化 {score - base:+.5f}。"
                "部署时还需考虑同时使用多个模型带来的推理时间和存储开销。")
    elif runs:
        r.p("深度模型的数值来自选择配置所用的验证集，可能高估模型对未见影评的表现。"
            "在完成锁定评估前，不能据此断言模型具有稳定的泛化优势。")
    else:
        r.p("深度模型尚无可纳入的正式验证记录。初稿仅给出模型、调参及消融设计，"
            "无法判断上下文建模或词向量预训练能否改善分类。")
    r.h("运行环境与文件", level=2)
    manifest = result / "deep" / "manifest.json"
    env = read_json(manifest).get("environment", {}) if runs and manifest.is_file() else {}
    if env:
        device = env.get("gpu") or env.get("device", "CPU")
        r.p(f"正式训练使用 Python {env['python']}、PyTorch {env['torch']}，设备为 {device}。")
    else:
        r.p("项目开发环境为 Windows、Python 3.12.10、PyTorch 2.11.0+cu128，"
            "显卡为 NVIDIA GeForce RTX 4070 Laptop GPU（8 GB）。")
    r.p("从项目根目录运行下列命令。深度训练读取已生成的训练与验证数据及基线模型。"
        "先核对 config/experiments.json 和数据划分记录，正式训练结束后检查 selection.json。"
        "最终评估仅在方案锁定后统一执行一次。")
    entries = [
        ["核对基线指标", "result/evaluation/tfidf_lr_val_summary.csv"],
        ["核对配对比较", "result/evaluation/tfidf_lr_val_mcnemar.csv"],
        ["训练和断点续训", r".\train_night.cmd"],
        ["核对选入模型", "result/deep/selection.json"],
    ]
    if extended:
        entries.extend([["多种子与融合实验", r".\train_extended.cmd"],
                        ["核对融合方案", "result/extended/selection.json"]])
    if "ensemble_b" in final:
        entries.extend([["冻结词向量补充实验", r".\run_frozen_fusion.cmd"],
                        ["核对 A、B、C 三组方案", "result/frozen_fusion/selection.json"]])
    entries.extend([["执行最终评估", r".\finalize.cmd"],
                    ["从已有结果重建报告", "python src/course_report.py"]])
    r.table("运行入口与复核证据", ["操作", "命令或记录"], entries, [37, 63])
    r.h("AI 使用声明", level=2)
    r.p("本项目使用 OpenAI Codex 辅助学习、编程与写作。前期由学生编写清洗、数据划分、基线和"
        "数据加载等代码，AI 提供原理讲解、检查和部分日志实现。后期 AI 参与实现深度模型、"
        "训练与评估流程、自动化检查和报告生成。报告中的实验数值来自项目记录。"
        "正式提交前需由作者核对数据、代码、实验解释和引用。")


def generate_report(root: Path, out_path: Path):
    """读取既有产物生成可编辑 DOCX。不会调用评估脚本。"""
    root, out_path = Path(root), Path(out_path)
    if out_path.suffix.lower() != ".docx":
        raise ValueError("输出文件应为 .docx")
    result = root / "result"
    split = read_json(result / "logs" / "split_info.json")
    records = sorted(read_csv(result / "evaluation" / "tfidf_lr_val_summary.csv"),
                     key=lambda x: x["experiment"])
    pairs = read_csv(result / "evaluation" / "tfidf_lr_val_mcnemar.csv")
    # 文字中涉及本次数据划分特有的长度、配对与案例。防止更换数据后沿用旧分析。
    if (split["train_size"], split["val_size"], split["random_seed"], split["overlap_count"]) != (19921, 4981, 42, 0):
        raise ValueError("数据划分已变化，请重新核对 EXPERIMENTS.md 中的长度与去重分析。")
    if ([rec["experiment"] for rec in records] != ["P1", "P2", "P3", "P4"]
            or [int(rec["val_errors"]) for rec in records] != [545, 543, 557, 556]
            or {s["before"] + s["after"]: (int(s["fixed"]), int(s["new_errors"])) for s in pairs}
            != {"P1P2": (16, 14), "P3P4": (18, 17), "P1P3": (83, 95), "P2P4": (89, 102)}):
        raise ValueError("基线结果已变化，请复核本次实验的误判案例与配对结论。")
    runs, final = read_results(result, split["val_size"])
    extended = read_extended(result, runs, final, split["val_size"])
    selected = selected_names(result / "deep", runs, final)
    status = "课程设计报告" if final else "验证阶段报告" if runs else "课程设计初稿"
    r = Report(status)
    p2 = records[1]
    introduction(r, split, p2, runs, final, extended)
    baseline(r, result, records, pairs)
    methods(r)
    if runs:
        validation(r, result / "deep", runs, p2, selected)
    if extended:
        extended_validation(r, extended, runs)
    if final:
        final_evaluation(r, result, final, runs, p2, extended)
    section = 6 + bool(runs) + bool(final)
    errors(r, result, selected, section)
    closing(r, result, runs, final, section + 1, extended)
    r.save(out_path)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "result" / "report" / "IMDB_report.docx")
    args = parser.parse_args()
    print("报告已保存", generate_report(ROOT, args.output))
