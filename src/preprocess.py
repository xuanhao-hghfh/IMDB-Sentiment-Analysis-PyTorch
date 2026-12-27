import random
import re
from pathlib import Path
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from functools import lru_cache

"""文本预处理"""

STEMMER = PorterStemmer()

#文本清洗
def clean_text(text: str):
    text = text.lower()
    text = re.sub(r"[‘’]","'",text)#中文单引号替换为英文单引号。是[‘’]不是[‘ ’]!!!
    # 用空格替换标签，避免把 good<br>movie 两侧的词粘成 goodmovie。
    text = re.sub(r"<!--.*?-->+"," ", text,flags=re.S)#去HTML注释,flags=re.S使得“.”可以跨行匹配注释
    text = re.sub(r"</?(?:br|i|em|hr|b|strong|p|u)\s*/?>", " ", text)#去HTML标签
    text = re.sub(r"\s+", " ", text)#空字符
    text = text.strip()
    return text

#缩写处理,处理清洗后的文本
def expand_contractions(text: str):
    # 先处理 won't 等不规则形式，再展开常见否定缩写。保留有多种解释的 'd 和 's。
    text = re.sub(r"won['’]t\b", "will not", text)
    text = re.sub(r"can['’]t\b", "cannot", text)
    text = re.sub(r"(?<!\bai)(?<!\bsha)n['’]t\b", " not", text)
    text = re.sub(r"['’]ve\b", " have", text)
    text = re.sub(r"['’]re\b", " are", text)
    text = re.sub(r"['’]ll\b", " will", text)
    text = re.sub(r"i['’]m\b", "i am", text)
    return text

#tokoen分词
def tokenize(text: str):#可使用白名单+首尾清除的方法消除单词前后的引号, 此处使用零宽断言
    # keep = "(?<=[a-z])'(?=[a-z])"
    # pattern = "[^" + keep + r"\w\s]+"
    # 零宽断言只检查撇号左右的字符。这样能去掉 'good' 两端的引号，同时保留 i'd 中的撇号。
    pattern = re.compile(
        r"""
        (?<![a-z])'    # 左侧没有字母的撇号
        |
        '(?![a-z])     # 右侧没有字母的撇号
        |
        [^\w\s']       # 白名单以外的字符
        """,
        re.VERBOSE
    )
    tokens = pattern.sub(" ", text)
    tokens = tokens.split()
    return tokens

#自定义停用词表
def custom_stopwords() -> set[str]:
    stop_words = set(stopwords.words('english'))
    negation_words = {
        "no", "not", "nor", "never", "cannot", "neither", "nothing", "nobody", "nowhere", "hardly",
        "barely", "without", "yet", "very", "really", "quite", "rather", "pretty", "fairly", "extremely",
        "absolutely", "completely", "totally", "utterly", "almost", "nearly", "hardly", "barely",
        "scarcely", "slightly", "somewhat", "a little", "too", "so", "enough", "much", "more", "less",
        "most", "least", "partly", "largely", "fully"
    }
    # 保留否定缩写
    negative_contractions = {
        word for word in stop_words if word.endswith("n't")
    }
    contrast_words = {
        "but", "however", "although", "though"
    }
    # 从停用词表中移除否定、程度和转折词，让过滤后的文本仍能区分 good 和 not good。
    stop_words = stop_words - negation_words - contrast_words - negative_contractions
    return stop_words

#过滤停用词
def remove_stopwords(tokens: list[str], stop_words: set[str]) -> list[str]:
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return filtered_tokens

#单个单词词干提取，带缓存
# 同一词形反复出现时直接复用词干，减少重复计算，同时保留词序和出现次数。
@lru_cache(maxsize=None)
def stem_word(token: str)-> str:
    return STEMMER.stem(token)

#词干提取
def stem_tokens(tokens: list[str]) -> list[str]:
    stemmed = []
    for token in tokens:
        stemmed.append(stem_word(token))
    return stemmed

STOP_WORDS = custom_stopwords()

#文本预处理流程
def preprocess(text: str ,expand: bool = True, delStopWords: bool = True) ->list[str]:
    # print("正在进行文本预处理")
    text = clean_text(text)#清洗
    if expand:#缩写
        text = expand_contractions(text)
    token = tokenize(text)#分词
    if delStopWords:#停用词过滤
        token = remove_stopwords(token,STOP_WORDS)
    # 先按原词形匹配停用词，再用 Porter 算法合并词形，例如 played 和 playing 都会变成 play。
    stems = stem_tokens(token)
    return stems

#测试函数
def oriText():
    #文本清洗示例
    # text = "  This MOVIE is GREAT!!!<br /><br />I didn't   expect it.  "
    # print(clean_text(text))
    """this movie is great!!! i didn't expect it."""

    # 缩写示例
    # text=["i don't like it","i can't recommend it","it wasn't good","i didn’t enjoy it",
    #       "this movie is amazing","i'm not like it","they're like it ","you'll like it",
    #       "i wasn't like it","i'd like it"]
    # printText = [expand_contractions(t) for t in text]
    # print(printText)

    # text = text = "i do not 'like this movie!' it's boring. 10/10 i'd"
    # print(tokenize(text))
    # """ 'i', 'do', 'not', 'like', 'this', 'movie',
    # "it's", 'boring', '10', '10', "i'd" """

    # nltk.download("stopwords")
    #完整的stopwords
    """['a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'am', 'an', 'and', 'any', 'are', 
    'aren', "aren't", 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 
    'but', 'by', 'can', 'couldn', "couldn't", 'd', 'did', 'didn', "didn't", 'do', 'does', 'doesn', 
    "doesn't", 'doing', 'don', "don't", 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 
    'hadn', "hadn't", 'has', 'hasn', "hasn't", 'have', 'haven', "haven't", 'having', 'he', "he'd", "he'll", 
    "he's", 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'i', "i'd", "i'll", "i'm", 
    "i've", 'if', 'in', 'into', 'is', 'isn', "isn't", 'it', "it'd", "it'll", "it's", 'its', 'itself', 'just', 
    'll', 'm', 'ma', 'me', 'mightn', "mightn't", 'more', 'most', 'mustn', "mustn't", 'my', 'myself', 'needn',
     "needn't", 'no', 'nor', 'not', 'now', 'o', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 
     'ours', 'ourselves', 'out', 'over', 'own', 're', 's', 'same', 'shan', "shan't", 'she', "she'd", 
     "she'll", "she's", 'should', "should've", 'shouldn', "shouldn't", 'so', 'some', 'such', 't', 'than', 
     'that', "that'll", 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 
     "they'd", "they'll", "they're", "they've", 'this', 'those', 'through', 'to', 'too', 'under', 'until', 
     'up', 've', 'very', 'was', 'wasn', "wasn't", 'we', "we'd", "we'll", "we're", "we've", 'were', 'weren', 
     "weren't", 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why', 'will', 'with', 'won', 
     "won't", 'wouldn', "wouldn't", 'y', 'you', "you'd", "you'll", "you're", "you've", 'your', 'yours', 
     'yourself', 'yourselves']"""
    stop_words = set(stopwords.words('english'))
    print(f"stop words length: {len(stop_words)}\n"
          f"{sorted(stop_words)[:20]}\n"
          f"{"not" in stop_words}\n"
          f"{"no" in stop_words}\n"
          f"{"very" in stop_words}\n"
          f"{"never" in stop_words}\n")
    """stop words length: 198
    ['a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'am', 'an', 'and', 'any', 'are', 'aren', "aren't", 'as', 'at', 'be', 'because', 'been']
    True
    True
    True
    False"""

    stemmer = PorterStemmer()
    words = [
        "play", "playing", "played", "plays",
        "movie", "movies",
        "love", "loving", "loved",
        "good", "better", "best",
        "happy", "happiness", "unhappy"
    ]
    for word in words:
        print(stemmer.stem(word))
        """play play play play movi movi love love love good better best happi happi unhappi"""


def main():
    root = Path(__file__).resolve().parent.parent / "data/raw/aclImdb/train/"
    neg = Path(root / "neg")
    pos = Path(root / "pos")

    neg_txt = list(neg.glob("*.txt"))
    neg_preprocess_text = [preprocess(text.read_text(encoding="utf-8"))
                      for text in neg_txt]

    pos_txt = list(pos.glob("*.txt"))
    pos_preprocess_text = [preprocess(text.read_text(encoding="utf-8"))
                      for text in pos_txt]
    # print(neg_preprocess_text[random.randint(0, len(neg_clean_text) - 1)])

    return neg_preprocess_text, pos_preprocess_text

if __name__ == "__main__":
    # oriText()
    main()

