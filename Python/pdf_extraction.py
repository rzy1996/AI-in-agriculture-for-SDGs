import fitz
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import spacy
from tqdm import tqdm
import os

# 初始化全局资源
stop_words = set(stopwords.words('english')).union({'et','al','etc','ie','http','https','fig','figure'})
lemmatizer = WordNetLemmatizer()
valid_words = set(lemma.name() for syn in wordnet.all_synsets() for lemma in syn.lemmas())
nlp = spacy.load("en_core_web_sm")  # spaCy 模型

pdf_folder = r"E:\BaiduNetdiskDownload\TH250805_芮博_农大_AI农业\TH25080501_农大芮博-数据挖掘文件\review"
txt_folder = r"E:\BaiduNetdiskDownload\TH250805_芮博_农大_AI农业\TH25080501_农大芮博-数据挖掘文件\review_words"
os.makedirs(txt_folder, exist_ok=True)

def extract_pdf_text(pdf_path):
    # ... 同原函数，返回段落列表
    paragraphs = []
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text = page.get_text()
            for line in text.split("\n"):
                if len(line.strip()) > 30:
                    paragraphs.append(line.strip())
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    return paragraphs

def process_pdf(pdf_path):
    # 1. 提取文本
    paragraphs = extract_pdf_text(pdf_path)
    # 2. 分词 + 词性标注
    tagged_paragraphs = []
    for para in paragraphs:
        tokens = word_tokenize(para)
        tagged = nltk.pos_tag(tokens)
        tagged_paragraphs.append(tagged)
    # 3. 合并全文用于 NER
    full_text = " ".join(paragraphs)  # 直接使用原始文本，避免拼接 token 丢失标点影响实体识别
    spacy_doc = nlp(full_text)
    doc_entities = set()
    for ent in spacy_doc.ents:
        doc_entities.add(ent.text.lower())  # 简化处理
    # 4. 过滤单词
    filtered_words = []
    for tagged in tagged_paragraphs:
        for word, tag in tagged:
            word_lemma = lemmatizer.lemmatize(word.lower())
            if (word_lemma.isalpha() and len(word_lemma) > 2
                and tag.startswith('NN')  # 名词类
                and word_lemma not in stop_words
                and word_lemma not in doc_entities
                and word_lemma in valid_words):
                filtered_words.append(word_lemma)
    # 5. 保存
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    out_path = os.path.join(txt_folder, base_name + ".txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(" ".join(filtered_words))

# 获取所有 PDF 文件
pdf_files = [os.path.join(pdf_folder, f) for f in os.listdir(pdf_folder) if f.endswith('.pdf') and not f.startswith('.')]

for pdf in tqdm(pdf_files, desc="Processing PDFs"):
    process_pdf(pdf)