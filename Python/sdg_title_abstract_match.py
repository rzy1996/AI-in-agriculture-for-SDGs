import os
import re
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# 可选：关闭 Hugging Face symlink 警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


# 1. 清洗文本
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# 2. 拼接标题和摘要
def build_paper_text(title, abstract):
    title = clean_text(title)
    abstract = clean_text(abstract)

    if title and abstract:
        return f"Title: {title}. Abstract: {abstract}"
    elif title:
        return f"Title: {title}"
    elif abstract:
        return f"Abstract: {abstract}"
    else:
        return ""


# 3. 清洗关键词并拆分
def parse_keywords(keywords):
    keywords = clean_text(keywords).lower()
    if not keywords:
        return []

    # 支持 ; , ， ； | 等分隔符
    parts = re.split(r"[;,；，|]+", keywords)
    parts = [p.strip() for p in parts if p.strip()]
    return parts


# 4. 定义17个SDG描述
sdg_descriptions = {
    "SDG1": "End poverty in all its forms everywhere.",
    "SDG2": "End hunger, achieve food security and improved nutrition, and promote sustainable agriculture.",
    "SDG3": "Ensure healthy lives and promote well-being for all at all ages.",
    "SDG4": "Ensure inclusive and equitable quality education and promote lifelong learning opportunities for all.",
    "SDG5": "Achieve gender equality and empower all women and girls.",
    "SDG6": "Ensure availability and sustainable management of water and sanitation for all.",
    "SDG7": "Ensure access to affordable, reliable, sustainable and modern energy for all.",
    "SDG8": "Promote sustained, inclusive and sustainable economic growth, full and productive employment and decent work for all.",
    "SDG9": "Build resilient infrastructure, promote inclusive and sustainable industrialization and foster innovation.",
    "SDG10": "Reduce inequality within and among countries.",
    "SDG11": "Make cities and human settlements inclusive, safe, resilient and sustainable.",
    "SDG12": "Ensure sustainable consumption and production patterns.",
    "SDG13": "Take urgent action to combat climate change and its impacts.",
    "SDG14": "Conserve and sustainably use the oceans, seas and marine resources for sustainable development.",
    "SDG15": "Protect, restore and promote sustainable use of terrestrial ecosystems, sustainably manage forests, combat desertification, halt and reverse land degradation and halt biodiversity loss.",
    "SDG16": "Promote peaceful and inclusive societies, provide access to justice for all and build effective, accountable and inclusive institutions at all levels.",
    "SDG17": "Strengthen the means of implementation and revitalize the global partnership for sustainable development."
}


# 5. SDG关键词词典
# 先给你一版适合 AI + agriculture + sustainability 的通用版本
sdg_keyword_dict = {
    "SDG1": ["poverty", "income", "rural development", "livelihood", "smallholder", "farmer income"],
    "SDG2": ["agriculture", "crop", "yield", "food", "food security", "nutrition", "farm", "farming", "irrigation", "harvest", "soil fertility", "precision agriculture"],
    "SDG3": ["health", "well-being", "disease", "nutrition health", "food safety", "human health"],
    "SDG4": ["education", "teaching", "learning", "training", "curriculum", "classroom"],
    "SDG5": ["gender", "women", "female", "equality", "empowerment"],
    "SDG6": ["water", "irrigation", "wastewater", "water quality", "water management", "sanitation", "water use efficiency"],
    "SDG7": ["energy", "renewable energy", "solar", "bioenergy", "biogas", "electricity", "energy efficiency"],
    "SDG8": ["economic growth", "employment", "labour", "labor", "productivity", "efficiency", "decent work"],
    "SDG9": ["innovation", "infrastructure", "industry", "industrial", "robot", "robotics", "automation", "machinery", "intelligent equipment"],
    "SDG10": ["inequality", "equity", "inclusion", "inclusive development"],
    "SDG11": ["city", "urban", "settlement", "resilient city", "smart city"],
    "SDG12": ["consumption", "production", "resource efficiency", "waste", "recycling", "sustainable production", "food loss"],
    "SDG13": ["climate", "climate change", "carbon", "emission", "greenhouse gas", "adaptation", "mitigation"],
    "SDG14": ["ocean", "sea", "marine", "fishery", "aquaculture", "coastal"],
    "SDG15": ["ecosystem", "forest", "biodiversity", "land", "soil", "desertification", "land degradation", "terrestrial"],
    "SDG16": ["governance", "institution", "policy", "justice", "peace", "regulation"],
    "SDG17": ["partnership", "collaboration", "cooperation", "international cooperation", "stakeholder"]
}


# 6. 关键词打分函数
def keyword_score_by_sdg(keywords_text, sdg_keyword_dict):
    """
    根据 keywords 计算每个 SDG 的关键词分数，范围 0~1
    """
    keywords_list = parse_keywords(keywords_text)
    joined_text = " ".join(keywords_list).lower()

    keyword_scores = {}

    for sdg, kw_list in sdg_keyword_dict.items():
        hit_count = 0
        total_kw = len(kw_list)

        for kw in kw_list:
            kw = kw.lower().strip()
            if kw and kw in joined_text:
                hit_count += 1

        # 归一化到 0~1
        score = hit_count / total_kw if total_kw > 0 else 0.0

        # 为了避免极小命中没意义，可以稍微放大前几次命中的影响
        # 这里给一个上限保护
        score = min(score * 2.0, 1.0)

        keyword_scores[sdg] = score

    return keyword_scores


# 7. 加载模型
model = SentenceTransformer("all-mpnet-base-v2")

# 8. 先把17个SDG描述转成向量
sdg_names = list(sdg_descriptions.keys())
sdg_texts = list(sdg_descriptions.values())

sdg_embeddings = model.encode(
    sdg_texts,
    convert_to_tensor=True,
    normalize_embeddings=True
)


# 9. 读取论文数据
input_file = r"C:\Users\Dell\Desktop\AI in agriculture for SDGs\papers.xlsx"
df = pd.read_excel(input_file)

# 清洗列名
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.replace("\n", " ", regex=False)
    .str.replace("\ufeff", "", regex=False)
)

print("实际列名：", df.columns.tolist())

# 自动兼容中英文列名
column_map = {
    "题目": "title",
    "标题": "title",
    "title": "title",
    "摘要": "abstract",
    "abstract": "abstract",
    "关键词": "keywords",
    "keywords": "keywords",
    "keyword": "keywords"
}
df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

required_cols = ["title", "abstract", "keywords"]
missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(f"以下列在表中不存在，请检查列名：{missing_cols}；当前列名为：{df.columns.tolist()}")


# 10. 对每篇论文做匹配
results = []

for idx, row in df.iterrows():
    title = row["title"]
    abstract = row["abstract"]
    keywords = row["keywords"]

    paper_text = build_paper_text(title, abstract)

    if not paper_text:
        results.append({
            "title": title,
            "keywords": keywords,
            "Top1_SDG": None,
            "Top1_score": None,
            "Top2_SDG": None,
            "Top2_score": None,
            "Top3_SDG": None,
            "Top3_score": None
        })
        continue

    # 10.1 语义分数
    paper_embedding = model.encode(
        paper_text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    semantic_scores = util.cos_sim(paper_embedding, sdg_embeddings)[0]

    # 10.2 关键词分数
    kw_scores_dict = keyword_score_by_sdg(keywords, sdg_keyword_dict)

    # 10.3 融合分数
    # 可以先用这个权重：语义 85%，关键词 15%
    scored_sdgs = []
    for i, sdg in enumerate(sdg_names):
        semantic_score = float(semantic_scores[i])
        keyword_score = kw_scores_dict.get(sdg, 0.0)

        final_score = 0.85 * semantic_score + 0.15 * keyword_score

        scored_sdgs.append((
            sdg,
            final_score,
            semantic_score,
            keyword_score
        ))

    scored_sdgs.sort(key=lambda x: x[1], reverse=True)

    results.append({
        "title": title,
        "keywords": keywords,

        "Top1_SDG": scored_sdgs[0][0],
        "Top1_score": scored_sdgs[0][1],
        "Top1_semantic": scored_sdgs[0][2],
        "Top1_keyword": scored_sdgs[0][3],

        "Top2_SDG": scored_sdgs[1][0],
        "Top2_score": scored_sdgs[1][1],
        "Top2_semantic": scored_sdgs[1][2],
        "Top2_keyword": scored_sdgs[1][3],

        "Top3_SDG": scored_sdgs[2][0],
        "Top3_score": scored_sdgs[2][1],
        "Top3_semantic": scored_sdgs[2][2],
        "Top3_keyword": scored_sdgs[2][3]
    })


# 11. 保存结果
output_file = r"C:\Users\Dell\Desktop\AI in agriculture for SDGs\papers_sdg_results-keywords.xlsx"
result_df = pd.DataFrame(results)
result_df.to_excel(output_file, index=False)

print(f"处理完成，结果已保存到：{output_file}")