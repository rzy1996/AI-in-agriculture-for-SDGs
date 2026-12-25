import os
import re
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# 可选：关闭 Hugging Face symlink 警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


# =========================
# 1. 文本清洗函数
# =========================
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# =========================
# 2. 拼接标题和摘要
# =========================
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


# =========================
# 3. 清洗关键词并拆分
# =========================
def parse_keywords(keywords):
    keywords = clean_text(keywords).lower()
    if not keywords:
        return []

    # 支持 ; , ， ； | 等分隔符
    parts = re.split(r"[;,；，|]+", keywords)
    parts = [p.strip() for p in parts if p.strip()]
    return parts


# =========================
# 4. 定义7个农业子领域描述
# =========================
subfield_descriptions = {
    "Crop Production": (
        "Research related to crop cultivation, planting, sowing, irrigation, fertilization, "
        "pest and disease control, harvesting, yield prediction, precision agriculture, "
        "field management, and crop production systems."
    ),
    "Agricultural Input Manufacturing": (
        "Research related to the design, manufacturing, development, optimization, and intelligent "
        "production of agricultural machinery, farm equipment, robots, sensors, fertilizers, pesticides, "
        "seeds, feed, and other agricultural input products."
    ),
    "Agricultural Ecological Protection": (
        "Research related to agricultural ecology, soil conservation, water resource protection, "
        "biodiversity, carbon emissions, climate adaptation, pollution control, land degradation, "
        "ecosystem restoration, and sustainable environmental management in agriculture."
    ),
    "Agricultural Product Processing": (
        "Research related to post-harvest handling, storage, preservation, drying, grading, sorting, "
        "packaging, transportation, quality assessment, food processing, and value-added processing "
        "of agricultural products."
    ),
    "Animal Husbandry": (
        "Research related to livestock farming, animal production, breeding, feeding, disease monitoring, "
        "animal welfare, precision livestock farming, smart feeding systems, and intelligent management "
        "of cattle, pigs, sheep, poultry, and other farm animals."
    ),
    "Forestry": (
        "Research related to forest resources, tree cultivation, silviculture, forest ecology, forest monitoring, "
        "forest fire detection, biodiversity conservation in forests, forest management, and sustainable use "
        "of forest ecosystems."
    ),
    "Fishery": (
        "Research related to fisheries, aquaculture, fish farming, aquatic animal production, water quality monitoring, "
        "feeding management in aquaculture, marine and freshwater resource management, and sustainable fishery systems."
    )
}


# =========================
# 5. 农业子领域关键词词典
# 现在这些关键词会在 title + abstract + keywords 中共同匹配
# =========================
subfield_keyword_dict = {
    "Crop Production": [
        "crop", "crops", "planting", "cultivation", "sowing", "seeding", "harvest", "harvesting",
        "yield", "yield prediction", "field", "farmland", "farm", "precision agriculture",
        "smart agriculture", "irrigation", "fertilization", "fertiliser", "fertilizer",
        "soil fertility", "crop monitoring", "disease detection", "pest detection",
        "weed detection", "crop growth", "phenotyping", "canopy", "farmland management",
        "orchard", "greenhouse", "maize", "wheat", "rice", "soybean", "corn", "cotton",
        "vegetable", "fruit", "horticulture"
    ],
    "Agricultural Input Manufacturing": [
        "agricultural machinery", "farm machinery", "agricultural equipment", "farm equipment",
        "tractor", "harvester", "seeder", "transplanter", "sprayer", "drone", "uav",
        "robot", "robotics", "end-effector", "manipulator", "automation", "intelligent equipment",
        "sensor", "biosensor", "machine vision", "embedded system", "control system",
        "manufacturing", "industrial design", "equipment design", "machinery design",
        "fertilizer", "fertiliser", "pesticide", "agrochemical", "seed technology",
        "seed coating", "feed production", "input production", "agricultural inputs",
        "mechatronics", "precision machinery"
    ],
    "Agricultural Ecological Protection": [
        "ecology", "agricultural ecology", "ecosystem", "ecological protection", "soil",
        "soil health", "soil quality", "soil conservation", "water conservation",
        "water quality", "water management", "biodiversity", "carbon", "carbon emission",
        "carbon sequestration", "climate change", "climate adaptation", "climate mitigation",
        "pollution", "non-point source pollution", "land degradation", "desertification",
        "ecological restoration", "environmental monitoring", "sustainability",
        "sustainable agriculture", "resource use efficiency", "nutrient runoff",
        "greenhouse gas", "methane", "nitrogen", "ecosystem services", "habitat",
        "resilience", "conservation"
    ],
    "Agricultural Product Processing": [
        "post-harvest", "postharvest", "processing", "food processing", "product processing",
        "storage", "preservation", "drying", "dehydration", "cooling", "cold chain",
        "sorting", "grading", "packing", "packaging", "transportation", "logistics",
        "quality assessment", "quality detection", "freshness", "shelf life",
        "food quality", "food safety", "fruit processing", "vegetable processing",
        "grain processing", "milling", "extraction", "fermentation", "value-added",
        "agricultural products", "produce", "post-harvest loss", "food loss reduction"
    ],
    "Animal Husbandry": [
        "animal husbandry", "livestock", "livestock farming", "precision livestock farming",
        "cattle", "cow", "dairy", "beef", "pig", "swine", "sheep", "goat", "poultry",
        "chicken", "broiler", "layer", "duck", "animal production", "animal breeding",
        "feeding", "feed intake", "animal nutrition", "ruminant", "barn", "housing",
        "animal welfare", "disease monitoring", "estrus detection", "oestrus detection",
        "health monitoring", "behaviour monitoring", "behavior monitoring",
        "smart livestock", "precision feeding", "manure management"
    ],
    "Forestry": [
        "forestry", "forest", "forest resources", "silviculture", "tree", "trees",
        "woodland", "timber", "forest ecology", "forest monitoring", "forest management",
        "forest fire", "fire detection", "wildfire", "canopy monitoring", "tree species",
        "reforestation", "afforestation", "deforestation", "forest biodiversity",
        "carbon sink", "forest carbon", "remote sensing of forests", "tree growth",
        "forest inventory", "habitat conservation", "ecosystem restoration"
    ],
    "Fishery": [
        "fishery", "fisheries", "aquaculture", "fish farming", "aquatic", "aquatic animals",
        "marine", "freshwater", "pond", "water quality", "dissolved oxygen", "feeding",
        "feeding management", "fish", "shrimp", "crab", "shellfish", "seafood",
        "aquatic environment", "stock assessment", "marine resources", "fish detection",
        "aquaculture monitoring", "smart aquaculture", "sustainable fishery",
        "fishing", "net cage", "recirculating aquaculture system", "ras"
    ]
}


# =========================
# 5.5 各子领域研究对象词典
# =========================
subfield_object_dict = {
    "Crop Production": [
        "wheat", "rice", "maize", "corn", "soybean", "cotton", "barley", "sorghum",
        "tomato", "potato", "cucumber", "pepper", "lettuce", "onion", "garlic",
        "apple", "orange", "banana", "grape", "strawberry", "tea", "coffee",
        "rapeseed", "canola", "sunflower", "peanut", "cassava", "sugarcane",
        "horticultural crop", "fruit", "vegetable", "crop", "crops", "soil", "nut",
        "coffee"
    ],
    "Agricultural Input Manufacturing": [
        "tractor", "harvester", "seeder", "transplanter", "sprayer", "drone", "uav",
        "robot", "manipulator", "end-effector", "sensor", "camera", "fertilizer",
        "fertiliser", "pesticide", "seed", "feed", "machinery", "equipment", "hardware",
        "model", "device", "instrument", "insecticide", "system", "fertilizer", "IoT",
        "testbed", "pump", "tank", "robot arm", "end effector", "material", "platform",
        "supply chain", "actuator", "controller", "turbine", "plastic", "vehicle", "framework",
        "biochar", "harvesting system"
    ],
    "Agricultural Ecological Protection": [
        "soil", "water", "farmland", "ecosystem", "biodiversity", "forest soil",
        "groundwater", "river", "watershed", "wetland", "land", "cropland",
        "climate", "carbon", "nitrogen", "phosphorus"
    ],
    "Agricultural Product Processing": [
        "wheat", "rice", "maize", "corn", "soybean", "milk", "meat", "fruit",
        "vegetable", "apple", "potato", "tomato", "tea", "coffee", "grain",
        "food", "agricultural products", "produce", "fungus", "bioadsorbent",
        "pesticide", "byproduct"
    ],
    "Animal Husbandry": [
        "dairy cow", "beef cattle", "cattle", "cow", "pig", "swine", "sheep", "goat",
        "chicken", "broiler", "layer", "duck", "goose", "buffalo", "horse",
        "livestock", "poultry", "ruminant", "ranch", "dairy farm", "animal", "dairy farming",
        "milk", "milk-producing", "manure"
    ],
    "Forestry": [
        "eucalyptus", "poplar", "bamboo", "pine", "fir", "spruce", "oak",
        "forest", "tree", "trees", "woodland", "landscape", "palm"
    ],
    "Fishery": [
        "shrimp", "crab", "shellfish", "salmon", "tilapia", "carp", "water quality",
        "catfish", "trout", "eel", "oyster", "mussel", "fish", "aquatic animals", "aquaculture",
        "fishery", "seawater", "crayfish", "marine life", "tuna"
    ]
}


# =========================
# 6. 子领域关键词打分函数
# 改动点：不再只看 keywords，而是同时看 title + abstract + keywords
# =========================
def keyword_score_by_category(title, abstract, keywords, keyword_dict):
    """
    根据 title + abstract + keywords 计算每个类别的关键词分数，范围 0~1
    """
    title_text = clean_text(title).lower()
    abstract_text = clean_text(abstract).lower()
    keywords_text = clean_text(keywords).lower()

    full_text = " ".join([title_text, abstract_text, keywords_text])

    keyword_scores = {}

    for category, kw_list in keyword_dict.items():
        hit_count = 0
        total_kw = len(kw_list)

        for kw in kw_list:
            kw = kw.lower().strip()
            if not kw:
                continue

            # 用单词边界匹配，减少误匹配
            pattern = r"\b" + re.escape(kw) + r"\b"
            if re.search(pattern, full_text):
                hit_count += 1

        score = hit_count / total_kw if total_kw > 0 else 0.0

        # 适度放大命中影响
        score = min(score * 2.0, 1.0)

        keyword_scores[category] = score

    return keyword_scores


# =========================
# 6.5 研究对象抽取函数
# =========================
def extract_research_object(title, abstract, keywords, category, object_dict):
    text = " ".join([
        clean_text(title).lower(),
        clean_text(abstract).lower(),
        clean_text(keywords).lower()
    ])

    candidate_objects = object_dict.get(category, [])
    candidate_objects = sorted(candidate_objects, key=len, reverse=True)

    matched_objects = []
    for obj in candidate_objects:
        # obj_pattern = r"\b" + re.escape(obj.lower()) + r"\b"
        obj_pattern = r"\b" + re.escape(obj.lower()) + r"(?:s|es)?\b"
        if re.search(obj_pattern, text):
            matched_objects.append(obj)

    if matched_objects:
        return matched_objects[0]

    return "Unknown"


# =========================
# 7. 加载模型
# =========================
print("正在加载 Sentence-BERT 模型...")
model = SentenceTransformer("all-mpnet-base-v2")


# =========================
# 8. 编码子领域描述
# =========================
subfield_names = list(subfield_descriptions.keys())
subfield_texts = list(subfield_descriptions.values())

print("正在编码农业子领域描述...")
subfield_embeddings = model.encode(
    subfield_texts,
    convert_to_tensor=True,
    normalize_embeddings=True
)


# =========================
# 9. 读取论文数据
# =========================
input_file = r"C:\Users\Dell\Desktop\AI in agriculture for SDGs\papers.xlsx"
output_file = r"C:\Users\Dell\Desktop\AI in agriculture for SDGs\papers_subfield_with_object_results-8-2.xlsx"

print(f"正在读取文件：{input_file}")
df = pd.read_excel(input_file)

df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.replace("\n", " ", regex=False)
    .str.replace("\ufeff", "", regex=False)
)

print("实际列名：", df.columns.tolist())

column_map = {
    "题目": "title",
    "标题": "title",
    "title": "title",
    "Title": "title",
    "摘要": "abstract",
    "abstract": "abstract",
    "Abstract": "abstract",
    "关键词": "keywords",
    "keyword": "keywords",
    "keywords": "keywords",
    "Keywords": "keywords"
}

df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

required_cols = ["title", "abstract", "keywords"]
missing_cols = [col for col in required_cols if col not in df.columns]
if missing_cols:
    raise ValueError(
        f"以下列在表中不存在，请检查列名：{missing_cols}；当前列名为：{df.columns.tolist()}"
    )


# =========================
# 10. 分类并抽取研究对象
# =========================
results = []

print("开始进行农业子领域分类与研究对象抽取...")

for idx, row in df.iterrows():
    title = row["title"]
    abstract = row["abstract"]
    keywords = row["keywords"]

    paper_text = build_paper_text(title, abstract)

    if not paper_text:
        results.append({
            "title": title,
            "abstract": abstract,
            "keywords": keywords,

            "Top1_Category": None,
            "Top1_Object": None,
            "Top1_score": None,
            "Top1_semantic": None,
            "Top1_keyword": None,

            "Top2_Category": None,
            "Top2_Object": None,
            "Top2_score": None,
            "Top2_semantic": None,
            "Top2_keyword": None,

            "Top3_Category": None,
            "Top3_Object": None,
            "Top3_score": None,
            "Top3_semantic": None,
            "Top3_keyword": None
        })
        continue

    # 10.1 语义分数
    paper_embedding = model.encode(
        paper_text,
        convert_to_tensor=True,
        normalize_embeddings=True
    )
    semantic_scores = util.cos_sim(paper_embedding, subfield_embeddings)[0]

    # 10.2 关键词分数
    # 改动点：这里传入 title, abstract, keywords
    kw_scores_dict = keyword_score_by_category(title, abstract, keywords, subfield_keyword_dict)

    # 10.3 融合分数
    scored_categories = []

    for i, category in enumerate(subfield_names):
        semantic_score = float(semantic_scores[i])
        keyword_score = kw_scores_dict.get(category, 0.0)

        # 可以按需要调整权重
        final_score = 0.8 * semantic_score + 0.2 * keyword_score

        scored_categories.append((
            category,
            final_score,
            semantic_score,
            keyword_score
        ))

    scored_categories.sort(key=lambda x: x[1], reverse=True)

    top1_category = scored_categories[0][0]
    top2_category = scored_categories[1][0]
    top3_category = scored_categories[2][0]

    top1_object = extract_research_object(title, abstract, keywords, top1_category, subfield_object_dict)
    top2_object = extract_research_object(title, abstract, keywords, top2_category, subfield_object_dict)
    top3_object = extract_research_object(title, abstract, keywords, top3_category, subfield_object_dict)

    results.append({
        "title": title,
        "abstract": abstract,
        "keywords": keywords,

        "Top1_Category": top1_category,
        "Top1_Object": top1_object,
        "Top1_score": scored_categories[0][1],
        "Top1_semantic": scored_categories[0][2],
        "Top1_keyword": scored_categories[0][3],

        "Top2_Category": top2_category,
        "Top2_Object": top2_object,
        "Top2_score": scored_categories[1][1],
        "Top2_semantic": scored_categories[1][2],
        "Top2_keyword": scored_categories[1][3],

        "Top3_Category": top3_category,
        "Top3_Object": top3_object,
        "Top3_score": scored_categories[2][1],
        "Top3_semantic": scored_categories[2][2],
        "Top3_keyword": scored_categories[2][3]
    })

    if (idx + 1) % 20 == 0:
        print(f"已处理 {idx + 1}/{len(df)} 篇论文")


# =========================
# 11. 保存结果
# =========================
result_df = pd.DataFrame(results)
result_df.to_excel(output_file, index=False)

print(f"\n处理完成，结果已保存到：{output_file}")
print("分类与研究对象抽取完成。")