# Artificial intelligence in agriculture for sustainable development

[Data workbook](database/master%20table.xlsx) · [Figures](images/) · [Python scripts](Python/) · [R analysis](word_analysis/R-files/manual_cloud.R)

Which agricultural problems do researchers tackle with artificial intelligence (AI), and which of the 17 United Nations [Sustainable Development Goals (SDGs)](https://sdgs.un.org/goals) receive the most attention? This repository provides the data, code and figures for our systematic review of **1,024 peer-reviewed articles**.

## 1. Study overview

We searched the Web of Science Core Collection in August 2025. Of 3,018 initial records, 1,708 passed the SDG relevance screening. The final corpus comprised **740 research articles** and **284 reviews**. We analysed the two groups separately to distinguish the vocabulary of empirical studies from that of literature reviews.

We identified eight themes in the research articles. Forecasting (201 articles) and remote sensing (137) were the two largest. Across themes, 417 articles focused on crop production. Four goals accounted for 668 of the 740 primary SDG assignments (90.3%).

| Sustainable Development Goal                    | Research articles |
| ----------------------------------------------- | ----------------: |
| SDG 15 · Life on Land                           |               274 |
| SDG 2 · Zero Hunger                             |               172 |
| SDG 12 · Responsible Consumption and Production |               138 |
| SDG 6 · Clean Water and Sanitation              |                84 |

By comparison, just one research article had SDG 5 (Gender Equality) as its primary goal and one had SDG 10 (Reduced Inequalities). These counts describe research priorities. They do not measure the impact of AI on progress towards the goals.

## 2. Repository structure

```text
.
├── database/
│   └── master table.xlsx
├── images/
│   └── figure 1.tif … figure 5.tif
├── Python/
│   ├── pdf_extraction.py
│   ├── sdg_title_abstract_match.py
│   └── agriculture subfield match.py
├── word_analysis/
│   ├── R-files/
│   │   └── manual_cloud.R
│   └── text_files/
│       ├── research_words/
│       └── review_words/
├── LICENSE
└── README.md
```

## 3. Exploring the data

The [Excel workbook](database/master%20table.xlsx) is **Supplementary Data 1** of the manuscript. Open it in a spreadsheet application to explore the study without running any code.

| Worksheet                  | Contents                                                     |
| -------------------------- | ------------------------------------------------------------ |
| `master_table`             | One row per article, including publication metadata, SDG, agricultural subfield, research subject, AI method, task and thematic cluster |
| `research_clusters`        | Cluster assignments and representative words for 740 research articles |
| `review_clusters`          | Cluster assignments and representative words for 284 reviews |
| `SDGs keywords`            | Reference terms for the 17 SDGs and a miscellaneous category |
| `algorithms_abbreviations` | Algorithm names, abbreviations, AI types and tasks           |
| `research_ai_type_role`    | Article-level coding of algorithms, AI types and tasks for research articles |

**Follow one article across the files.** The numeric value in `Filename (.pdf)` links each workbook record to its text file. For example, article `40` is a [study of greenhouse farming](https://doi.org/10.3390/su162410958). The workbook links it to SDG 13 (Climate Action), places it in the *Forecasting* cluster and records a long short-term memory (LSTM) network as its AI method. The extracted nouns are in [40.txt](word_analysis/text_files/research_words/40.txt).

**Group articles by the workbook.** Each of the 1,024 IDs has one text file. The `research_words` folder contains all 740 research articles and 108 reviews. Use `Article Type` in `master_table` to separate the two groups. Cluster numbers are specific to each group.

### Figures from the manuscript

| Figure                     | What it shows                                                |
| -------------------------- | ------------------------------------------------------------ |
| [1](images/figure%201.tif) | Publication trends and the geographic distribution of first-author affiliations |
| [2](images/figure%202.tif) | Eight research themes and their indicator words in a detrended correspondence analysis (DCA) |
| [3](images/figure%203.tif) | AI tasks, such as classification and regression, across research themes |
| [4](images/figure%204.tif) | AI methods, such as deep learning and supervised machine learning, across research themes |
| [5](images/figure%205.tif) | Agricultural subfields and their associations with the 17 SDGs |

An article can report several AI methods or tasks, or leave them unspecified. Counts in Figures 3 and 4 can therefore differ from the number of articles.

## 4. Running the analyses

Download the repository with **Code → Download ZIP**, or clone it with Git.

```bash
git clone https://github.com/rzy1996/AI-in-agriculture-for-SDGs.git
cd AI-in-agriculture-for-SDGs
```

The scripts contain local Windows paths. Update the paths described below before running each script. The workbook records the study classifications, while the scripts support individual stages of the analysis.

### Prepare the inputs

The example below reads the workbook, prepares the input for both matching scripts and groups the text files for R. Install the required Python packages first.

```bash
python -m pip install pandas openpyxl sentence-transformers
```

<details>
<summary>Prepare papers.xlsx and separate the text files by article type</summary>


Run the following Python code from the repository root. It creates a new `work/` directory and leaves the source files unchanged. Use a fresh output directory for each run.

```python
from pathlib import Path
from shutil import copyfile
import pandas as pd

papers = pd.read_excel("database/master table.xlsx", sheet_name="master_table")
files = list(Path("word_analysis/text_files").glob("*/*.txt"))
texts = {int(path.stem): path for path in files}
ids = papers["Filename (.pdf)"].astype(int)
assert len(texts) == len(files) == len(papers) == 1024
assert set(ids) == set(texts)

work = Path("work")
work.mkdir(exist_ok=False)
columns = {"Article Title": "title", "Abstract": "abstract", "Keywords": "keywords"}
papers[list(columns)].rename(columns=columns).to_excel(work / "papers.xlsx", index=False)

for kind in ("Research", "Review"):
    folder = work / kind
    folder.mkdir()
    for article_id in ids[papers["Article Type"] == kind]:
        copyfile(texts[article_id], folder / f"{article_id}.txt")
    print(kind, len(list(folder.glob("*.txt"))))
```

The expected counts are `Research 740` and `Review 284`.

</details>

### Match articles to SDGs and agricultural subfields

Both scripts read the first worksheet of `papers.xlsx` with the columns `title`, `abstract` and `keywords`. Set `input_file` to `work/papers.xlsx` and choose a different `output_file` for each script. Both use [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) to compare titles and abstracts with category descriptions.

| Script                                                       | Scoring and output                                           |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| [SDG matching](Python/sdg_title_abstract_match.py)           | Ranks 17 goals using 85% cosine similarity and 15% keyword score. Exports the top three goals and their scores. |
| [Agricultural subfield matching](Python/agriculture%20subfield%20match.py) | Ranks seven subfields using 80% cosine similarity and 20% keyword score. Exports the top three subfields and the research subjects it identifies. |

The scripts define their own keyword dictionaries. Their outputs are ranked candidates. Use the workbook for the single primary SDG recorded for each article.

```bash
python Python/sdg_title_abstract_match.py
python "Python/agriculture subfield match.py"
```

### Analyse the article vocabulary in R

[manual_cloud.R](word_analysis/R-files/manual_cloud.R) constructs a word-frequency matrix, applies Ward’s hierarchical clustering, identifies indicator words and plots the DCA results. The script uses eight clusters and selects five words per cluster for the plot.

```r
install.packages(c("tm", "plyr", "cluster", "labdsv", "vegan",
                   "dendextend", "plotrix", "openxlsx"))
```

Run the script in an interactive R session, once for each article type. Set the first `setwd()` to the absolute path of `work/Research` or `work/Review`. Set the second to a separate, existing output directory for each run. Both runs write `all_articles_clusters.xlsx`.

<details>
<summary>Optional · Extract nouns from the original PDFs</summary>


The repository includes processed noun lists. To repeat extraction, supply your own copies of the source PDFs and set `pdf_folder` and `txt_folder` in [pdf_extraction.py](Python/pdf_extraction.py). Use the article IDs as PDF filenames and choose a new output directory.

```bash
python -m pip install pymupdf nltk spacy tqdm
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng stopwords wordnet
python -m spacy download en_core_web_sm
python Python/pdf_extraction.py
```

The script extracts machine-readable text, filters and lemmatises English nouns, and writes one UTF-8 text file per PDF.

</details>

## 5. Citation and licence

When using these materials, please cite the accompanying manuscript and identify the repository revision you used.

> Rui, Z., Zhang, Z., Mhamed, M. & Abdelhamid, M. A. *Artificial intelligence in agriculture for sustainable development*. Manuscript.

The code is available under the [MIT License](LICENSE). Third-party publications remain subject to their respective rights and terms of use.
