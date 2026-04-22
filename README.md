# 💘 LLM vs Human Romantic Preferences Study

This repository explores the **differences and alignment** between **Large Language Models (LLMs)** and **human respondents** in romantic attitudes and mate selection preferences.

It provides a full pipeline for:

* Processing large-scale **cross-cultural dating datasets**
* Sampling and constructing **user demographic profiles**
* Generating **LLM-based survey responses**
* Comparing **LLM vs human behavioral patterns**

---

## ⚙️ Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 📂 Dataset Structure

The dataset should be organized as follows:

```
dating/
└── large_scale_cross_cultural_dataset/
    ├── data_description/
    ├── dataset/
    └── survey/
```

### Description

* `dataset/Final_dataset.csv` — Main user-level dataset
* `survey/` — Survey questionnaires
* `data_description/` — Metadata and documentation

---

## 👤 Extract User Profiles (JSON)

Generate structured JSON files representing user demographics for LLM input:

```bash
python generate_demographics_to_json.py
```

### 🚧 TODO

* Improve data cleaning logic for demographic fields
* Standardize missing value handling and encoding

---

## 🎯 Sample 10,000 Users

Randomly sample **10,000 users** from the full dataset to create a manageable and representative subset.

```bash
python sample_10k_profiles.py
```

### Input

```
dating/large_scale_cross_cultural_dataset/dataset/Final_dataset.csv
```

### Sampling Criteria

* Fixed random seed: `42`
* Users must have at least **5 non-empty demographic attributes**

### Output

* `output/demographics_subset_10k.json` — Sampled user profiles
* `output/selected_profile_indices_10k.csv` — Selected indices

### 🚧 TODO

* Improve sampling strategy:

  * Stratified sampling across demographic groups
  * Incorporate response duration filtering
* Validate sample completeness and balance
* Add descriptive statistics and distribution plots

---

## 🤖 Generate LLM Responses

### 1. Prepare Required Files

* `survey_prompt_clean.txt`
  *(Currently hardcoded due to earlier inconsistencies)*

* Pretrained model:

```
model/<MODEL_NAME>
```

### 🚧 TODO

* Expand survey prompts for broader coverage
* Support multiple LLMs for comparative analysis


### 2. Run Generation

```bash
# Navigate to project directory
cd /data/jingxuanzhang/dating

# Default (multi-GPU)
./run.sh

# Specify output directory and GPUs
./run.sh <OUTPUT_FOLDER> [GPU_IDS]

# Examples
./run.sh output/answers_20251218_multigpu_auto
./run.sh my_run "0,1,2,3,4,5,6,7"
./run.sh my_run "0,1,2,3" --model_id /path/to/model
```

---

## 📊 Analysis

**Notebook:** `analysis.ipynb`

This notebook analyzes **LLM-generated responses**, for example:

```
output/answers_mistral_0316/batch_00000.txt
```

---

### 🔍 Key Steps

* **Data Cleaning**
  Extract structured scores from raw LLM outputs *(needs refinement)*

* **Data Integration**
  Combine LLM responses with **human responses** (sampled 10k users)

* **Research Questions (RQs)**
  Analyze alignment and divergence between LLMs and humans across key dimensions

---

### 🚧 TODO

* Improve answer parsing and cleaning pipeline
* Explore more advanced statistical methods:

  * Mixed-effects models
  * Distributional comparison (e.g., KS test)
  * Individual-level alignment metrics
