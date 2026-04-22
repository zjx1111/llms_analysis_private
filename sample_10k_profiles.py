import pandas as pd
import json

SEED = 42
N_SAMPLE = 10000

DEMOGRAPHICS_PATH = "output/demographics.json"

# ===== 1 读取 answers =====

answers = pd.read_csv(
    "large_scale_cross_cultural_dataset/dataset/Final_dataset.csv",
    sep=";",
    encoding="latin1",
    low_memory=False
)

# ===== 2 demographic columns =====

demographic_columns = [i for i in answers.columns if "recoded" in i] + [
    "Age",
    "Sex_birth",
    "Country_live",
    "Country_raised",
    "Country_live_time",
    "Employment",
    "Children",
    "Time_social_media_1",
    "Time_watching_TV_1",
    "Time_free_1",
    "mate_age",
]

demographic_columns = [c for c in demographic_columns if c in answers.columns]


# ===== 3 计算 demographic completeness =====

answers["demo_non_null"] = answers[demographic_columns].notna().sum(axis=1)


# ===== 4 过滤至少5个字段 =====

answers_filtered = answers[answers["demo_non_null"] >= 5]


# ===== 5 随机抽样 10000 =====

sample_indices = answers_filtered.sample(
    n=N_SAMPLE,
    random_state=SEED
).index.tolist()


print("sampled profiles:", len(sample_indices))


# ===== 6 读取 demographics.json =====

with open(DEMOGRAPHICS_PATH, "r", encoding="utf-8") as f:
    demographics_json = json.load(f)

if isinstance(demographics_json, list):
    profiles = demographics_json
else:
    profiles = [demographics_json]


# ===== 7 根据 index 取 subset =====

profiles_subset = [profiles[i] for i in sample_indices if i < len(profiles)]


print("profiles subset:", len(profiles_subset))


# ===== 8 保存 subset =====

with open("output/demographics_subset_10k_2.json", "w", encoding="utf-8") as f:
    json.dump(profiles_subset, f, ensure_ascii=False, indent=2)


# ===== 9 保存 index（方便复现实验）=====

pd.Series(sample_indices).to_csv(
    "output/selected_profile_indices_10k_2.csv",
    index=False
)
