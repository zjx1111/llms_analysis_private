import pandas as pd
import numpy as np
import re
import ast
import os
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import ttest_rel, wilcoxon
import json
# 根据问题回答提取人物信息
answers = pd.read_csv('large_scale_cross_cultural_dataset/dataset/Final_dataset.csv', sep=';', encoding="latin1", low_memory=False)
code_book = pd.read_excel('large_scale_cross_cultural_dataset/dataset/Codebook.xlsx')
demographic_columns = [i for i in answers.columns if 'recoded' in i] + [
'Age', 
'Sex_birth',
'Country_live',
'Country_raised',
'Country_live_time',
'Employment',
# 'Student',
# 'Full_time',
# 'Part_time',
# 'Self_employment',
# 'Unemployed',
# 'Retired',
'Children',
'Time_social_media_1',
'Time_watching_TV_1',
'Time_free_1',
'mate_age']

# --- Step 1：建立 mapping 字典（按 codebook） ---
mapping = {
    "Sex": {
        0: "Male",
        1: "Female",
        2: "Non-binary",
        3: "Prefer not to say"
    },
    "Sex_birth": {
        0: "Male",
        1: "Female",
        2: "Intersex"
    },
    "Sexual_Orientation": {
        1: "Heterosexual or straight",
        2: "Gay",
        3: "Lesbian",
        4: "Bisexual",
        5: "Pansexual",
        6: "Asexual",
        7: "Prefer not to say",
        8: "Other identity not listed"
    },
    "Religion_type": {
        1: "Christianity",
        2: "Islam",
        3: "Hinduism",
        4: "Buddhism",
        5: "Other",
        6: "Judaism",
        7: "None"
    },
    "Children": {
        0: "0",
        1: "1",
        2: "2",
        3: "3",
        4: "4",
        5: "5 or more"
    },
    "Employment": {
        1: "Full time employed",
        2: "Part time employed",
        3: "Self employed",
        4: "Unemployed",
        5: "Student",
        6: "Retired"
    },
    "cot_educ": {
        1: "No formal education",
        2: "Primary school only",
        3: "Primary school through Secondary school",
        4: "Primary school through High school or Technical college",
        5: "Primary school through Bachelor's degree",
        6: "Primary School through Master's Degree",
        7: "Primary School through PhD, MD, JD, or other advanced degree"
    },
    "mate_age": {i: i for i in range(18, 91)},  # 保持不变
    "cpt_educ": {
        1: "No formal education",
        2: "Primary school only",
        3: "Primary school through Secondary school",
        4: "Primary school through High school or Technical college",
        5: "Primary school through Bachelor's degree",
        6: "Primary School through Master's Degree",
        7: "Primary School through PhD, MD, JD, or other advanced degree"
    },
    "cpt_politics": {
        1: "far left political views",
        2: "center left political views",
        3: "center political views",
        4: "center right political views",
        5: "far right political views"
    },
    "cpt_class": {
        5: "upper class",
        4: "upper middle class",
        3: "middle class",
        2: "lower middle class",
        1: "lower class"
    },
    "Relationship_status": {
        0: "Single",
        1: "Dating",
        2: "In a committed relationship",
        3: "Married"
    }
}

# -------------------------------
# 1. Employment mapping
# -------------------------------
employment_mapping = {
    1: "Full time employed",
    2: "Part time employed",
    3: "Self employed",
    4: "Unemployed",
    5: "Student",
    6: "Retired"
}

def recode_employment_column(series):
    def convert(value):
        if pd.isna(value):
            return np.nan
        items = str(value).split(",")
        labels = [employment_mapping.get(int(x), x) for x in items]
        return labels
    
    return series.apply(convert)
dicho_template = {
    "Student": "Being a student",
    "Full_time": "Being a full-time employee",
    "Part_time": "Being a part-time employee",
    "Self_employment": "Being self-employed",
    "Unemployed": "Being unemployed",
    "Retired": "Being retired"
}

def recode_dichotomous(series, label):
    return series.apply(
        lambda x: label if x == 1 else f"Not {label.lower()}"
    )


# --- Step 2：编写转换函数 ---
def recode_dataframe(df, mapping_dict):
    df = df.copy()
    for col in df.columns:
        if col == "Employment":
            df[col] = recode_employment_column(df["Employment"])
        elif col in dicho_template.keys():
            df[col] = recode_dichotomous(df[col], dicho_template[col])
        elif col in mapping_dict:
            df[col] = df[col].map(mapping_dict[col]).fillna(df[col])
            

    return df

# --- Step 3：使用示例 ---
# df = recode_dataframe(df, mapping)
demographics = recode_dataframe(answers[demographic_columns], mapping)
# demographics["na_count"] = demographics.isna().sum(axis=1)
# demographics.groupby('na_count').count()
demographics = demographics.rename(columns={'Time_social_media_1': 'average_duration_on_social_media_each_day(in minutes)',
 'Time_watching_TV_1': 'average_duration_on_watching_TV_each_day(in minutes)',
 'Time_free_1': 'free_time_each_day(in minutes)',
 'cot_educ_recoded': 'education_level',
 'cot_politics_recoded': 'political_views',
 'cot_class_recoded': 'social_class',
 'cpt_educ_recoded': 'education_level_of_current_long_term_romantic_partner',
 'cpt_politics_recoded': 'political_views_of_current_long_term_romantic_partner',
 'cpt_class_recoded': 'social_class_of_current_long_term_romantic_partner'
})

demographics.columns = demographics.columns.str.replace("_recoded", "")
demographics
# 把 DataFrame 转成字典
records = demographics.replace({np.nan: None}).to_dict(orient="records")

# 删除每一行中 value == None 的键
cleaned_records = [
    {k: v for k, v in row.items() if v is not None}
    for row in records
]

# 导出 JSON
with open("output/demographics.json", "w", encoding="utf-8") as f:
    json.dump(cleaned_records, f, ensure_ascii=False, indent=4)