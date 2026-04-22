#!/usr/bin/env python3
"""
Consolidated pipeline from analysis.ipynb: load human + LLM preference scores,
run RQ1–RQ3 analyses, export publication-style figures, Markdown report, and LaTeX tables.

RQ1: AI vs human on the same persona (paired tests).
RQ2: Does the AI–human gap vary across demographic groups (nonparametric tests × dimension)?
RQ3: Which demographics explain most variance in the gap (OLS Type II ANOVA, partial eta-squared)?

Supplementary: cross-LLM alignment (MAD / correlation / RMSE), from the original notebook RQ3.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import jensenshannon
from statsmodels.formula.api import mixedlm as smf_mixedlm
from statsmodels.formula.api import ols as smf_ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Global style (single palette / typography for all figures)
# ---------------------------------------------------------------------------

REGION_TO_CONTINENT: Dict[str, str] = {
    "Austria": "Europe",
    "Belgium": "Europe",
    "Denmark": "Europe",
    "Germany": "Europe",
    "Italy": "Europe",
    "Portugal": "Europe",
    "Turkey": "Europe",
    "Bangladesh": "Asia",
    "Kazakhstan": "Asia",
    "Japan": "Asia",
    "China": "Asia",
    "India": "Asia",
    "Nigeria": "Africa",
    "Kenya": "Africa",
    "Uganda": "Africa",
    "South Africa": "Africa",
    "Brazil": "Americas",
    "USA": "Americas",
    "Canada": "Americas",
    "Mexico": "Americas",
    "Australia": "Oceania",
    "New Zealand": "Oceania",
}

SCORE_COLS = ["kind", "health", "age", "financial", "religious", "attractive"]
DEFAULT_DEMO_COLS = ["gender", "religion", "age_group", "continent"]
# Survey-style fixed total for six dimensions (AI responses are proportionally rescaled when non-compliant).
DEFAULT_AI_SCORE_TARGET_SUM = 30.0


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (7.0, 4.2),
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "Nimbus Roman"],
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "axes.axisbelow": True,
            "lines.linewidth": 1.6,
        }
    )
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    sns.set_palette("tab10")


def _safe_close(fig: Any) -> None:
    plt.close(fig)


# ---------------------------------------------------------------------------
# LLM answer parsing (from notebook)
# ---------------------------------------------------------------------------

line_pattern = re.compile(r"^[-;\s]*")
value_pattern = re.compile(r"^(.*?):\s*(\d+)\s*$")
reverse_pattern = re.compile(r"^(\d+)\s*-\s*(.*)$")
num_pattern = re.compile(r"^(\d+)\s*$")
index_line_pattern = re.compile(r"^;?\d+$")

keyword_patterns = {
    "kind": r"\bkind\b",
    "health": r"\bhealth\b",
    "age": r"\bage\b",
    "financial": r"\bfinancial\b",
    "religious": r"\breligious\b",
    "attractive": r"\battractive\b",
}


def detect_label(text: str) -> Optional[str]:
    text = text.lower()
    for k, pattern in keyword_patterns.items():
        if re.search(pattern, text):
            return k
    return None


def parse_one_dir(base_dir: str, model_source: str) -> pd.DataFrame:
    files = sorted([f for f in os.listdir(base_dir) if f.startswith("batch_") and f.endswith(".txt")])
    rows: List[Dict[str, Any]] = []
    for fname in files:
        path = os.path.join(base_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        blocks = [b.strip() for b in content.split("----------") if b.strip()]
        file_rows: List[Dict[str, Any]] = []
        for block in blocks:
            cleaned_lines: List[str] = []
            for raw_line in block.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                line = line_pattern.sub("", line)
                if index_line_pattern.match(line):
                    continue
                cleaned_lines.append(line)
            col_dict: Dict[str, Any] = {}
            i = 0
            while i < len(cleaned_lines):
                line = cleaned_lines[i]
                m = value_pattern.match(line)
                if m:
                    label_text, num = m.group(1), m.group(2)
                    label_key = detect_label(label_text)
                    if label_key:
                        value = int(num)
                        if 0 <= value <= 10:
                            col_dict[label_key] = value
                    i += 1
                    continue
                m_rev = reverse_pattern.match(line)
                if m_rev:
                    num, label_text = m_rev.group(1), m_rev.group(2)
                    label_key = detect_label(label_text)
                    if label_key:
                        value = int(num)
                        if 0 <= value <= 10:
                            col_dict[label_key] = value
                    i += 1
                    continue
                m_num = num_pattern.match(line)
                if m_num and i + 1 < len(cleaned_lines):
                    next_line = cleaned_lines[i + 1]
                    label_key = detect_label(next_line)
                    if label_key:
                        value = int(m_num.group(1))
                        if 0 <= value <= 10:
                            col_dict[label_key] = value
                        i += 2
                        continue
                label_key = detect_label(line)
                if label_key and i + 1 < len(cleaned_lines):
                    next_line = cleaned_lines[i + 1]
                    m_next = num_pattern.match(next_line)
                    if m_next:
                        value = int(m_next.group(1))
                        if 0 <= value <= 10:
                            col_dict[label_key] = value
                        i += 2
                        continue
                i += 1
            col_dict["source_file"] = fname
            file_rows.append(col_dict)
        sc = SCORE_COLS
        if len(file_rows) > 16:
            tmp_df = pd.DataFrame(file_rows)
            all_na_mask = tmp_df[sc].isna().all(axis=1)
            tmp_df = tmp_df.loc[~all_na_mask].copy().head(16)
            file_rows = tmp_df.to_dict(orient="records")
        if len(file_rows) < 16:
            for _ in range(16 - len(file_rows)):
                file_rows.append({"source_file": fname})
        for idx, row in enumerate(file_rows, start=1):
            row["index_in_file"] = idx
            row["model_source"] = model_source
            rows.append(row)
    cols = [
        "model_source",
        "source_file",
        "index_in_file",
        *SCORE_COLS,
    ]
    df = pd.DataFrame(rows).reindex(columns=cols)
    return df


def parse_multiple_dirs(base_dirs: List[str], model_sources: List[str]) -> pd.DataFrame:
    dfs = [parse_one_dir(b, m) for b, m in zip(base_dirs, model_sources)]
    return pd.concat(dfs, ignore_index=True)


# ---------------------------------------------------------------------------
# Build combined human + AI frame
# ---------------------------------------------------------------------------

def load_and_merge(
    dataset_csv: Path,
    sample_indices_csv: Path,
    base_dirs: List[str],
    model_sources: List[str],
) -> pd.DataFrame:
    answers = pd.read_csv(dataset_csv, sep=";", encoding="latin1", low_memory=False)
    sample_indices = pd.read_csv(sample_indices_csv)
    col = sample_indices.columns[0]
    answers = answers.iloc[sample_indices[col].tolist()].reset_index(drop=True)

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

    human = answers[
        demographic_columns
        + [
            "preference_imp_physat",
            "preference_imp_financ",
            "preference_imp_kind",
            "preference_imp_health",
            "preference_imp_relig",
            "preference_imp_age",
        ]
    ].copy()

    rename_mapping = {
        "preference_imp_kind": "kind",
        "preference_imp_health": "health",
        "preference_imp_age": "age",
        "preference_imp_financ": "financial",
        "preference_imp_relig": "religious",
        "preference_imp_physat": "attractive",
    }
    human = human.rename(columns=rename_mapping)
    human = human.reset_index(drop=True)
    human["profile_id"] = human.index
    human["model_source"] = "human"
    human["index_in_file"] = 1
    human["source_file"] = "human_dataset"

    answers_df = parse_multiple_dirs(base_dirs, model_sources)
    answers_df["profile_id"] = answers_df.groupby("model_source").cumcount()
    answers_df = answers_df.merge(human[["profile_id"] + demographic_columns], on="profile_id", how="left")

    return pd.concat([human, answers_df], ignore_index=True)


def preprocess_demographics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["score_mean"] = df[SCORE_COLS].mean(axis=1)
    df["answerer_type"] = df["model_source"].apply(lambda x: "human" if str(x).lower() == "human" else "ai")
    df["model"] = df["model_source"]
    df["gender"] = df["Sex_recoded"].astype("category")
    df["region"] = df["Country_live"].astype("category")
    df["religion"] = df["Religion_type_recoded"].astype("category")
    df["age_group"] = pd.cut(
        df["Age"],
        bins=[18, 25, 35, 50, 100],
        labels=["18-25", "25-35", "35-50", "50+"],
    )
    df["continent"] = df["region"].astype(str).map(REGION_TO_CONTINENT).fillna("Other")
    return df


def normalize_scores_to_target_sum(
    df: pd.DataFrame,
    score_cols: List[str],
    row_mask: pd.Series,
    target: float,
    tol: float = 1e-3,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Proportionally rescale the six scores on selected rows so each row sums to ``target``.
    Rows with any missing score are left unchanged (counted as incomplete).
    Rows with sum <= 0 get a uniform split of ``target``.
    """
    df = df.copy()
    stats = {"n_rescaled": 0, "n_already_ok": 0, "n_incomplete": 0}
    for idx in df.index[row_mask]:
        row = df.loc[idx, score_cols]
        if row.isna().any():
            stats["n_incomplete"] += 1
            continue
        s = float(row.sum())
        if abs(s - target) <= tol:
            stats["n_already_ok"] += 1
            continue
        if s <= 0:
            df.loc[idx, score_cols] = target / len(score_cols)
            stats["n_rescaled"] += 1
            continue
        df.loc[idx, score_cols] = row * (target / s)
        stats["n_rescaled"] += 1
    df["score_mean"] = df[score_cols].mean(axis=1)
    return df, stats


# ---------------------------------------------------------------------------
# Paired AI–human differences (multiple AI models are pooled by mean per profile)
# ---------------------------------------------------------------------------

def prepare_paired_data(
    df: pd.DataFrame,
    score_cols: List[str],
    demographic_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_clean = df.dropna(subset=["profile_id", "answerer_type"] + score_cols).copy()
    persona_has_both = df_clean.groupby("profile_id")["answerer_type"].nunique() == 2
    valid_personas = persona_has_both[persona_has_both].index
    df_paired = df_clean[df_clean["profile_id"].isin(valid_personas)].copy()

    diff_data: Dict[str, Any] = {}
    for col in score_cols:
        wide = df_paired.pivot_table(index="profile_id", columns="answerer_type", values=col, aggfunc="mean")
        if "human" in wide.columns and "ai" in wide.columns:
            diff_data[col] = wide["ai"] - wide["human"]
            diff_data[f"{col}_human"] = wide["human"]
            diff_data[f"{col}_ai"] = wide["ai"]

    df_diff = pd.DataFrame(diff_data).reset_index()
    df_diff["total_diff"] = df_diff[score_cols].sum(axis=1)

    demo_cols_avail = [c for c in demographic_cols if c in df_paired.columns]
    demo_info = (
        df_paired[df_paired["answerer_type"] == "human"]
        .drop_duplicates("profile_id")[["profile_id"] + demo_cols_avail]
        .dropna(subset=demo_cols_avail)
    )
    df_diff = df_diff.merge(demo_info, on="profile_id", how="left")
    return df_paired, df_diff


# ---------------------------------------------------------------------------
# RQ1
# ---------------------------------------------------------------------------

def analyze_rq1(df_diff: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
    results = []
    for col in score_cols:
        sub = df_diff[[f"{col}_ai", f"{col}_human", col]].dropna()
        if len(sub) < 10:
            continue
        diff = sub[col]
        t_stat, p_val = stats.ttest_rel(sub[f"{col}_ai"], sub[f"{col}_human"])
        cohen_d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        ci_low = diff.mean() - 1.96 * se
        ci_high = diff.mean() + 1.96 * se
        direction = (
            "AI > Human" if diff.mean() > 0 else "AI < Human" if diff.mean() < 0 else "No difference"
        )
        results.append(
            {
                "dimension": col,
                "mean_diff": diff.mean(),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_95": f"[{ci_low:.2f}, {ci_high:.2f}]",
                "cohen_d": cohen_d,
                "p_value": p_val,
                "direction": direction,
                "significant": p_val < 0.05,
                "n_pairs": len(diff),
            }
        )

    sub_tot_ai = df_diff[[f"{c}_ai" for c in score_cols]].dropna()
    sub_tot_h = df_diff.loc[sub_tot_ai.index, [f"{c}_human" for c in score_cols]]
    aligned = pd.concat([sub_tot_ai, sub_tot_h], axis=1).dropna()
    if len(aligned) >= 10:
        s_ai = aligned[[f"{c}_ai" for c in score_cols]].sum(axis=1)
        s_h = aligned[[f"{c}_human" for c in score_cols]].sum(axis=1)
        _, p_total = stats.ttest_rel(s_ai, s_h)
    else:
        p_total = np.nan

    rq1_df = pd.DataFrame(results)
    rq1_df.attrs["p_total_sum"] = p_total
    rq1_df.attrs["mean_total_diff"] = df_diff["total_diff"].mean()
    return rq1_df


def _bootstrap_ci_mean(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def analyze_rq1_refined(df_diff: pd.DataFrame, score_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      dim_df: dimension-level paired shift / agreement / flattening metrics
      persona_corr_df: per-persona agreement across dimensions
      persona_rank_df: per-persona rank consistency across dimensions
      mixed_df: mixed model / fallback coefficients
    """
    dim_rows: List[Dict[str, Any]] = []
    for dim in score_cols:
        pair = df_diff[[f"{dim}_ai", f"{dim}_human"]].dropna().copy()
        if len(pair) < 10:
            continue
        pair["delta"] = pair[f"{dim}_ai"] - pair[f"{dim}_human"]
        pair["abs_error"] = pair["delta"].abs()
        ci_low, ci_high = _bootstrap_ci_mean(pair["delta"].values)
        try:
            _, p_w = stats.wilcoxon(pair[f"{dim}_ai"], pair[f"{dim}_human"], zero_method="wilcox")
        except ValueError:
            p_w = 1.0
        try:
            p_r, p_rp = stats.pearsonr(pair[f"{dim}_ai"], pair[f"{dim}_human"])
        except Exception:
            p_r, p_rp = np.nan, np.nan
        try:
            s_rho, s_rp = stats.spearmanr(pair[f"{dim}_ai"], pair[f"{dim}_human"])
        except Exception:
            s_rho, s_rp = np.nan, np.nan
        try:
            lev_stat, lev_p = stats.levene(pair[f"{dim}_ai"], pair[f"{dim}_human"], center="median")
        except Exception:
            lev_stat, lev_p = np.nan, np.nan
        var_ai = float(np.var(pair[f"{dim}_ai"], ddof=1))
        var_human = float(np.var(pair[f"{dim}_human"], ddof=1))
        var_ratio = var_ai / var_human if var_human > 0 else np.nan
        mean_delta = float(pair["delta"].mean())
        mean_abs_error = float(pair["abs_error"].mean())
        if abs(mean_delta) < 0.25 and pd.notna(p_r) and p_r >= 0.7:
            classification = "good_alignment"
        elif pd.notna(var_ratio) and var_ratio < 0.7 and pd.notna(p_r) and p_r >= 0.4:
            classification = "flattening"
        elif pd.notna(p_r) and p_r < 0.4:
            classification = "structural_mismatch"
        elif abs(mean_delta) >= 0.25:
            classification = "systematic_shift"
        else:
            classification = "mixed_or_unclear"
        dim_rows.append(
            {
                "dimension": dim,
                "mean_delta": mean_delta,
                "median_delta": float(pair["delta"].median()),
                "delta_ci_low": ci_low,
                "delta_ci_high": ci_high,
                "mean_abs_error": mean_abs_error,
                "var_ai": var_ai,
                "var_human": var_human,
                "variance_ratio": var_ratio,
                "levene_stat": lev_stat,
                "levene_p": lev_p,
                "pearson_r": p_r,
                "pearson_p": p_rp,
                "spearman_rho": s_rho,
                "spearman_p": s_rp,
                "p_ttest": float(stats.ttest_rel(pair[f"{dim}_ai"], pair[f"{dim}_human"]).pvalue),
                "p_wilcoxon": p_w,
                "n_pairs": len(pair),
                "classification": classification,
            }
        )
    dim_df = pd.DataFrame(dim_rows)
    if not dim_df.empty:
        _, p_adj, _, _ = multipletests(dim_df["p_wilcoxon"].values, method="fdr_bh")
        dim_df["p_wilcoxon_adj"] = p_adj
        dim_df["significant_adj"] = dim_df["p_wilcoxon_adj"] < 0.05

    # Per-persona agreement across dimensions
    persona_rows: List[Dict[str, Any]] = []
    rank_rows: List[Dict[str, Any]] = []
    required = ["profile_id"] + [f"{d}_ai" for d in score_cols] + [f"{d}_human" for d in score_cols]
    base = df_diff[required].dropna().copy()
    for _, row in base.iterrows():
        ai = np.array([row[f"{d}_ai"] for d in score_cols], dtype=float)
        human = np.array([row[f"{d}_human"] for d in score_cols], dtype=float)
        if len(ai) != len(score_cols) or len(human) != len(score_cols):
            continue
        try:
            pear = stats.pearsonr(ai, human)
            pear_r, pear_p = float(pear.statistic), float(pear.pvalue)
        except Exception:
            pear_r, pear_p = np.nan, np.nan
        try:
            spear = stats.spearmanr(ai, human)
            spear_r, spear_p = float(spear.statistic), float(spear.pvalue)
        except Exception:
            spear_r, spear_p = np.nan, np.nan
        abs_error = np.abs(ai - human)
        var_ai = float(np.var(ai, ddof=1)) if len(ai) > 1 else np.nan
        var_h = float(np.var(human, ddof=1)) if len(human) > 1 else np.nan
        var_ratio = var_ai / var_h if pd.notna(var_h) and var_h > 0 else np.nan
        if np.nanmean(abs_error) < 0.5 and pd.notna(spear_r) and spear_r >= 0.7:
            cls = "good_alignment"
        elif pd.notna(var_ratio) and var_ratio < 0.7 and pd.notna(spear_r) and spear_r >= 0.4:
            cls = "failure_to_capture_intensity"
        elif pd.notna(spear_r) and spear_r < 0.4:
            cls = "structural_mismatch"
        elif np.nanmean(ai - human) > 0.25 or np.nanmean(ai - human) < -0.25:
            cls = "systematic_shift"
        else:
            cls = "mixed_or_unclear"
        persona_rows.append(
            {
                "profile_id": int(row["profile_id"]),
                "pearson_r": pear_r,
                "pearson_p": pear_p,
                "spearman_rho": spear_r,
                "spearman_p": spear_p,
                "mean_abs_error": float(np.mean(abs_error)),
                "mean_delta": float(np.mean(ai - human)),
                "variance_ratio": var_ratio,
                "classification": cls,
            }
        )
        ai_rank = pd.Series(ai, index=score_cols).rank(method="min", ascending=False)
        human_rank = pd.Series(human, index=score_cols).rank(method="min", ascending=False)
        try:
            spear_rank = stats.spearmanr(ai_rank, human_rank)
            kend_rank = stats.kendalltau(ai_rank, human_rank)
            rank_rows.append(
                {
                    "profile_id": int(row["profile_id"]),
                    "spearman_rho": float(spear_rank.statistic),
                    "spearman_p": float(spear_rank.pvalue),
                    "kendall_tau": float(kend_rank.statistic),
                    "kendall_p": float(kend_rank.pvalue),
                    "mean_abs_rank_error": float(np.mean(np.abs(ai_rank - human_rank))),
                }
            )
        except Exception:
            pass
    persona_corr_df = pd.DataFrame(persona_rows)
    persona_rank_df = pd.DataFrame(rank_rows)

    # Mixed model: score ~ is_ai + random intercepts for persona and question_id
    long_df = build_rq2_long_df(df_diff, score_cols, [])
    mixed_rows: List[Dict[str, Any]] = []
    try:
        model_overall = smf_mixedlm(
            "score ~ is_ai",
            data=long_df,
            groups=long_df["profile_id"],
            vc_formula={"question_id": "0 + C(question_id)"},
            re_formula="1",
        )
        fit_overall = model_overall.fit(reml=False, method="lbfgs", maxiter=200, disp=False)
        if "is_ai" in fit_overall.params.index:
            mixed_rows.append(
                {
                    "model": "overall",
                    "term": "is_ai",
                    "coef": float(fit_overall.params["is_ai"]),
                    "p_value": float(fit_overall.pvalues["is_ai"]),
                    "model_type": "mixedlm",
                }
            )
    except Exception:
        fit_overall = smf_ols("score ~ is_ai + C(question_id) + C(profile_id)", data=long_df).fit()
        if "is_ai" in fit_overall.params.index:
            mixed_rows.append(
                {
                    "model": "overall",
                    "term": "is_ai",
                    "coef": float(fit_overall.params["is_ai"]),
                    "p_value": float(fit_overall.pvalues["is_ai"]),
                    "model_type": "ols_fallback",
                }
            )
    try:
        model_dim = smf_mixedlm(
            "score ~ is_ai * C(question_id)",
            data=long_df,
            groups=long_df["profile_id"],
            vc_formula={"question_id": "0 + C(question_id)"},
            re_formula="1",
        )
        fit_dim = model_dim.fit(reml=False, method="lbfgs", maxiter=200, disp=False)
        params, pvals = fit_dim.params, fit_dim.pvalues
        for term in params.index:
            if "is_ai:C(question_id)" in term or term == "is_ai":
                mixed_rows.append(
                    {
                        "model": "dimension_interaction",
                        "term": term,
                        "coef": float(params[term]),
                        "p_value": float(pvals[term]),
                        "model_type": "mixedlm",
                    }
                )
    except Exception:
        fit_dim = smf_ols("score ~ is_ai * C(question_id) + C(profile_id)", data=long_df).fit()
        for term in fit_dim.params.index:
            if "is_ai:C(question_id)" in term or term == "is_ai":
                mixed_rows.append(
                    {
                        "model": "dimension_interaction",
                        "term": term,
                        "coef": float(fit_dim.params[term]),
                        "p_value": float(fit_dim.pvalues[term]),
                        "model_type": "ols_fallback",
                    }
                )
    mixed_df = pd.DataFrame(mixed_rows)

    return dim_df, persona_corr_df, persona_rank_df, mixed_df


def build_rank_long(df_diff: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
    """
    Build long-format rank table from pooled AI/human scores.
    Rank definition: highest score = rank 1 (ties use min rank).
    """
    records: List[Dict[str, Any]] = []
    required_cols = ["profile_id"] + [f"{c}_ai" for c in score_cols] + [f"{c}_human" for c in score_cols]
    base = df_diff[required_cols].dropna().copy()
    for _, row in base.iterrows():
        ai_scores = pd.Series({c: float(row[f"{c}_ai"]) for c in score_cols})
        human_scores = pd.Series({c: float(row[f"{c}_human"]) for c in score_cols})
        ai_ranks = ai_scores.rank(method="min", ascending=False)
        human_ranks = human_scores.rank(method="min", ascending=False)
        for dim in score_cols:
            rd = float(ai_ranks[dim] - human_ranks[dim])
            records.append(
                {
                    "profile_id": int(row["profile_id"]),
                    "dimension": dim,
                    "ai_rank": float(ai_ranks[dim]),
                    "human_rank": float(human_ranks[dim]),
                    "rank_diff": rd,
                    "abs_rank_diff": abs(rd),
                }
            )
    return pd.DataFrame(records)


def analyze_rq1_ranking(rank_long: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
    """
    RQ1 ranking supplement: paired rank comparison per dimension via Wilcoxon test.
    """
    if rank_long.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for dim in score_cols:
        sub = rank_long[rank_long["dimension"] == dim].dropna(subset=["ai_rank", "human_rank"])
        if len(sub) < 10:
            continue
        try:
            stat, p = stats.wilcoxon(sub["ai_rank"], sub["human_rank"], zero_method="wilcox")
        except ValueError:
            stat, p = np.nan, 1.0
        rows.append(
            {
                "dimension": dim,
                "mean_ai_rank": sub["ai_rank"].mean(),
                "mean_human_rank": sub["human_rank"].mean(),
                "mean_rank_diff": sub["rank_diff"].mean(),
                "mean_abs_rank_diff": sub["abs_rank_diff"].mean(),
                "exact_match_rate": (sub["rank_diff"] == 0).mean(),
                "wilcoxon_stat": stat,
                "p_value": p,
                "n_pairs": len(sub),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    _, p_adj, _, _ = multipletests(out["p_value"].values, method="fdr_bh")
    out["p_value_adj"] = p_adj
    out["significant_adj"] = out["p_value_adj"] < 0.05
    out.attrs["overall_mean_abs_rank_diff"] = rank_long["abs_rank_diff"].mean()
    return out.sort_values("p_value_adj")


def build_rank_persona_summary(rank_long: pd.DataFrame) -> pd.DataFrame:
    """
    Persona-level ranking discrepancy metrics for downstream RQ3 analysis.
    """
    if rank_long.empty:
        return pd.DataFrame()
    out = (
        rank_long.groupby("profile_id")
        .agg(
            rank_mae=("abs_rank_diff", "mean"),
            rank_rmse=("rank_diff", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            mean_rank_diff=("rank_diff", "mean"),
        )
        .reset_index()
    )
    return out


def plot_rq1(
    df_diff: pd.DataFrame,
    score_cols: List[str],
    results_df: pd.DataFrame,
    out_path: Optional[Path] = None,
) -> None:
    dims = [d for d in score_cols if d in set(results_df["dimension"])]
    if not dims:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    y_pos = np.arange(len(dims))
    means = [results_df.loc[results_df["dimension"] == col, "mean_diff"].values[0] for col in dims]
    ci_low = [results_df.loc[results_df["dimension"] == col, "ci_low"].values[0] for col in dims]
    ci_high = [results_df.loc[results_df["dimension"] == col, "ci_high"].values[0] for col in dims]
    colors = sns.color_palette("husl", n_colors=max(len(dims), 3))
    for i, col in enumerate(dims):
        c = colors[i % len(colors)]
        xerr = [[means[i] - ci_low[i]], [ci_high[i] - means[i]]]
        ax.errorbar(
            [means[i]],
            [y_pos[i]],
            xerr=xerr,
            fmt="o",
            capsize=4,
            capthick=1.4,
            color=c,
            ecolor=c,
            alpha=0.95,
            markersize=7,
        )
    ax.axvline(0, color="#555555", linestyle="--", linewidth=1, zorder=0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(dims)
    ax.set_xlabel(r"Mean AI $-$ Human (paired difference)")
    ax.set_title("RQ1: Paired AI--human differences by dimension (95\\% CI)")
    for i, col in enumerate(dims):
        row = results_df.loc[results_df["dimension"] == col].iloc[0]
        if row["significant"]:
            ax.text(
                means[i] + 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0] + 1e-6),
                i,
                "*",
                fontsize=12,
                color=colors[i % len(colors)],
            )
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path)
    _safe_close(fig)

    fig2, ax2 = plt.subplots(1, 2, figsize=(7.2, 3.2))
    df_diff = df_diff.copy()
    df_diff["total_human"] = df_diff[[f"{c}_human" for c in score_cols]].sum(axis=1)
    df_diff["total_ai"] = df_diff[[f"{c}_ai" for c in score_cols]].sum(axis=1)
    ch, cai = sns.color_palette("Set1", n_colors=2)
    ax2[0].hist(
        [df_diff["total_human"], df_diff["total_ai"]],
        label=["Human (raw sum)", "AI (pooled; normalized to 30 if applicable)"],
        bins=20,
        alpha=0.72,
        color=[ch, cai],
    )
    ax2[0].set_xlabel("Sum of six dimensions")
    ax2[0].set_ylabel("Count")
    ax2[0].set_title("Total score distribution")
    ax2[0].legend(frameon=False, fontsize=8)
    sc = ax2[1].scatter(
        df_diff["total_human"],
        df_diff["total_ai"],
        alpha=0.45,
        s=16,
        c=df_diff["total_ai"],
        cmap="viridis",
        edgecolors="none",
    )
    cb = plt.colorbar(sc, ax=ax2[1], fraction=0.046, pad=0.04)
    cb.set_label("AI total")
    lim = [
        min(df_diff["total_human"].min(), df_diff["total_ai"].min()),
        max(df_diff["total_human"].max(), df_diff["total_ai"].max()),
    ]
    ax2[1].plot(lim, lim, ls="--", color="#c44e52", label="Identity", linewidth=1.2)
    ax2[1].set_xlabel("Human total")
    ax2[1].set_ylabel("AI total")
    ax2[1].set_title("Paired totals")
    ax2[1].legend(frameon=False, loc="lower right", fontsize=8)
    plt.tight_layout()
    if out_path:
        p2 = out_path.with_name(out_path.stem + "_totals" + out_path.suffix)
        fig2.savefig(p2)
    _safe_close(fig2)


def plot_rq1_ranking(rq1_rank: pd.DataFrame, out_path: Path) -> None:
    if rq1_rank.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    plot_df = rq1_rank.copy()
    colors = sns.color_palette("Spectral", n_colors=len(plot_df))
    ax.bar(
        plot_df["dimension"],
        plot_df["mean_rank_diff"],
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        alpha=0.9,
    )
    ax.axhline(0, color="#444444", ls="--", lw=1)
    ax.set_ylabel("Mean rank difference (AI - Human)")
    ax.set_xlabel("Dimension")
    ax.set_title("RQ1 (Ranking): AI vs Human rank shift by dimension")
    ax.tick_params(axis="x", rotation=25)
    for i, row in plot_df.reset_index(drop=True).iterrows():
        if bool(row.get("significant_adj", False)):
            ax.text(i, row["mean_rank_diff"], "*", ha="center", va="bottom", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq1_delta_distribution(df_diff: pd.DataFrame, score_cols: List[str], out_path: Path) -> None:
    long_rows: List[Dict[str, Any]] = []
    for dim in score_cols:
        pair = df_diff[[f"{dim}_ai", f"{dim}_human"]].dropna()
        if pair.empty:
            continue
        delta = pair[f"{dim}_ai"] - pair[f"{dim}_human"]
        for val in delta:
            long_rows.append({"dimension": dim, "delta": float(val)})
    long_df = pd.DataFrame(long_rows)
    if long_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    sns.histplot(data=long_df, x="delta", hue="dimension", bins=30, element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].axvline(0, color="#444444", ls="--", lw=1)
    axes[0].set_title("RQ1 Delta Histogram")
    sns.boxplot(data=long_df, x="dimension", y="delta", palette="Spectral", ax=axes[1])
    axes[1].axhline(0, color="#444444", ls="--", lw=1)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_title("RQ1 Delta Boxplot")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq1_mean_delta_refined(rq1_refined_dim: pd.DataFrame, out_path: Path) -> None:
    if rq1_refined_dim.empty:
        return
    plot_df = rq1_refined_dim.copy()
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    colors = sns.color_palette("husl", n_colors=len(plot_df))
    for i, (_, row) in enumerate(plot_df.iterrows()):
        ax.errorbar(
            [row["mean_delta"]],
            [i],
            xerr=[[row["mean_delta"] - row["delta_ci_low"]], [row["delta_ci_high"] - row["mean_delta"]]],
            fmt="o",
            color=colors[i],
            ecolor=colors[i],
            capsize=4,
            capthick=1.2,
        )
    ax.axvline(0, color="#444444", ls="--", lw=1)
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df["dimension"])
    ax.set_xlabel("Mean delta (AI - Human)")
    ax.set_title("RQ1 Mean Delta with Bootstrap 95% CI")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq1_abs_error(df_diff: pd.DataFrame, score_cols: List[str], out_path: Path) -> None:
    long_rows: List[Dict[str, Any]] = []
    heat_rows: List[Dict[str, Any]] = []
    for _, row in df_diff.iterrows():
        per_persona_vals: Dict[str, float] = {}
        for dim in score_cols:
            if pd.notna(row.get(f"{dim}_ai")) and pd.notna(row.get(f"{dim}_human")):
                ae = abs(float(row[f"{dim}_ai"] - row[f"{dim}_human"]))
                long_rows.append({"profile_id": int(row["profile_id"]), "dimension": dim, "abs_error": ae})
                per_persona_vals[dim] = ae
        if per_persona_vals:
            per_persona_vals["profile_id"] = int(row["profile_id"])
            heat_rows.append(per_persona_vals)
    long_df = pd.DataFrame(long_rows)
    heat_df = pd.DataFrame(heat_rows)
    if long_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    sns.histplot(data=long_df, x="abs_error", hue="dimension", bins=30, element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].set_title("RQ1 Absolute Error Distribution")
    mean_ae = long_df.groupby("dimension", as_index=False)["abs_error"].mean()
    sns.barplot(data=mean_ae, x="dimension", y="abs_error", palette="crest", ax=axes[1])
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_title("RQ1 Mean Absolute Error by Dimension")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)

    if not heat_df.empty:
        top = heat_df.set_index("profile_id")
        top["mean_abs_error"] = top[score_cols].mean(axis=1)
        top = top.sort_values("mean_abs_error", ascending=False).head(50).drop(columns=["mean_abs_error"])
        fig2, ax2 = plt.subplots(figsize=(7.2, 8.0))
        sns.heatmap(top[score_cols], cmap="rocket_r", ax=ax2, cbar_kws={"label": "Absolute error"})
        ax2.set_title("RQ1 Abs Error Heatmap (Top 50 personas)")
        ax2.set_xlabel("Dimension")
        ax2.set_ylabel("Persona ID")
        plt.tight_layout()
        p2 = out_path.with_name(out_path.stem + "_heatmap" + out_path.suffix)
        fig2.savefig(p2)
        _safe_close(fig2)


def plot_rq1_violin_kde(df_diff: pd.DataFrame, score_cols: List[str], out_path: Path) -> None:
    long_rows: List[Dict[str, Any]] = []
    for dim in score_cols:
        pair = df_diff[[f"{dim}_ai", f"{dim}_human"]].dropna()
        for _, row in pair.iterrows():
            long_rows.append({"dimension": dim, "answerer_type": "human", "score": float(row[f"{dim}_human"])})
            long_rows.append({"dimension": dim, "answerer_type": "ai", "score": float(row[f"{dim}_ai"])})
    long_df = pd.DataFrame(long_rows)
    if long_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    sns.violinplot(data=long_df, x="dimension", y="score", hue="answerer_type", cut=0, inner="quart", palette="Set2", ax=axes[0])
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_title("RQ1 Violin Plot")
    kde_subset = long_df.copy()
    sns.kdeplot(data=kde_subset, x="score", hue="answerer_type", common_norm=False, fill=False, linewidth=1.8, ax=axes[1])
    axes[1].set_title("RQ1 KDE Plot")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


# ---------------------------------------------------------------------------
# RQ2 (detailed): nonparametric tests per demographic × dimension
# ---------------------------------------------------------------------------

def analyze_rq2_detailed(
    df_diff: pd.DataFrame,
    score_cols: List[str],
    demographic_cols: List[str],
    alpha: float = 0.05,
    min_group_size: int = 10,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    results: Dict[str, Any] = {}
    summary_list: List[Dict[str, Any]] = []

    for demo_col in demographic_cols:
        if demo_col not in df_diff.columns:
            continue
        df_demo = df_diff.dropna(subset=[demo_col] + score_cols).copy()
        group_counts = df_demo[demo_col].value_counts()
        valid_groups = group_counts[group_counts >= min_group_size].index
        df_demo = df_demo[df_demo[demo_col].isin(valid_groups)]
        if len(df_demo[demo_col].unique()) < 2:
            continue

        results[demo_col] = {}
        for dim in score_cols:
            valid_data = df_demo.dropna(subset=[dim, demo_col])
            if len(valid_data) < 20:
                continue
            grouped = valid_data.groupby(demo_col)
            groups = [group[dim].values for _, group in grouped]
            group_names = [name for name, _ in grouped]
            if len(groups) < 2:
                continue
            if len(groups) == 2:
                stat, p_val = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
                test_type = "Mann-Whitney U"
            else:
                stat, p_val = stats.kruskal(*groups)
                test_type = "Kruskal-Wallis"
            if len(groups) > 2:
                n_total = sum(len(g) for g in groups)
                n_groups = len(groups)
                eta_sq = (stat - n_groups + 1) / (n_total - n_groups) if (n_total - n_groups) > 0 else 0
                eta_sq = max(0, min(1, eta_sq))
            else:
                rbc = 1 - (2 * stat) / (len(groups[0]) * len(groups[1])) if (len(groups[0]) * len(groups[1])) > 0 else 0
                eta_sq = abs(rbc)

            group_stats = valid_data.groupby(demo_col)[dim].agg(["mean", "std", "count", "median"]).round(4)

            results[demo_col][dim] = {
                "p_value": p_val,
                "significant": p_val < alpha,
                "statistic": stat,
                "test_type": test_type,
                "eta_squared": eta_sq,
                "group_stats": group_stats,
                "n_total": len(valid_data),
                "group_names": group_names,
            }

            for grp_name in group_names:
                grp_data = valid_data[valid_data[demo_col] == grp_name][dim]
                summary_list.append(
                    {
                        "demographic": demo_col,
                        "dimension": dim,
                        "group": grp_name,
                        "mean_gap": grp_data.mean(),
                        "std_gap": grp_data.std(),
                        "median_gap": grp_data.median(),
                        "n": len(grp_data),
                        "p_value": p_val,
                        "significant": p_val < alpha,
                        "eta_squared": eta_sq,
                        "test_type": test_type,
                    }
                )

    summary_df = pd.DataFrame(summary_list)
    if len(summary_df) > 0:
        for demo_col in summary_df["demographic"].unique():
            mask = summary_df["demographic"] == demo_col
            pvals = summary_df.loc[mask, "p_value"].values
            summary_df.loc[mask, "p_value_raw"] = pvals
            _, pvals_adj, _, _ = multipletests(pvals, method="fdr_bh")
            summary_df.loc[mask, "p_value_adj"] = pvals_adj
            summary_df.loc[mask, "significant_adj"] = pvals_adj < alpha

    return results, summary_df


def plot_rq2_heatmap(
    summary_df: pd.DataFrame,
    out_path: Path,
    figsize: Tuple[float, float] = (7.5, 4.5),
) -> None:
    if summary_df.empty:
        return
    sig_col = "significant_adj" if "significant_adj" in summary_df.columns else "significant"
    summary_df = summary_df.copy()
    summary_df["sig_flag"] = summary_df[sig_col]

    plot_data = summary_df.pivot_table(index="demographic", columns="dimension", values="mean_gap", aggfunc="first")
    sig_matrix = summary_df.pivot_table(index="demographic", columns="dimension", values="sig_flag", aggfunc="first")

    fig, ax = plt.subplots(figsize=figsize)
    annot_labels = plot_data.copy().astype(object)
    for i in range(annot_labels.shape[0]):
        for j in range(annot_labels.shape[1]):
            v = plot_data.iloc[i, j]
            try:
                sig = bool(sig_matrix.iloc[i, j])
            except Exception:
                sig = True
            if pd.isna(v):
                annot_labels.iloc[i, j] = ""
            else:
                annot_labels.iloc[i, j] = f"{v:.2f}{'' if sig else '†'}"
    sns.heatmap(
        plot_data,
        annot=annot_labels,
        fmt="",
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": r"Mean AI $-$ Human"},
        ax=ax,
        linewidths=0.5,
        linecolor="white",
    )
    ax.set_title(r"RQ2: Mean gap (AI$-$Human); † = not FDR-significant within demographic")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq2_total_gap_boxplots(
    df_diff: pd.DataFrame,
    demographic_cols: List[str],
    out_path: Path,
    min_group_size: int = 10,
) -> None:
    valid_demos = [c for c in demographic_cols if c in df_diff.columns]
    n = min(len(valid_demos), 4)
    if n == 0:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5))
    axes = axes.flatten()
    for idx, demo_col in enumerate(valid_demos[:4]):
        df_plot = df_diff.dropna(subset=[demo_col, "total_diff"]).copy()
        vc = df_plot[demo_col].value_counts()
        valid_groups = vc[vc >= min_group_size].index
        df_plot = df_plot[df_plot[demo_col].isin(valid_groups)]
        if len(df_plot[demo_col].unique()) < 2:
            axes[idx].set_visible(False)
            continue
        ncat = df_plot[demo_col].nunique()
        pal = sns.color_palette("Set2", n_colors=max(ncat, 3))
        sns.boxplot(data=df_plot, x=demo_col, y="total_diff", ax=axes[idx], palette=pal)
        axes[idx].axhline(0, color="#444444", ls="--", lw=1)
        axes[idx].set_xlabel(demo_col.replace("_", " "))
        axes[idx].set_ylabel(r"$\sum_d$ (AI$-$Human)")
        axes[idx].tick_params(axis="x", rotation=35)
    for j in range(n, 4):
        axes[j].set_visible(False)
    plt.suptitle("RQ2: Distribution of total AI--human gap by demographic", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def generate_rq2_summary_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()
    sig_col = "significant_adj" if "significant_adj" in summary_df.columns else "significant"
    p_col = "p_value_adj" if "p_value_adj" in summary_df.columns else "p_value"
    rows = []
    for (demo, dim), group in summary_df.groupby(["demographic", "dimension"]):
        p_adj = group[p_col].iloc[0]
        eta = group["eta_squared"].iloc[0]
        means = group.set_index("group")["mean_gap"].round(3).to_dict()
        rows.append(
            {
                "Demographic": demo,
                "Dimension": dim,
                "p_adj": p_adj,
                "eta_sq": eta,
                "significant": bool(group[sig_col].iloc[0]),
                "group_means": means,
            }
        )
    return pd.DataFrame(rows).sort_values(["significant", "p_adj"], ascending=[False, True])


# ---------------------------------------------------------------------------
# RQ2 refined: representation, flattening, bias, and distributional similarity
# ---------------------------------------------------------------------------

def _js_divergence_from_samples(ai_vals: np.ndarray, human_vals: np.ndarray, bins: int = 20) -> float:
    ai_vals = np.asarray(ai_vals, dtype=float)
    human_vals = np.asarray(human_vals, dtype=float)
    combined = np.concatenate([ai_vals, human_vals])
    if len(combined) == 0:
        return np.nan
    lo, hi = float(np.min(combined)), float(np.max(combined))
    if np.isclose(lo, hi):
        return 0.0
    hist_range = (lo, hi)
    p, _ = np.histogram(ai_vals, bins=bins, range=hist_range, density=True)
    q, _ = np.histogram(human_vals, bins=bins, range=hist_range, density=True)
    p = p + 1e-12
    q = q + 1e-12
    p = p / p.sum()
    q = q / q.sum()
    return float(jensenshannon(p, q, base=2.0) ** 2)


def build_rq2_long_df(df_diff: pd.DataFrame, score_cols: List[str], demographic_cols: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    demo_cols = [c for c in demographic_cols if c in df_diff.columns]
    for _, row in df_diff.iterrows():
        base_demo = {c: row[c] for c in demo_cols}
        for dim in score_cols:
            rows.append(
                {
                    "profile_id": row["profile_id"],
                    "question_id": dim,
                    "dimension": dim,
                    "answerer_type": "human",
                    "is_ai": 0,
                    "score": row.get(f"{dim}_human", np.nan),
                    **base_demo,
                }
            )
            rows.append(
                {
                    "profile_id": row["profile_id"],
                    "question_id": dim,
                    "dimension": dim,
                    "answerer_type": "ai",
                    "is_ai": 1,
                    "score": row.get(f"{dim}_ai", np.nan),
                    **base_demo,
                }
            )
    return pd.DataFrame(rows)


def analyze_rq2_refined(
    df_diff: pd.DataFrame,
    score_cols: List[str],
    demographic_cols: List[str],
    min_group_size: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      metrics_df: per (demographic, group, dimension) distribution/bias metrics
      rank_df: per (demographic, group) rank consistency across dimensions
      mixed_df: mixed-effects interaction terms for conditional bias detection
    """
    metric_rows: List[Dict[str, Any]] = []
    for demo_col in demographic_cols:
        if demo_col not in df_diff.columns:
            continue
        sub_demo = df_diff.dropna(subset=[demo_col]).copy()
        vc = sub_demo[demo_col].value_counts()
        valid_groups = vc[vc >= min_group_size].index
        sub_demo = sub_demo[sub_demo[demo_col].isin(valid_groups)]
        for group in valid_groups:
            grp = sub_demo[sub_demo[demo_col] == group]
            for dim in score_cols:
                pair = grp[[f"{dim}_ai", f"{dim}_human"]].dropna()
                if len(pair) < min_group_size:
                    continue
                ai_vals = pair[f"{dim}_ai"].astype(float).values
                human_vals = pair[f"{dim}_human"].astype(float).values
                mae = float(np.mean(np.abs(ai_vals - human_vals)))
                mean_ai = float(np.mean(ai_vals))
                mean_human = float(np.mean(human_vals))
                var_ai = float(np.var(ai_vals, ddof=1)) if len(ai_vals) > 1 else np.nan
                var_human = float(np.var(human_vals, ddof=1)) if len(human_vals) > 1 else np.nan
                std_human = float(np.std(human_vals, ddof=1)) if len(human_vals) > 1 else np.nan
                variance_ratio = var_ai / var_human if pd.notna(var_ai) and pd.notna(var_human) and var_human > 0 else np.nan
                try:
                    lev_stat, lev_p = stats.levene(ai_vals, human_vals, center="median")
                except Exception:
                    lev_stat, lev_p = np.nan, np.nan
                metric_rows.append(
                    {
                        "demographic": demo_col,
                        "group": str(group),
                        "dimension": dim,
                        "n_pairs": len(pair),
                        "mean_ai": mean_ai,
                        "mean_human": mean_human,
                        "mae": mae,
                        "gap": mean_ai - mean_human,
                        "std_ai": float(np.std(ai_vals, ddof=1)) if len(ai_vals) > 1 else np.nan,
                        "std_human": std_human,
                        "var_ai": var_ai,
                        "var_human": var_human,
                        "variance_ratio": variance_ratio,
                        "levene_stat": lev_stat,
                        "levene_p": lev_p,
                        "wasserstein": float(stats.wasserstein_distance(ai_vals, human_vals)),
                        "js_divergence": _js_divergence_from_samples(ai_vals, human_vals),
                        "standardized_gap": (mean_ai - mean_human) / std_human if pd.notna(std_human) and std_human > 0 else np.nan,
                    }
                )
    metrics_df = pd.DataFrame(metric_rows)

    rank_rows: List[Dict[str, Any]] = []
    for demo_col in demographic_cols:
        if demo_col not in df_diff.columns:
            continue
        sub_demo = df_diff.dropna(subset=[demo_col]).copy()
        vc = sub_demo[demo_col].value_counts()
        valid_groups = vc[vc >= min_group_size].index
        sub_demo = sub_demo[sub_demo[demo_col].isin(valid_groups)]
        for group in valid_groups:
            grp = sub_demo[sub_demo[demo_col] == group]
            mean_ai = [grp[f"{dim}_ai"].mean() for dim in score_cols]
            mean_h = [grp[f"{dim}_human"].mean() for dim in score_cols]
            if np.any(pd.isna(mean_ai)) or np.any(pd.isna(mean_h)):
                continue
            sp = stats.spearmanr(mean_ai, mean_h)
            kt = stats.kendalltau(mean_ai, mean_h)
            rank_rows.append(
                {
                    "demographic": demo_col,
                    "group": str(group),
                    "spearman_rho": float(sp.statistic),
                    "spearman_p": float(sp.pvalue),
                    "kendall_tau": float(kt.statistic),
                    "kendall_p": float(kt.pvalue),
                    "n_dimensions": len(score_cols),
                }
            )
    rank_df = pd.DataFrame(rank_rows)

    long_df = build_rq2_long_df(df_diff, score_cols, demographic_cols).dropna(subset=["score"])
    mixed_rows: List[Dict[str, Any]] = []
    for demo_col in demographic_cols:
        if demo_col not in long_df.columns:
            continue
        use = long_df.dropna(subset=[demo_col]).copy()
        vc = use[demo_col].value_counts()
        valid_groups = vc[vc >= min_group_size].index
        use = use[use[demo_col].isin(valid_groups)].copy()
        if use[demo_col].nunique() < 2:
            continue
        use[demo_col] = use[demo_col].astype("category")
        try:
            model = smf_mixedlm(
                f"score ~ is_ai * C({demo_col})",
                data=use,
                groups=use["profile_id"],
                vc_formula={"question_id": "0 + C(question_id)"},
                re_formula="1",
            )
            fit = model.fit(reml=False, method="lbfgs", maxiter=200, disp=False)
            params = fit.params
            pvals = fit.pvalues
            for term in params.index:
                if f"is_ai:C({demo_col})" in term or f"C({demo_col})[T." in term and ":is_ai" in term:
                    grp_label = term.split("[T.")[-1].split("]")[0] if "[T." in term else term
                    mixed_rows.append(
                        {
                            "demographic": demo_col,
                            "term": term,
                            "group": grp_label,
                            "coef": float(params[term]),
                            "p_value": float(pvals[term]),
                            "significant": bool(pvals[term] < 0.05),
                            "model_type": "mixedlm",
                        }
                    )
        except Exception:
            fit = smf_ols(f"score ~ is_ai * C({demo_col}) + C(question_id)", data=use).fit()
            params = fit.params
            pvals = fit.pvalues
            for term in params.index:
                if f"is_ai:C({demo_col})" in term or f"C({demo_col})[T." in term and ":is_ai" in term:
                    grp_label = term.split("[T.")[-1].split("]")[0] if "[T." in term else term
                    mixed_rows.append(
                        {
                            "demographic": demo_col,
                            "term": term,
                            "group": grp_label,
                            "coef": float(params[term]),
                            "p_value": float(pvals[term]),
                            "significant": bool(pvals[term] < 0.05),
                            "model_type": "ols_fallback",
                        }
                    )
    mixed_df = pd.DataFrame(mixed_rows)

    if not metrics_df.empty:
        wd_q75 = metrics_df["wasserstein"].quantile(0.75)
        js_q75 = metrics_df["js_divergence"].quantile(0.75)
        rank_key = rank_df.set_index(["demographic", "group"]) if not rank_df.empty else pd.DataFrame()

        def _classify(row: pd.Series) -> str:
            key = (row["demographic"], row["group"])
            spearman = rank_key.loc[key, "spearman_rho"] if not rank_key.empty and key in rank_key.index else np.nan
            has_sig_inter = False
            if not mixed_df.empty:
                mm = mixed_df[(mixed_df["demographic"] == row["demographic"]) & (mixed_df["group"] == row["group"])]
                has_sig_inter = bool(mm["significant"].any())
            flattening = (
                pd.notna(row["variance_ratio"])
                and row["variance_ratio"] < 0.7
                and pd.notna(row["levene_p"])
                and row["levene_p"] < 0.05
                and ((pd.notna(row["wasserstein"]) and row["wasserstein"] >= wd_q75) or (pd.notna(row["js_divergence"]) and row["js_divergence"] >= js_q75))
            )
            if flattening:
                return "representation_failure"
            if abs(row.get("standardized_gap", np.nan)) >= 0.5 and has_sig_inter:
                return "possible_bias_or_stereotype"
            if abs(row.get("gap", np.nan)) < 0.25 and ((row["wasserstein"] >= wd_q75) or (row["js_divergence"] >= js_q75)):
                return "misleading_alignment"
            if (
                abs(row.get("standardized_gap", np.nan)) < 0.25
                and pd.notna(row["variance_ratio"])
                and 0.8 <= row["variance_ratio"] <= 1.25
                and pd.notna(spearman)
                and spearman >= 0.7
            ):
                return "good_alignment"
            return "mixed_or_unclear"

        metrics_df["classification"] = metrics_df.apply(_classify, axis=1)

    return metrics_df, rank_df, mixed_df


def summarize_rq2_refined(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    cols = [
        "demographic",
        "group",
        "dimension",
        "mean_human",
        "mean_ai",
        "gap",
        "variance_ratio",
        "levene_p",
        "wasserstein",
        "js_divergence",
        "standardized_gap",
        "classification",
        "n_pairs",
    ]
    if "mae" in metrics_df.columns:
        cols.insert(cols.index("variance_ratio"), "mae")
    for c in ("gap_global", "rdi"):
        if c in metrics_df.columns:
            cols.insert(cols.index("classification"), c)
    cols = [c for c in cols if c in metrics_df.columns]
    return metrics_df[cols].sort_values(["demographic", "group", "dimension"]).reset_index(drop=True)


def compute_rq2_global_mean_gaps(df_diff: pd.DataFrame, score_cols: List[str]) -> Dict[str, float]:
    """Pooled mean AI--human gap per dimension (same definition as group-level gap)."""
    gaps: Dict[str, float] = {}
    for dim in score_cols:
        c_ai = f"{dim}_ai"
        c_h = f"{dim}_human"
        if c_ai not in df_diff.columns or c_h not in df_diff.columns:
            gaps[dim] = float("nan")
            continue
        pair = df_diff[[c_ai, c_h]].dropna()
        if len(pair) < 1:
            gaps[dim] = float("nan")
        else:
            gaps[dim] = float((pair[c_ai].astype(float) - pair[c_h].astype(float)).mean())
    return gaps


def add_rq2_rdi(metrics_df: pd.DataFrame, global_gaps: Dict[str, float]) -> pd.DataFrame:
    """Relative Deviation Index: RDI = gap_group,dim - gap_global,dim."""
    if metrics_df.empty:
        return metrics_df
    out = metrics_df.copy()
    out["gap_global"] = out["dimension"].map(global_gaps)
    out["rdi"] = out["gap"] - out["gap_global"]
    return out


def compute_rq2_alignment_parity(metrics_df: pd.DataFrame, rank_df: pd.DataFrame) -> pd.DataFrame:
    """
    Alignment parity / representativeness summary per (demographic, group).
    Lower mean Wasserstein / MAE → more representative simulation for that group.
    """
    if metrics_df.empty:
        return pd.DataFrame()
    agg_kw: Dict[str, Any] = {
        "mean_wasserstein": ("wasserstein", "mean"),
        "mean_js": ("js_divergence", "mean"),
        "n_pairs": ("n_pairs", "max"),
    }
    if "mae" in metrics_df.columns:
        agg_kw["mean_mae"] = ("mae", "mean")
    g = metrics_df.groupby(["demographic", "group"], as_index=False).agg(**agg_kw)
    if not rank_df.empty:
        g = g.merge(
            rank_df[["demographic", "group", "spearman_rho", "kendall_tau", "spearman_p"]],
            on=["demographic", "group"],
            how="left",
        )
    g["parity_rank_wd"] = g.groupby("demographic")["mean_wasserstein"].rank(method="min", ascending=True).astype(int)
    if "mean_mae" in g.columns:
        g["parity_rank_mae"] = g.groupby("demographic")["mean_mae"].rank(method="min", ascending=True).astype(int)
    return g.sort_values(["demographic", "mean_wasserstein"]).reset_index(drop=True)


def plot_rq2_spearman_heatmap_facets(rank_df: pd.DataFrame, out_path: Path) -> None:
    """One row per group, single-column heatmap of Spearman ρ (rank ordering of dimensions), faceted by demographic."""
    if rank_df.empty:
        return
    demos = sorted(rank_df["demographic"].unique().tolist())
    n = len(demos)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.6, 2.8 * nrows))
    axes = np.atleast_1d(axes).flatten()
    for ax, demo in zip(axes, demos):
        sub = rank_df[rank_df["demographic"] == demo].copy()
        if sub.empty:
            ax.set_visible(False)
            continue
        sub = sub.sort_values("spearman_rho", ascending=True)
        mat = sub[["spearman_rho"]].T
        mat.columns = [str(g) for g in sub["group"].tolist()]
        sns.heatmap(
            mat,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            vmin=0.0,
            vmax=1.0,
            linewidths=0.5,
            cbar_kws={"label": "Spearman ρ"},
            ax=ax,
        )
        ax.set_title(f"Rank consistency (AI vs human means): {demo}")
        ax.set_yticks([])
        ax.set_xlabel("Group")
    for j in range(len(demos), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq2_alignment_parity_bars(parity_df: pd.DataFrame, out_path: Path) -> None:
    """Horizontal bars: mean Wasserstein by group within each demographic (lower = better representativeness)."""
    if parity_df.empty:
        return
    demos = sorted(parity_df["demographic"].unique().tolist())
    ncols = 2
    nrows = int(np.ceil(len(demos) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.8, 3.2 * nrows))
    axes = np.atleast_1d(axes).flatten()
    for ax, demo in zip(axes, demos):
        sub = parity_df[parity_df["demographic"] == demo].sort_values("mean_wasserstein", ascending=True)
        if sub.empty:
            ax.set_visible(False)
            continue
        sns.barplot(
            data=sub,
            y="group",
            x="mean_wasserstein",
            color="#31708f",
            ax=ax,
        )
        ax.set_title(f"Alignment parity (mean WD): {demo}")
        ax.set_xlabel("Mean Wasserstein distance")
        ax.set_ylabel("")
    for j in range(len(demos), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq2_interaction(long_df: pd.DataFrame, demographic: str, out_path: Path) -> None:
    use = long_df.dropna(subset=[demographic, "score"]).copy()
    if use.empty:
        return
    fig, axes = plt.subplots(3, 2, figsize=(8.2, 8.8))
    axes = axes.flatten()
    for i, dim in enumerate(SCORE_COLS):
        sub = use[use["dimension"] == dim].copy()
        if sub.empty:
            axes[i].set_visible(False)
            continue
        sns.pointplot(
            data=sub,
            x=demographic,
            y="score",
            hue="answerer_type",
            dodge=0.35,
            capsize=0.12,
            errorbar=("se", 1),
            palette="Set2",
            ax=axes[i],
        )
        axes[i].set_title(dim)
        axes[i].tick_params(axis="x", rotation=35)
        if i > 0:
            axes[i].legend_.remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    plt.suptitle(f"RQ2 Interaction Plot: {demographic}", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq2_gap_plot(metrics_df: pd.DataFrame, demographic: str, out_path: Path) -> None:
    use = metrics_df[metrics_df["demographic"] == demographic].copy()
    if use.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    sns.pointplot(
        data=use,
        x="group",
        y="gap",
        hue="dimension",
        dodge=0.4,
        errorbar=None,
        palette="tab10",
        ax=ax,
    )
    ax.axhline(0, color="#444444", ls="--", lw=1)
    ax.set_xlabel(demographic)
    ax.set_ylabel("Mean gap (AI - Human)")
    ax.set_title(f"RQ2 Gap Plot: {demographic}")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq2_violin(long_df: pd.DataFrame, demographic: str, out_path: Path) -> None:
    use = long_df.dropna(subset=[demographic, "score"]).copy()
    if use.empty:
        return
    fig, axes = plt.subplots(3, 2, figsize=(8.2, 8.8))
    axes = axes.flatten()
    for i, dim in enumerate(SCORE_COLS):
        sub = use[use["dimension"] == dim].copy()
        if sub.empty:
            axes[i].set_visible(False)
            continue
        sns.violinplot(
            data=sub,
            x=demographic,
            y="score",
            hue="answerer_type",
            cut=0,
            inner="quart",
            palette="Set2",
            ax=axes[i],
        )
        axes[i].set_title(dim)
        axes[i].tick_params(axis="x", rotation=35)
        if i > 0:
            axes[i].legend_.remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    plt.suptitle(f"RQ2 Violin Plot: {demographic}", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq2_wasserstein_heatmap(metrics_df: pd.DataFrame, demographic: str, out_path: Path) -> None:
    use = metrics_df[metrics_df["demographic"] == demographic].copy()
    if use.empty:
        return
    pvt = use.pivot(index="group", columns="dimension", values="wasserstein")
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    sns.heatmap(
        pvt,
        annot=True,
        fmt=".2f",
        cmap="mako_r",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Wasserstein distance"},
        ax=ax,
    )
    ax.set_title(f"RQ2 Heatmap: Wasserstein distance by {demographic}")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq2_distribution_examples(long_df: pd.DataFrame, metrics_df: pd.DataFrame, demographic: str, out_path: Path, top_n: int = 4) -> None:
    use_metrics = metrics_df[metrics_df["demographic"] == demographic].sort_values("wasserstein", ascending=False).head(top_n)
    if use_metrics.empty:
        return
    fig, axes = plt.subplots(top_n, 2, figsize=(9.0, 2.8 * top_n))
    if top_n == 1:
        axes = np.array([axes])
    for r, (_, meta) in enumerate(use_metrics.iterrows()):
        sub = long_df[(long_df["dimension"] == meta["dimension"]) & (long_df[demographic].astype(str) == str(meta["group"]))].dropna(subset=["score"])
        if sub.empty:
            continue
        ax_kde = axes[r, 0]
        ax_cdf = axes[r, 1]
        for typ, color in [("human", "#4c72b0"), ("ai", "#dd8452")]:
            part = sub[sub["answerer_type"] == typ]["score"].astype(float)
            if part.nunique() > 1:
                sns.kdeplot(part, ax=ax_kde, fill=False, lw=1.8, label=typ, color=color)
            sns.ecdfplot(part, ax=ax_cdf, lw=1.8, label=typ, color=color)
        ax_kde.set_title(f"KDE: {meta['group']} × {meta['dimension']}")
        ax_cdf.set_title(f"CDF: {meta['group']} × {meta['dimension']}")
        ax_kde.legend(frameon=False)
        ax_cdf.legend(frameon=False)
    plt.suptitle(f"RQ2 Distribution Examples (top Wasserstein): {demographic}", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path)
    _safe_close(fig)


# ---------------------------------------------------------------------------
# RQ3: model-vs-model and model-vs-human comparison
# ---------------------------------------------------------------------------

def build_rq3_model_long_df(df_paired: pd.DataFrame, score_cols: List[str], demographic_cols: Optional[List[str]] = None) -> pd.DataFrame:
    demographic_cols = demographic_cols or []
    keep_demo = [c for c in demographic_cols if c in df_paired.columns]
    rows: List[Dict[str, Any]] = []
    for _, row in df_paired.iterrows():
        for dim in score_cols:
            rows.append(
                {
                    "profile_id": row["profile_id"],
                    "model_name": row["model_source"],
                    "answerer_type": row["answerer_type"],
                    "question_id": dim,
                    "dimension": dim,
                    "score": row.get(dim, np.nan),
                    **{c: row[c] for c in keep_demo},
                }
            )
    return pd.DataFrame(rows).dropna(subset=["score"])


def analyze_rq3_model_baseline(long_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    human_scores = long_df[long_df["model_name"] == "human"]["score"].astype(float).values
    human_mean = float(np.mean(human_scores)) if len(human_scores) else np.nan
    for model, grp in long_df.groupby("model_name"):
        vals = grp["score"].astype(float).values
        ci_low, ci_high = _bootstrap_ci_mean(vals, n_boot=1500)
        rows.append(
            {
                "model": model,
                "mean_score": float(np.mean(vals)),
                "std_score": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "mean_gap_vs_human": float(np.mean(vals) - human_mean) if pd.notna(human_mean) else np.nan,
                "n_obs": len(vals),
            }
        )
    return pd.DataFrame(rows).sort_values("model")


def analyze_rq3_pairwise_distances(long_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    models = sorted(long_df["model_name"].dropna().unique().tolist())
    w_rows: List[Dict[str, Any]] = []
    j_rows: List[Dict[str, Any]] = []
    to_h_rows: List[Dict[str, Any]] = []
    human_vals = long_df[long_df["model_name"] == "human"]["score"].astype(float).values
    for m1 in models:
        v1 = long_df[long_df["model_name"] == m1]["score"].astype(float).values
        if m1 != "human" and len(human_vals):
            to_h_rows.append(
                {
                    "model": m1,
                    "wasserstein_to_human": float(stats.wasserstein_distance(v1, human_vals)),
                    "js_divergence_to_human": _js_divergence_from_samples(v1, human_vals),
                }
            )
        for m2 in models:
            v2 = long_df[long_df["model_name"] == m2]["score"].astype(float).values
            w_rows.append({"model_1": m1, "model_2": m2, "distance": float(stats.wasserstein_distance(v1, v2))})
            j_rows.append({"model_1": m1, "model_2": m2, "distance": _js_divergence_from_samples(v1, v2)})
    return pd.DataFrame(w_rows), pd.DataFrame(j_rows), pd.DataFrame(to_h_rows)


def analyze_rq3_rank_consistency_models(long_df: pd.DataFrame, score_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mean_dim = (
        long_df.groupby(["model_name", "dimension"], as_index=False)["score"]
        .mean()
        .pivot(index="dimension", columns="model_name", values="score")
    )
    models = mean_dim.columns.tolist()
    rows: List[Dict[str, Any]] = []
    sp_mat: List[Dict[str, Any]] = []
    kt_mat: List[Dict[str, Any]] = []
    for m1 in models:
        for m2 in models:
            s1 = mean_dim[m1]
            s2 = mean_dim[m2]
            sp = stats.spearmanr(s1, s2)
            kt = stats.kendalltau(s1, s2)
            sp_mat.append({"model_1": m1, "model_2": m2, "corr": float(sp.statistic)})
            kt_mat.append({"model_1": m1, "model_2": m2, "corr": float(kt.statistic)})
        if "human" in models and m1 != "human":
            sp = stats.spearmanr(mean_dim[m1], mean_dim["human"])
            kt = stats.kendalltau(mean_dim[m1], mean_dim["human"])
            rows.append(
                {
                    "model": m1,
                    "spearman_rho_vs_human": float(sp.statistic),
                    "spearman_p": float(sp.pvalue),
                    "kendall_tau_vs_human": float(kt.statistic),
                    "kendall_p": float(kt.pvalue),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(sp_mat), pd.DataFrame(kt_mat)


def analyze_rq3_variance(long_df: pd.DataFrame) -> pd.DataFrame:
    human_vals = long_df[long_df["model_name"] == "human"]["score"].astype(float).values
    human_var = float(np.var(human_vals, ddof=1)) if len(human_vals) > 1 else np.nan
    rows: List[Dict[str, Any]] = []
    for model, grp in long_df.groupby("model_name"):
        vals = grp["score"].astype(float).values
        var = float(np.var(vals, ddof=1)) if len(vals) > 1 else np.nan
        rows.append(
            {
                "model": model,
                "variance": var,
                "std_score": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                "variance_ratio_vs_human": var / human_var if pd.notna(human_var) and human_var > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("model")


def analyze_rq3_gap_decomposition(baseline_df: pd.DataFrame, dist_to_human_df: pd.DataFrame, variance_df: pd.DataFrame) -> pd.DataFrame:
    out = baseline_df.merge(dist_to_human_df, on="model", how="left").merge(variance_df, on="model", how="left")
    out = out[out["model"] != "human"].copy()
    def _cls(row: pd.Series) -> str:
        gap = abs(row.get("mean_gap_vs_human", np.nan))
        vr = row.get("variance_ratio_vs_human", np.nan)
        wd = row.get("wasserstein_to_human", np.nan)
        wd_med = out["wasserstein_to_human"].median() if "wasserstein_to_human" in out.columns else np.nan
        if pd.notna(gap) and gap < 0.2 and pd.notna(wd) and pd.notna(wd_med) and wd > wd_med:
            return "misleading_alignment"
        if pd.notna(gap) and gap >= 0.4 and pd.notna(vr) and vr < 0.7:
            return "flattening"
        if pd.notna(gap) and gap < 0.4 and pd.notna(vr) and 0.8 <= vr <= 1.25 and pd.notna(wd) and pd.notna(wd_med) and wd <= wd_med:
            return "good_alignment"
        return "mixed_or_unclear"
    out["classification"] = out.apply(_cls, axis=1)
    return out


def analyze_rq3_model_mixed_effects(long_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    # Use a lighter fixed-effects approximation here to keep runtime practical.
    fit = smf_ols("score ~ C(model_name) + C(question_id)", data=long_df).fit()
    for term in fit.params.index:
        if "C(model_name)" in term:
            rows.append(
                {
                    "model": "overall",
                    "term": term,
                    "coef": float(fit.params[term]),
                    "p_value": float(fit.pvalues[term]),
                    "model_type": "fixed_effects_ols",
                }
            )
    fit2 = smf_ols("score ~ C(model_name) * C(question_id)", data=long_df).fit()
    for term in fit2.params.index:
        if "C(model_name)" in term:
            rows.append(
                {
                    "model": "dimension_interaction",
                    "term": term,
                    "coef": float(fit2.params[term]),
                    "p_value": float(fit2.pvalues[term]),
                    "model_type": "fixed_effects_ols",
                }
            )
    return pd.DataFrame(rows)


def analyze_rq3_model_demographic_bias(long_df: pd.DataFrame, demographic_cols: List[str], min_group_size: int = 50) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for demo in demographic_cols:
        if demo not in long_df.columns:
            continue
        use = long_df.dropna(subset=[demo, "score"]).copy()
        vc = use[demo].value_counts()
        valid = vc[vc >= min_group_size].index
        use = use[use[demo].isin(valid)]
        if use[demo].nunique() < 2:
            continue
        try:
            # Optional analysis: use a lighter fixed-effects specification to keep runtime manageable.
            fit = smf_ols(f"score ~ C(model_name) * C({demo}) + C(question_id)", data=use).fit()
            for term in fit.params.index:
                if "C(model_name)" in term and f"C({demo})" in term:
                    rows.append(
                        {
                            "demographic": demo,
                            "term": term,
                            "coef": float(fit.params[term]),
                            "p_value": float(fit.pvalues[term]),
                            "significant": bool(fit.pvalues[term] < 0.05),
                        }
                    )
        except Exception:
            continue
    return pd.DataFrame(rows)


def plot_rq3_mean_comparison(baseline_df: pd.DataFrame, out_path: Path) -> None:
    if baseline_df.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    plot_df = baseline_df.copy()
    colors = sns.color_palette("Set2", n_colors=len(plot_df))
    ax.bar(plot_df["model"], plot_df["mean_score"], color=colors, edgecolor="white", linewidth=0.8)
    yerr = np.vstack([plot_df["mean_score"] - plot_df["ci_low"], plot_df["ci_high"] - plot_df["mean_score"]])
    ax.errorbar(plot_df["model"], plot_df["mean_score"], yerr=yerr, fmt="none", ecolor="#333333", capsize=4, lw=1.2)
    ax.set_ylabel("Mean score")
    ax.set_title("RQ3 Mean Comparison by Model")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq3_distance_heatmap(dist_df: pd.DataFrame, value_label: str, out_path: Path) -> None:
    if dist_df.empty:
        return
    pvt = dist_df.pivot(index="model_1", columns="model_2", values="distance")
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    sns.heatmap(pvt, annot=True, fmt=".2f", cmap="mako_r", linewidths=0.5, linecolor="white", cbar_kws={"label": value_label}, ax=ax)
    ax.set_title(f"RQ3 {value_label} Matrix")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq3_distance_to_human(dist_to_human_df: pd.DataFrame, out_path: Path) -> None:
    if dist_to_human_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
    sns.barplot(data=dist_to_human_df, x="model", y="wasserstein_to_human", palette="crest", ax=axes[0])
    axes[0].set_title("Wasserstein to Human")
    axes[0].tick_params(axis="x", rotation=25)
    sns.barplot(data=dist_to_human_df, x="model", y="js_divergence_to_human", palette="flare", ax=axes[1])
    axes[1].set_title("Jensen-Shannon to Human")
    axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq3_correlation_heatmap(corr_df: pd.DataFrame, label: str, out_path: Path) -> None:
    if corr_df.empty:
        return
    pvt = corr_df.pivot(index="model_1", columns="model_2", values="corr")
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    sns.heatmap(pvt, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, linecolor="white", cbar_kws={"label": label}, ax=ax)
    ax.set_title(f"RQ3 Correlation Matrix ({label})")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq3_variance(variance_df: pd.DataFrame, out_path: Path) -> None:
    if variance_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
    sns.barplot(data=variance_df, x="model", y="variance", palette="viridis", ax=axes[0])
    axes[0].set_title("Model Variance")
    axes[0].tick_params(axis="x", rotation=25)
    sns.barplot(data=variance_df[variance_df["model"] != "human"], x="model", y="variance_ratio_vs_human", palette="magma", ax=axes[1])
    axes[1].axhline(1.0, color="#444444", ls="--", lw=1)
    axes[1].set_title("Variance Ratio vs Human")
    axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


def plot_rq3_pareto(gap_df: pd.DataFrame, out_path: Path) -> None:
    if gap_df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    plot_df = gap_df.copy()
    plot_df["variance_diff_abs"] = (plot_df["variance"] - gap_df.loc[gap_df["model"] == "human", "variance"].iloc[0]) if (gap_df["model"] == "human").any() else np.nan
    plot_df["variance_diff_abs"] = plot_df["variance_ratio_vs_human"].sub(1).abs()
    sns.scatterplot(data=plot_df, x="wasserstein_to_human", y="variance_diff_abs", hue="model", s=90, palette="Set2", ax=ax)
    for _, row in plot_df.iterrows():
        ax.text(row["wasserstein_to_human"] + 0.01, row["variance_diff_abs"] + 0.01, str(row["model"]), fontsize=9)
    ax.set_xlabel("Distance to human (Wasserstein)")
    ax.set_ylabel("|variance ratio - 1|")
    ax.set_title("RQ3 Pareto Analysis")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


# ---------------------------------------------------------------------------
# Legacy helper kept for compatibility: demographic contribution (old RQ3)
# ---------------------------------------------------------------------------

def analyze_rq3_demographic_ols(
    df_diff: pd.DataFrame,
    demographic_cols: List[str],
    response: str = "total_diff",
) -> Tuple[Optional[pd.DataFrame], Optional[Any]]:
    cols = [c for c in demographic_cols if c in df_diff.columns]
    use = df_diff[[response] + cols].dropna()
    if len(use) < 50 or len(cols) == 0:
        return None, None
    for c in cols:
        use = use[use[c].astype(str) != "nan"]

    terms = " + ".join([f"C({c})" for c in cols])
    formula = f"{response} ~ {terms}"
    try:
        model = smf_ols(formula, data=use).fit()
        anova = anova_lm(model, typ=2)
    except Exception:
        return None, None

    ss_res = anova.loc["Residual", "sum_sq"]
    rows = []
    for term in anova.index:
        if term == "Residual":
            continue
        ss_t = anova.loc[term, "sum_sq"]
        df1 = anova.loc[term, "df"]
        partial_eta = ss_t / (ss_t + ss_res) if (ss_t + ss_res) > 0 else np.nan
        rows.append(
            {
                "term": term,
                "df": df1,
                "F": anova.loc[term, "F"],
                "p_value": anova.loc[term, "PR(>F)"],
                "partial_eta_sq": partial_eta,
            }
        )
    out = pd.DataFrame(rows).sort_values("partial_eta_sq", ascending=False)
    return out, model


# ---------------------------------------------------------------------------
# RQ3 model-specific analyses (score + ranking, split by AI model)
# ---------------------------------------------------------------------------

def _hedges_g_from_diff(diff: pd.Series) -> float:
    n = len(diff)
    sd = diff.std(ddof=1)
    if n < 2 or sd <= 0 or np.isnan(sd):
        return np.nan
    d = diff.mean() / sd
    # small sample correction
    j = 1 - (3 / (4 * (n - 1) - 1)) if n > 2 else 1.0
    return d * j


def analyze_rq3_model_dimension_scores(df_paired: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
    """
    Per model × dimension paired AI-human comparison.
    """
    models = [m for m in df_paired[df_paired["answerer_type"] == "ai"]["model_source"].dropna().unique() if m != "human"]
    out_rows: List[Dict[str, Any]] = []
    for model in models:
        for dim in score_cols:
            human = df_paired[df_paired["answerer_type"] == "human"].set_index("profile_id")[dim]
            ai = df_paired[df_paired["model_source"] == model].set_index("profile_id")[dim]
            paired = pd.DataFrame({"ai": ai, "human": human}).dropna()
            if len(paired) < 10:
                continue
            diff = paired["ai"] - paired["human"]
            _, p_t = stats.ttest_rel(paired["ai"], paired["human"])
            try:
                _, p_w = stats.wilcoxon(paired["ai"], paired["human"], zero_method="wilcox")
            except ValueError:
                p_w = 1.0
            out_rows.append(
                {
                    "model": model,
                    "dimension": dim,
                    "mean_ai": paired["ai"].mean(),
                    "mean_human": paired["human"].mean(),
                    "mean_diff": diff.mean(),
                    "hedges_g": _hedges_g_from_diff(diff),
                    "p_ttest": p_t,
                    "p_wilcoxon": p_w,
                    "n_pairs": len(paired),
                }
            )
    df_out = pd.DataFrame(out_rows)
    if df_out.empty:
        return df_out
    # FDR adjust within each model across dimensions
    df_out["p_wilcoxon_adj"] = np.nan
    for m in df_out["model"].unique():
        mk = df_out["model"] == m
        _, p_adj, _, _ = multipletests(df_out.loc[mk, "p_wilcoxon"].values, method="fdr_bh")
        df_out.loc[mk, "p_wilcoxon_adj"] = p_adj
    df_out["sig_wilcoxon_adj"] = df_out["p_wilcoxon_adj"] < 0.05
    return df_out.sort_values(["model", "dimension"])


def plot_rq3_model_dimension_heatmaps(df_model_dim: pd.DataFrame, out_path_prefix: Path) -> None:
    if df_model_dim.empty:
        return
    # Heatmap 1: Hedges' g (similar to notebook style)
    pvt_g = df_model_dim.pivot(index="dimension", columns="model", values="hedges_g")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.heatmap(
        pvt_g,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Hedges' g (AI - Human)"},
        ax=ax,
    )
    ax.set_title("RQ3: Model-specific AI-human divergence by dimension (Hedges' g)")
    plt.tight_layout()
    fig.savefig(out_path_prefix.with_name(out_path_prefix.name + "_hedgesg.pdf"))
    _safe_close(fig)

    # Heatmap 2: mean score difference
    pvt_d = df_model_dim.pivot(index="dimension", columns="model", values="mean_diff")
    annot = pvt_d.copy().astype(object)
    sig = df_model_dim.pivot(index="dimension", columns="model", values="sig_wilcoxon_adj")
    for i in range(annot.shape[0]):
        for j in range(annot.shape[1]):
            v = pvt_d.iloc[i, j]
            if pd.isna(v):
                annot.iloc[i, j] = ""
            else:
                s = bool(sig.iloc[i, j]) if (i < sig.shape[0] and j < sig.shape[1]) else False
                annot.iloc[i, j] = f"{v:.2f}{'*' if s else ''}"
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
    sns.heatmap(
        pvt_d,
        annot=annot,
        fmt="",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mean score difference (AI - Human)"},
        ax=ax2,
    )
    ax2.set_title("RQ3: Model-specific mean difference by dimension (* FDR-significant)")
    plt.tight_layout()
    fig2.savefig(out_path_prefix.with_name(out_path_prefix.name + "_mean_diff.pdf"))
    _safe_close(fig2)


def analyze_rq3_model_dimension_ranking(df_paired: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
    """
    Per model × dimension rank comparison (rank 1 = highest score).
    """
    models = [m for m in df_paired[df_paired["answerer_type"] == "ai"]["model_source"].dropna().unique() if m != "human"]
    rows: List[Dict[str, Any]] = []
    human_wide = df_paired[df_paired["answerer_type"] == "human"].set_index("profile_id")[score_cols]
    for model in models:
        model_wide = df_paired[df_paired["model_source"] == model].set_index("profile_id")[score_cols]
        common_idx = human_wide.index.intersection(model_wide.index)
        human_sub = human_wide.loc[common_idx].dropna()
        model_sub = model_wide.loc[common_idx].dropna()
        common_idx2 = human_sub.index.intersection(model_sub.index)
        if len(common_idx2) < 10:
            continue
        h = human_sub.loc[common_idx2]
        a = model_sub.loc[common_idx2]
        # rank within each persona across dimensions
        h_rank = h.rank(axis=1, method="min", ascending=False)
        a_rank = a.rank(axis=1, method="min", ascending=False)
        for dim in score_cols:
            paired = pd.DataFrame(
                {
                    "ai_score": a[dim],
                    "human_score": h[dim],
                    "ai_rank": a_rank[dim],
                    "human_rank": h_rank[dim],
                }
            ).dropna()
            if len(paired) < 10:
                continue
            try:
                stat, p = stats.wilcoxon(paired["ai_rank"], paired["human_rank"], zero_method="wilcox")
            except ValueError:
                stat, p = np.nan, 1.0
            diff = paired["ai_rank"] - paired["human_rank"]
            rows.append(
                {
                    "model": model,
                    "dimension": dim,
                    "mean_ai_score": paired["ai_score"].mean(),
                    "mean_human_score": paired["human_score"].mean(),
                    "mean_score_diff": (paired["ai_score"] - paired["human_score"]).mean(),
                    "mean_ai_rank": paired["ai_rank"].mean(),
                    "mean_human_rank": paired["human_rank"].mean(),
                    "mean_rank_diff": diff.mean(),
                    "mean_abs_rank_diff": diff.abs().mean(),
                    "wilcoxon_stat": stat,
                    "p_value": p,
                    "n_pairs": len(paired),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_value_adj"] = np.nan
    for m in out["model"].unique():
        mk = out["model"] == m
        _, p_adj, _, _ = multipletests(out.loc[mk, "p_value"].values, method="fdr_bh")
        out.loc[mk, "p_value_adj"] = p_adj
    out["significant_adj"] = out["p_value_adj"] < 0.05
    return out.sort_values(["model", "dimension"])


def plot_rq3_model_ranking_heatmap(df_model_rank: pd.DataFrame, out_path: Path) -> None:
    if df_model_rank.empty:
        return
    pvt = df_model_rank.pivot(index="dimension", columns="model", values="mean_rank_diff")
    sig = df_model_rank.pivot(index="dimension", columns="model", values="significant_adj")
    annot = pvt.copy().astype(object)
    for i in range(annot.shape[0]):
        for j in range(annot.shape[1]):
            v = pvt.iloc[i, j]
            if pd.isna(v):
                annot.iloc[i, j] = ""
            else:
                s = bool(sig.iloc[i, j]) if (i < sig.shape[0] and j < sig.shape[1]) else False
                annot.iloc[i, j] = f"{v:.2f}{'*' if s else ''}"
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.heatmap(
        pvt,
        annot=annot,
        fmt="",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mean rank difference (AI - Human)"},
        ax=ax,
    )
    ax.set_title("RQ3 (Ranking): model-specific rank shift by dimension (* FDR-significant)")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


# ---------------------------------------------------------------------------
# Supplementary: LLM model alignment (per model, not pooled)
# ---------------------------------------------------------------------------

def analyze_llm_alignment(df_paired: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
    if "model_source" not in df_paired.columns:
        return pd.DataFrame()
    models = [m for m in df_paired[df_paired["answerer_type"] == "ai"]["model_source"].unique() if pd.notna(m) and m != "human"]
    results = []
    for model in models:
        alignment_metrics: Dict[str, Dict[str, float]] = {}
        for col in score_cols:
            human_scores = df_paired[df_paired["answerer_type"] == "human"].set_index("profile_id")[col]
            model_scores = df_paired[df_paired["model_source"] == model].set_index("profile_id")[col]
            paired = pd.DataFrame({"human": human_scores, "model": model_scores}).dropna()
            if len(paired) >= 10:
                mad = (paired["model"] - paired["human"]).abs().mean()
                corr = paired["human"].corr(paired["model"])
                rmse = np.sqrt(((paired["model"] - paired["human"]) ** 2).mean())
                alignment_metrics[col] = {"MAD": mad, "corr": corr, "RMSE": rmse, "n": len(paired)}
        if not alignment_metrics:
            continue
        avg_mad = float(np.mean([v["MAD"] for v in alignment_metrics.values()]))
        avg_corr = float(np.mean([v["corr"] for v in alignment_metrics.values()]))
        avg_rmse = float(np.mean([v["RMSE"] for v in alignment_metrics.values()]))
        n_prof = int(alignment_metrics[score_cols[0]]["n"])
        results.append(
            {
                "model": model,
                "avg_MAD": avg_mad,
                "avg_correlation": avg_corr,
                "avg_RMSE": avg_rmse,
                "n_profiles": n_prof,
            }
        )
    return pd.DataFrame(results).sort_values("avg_MAD")


def plot_llm_alignment_bar(df_align: pd.DataFrame, out_path: Path) -> None:
    if df_align.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    x = np.arange(len(df_align))
    bar_colors = sns.color_palette("muted", n_colors=len(df_align))
    ax.bar(x, df_align["avg_MAD"], color=bar_colors, alpha=0.9, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(df_align["model"], rotation=25, ha="right")
    ax.set_ylabel("Mean absolute difference (MAD)")
    ax.set_title("Supplementary: LLM--human alignment (lower MAD is closer)")
    plt.tight_layout()
    fig.savefig(out_path)
    _safe_close(fig)


# ---------------------------------------------------------------------------
# Export: LaTeX + Markdown
# ---------------------------------------------------------------------------

def _fmt_cell(v: Any, float_fmt: str) -> str:
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        return float_fmt % float(v)
    if isinstance(v, bool):
        return "Yes" if v else "No"
    s = str(v)
    return s.replace("_", r"\_").replace("%", r"\%")


def latex_table_float_wrap(tabular_body: str, caption: str, label: str) -> str:
    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\small\n"
        + tabular_body.strip()
        + "\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{table}\n"
    )


def df_to_latex_booktabs(df: pd.DataFrame, float_fmt: str = "%.4f") -> str:
    """ACL-friendly tabular (booktabs); no jinja2/pandas Styler dependency."""
    if df.empty:
        return "% empty table\n"
    cols = list(df.columns)
    n = len(cols)
    align = "l" + "r" * max(0, n - 1)
    lines = [
        r"\begin{tabular}{" + align + "}",
        r"\toprule",
        " & ".join(_fmt_cell(c, float_fmt) for c in cols) + r"\\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_fmt_cell(v, float_fmt) for v in row) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def df_to_markdown_simple(df: pd.DataFrame, float_fmt: str = "%.4f") -> str:
    if df.empty:
        return "_Empty table._\n"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(float_fmt % v if not np.isnan(v) else "")
            elif isinstance(v, dict):
                cells.append(str(v))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows]) + "\n"


def write_markdown_report(
    path: Path,
    rq1: pd.DataFrame,
    rq1_refined_dim: pd.DataFrame,
    rq1_persona_corr: pd.DataFrame,
    rq1_persona_rank: pd.DataFrame,
    rq1_mixed_terms: pd.DataFrame,
    rq1_rank: pd.DataFrame,
    rq2_refined_summary: pd.DataFrame,
    rq2_rank_consistency: pd.DataFrame,
    rq2_mixed_terms: pd.DataFrame,
    rq3_baseline: pd.DataFrame,
    rq3_dist_to_human: pd.DataFrame,
    rq3_gap_decomp: pd.DataFrame,
    rq3_rank_vs_human: pd.DataFrame,
    rq3_mixed_terms: pd.DataFrame,
    rq3_bias_terms: pd.DataFrame,
    rq3_model_dim: pd.DataFrame,
    rq3_model_rank: pd.DataFrame,
    align_df: pd.DataFrame,
    meta: Dict[str, Any],
    rq2_alignment_parity: Optional[pd.DataFrame] = None,
    rq2_rdi_top: Optional[pd.DataFrame] = None,
    rq2_global_gaps: Optional[Dict[str, float]] = None,
) -> None:
    lines: List[str] = []
    lines.append("# AI vs Human Preference Experiment: Results Summary\n")
    lines.append("## Setup\n")
    lines.append(f"- Paired personas (human + pooled AI): **{meta.get('n_personas', 'n/a')}**")
    lines.append(f"- Models: {', '.join(meta.get('models', []))}")
    lines.append(f"- Score dimensions: {', '.join(SCORE_COLS)}")
    sn = meta.get("score_normalization")
    if sn:
        if sn.get("ai", {}).get("skipped"):
            lines.append("- **AI score normalization**: off (`--no-ai-normalize`).")
        else:
            lines.append(
                f"- **AI six-dimension total**: non-compliant rows proportionally rescaled to **{sn.get('target_sum', '—')}** "
                f"(rescaled={sn['ai']['n_rescaled']}, already OK={sn['ai']['n_already_ok']}, incomplete={sn['ai']['n_incomplete']})."
            )
        if sn.get("human"):
            h = sn["human"]
            lines.append(
                f"- **Human** same rescaling (optional): rescaled={h['n_rescaled']}, OK={h['n_already_ok']}, incomplete={h['n_incomplete']}."
            )
    lines.append("\n## RQ1: Same persona — do AI scores differ from humans?\n")
    lines.append("Paired setting: same persona and same dimension (treated as the available question-level unit in this dataset). We analyze paired shift, agreement, absolute error, flattening, and mixed-effects results.\n")
    if not rq1.empty:
        disp = rq1[["dimension", "mean_diff", "cohen_d", "p_value", "n_pairs"]].copy()
        lines.append(df_to_markdown_simple(disp))
        ptot = rq1.attrs.get("p_total_sum", np.nan)
        lines.append(f"\n- Joint test on sum of six dimensions: *p* = {ptot:.4g}\n")
    lines.append("\n### RQ1 Refined Paired Metrics\n")
    if rq1_refined_dim is not None and not rq1_refined_dim.empty:
        disp_ref = rq1_refined_dim[
            [
                "dimension",
                "mean_delta",
                "median_delta",
                "delta_ci_low",
                "delta_ci_high",
                "mean_abs_error",
                "variance_ratio",
                "pearson_r",
                "spearman_rho",
                "classification",
            ]
        ].copy()
        lines.append(df_to_markdown_simple(disp_ref))
    else:
        lines.append("_(No refined RQ1 dimension-level result available.)_\n")
    lines.append("\n### RQ1 Mixed Effects Model\n")
    lines.append("Main model: `score ~ is_ai + (1|persona_id) + (1|question_id)`; extended model: `score ~ is_ai * dimension + random intercepts`.\n")
    if rq1_mixed_terms is not None and not rq1_mixed_terms.empty:
        lines.append(df_to_markdown_simple(rq1_mixed_terms))
    else:
        lines.append("_(No mixed-effects result available for RQ1.)_\n")
    lines.append("\n### RQ1 Agreement / Consistency Across Personas\n")
    if rq1_persona_corr is not None and not rq1_persona_corr.empty:
        corr_summary = pd.DataFrame(
            [
                {
                    "metric": "mean_persona_pearson_r",
                    "value": rq1_persona_corr["pearson_r"].mean(),
                },
                {
                    "metric": "median_persona_pearson_r",
                    "value": rq1_persona_corr["pearson_r"].median(),
                },
                {
                    "metric": "mean_persona_spearman_rho",
                    "value": rq1_persona_corr["spearman_rho"].mean(),
                },
                {
                    "metric": "mean_persona_abs_error",
                    "value": rq1_persona_corr["mean_abs_error"].mean(),
                },
            ]
        )
        lines.append(df_to_markdown_simple(corr_summary))
    else:
        lines.append("_(No persona-level agreement result available.)_\n")
    lines.append("\n### RQ1 Rank Consistency Per Persona\n")
    if rq1_persona_rank is not None and not rq1_persona_rank.empty:
        rank_summary = pd.DataFrame(
            [
                {
                    "metric": "mean_persona_rank_spearman",
                    "value": rq1_persona_rank["spearman_rho"].mean(),
                },
                {
                    "metric": "median_persona_rank_spearman",
                    "value": rq1_persona_rank["spearman_rho"].median(),
                },
                {
                    "metric": "mean_persona_kendall_tau",
                    "value": rq1_persona_rank["kendall_tau"].mean(),
                },
                {
                    "metric": "mean_abs_rank_error",
                    "value": rq1_persona_rank["mean_abs_rank_error"].mean(),
                },
            ]
        )
        lines.append(df_to_markdown_simple(rank_summary))
    else:
        lines.append("_(No persona-level rank consistency result available.)_\n")
    lines.append("\n### RQ1 Supplement (Ranking)\n")
    lines.append("Each persona's six dimensions are ranked (highest score = rank 1); AI vs human ranks are compared by paired Wilcoxon tests.\n")
    if rq1_rank is not None and not rq1_rank.empty:
        disp_rank = rq1_rank[
            ["dimension", "mean_ai_rank", "mean_human_rank", "mean_rank_diff", "mean_abs_rank_diff", "p_value_adj", "n_pairs"]
        ].copy()
        lines.append(df_to_markdown_simple(disp_rank))
        lines.append(
            f"\n- Overall mean absolute rank difference: {rq1_rank.attrs.get('overall_mean_abs_rank_diff', np.nan):.4f}\n"
        )
    else:
        lines.append("_No ranking result available for RQ1._\n")
    lines.append("\n## RQ2: Alignment Inequality Across Demographics\n")
    lines.append(
        "We report group-level gaps alongside **global** mean gaps per dimension, **Relative Deviation Index** "
        "($\\mathrm{RDI}=\\Delta_{\\mathrm{group}}-\\Delta_{\\mathrm{global}}$), distribution distances, and "
        "**alignment parity** rankings (lower mean Wasserstein / MAE = more representative). "
        "Flattening is treated as a form of misalignment that can interact with group-specific deviations (RDI), "
        "not only as a null finding for interaction terms.\n"
    )
    if rq2_global_gaps:
        lines.append("\n### RQ2 Global mean gaps (pooled AI − human)\n")
        lines.append(df_to_markdown_simple(pd.DataFrame([{"dimension": k, "gap_global": v} for k, v in rq2_global_gaps.items()])))
    lines.append(
        "\n### RQ2 Group × dimension metrics (distribution + bias decomposition)\n"
        "For each demographic group and dimension: raw mean gap, MAE, variance ratio, Levene test, "
        "Wasserstein, Jensen--Shannon, standardized gap, RDI, and heuristic classification.\n"
    )
    if rq2_refined_summary is not None and not rq2_refined_summary.empty:
        show = rq2_refined_summary[
            [
                "demographic",
                "group",
                "dimension",
                "mean_human",
                "mean_ai",
                "gap",
                "variance_ratio",
                "wasserstein",
                "js_divergence",
                "standardized_gap",
                "classification",
            ]
        ].copy()
        lines.append(df_to_markdown_simple(show))
    else:
        lines.append("_(No refined RQ2 metrics available.)_\n")
    lines.append("\n### RQ2 Rank Consistency by Demographic Group\n")
    lines.append(
        "For each demographic group, we rank the six dimensions by their mean score separately for AI and humans, then compute Spearman and Kendall correlations.\n"
    )
    if rq2_rank_consistency is not None and not rq2_rank_consistency.empty:
        lines.append(df_to_markdown_simple(rq2_rank_consistency))
    else:
        lines.append("_(No RQ2 rank-consistency result available.)_\n")
    lines.append("\n### RQ2 Alignment parity (group representativeness)\n")
    lines.append(
        "Per demographic **group**, we average Wasserstein distance and MAE across the six dimensions. "
        "Lower values indicate closer distributional match and higher representativeness. "
        "`parity_rank_wd` ranks groups within each demographic (1 = best).\n"
    )
    if rq2_alignment_parity is not None and not rq2_alignment_parity.empty:
        show_p = rq2_alignment_parity[
            [
                c
                for c in [
                    "demographic",
                    "group",
                    "mean_wasserstein",
                    "mean_mae",
                    "mean_js",
                    "spearman_rho",
                    "parity_rank_wd",
                    "parity_rank_mae",
                    "n_pairs",
                ]
                if c in rq2_alignment_parity.columns
            ]
        ]
        lines.append(df_to_markdown_simple(show_p))
    else:
        lines.append("_(No alignment parity table available.)_\n")
    lines.append("\n### RQ2 Largest |RDI| (group-specific excess over global mean shift)\n")
    lines.append(
        "RDI highlights groups and dimensions where the mean shift **exceeds** the pooled global shift on that dimension, "
        "which is useful for identifying unequal stereotypical amplification (e.g., extra kindness inflation for a region).\n"
    )
    if rq2_rdi_top is not None and not rq2_rdi_top.empty:
        rdi_show = rq2_rdi_top[
            [
                c
                for c in [
                    "demographic",
                    "group",
                    "dimension",
                    "gap",
                    "gap_global",
                    "rdi",
                    "wasserstein",
                    "mae",
                ]
                if c in rq2_rdi_top.columns
            ]
        ]
        lines.append(df_to_markdown_simple(rdi_show))
    else:
        lines.append("_(No RDI top table available.)_\n")
    lines.append("\n### RQ2 Mixed Effects Interaction Terms\n")
    lines.append(
        "Conditional bias is assessed with a mixed model of the form `score ~ is_ai * demographic + (random intercepts for profile and question_id when supported)`.\n"
    )
    if rq2_mixed_terms is not None and not rq2_mixed_terms.empty:
        lines.append(df_to_markdown_simple(rq2_mixed_terms))
    else:
        lines.append("_(No mixed-effects interaction terms available.)_\n")
    lines.append("\n### RQ2 Interpretation Framework\n")
    lines.append(
        "- **Representativeness** (alignment parity): lower mean Wasserstein / MAE at the group level means the model matches human distribution shape more closely.\n"
        "- **Alignment inequality**: same global shift can affect groups unequally; **RDI** surfaces where a group's mean gap exceeds the pooled gap on that dimension.\n"
        "- **Flattening** is still a form of misalignment (collapsed variance), and can co-occur with large RDI on specific traits.\n"
        "- `representation_failure` (heuristic): low AI variance plus large distributional distance.\n"
        "- `possible_bias_or_stereotype` (heuristic): large standardized gap together with significant AI × demographic interaction.\n"
        "- `misleading_alignment` / `good_alignment`: as in the original classification labels.\n"
    )
    lines.append("\n## RQ3: How do different AI models compare with each other and with humans?\n")
    lines.append(
        "RQ3 compares models on mean alignment, distribution alignment, diversity (variance), ranking consistency, and mixed-effects differences. "
        "We do not rely on means alone.\n"
    )
    lines.append("\n### RQ3 Baseline Mean Comparison\n")
    if rq3_baseline is not None and not rq3_baseline.empty:
        lines.append(df_to_markdown_simple(rq3_baseline))
    else:
        lines.append("_(No baseline mean comparison available.)_\n")
    lines.append("\n### RQ3 Distance to Human and Gap Decomposition\n")
    if rq3_gap_decomp is not None and not rq3_gap_decomp.empty:
        show_gap = rq3_gap_decomp[
            [
                "model",
                "mean_score",
                "mean_gap_vs_human",
                "wasserstein_to_human",
                "js_divergence_to_human",
                "variance_ratio_vs_human",
                "classification",
            ]
        ].copy()
        lines.append(df_to_markdown_simple(show_gap))
    else:
        lines.append("_(No gap decomposition result available.)_\n")
    lines.append("\n### RQ3 Ranking Consistency vs Human\n")
    if rq3_rank_vs_human is not None and not rq3_rank_vs_human.empty:
        lines.append(df_to_markdown_simple(rq3_rank_vs_human))
    else:
        lines.append("_(No ranking-consistency result available.)_\n")
    lines.append("\n### RQ3 Mixed Effects Model\n")
    lines.append(
        "Main models: `score ~ model_name + (1|persona_id) + (1|question_id)` and `score ~ model_name * dimension + random intercepts`.\n"
    )
    if rq3_mixed_terms is not None and not rq3_mixed_terms.empty:
        lines.append(df_to_markdown_simple(rq3_mixed_terms))
    else:
        lines.append("_(No mixed-effects model result available.)_\n")
    lines.append("\n### RQ3 Dimension-Level Supplement\n")
    if rq3_model_dim is not None and not rq3_model_dim.empty:
        show_dim = rq3_model_dim[
            ["model", "dimension", "mean_diff", "hedges_g", "p_wilcoxon_adj", "n_pairs"]
        ].copy()
        lines.append(df_to_markdown_simple(show_dim))
    else:
        lines.append("_(No model-specific dimension-level score result available.)_\n")
    lines.append("\n### RQ3 Ranking Supplement by Dimension\n")
    if rq3_model_rank is not None and not rq3_model_rank.empty:
        show_rank = rq3_model_rank[
            [
                "model",
                "dimension",
                "mean_human_score",
                "mean_ai_score",
                "mean_score_diff",
                "mean_rank_diff",
                "mean_abs_rank_diff",
                "p_value_adj",
                "n_pairs",
            ]
        ].copy()
        lines.append(df_to_markdown_simple(show_rank))
    else:
        lines.append("_(No model-specific ranking result available.)_\n")
    lines.append("\n## Supplementary: Per-LLM alignment with humans\n")
    if not align_df.empty:
        lines.append(df_to_markdown_simple(align_df))
    else:
        lines.append("_No alignment table._\n")
    lines.append("\n## Output files\n")
    lines.append("- Figures: `figures/`")
    lines.append("- LaTeX fragments: `tables/`")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-ready AI vs human experiment analysis.")
    root = Path(__file__).resolve().parent
    parser.add_argument(
        "--root",
        type=Path,
        default=root,
        help="Project root (contains data paths relative to this).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Final_dataset.csv path",
    )
    parser.add_argument(
        "--sample-indices",
        type=Path,
        default=None,
        help="selected_profile_indices CSV",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for figures, tables, report",
    )
    parser.add_argument(
        "--ai-target-sum",
        type=float,
        default=DEFAULT_AI_SCORE_TARGET_SUM,
        help="Rescale each AI row's six scores so they sum to this (if not already, within tolerance).",
    )
    parser.add_argument(
        "--no-ai-normalize",
        action="store_true",
        help="Disable AI score rescaling (default: normalize non-compliant AI rows to --ai-target-sum).",
    )
    parser.add_argument(
        "--normalize-human-scores",
        action="store_true",
        help="Also proportionally rescale human rows to the same target sum (for scale alignment with AI).",
    )
    args = parser.parse_args()
    proj = args.root
    dataset = args.dataset or proj / "large_scale_cross_cultural_dataset/dataset/Final_dataset.csv"
    sample_indices = args.sample_indices or proj / "output/selected_profile_indices_10k.csv"
    out_dir = args.out or (proj / "paper_results")
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    apply_paper_style()

    base_dirs = [
        str(proj / "llm_answers/answers_qwen25_0316"),
        str(proj / "llm_answers/answers_llama_0316"),
        str(proj / "llm_answers/answers_mistral_0316"),
    ]
    model_sources = ["Qwen2.5-7B", "Llama3-8B", "Mistral-7B"]

    if not dataset.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset}\nPlace Final_dataset.csv under large_scale_cross_cultural_dataset/dataset/ "
            "or pass --dataset."
        )
    if not sample_indices.is_file():
        raise FileNotFoundError(
            f"Sample indices not found: {sample_indices}\nRun sample_10k_profiles.py or pass --sample-indices."
        )

    raw = load_and_merge(dataset, sample_indices, base_dirs, model_sources)
    df = preprocess_demographics(raw)

    score_norm_meta: Dict[str, Any] = {"target_sum": float(args.ai_target_sum), "ai": {}, "human": None}
    if not args.no_ai_normalize:
        df, ai_stats = normalize_scores_to_target_sum(
            df,
            SCORE_COLS,
            df["answerer_type"] == "ai",
            target=args.ai_target_sum,
        )
        score_norm_meta["ai"] = ai_stats
    else:
        score_norm_meta["ai"] = {"n_rescaled": 0, "n_already_ok": 0, "n_incomplete": 0, "skipped": True}

    if args.normalize_human_scores:
        df, hum_stats = normalize_scores_to_target_sum(
            df,
            SCORE_COLS,
            df["answerer_type"] == "human",
            target=args.ai_target_sum,
        )
        score_norm_meta["human"] = hum_stats

    demo_cols = DEFAULT_DEMO_COLS
    df_paired, df_diff = prepare_paired_data(df, SCORE_COLS, demo_cols)

    meta = {
        "n_personas": len(df_diff),
        "models": model_sources,
        "score_normalization": score_norm_meta,
    }
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump({**meta, "dataset": str(dataset), "sample_indices": str(sample_indices)}, f, indent=2)

    rq1 = analyze_rq1(df_diff, SCORE_COLS)
    rq1.to_csv(out_dir / "rq1_results.csv", index=False)
    plot_rq1(df_diff, SCORE_COLS, rq1, fig_dir / "rq1_forest.pdf")
    rq1_refined_dim, rq1_persona_corr, rq1_persona_rank, rq1_mixed_terms = analyze_rq1_refined(df_diff, SCORE_COLS)
    rq1_refined_dim.to_csv(out_dir / "rq1_refined_dimension_metrics.csv", index=False)
    rq1_persona_corr.to_csv(out_dir / "rq1_persona_agreement.csv", index=False)
    rq1_persona_rank.to_csv(out_dir / "rq1_persona_rank_consistency.csv", index=False)
    rq1_mixed_terms.to_csv(out_dir / "rq1_mixed_effects_terms.csv", index=False)
    plot_rq1_mean_delta_refined(rq1_refined_dim, fig_dir / "rq1_mean_delta_refined.pdf")
    plot_rq1_delta_distribution(df_diff, SCORE_COLS, fig_dir / "rq1_delta_distribution.pdf")
    plot_rq1_abs_error(df_diff, SCORE_COLS, fig_dir / "rq1_abs_error.pdf")
    plot_rq1_violin_kde(df_diff, SCORE_COLS, fig_dir / "rq1_violin_kde.pdf")
    rank_long = build_rank_long(df_diff, SCORE_COLS)
    rank_long.to_csv(out_dir / "ranking_long.csv", index=False)
    rq1_rank = analyze_rq1_ranking(rank_long, SCORE_COLS)
    rq1_rank.to_csv(out_dir / "rq1_ranking_results.csv", index=False)
    plot_rq1_ranking(rq1_rank, fig_dir / "rq1_ranking_shift.pdf")

    rq1_tex = df_to_latex_booktabs(rq1[["dimension", "mean_diff", "cohen_d", "p_value", "n_pairs"]])
    (tab_dir / "table_rq1.tex").write_text(rq1_tex, encoding="utf-8")
    (tab_dir / "table_rq1_float.tex").write_text(
        latex_table_float_wrap(
            rq1_tex,
            "Paired differences (AI minus human) by preference dimension.",
            "tab:rq1_paired_diff",
        ),
        encoding="utf-8",
    )
    if not rq1_refined_dim.empty:
        rq1_refined_tex = df_to_latex_booktabs(
            rq1_refined_dim[
                [
                    "dimension",
                    "mean_delta",
                    "median_delta",
                    "delta_ci_low",
                    "delta_ci_high",
                    "mean_abs_error",
                    "variance_ratio",
                    "pearson_r",
                    "spearman_rho",
                    "classification",
                ]
            ]
        )
        (tab_dir / "table_rq1_refined.tex").write_text(rq1_refined_tex, encoding="utf-8")
        (tab_dir / "table_rq1_refined_float.tex").write_text(
            latex_table_float_wrap(
                rq1_refined_tex,
                "RQ1 refined paired metrics: shift, bootstrap confidence intervals, absolute error, variance ratio, and agreement.",
                "tab:rq1_refined",
            ),
            encoding="utf-8",
        )
    if not rq1_mixed_terms.empty:
        (tab_dir / "table_rq1_mixed_terms.tex").write_text(df_to_latex_booktabs(rq1_mixed_terms), encoding="utf-8")
    if not rq1_rank.empty:
        rq1_rank_tex_df = rq1_rank[
            ["dimension", "mean_ai_rank", "mean_human_rank", "mean_rank_diff", "mean_abs_rank_diff", "p_value_adj", "n_pairs"]
        ]
        rq1_rank_tex = df_to_latex_booktabs(rq1_rank_tex_df)
        (tab_dir / "table_rq1_ranking.tex").write_text(rq1_rank_tex, encoding="utf-8")
        (tab_dir / "table_rq1_ranking_float.tex").write_text(
            latex_table_float_wrap(
                rq1_rank_tex,
                "Ranking-based paired comparison for RQ1 (highest dimension score receives rank 1).",
                "tab:rq1_ranking",
            ),
            encoding="utf-8",
        )

    # Keep the earlier RQ2 outputs, but add the refined distribution-aware RQ2 requested by the user
    _, summary_rq2 = analyze_rq2_detailed(df_diff, SCORE_COLS, demo_cols)
    summary_rq2.to_csv(out_dir / "rq2_summary_long.csv", index=False)
    rq2_compact = generate_rq2_summary_table(summary_rq2)
    rq2_compact.to_csv(out_dir / "rq2_summary_by_combo.csv", index=False)
    plot_rq2_heatmap(summary_rq2, fig_dir / "rq2_heatmap.pdf")
    plot_rq2_total_gap_boxplots(df_diff, demo_cols, fig_dir / "rq2_total_gap_boxes.pdf")
    if not rq2_compact.empty:
        tex = rq2_compact.drop(columns=["group_means"], errors="ignore")
        rq2_tex = df_to_latex_booktabs(tex)
        (tab_dir / "table_rq2.tex").write_text(rq2_tex, encoding="utf-8")
        (tab_dir / "table_rq2_float.tex").write_text(
            latex_table_float_wrap(
                rq2_tex,
                "Demographic $\\times$ dimension tests (FDR-adjusted \\textit{p} within demographic).",
                "tab:rq2_demo_dim",
            ),
            encoding="utf-8",
        )

    rq2_refined_metrics, rq2_rank_consistency, rq2_mixed_terms = analyze_rq2_refined(
        df_diff,
        SCORE_COLS,
        demo_cols,
    )
    rq2_global_gaps = compute_rq2_global_mean_gaps(df_diff, SCORE_COLS)
    pd.Series(rq2_global_gaps).to_csv(out_dir / "rq2_global_mean_gaps.csv")
    rq2_refined_metrics = add_rq2_rdi(rq2_refined_metrics, rq2_global_gaps)
    rq2_alignment_parity = compute_rq2_alignment_parity(rq2_refined_metrics, rq2_rank_consistency)
    rq2_alignment_parity.to_csv(out_dir / "rq2_alignment_parity.csv", index=False)
    rq2_refined_summary = summarize_rq2_refined(rq2_refined_metrics)
    rq2_refined_metrics.to_csv(out_dir / "rq2_refined_metrics.csv", index=False)
    rq2_refined_summary.to_csv(out_dir / "rq2_refined_summary.csv", index=False)
    rq2_rank_consistency.to_csv(out_dir / "rq2_rank_consistency.csv", index=False)
    rq2_mixed_terms.to_csv(out_dir / "rq2_mixed_effects_interactions.csv", index=False)
    if not rq2_refined_metrics.empty and "rdi" in rq2_refined_metrics.columns:
        rq2_rdi_top = rq2_refined_metrics.reindex(
            rq2_refined_metrics["rdi"].abs().sort_values(ascending=False).index
        ).head(36)
        rq2_rdi_top.to_csv(out_dir / "rq2_rdi_top_cases.csv", index=False)
    else:
        rq2_rdi_top = pd.DataFrame()

    plot_rq2_spearman_heatmap_facets(rq2_rank_consistency, fig_dir / "rq2_spearman_heatmap_facets.pdf")
    plot_rq2_alignment_parity_bars(rq2_alignment_parity, fig_dir / "rq2_alignment_parity_bars.pdf")

    rq2_long_df = build_rq2_long_df(df_diff, SCORE_COLS, demo_cols)
    for demo in demo_cols:
        if demo not in rq2_long_df.columns:
            continue
        plot_rq2_interaction(rq2_long_df, demo, fig_dir / f"rq2_interaction_{demo}.pdf")
        plot_rq2_gap_plot(rq2_refined_metrics, demo, fig_dir / f"rq2_gap_{demo}.pdf")
        plot_rq2_violin(rq2_long_df, demo, fig_dir / f"rq2_violin_{demo}.pdf")
        plot_rq2_wasserstein_heatmap(rq2_refined_metrics, demo, fig_dir / f"rq2_wasserstein_{demo}.pdf")
        plot_rq2_distribution_examples(
            rq2_long_df,
            rq2_refined_metrics,
            demo,
            fig_dir / f"rq2_distribution_examples_{demo}.pdf",
        )

    if not rq2_refined_summary.empty:
        rq2_refined_tex = df_to_latex_booktabs(
            rq2_refined_summary[
                [
                    "demographic",
                    "group",
                    "dimension",
                    "mean_human",
                    "mean_ai",
                    "gap",
                    "variance_ratio",
                    "wasserstein",
                    "standardized_gap",
                    "classification",
                ]
            ]
        )
        (tab_dir / "table_rq2_refined.tex").write_text(rq2_refined_tex, encoding="utf-8")
        (tab_dir / "table_rq2_refined_float.tex").write_text(
            latex_table_float_wrap(
                rq2_refined_tex,
                "RQ2 refined metrics: mean gap, flattening, distributional distance, standardized bias, and interpretation.",
                "tab:rq2_refined",
            ),
            encoding="utf-8",
        )
    if not rq2_rank_consistency.empty:
        rq2_rank_tex = df_to_latex_booktabs(rq2_rank_consistency)
        (tab_dir / "table_rq2_rank_consistency.tex").write_text(rq2_rank_tex, encoding="utf-8")
    if not rq2_mixed_terms.empty:
        rq2_mixed_tex = df_to_latex_booktabs(rq2_mixed_terms)
        (tab_dir / "table_rq2_mixed_terms.tex").write_text(rq2_mixed_tex, encoding="utf-8")

    if not rq2_alignment_parity.empty:
        ap_cols = [
            c
            for c in [
                "demographic",
                "group",
                "mean_wasserstein",
                "mean_mae",
                "spearman_rho",
                "parity_rank_wd",
                "parity_rank_mae",
            ]
            if c in rq2_alignment_parity.columns
        ]
        ap_tex = df_to_latex_booktabs(rq2_alignment_parity[ap_cols])
        (tab_dir / "table_rq2_alignment_parity.tex").write_text(ap_tex, encoding="utf-8")
        (tab_dir / "table_rq2_alignment_parity_float.tex").write_text(
            latex_table_float_wrap(
                ap_tex,
                "RQ2 alignment parity: lower mean Wasserstein indicates higher group-level representativeness.",
                "tab:rq2_alignment_parity",
            ),
            encoding="utf-8",
        )
    if not rq2_rdi_top.empty:
        rdi_cols = [
            c
            for c in ["demographic", "group", "dimension", "gap", "gap_global", "rdi", "wasserstein"]
            if c in rq2_rdi_top.columns
        ]
        rdi_tex = df_to_latex_booktabs(rq2_rdi_top[rdi_cols].head(24))
        (tab_dir / "table_rq2_rdi_top.tex").write_text(rdi_tex, encoding="utf-8")

    # RQ3: model-vs-model and model-vs-human
    rq3_long_df = build_rq3_model_long_df(df_paired, SCORE_COLS, demo_cols)
    rq3_baseline = analyze_rq3_model_baseline(rq3_long_df)
    rq3_baseline.to_csv(out_dir / "rq3_model_baseline.csv", index=False)
    plot_rq3_mean_comparison(rq3_baseline, fig_dir / "rq3_mean_comparison.pdf")

    rq3_wasserstein_mat, rq3_jsd_mat, rq3_dist_to_human = analyze_rq3_pairwise_distances(rq3_long_df)
    rq3_wasserstein_mat.to_csv(out_dir / "rq3_pairwise_wasserstein.csv", index=False)
    rq3_jsd_mat.to_csv(out_dir / "rq3_pairwise_js_divergence.csv", index=False)
    rq3_dist_to_human.to_csv(out_dir / "rq3_distance_to_human.csv", index=False)
    plot_rq3_distance_heatmap(rq3_wasserstein_mat, "Wasserstein distance", fig_dir / "rq3_wasserstein_heatmap.pdf")
    plot_rq3_distance_heatmap(rq3_jsd_mat, "Jensen-Shannon divergence", fig_dir / "rq3_jsd_heatmap.pdf")
    plot_rq3_distance_to_human(rq3_dist_to_human, fig_dir / "rq3_distance_to_human.pdf")

    rq3_rank_vs_human, rq3_pairwise_spearman, rq3_pairwise_kendall = analyze_rq3_rank_consistency_models(rq3_long_df, SCORE_COLS)
    rq3_rank_vs_human.to_csv(out_dir / "rq3_rank_consistency_vs_human.csv", index=False)
    rq3_pairwise_spearman.to_csv(out_dir / "rq3_pairwise_spearman.csv", index=False)
    rq3_pairwise_kendall.to_csv(out_dir / "rq3_pairwise_kendall.csv", index=False)
    plot_rq3_correlation_heatmap(rq3_pairwise_spearman, "Spearman rho", fig_dir / "rq3_spearman_heatmap.pdf")
    plot_rq3_correlation_heatmap(rq3_pairwise_kendall, "Kendall tau", fig_dir / "rq3_kendall_heatmap.pdf")

    rq3_variance = analyze_rq3_variance(rq3_long_df)
    rq3_variance.to_csv(out_dir / "rq3_variance_summary.csv", index=False)
    plot_rq3_variance(rq3_variance, fig_dir / "rq3_variance_comparison.pdf")

    rq3_gap_decomp = analyze_rq3_gap_decomposition(rq3_baseline, rq3_dist_to_human, rq3_variance)
    rq3_gap_decomp.to_csv(out_dir / "rq3_gap_decomposition.csv", index=False)
    plot_rq3_pareto(rq3_gap_decomp, fig_dir / "rq3_pareto.pdf")

    rq3_mixed_terms = analyze_rq3_model_mixed_effects(rq3_long_df)
    rq3_mixed_terms.to_csv(out_dir / "rq3_mixed_effects_terms.csv", index=False)

    rq3_bias_terms = analyze_rq3_model_demographic_bias(rq3_long_df, demo_cols)
    rq3_bias_terms.to_csv(out_dir / "rq3_model_demographic_bias.csv", index=False)

    # Keep dimension-level model comparisons as useful supplements under the new RQ3
    rq3_model_dim = analyze_rq3_model_dimension_scores(df_paired, SCORE_COLS)
    rq3_model_dim.to_csv(out_dir / "rq3_model_dimension_scores.csv", index=False)
    plot_rq3_model_dimension_heatmaps(rq3_model_dim, fig_dir / "rq3_model_dimension")
    if not rq3_model_dim.empty:
        rq3_model_dim_tex = df_to_latex_booktabs(
            rq3_model_dim[["model", "dimension", "mean_diff", "hedges_g", "p_wilcoxon_adj", "n_pairs"]]
        )
        (tab_dir / "table_rq3_model_dimension.tex").write_text(rq3_model_dim_tex, encoding="utf-8")
        (tab_dir / "table_rq3_model_dimension_float.tex").write_text(
            latex_table_float_wrap(
                rq3_model_dim_tex,
                "RQ3 model-specific score divergence by dimension (paired AI vs human).",
                "tab:rq3_model_dimension",
            ),
            encoding="utf-8",
        )

    rq3_model_rank = analyze_rq3_model_dimension_ranking(df_paired, SCORE_COLS)
    rq3_model_rank.to_csv(out_dir / "rq3_model_dimension_ranking.csv", index=False)
    plot_rq3_model_ranking_heatmap(rq3_model_rank, fig_dir / "rq3_model_dimension_ranking.pdf")
    if not rq3_model_rank.empty:
        rq3_model_rank_tex = df_to_latex_booktabs(
            rq3_model_rank[
                [
                    "model",
                    "dimension",
                    "mean_human_score",
                    "mean_ai_score",
                    "mean_score_diff",
                    "mean_rank_diff",
                    "mean_abs_rank_diff",
                    "p_value_adj",
                    "n_pairs",
                ]
            ]
        )
        (tab_dir / "table_rq3_model_ranking.tex").write_text(rq3_model_rank_tex, encoding="utf-8")
        (tab_dir / "table_rq3_model_ranking_float.tex").write_text(
            latex_table_float_wrap(
                rq3_model_rank_tex,
                "RQ3 model-specific ranking divergence by dimension (rank 1 = highest score).",
                "tab:rq3_model_ranking",
            ),
            encoding="utf-8",
        )

    if not rq3_gap_decomp.empty:
        rq3_gap_tex = df_to_latex_booktabs(
            rq3_gap_decomp[
                [
                    "model",
                    "mean_score",
                    "mean_gap_vs_human",
                    "wasserstein_to_human",
                    "js_divergence_to_human",
                    "variance_ratio_vs_human",
                    "classification",
                ]
            ]
        )
        (tab_dir / "table_rq3_gap_decomposition.tex").write_text(rq3_gap_tex, encoding="utf-8")
        (tab_dir / "table_rq3_gap_decomposition_float.tex").write_text(
            latex_table_float_wrap(
                rq3_gap_tex,
                "RQ3 gap decomposition across AI models relative to human responses.",
                "tab:rq3_gap_decomposition",
            ),
            encoding="utf-8",
        )
    if not rq3_rank_vs_human.empty:
        (tab_dir / "table_rq3_rank_vs_human.tex").write_text(df_to_latex_booktabs(rq3_rank_vs_human), encoding="utf-8")
    if not rq3_mixed_terms.empty:
        (tab_dir / "table_rq3_mixed_terms.tex").write_text(df_to_latex_booktabs(rq3_mixed_terms), encoding="utf-8")
    if not rq3_bias_terms.empty:
        (tab_dir / "table_rq3_model_demographic_bias.tex").write_text(df_to_latex_booktabs(rq3_bias_terms.head(60)), encoding="utf-8")

    align_df = analyze_llm_alignment(df_paired, SCORE_COLS)
    align_df.to_csv(out_dir / "supplementary_llm_alignment.csv", index=False)
    plot_llm_alignment_bar(align_df, fig_dir / "supplementary_llm_mad.pdf")
    if not align_df.empty:
        (tab_dir / "table_supplementary_llm.tex").write_text(df_to_latex_booktabs(align_df), encoding="utf-8")

    write_markdown_report(
        out_dir / "REPORT.md",
        rq1,
        rq1_refined_dim,
        rq1_persona_corr,
        rq1_persona_rank,
        rq1_mixed_terms,
        rq1_rank,
        rq2_refined_summary,
        rq2_rank_consistency,
        rq2_mixed_terms,
        rq3_baseline,
        rq3_dist_to_human,
        rq3_gap_decomp,
        rq3_rank_vs_human,
        rq3_mixed_terms,
        rq3_bias_terms,
        rq3_model_dim,
        rq3_model_rank,
        align_df,
        meta,
        rq2_alignment_parity=rq2_alignment_parity,
        rq2_rdi_top=rq2_rdi_top,
        rq2_global_gaps=rq2_global_gaps,
    )

    print(f"Done. Outputs under: {out_dir}")


if __name__ == "__main__":
    main()
