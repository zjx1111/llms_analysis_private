#!/usr/bin/env python3
"""
Build survey JSON from Excel for LLM prompts.

Reads the first column (PhraseID) and second column (English) from
'Translated survey - all languages.xlsx', and Codebook.xlsx for variable names.
- Excludes Demographics from the final survey prompt.
- When survey question text matches Codebook ITEMS, uses variable_name instead of QID.

Outputs:
1. survey_flat.json  - list of {question_id, content}; no Demographics; variable_name when matched
2. survey_for_prompt.json - grouped blocks (question + choices); no Demographics; variable_name when matched
3. survey_prompt_text.txt - plain text for copy-paste into prompt
"""

import json
import re
from pathlib import Path

import pandas as pd


def _norm_text(t: str) -> str:
    """Normalize question text for matching: strip and collapse whitespace."""
    if not t or (isinstance(t, float) and pd.isna(t)):
        return ""
    return " ".join(str(t).strip().split())


def load_codebook(codebook_path: str) -> tuple[dict[str, str], set[str]]:
    """
    Load Codebook.xlsx. Return:
    - item_to_var: normalized ITEMS -> VARIABLE NAME (only for non-Demographics, actual question items)
    - demographics_norms: set of normalized ITEMS that are Demographics (to exclude from prompt)
    """
    cb = pd.read_excel(codebook_path)
    # Only rows with actual survey question text (exclude "A transformed...", "A dichotomized...", etc.)
    skip = (
        cb["ITEMS"].astype(str).str.startswith("A transformed", na=False)
        | cb["ITEMS"].astype(str).str.startswith("A dichotomized", na=False)
        | cb["ITEMS"].astype(str).str.contains("List with available", na=False)
    )
    cb = cb[~skip].dropna(subset=["ITEMS"])
    cb = cb[cb["ITEMS"].astype(str).str.strip() != ""]

    item_to_var: dict[str, str] = {}
    demographics_norms: set[str] = set()

    for _, row in cb.iterrows():
        norm = _norm_text(row["ITEMS"])
        if not norm:
            continue
        sub = row.get("SUBCATEGORY") or ""
        var = row.get("VARIABLE NAME")
        if pd.isna(var):
            continue
        var = str(var).strip()
        if sub == "Demographics":
            demographics_norms.add(norm)
        else:
            # First occurrence wins for same ITEMS
            if norm not in item_to_var:
                item_to_var[norm] = var

    return item_to_var, demographics_norms


def load_survey_excel(excel_path: str) -> pd.DataFrame:
    """Load Excel, return DataFrame with columns phrase_id, content (English only)."""
    df = pd.read_excel(excel_path, header=None)
    # Row 0: language names, Row 1: "PhraseID", "EN", ...
    data = df.iloc[2:, [0, 1]].copy()
    data.columns = ["phrase_id", "content"]
    data = data.dropna(subset=["phrase_id"])
    data["phrase_id"] = data["phrase_id"].astype(str).str.strip()
    data = data[data["phrase_id"] != ""]
    data = data[data["content"].notna()]
    data["content"] = data["content"].astype(str).str.strip()
    data = data[data["content"] != ""]
    return data.reset_index(drop=True)


def build_flat_survey(
    df: pd.DataFrame,
    item_to_var: dict[str, str],
    demographics_norms: set[str],
) -> list[dict]:
    """One item per row: question_id + content. Excludes Demographics; uses variable_name when matched."""
    qid_pat = re.compile(r"^(QID\d+)_(QuestionText|Choice\d+)$")
    # Resolve which QIDs are Demographics (question text normalized matches demographics_norms)
    survey_qt = df[df["phrase_id"].astype(str).str.endswith("_QuestionText")].copy()
    survey_qt["norm"] = survey_qt["content"].apply(_norm_text)
    qid_to_var_or_qid: dict[str, str] = {}
    demographics_qids: set[str] = set()
    for _, row in survey_qt.iterrows():
        m = qid_pat.match(str(row["phrase_id"]))
        if not m:
            continue
        qid = m.group(1)
        norm = row["norm"]
        if norm in demographics_norms:
            demographics_qids.add(qid)
            continue
        qid_to_var_or_qid[qid] = item_to_var.get(norm, qid)

    out = []
    for _, row in df.iterrows():
        pid = str(row["phrase_id"])
        m = qid_pat.match(pid)
        if m:
            qid = m.group(1)
            if qid in demographics_qids:
                continue
            display_id = qid_to_var_or_qid.get(qid, qid)
            part = m.group(2)
            if part == "QuestionText":
                out.append({"question_id": display_id, "content": row["content"]})
            else:
                out.append({"question_id": f"{display_id}_{part}", "content": row["content"]})
        else:
            # Non-QID phrase (e.g. consent); include unless we had a way to mark Demographics
            out.append({"question_id": pid, "content": row["content"]})
    return out


def build_grouped_survey(
    df: pd.DataFrame,
    item_to_var: dict[str, str],
    demographics_norms: set[str],
) -> list[dict]:
    """
    Group by QID: each block has question_id (variable_name when matched), question_text, choices.
    Excludes Demographics blocks. Uses variable_name instead of QID when survey matches Codebook ITEMS.
    """
    qid_pat = re.compile(r"^(QID\d+)_(QuestionText|Choice\d+)$")
    blocks: dict[str, dict] = {}

    for _, row in df.iterrows():
        pid = row["phrase_id"]
        content = row["content"]
        m = qid_pat.match(pid)
        if not m:
            blocks[pid] = {"question_id": pid, "question_text": content, "choices": []}
            continue
        qid, part = m.group(1), m.group(2)
        if qid not in blocks:
            blocks[qid] = {"question_id": qid, "question_text": "", "choices": []}
        if part == "QuestionText":
            blocks[qid]["question_text"] = content
        else:
            blocks[qid]["choices"].append({"id": f"{qid}_{part}", "text": content})

    # Resolve variable_name and exclude Demographics
    order = []
    seen = set()
    for _, row in df.iterrows():
        pid = row["phrase_id"]
        m = qid_pat.match(pid)
        key = m.group(1) if m else pid
        if key not in seen:
            seen.add(key)
            order.append(key)

    result = []
    for k in order:
        if k not in blocks:
            continue
        blk = blocks[k]
        qtext = blk.get("question_text", "").strip()
        norm = _norm_text(qtext)
        if norm in demographics_norms:
            continue
        display_id = item_to_var.get(norm, k)
        choices = [
            {"id": f"{display_id}_{c['id'].split('_')[-1]}", "text": c["text"]}
            for c in blk["choices"]
        ]
        result.append({
            "question_id": display_id,
            "question_text": qtext,
            "choices": choices,
        })

    # Include standalone (non-QID) blocks only if not Demographics (no match => include)
    for k, blk in blocks.items():
        if k in order:
            continue
        if _norm_text(blk.get("question_text", "")) in demographics_norms:
            continue
        result.append({
            "question_id": blk["question_id"],
            "question_text": blk.get("question_text", ""),
            "choices": blk.get("choices", []),
        })
    return result


def main():
    base = Path(__file__).resolve().parent
    dataset_dir = base.parent / "dataset"
    excel_path = base / "Translated survey - all languages.xlsx"
    codebook_path = dataset_dir / "Codebook.xlsx"
    if not excel_path.exists():
        raise FileNotFoundError(f"Excel not found: {excel_path}")
    if not codebook_path.exists():
        raise FileNotFoundError(f"Codebook not found: {codebook_path}")

    item_to_var, demographics_norms = load_codebook(str(codebook_path))
    print(f"Codebook: {len(item_to_var)} non-Demographics item->variable, {len(demographics_norms)} Demographics items (excluded).")

    df = load_survey_excel(str(excel_path))
    print(f"Loaded {len(df)} rows (phrase_id + English content).")

    # 1. Flat list: no Demographics; variable_name when matched
    flat = build_flat_survey(df, item_to_var, demographics_norms)
    out_flat = base / "survey_flat.json"
    with open(out_flat, "w", encoding="utf-8") as f:
        json.dump(flat, f, ensure_ascii=False, indent=2)
    print(f"Wrote {out_flat} ({len(flat)} items).")

    # 2. Grouped by question: no Demographics; variable_name when matched
    grouped = build_grouped_survey(df, item_to_var, demographics_norms)
    out_prompt = base / "survey_for_prompt.json"
    with open(out_prompt, "w", encoding="utf-8") as f:
        json.dump(grouped, f, ensure_ascii=False, indent=2)
    print(f"Wrote {out_prompt} ({len(grouped)} question blocks).")

    # 3. Plain text for copy-paste into prompt
    prompt_lines = []
    for blk in grouped:
        qid = blk["question_id"]
        qtext = blk.get("question_text", "").strip()
        choices = blk.get("choices", [])
        if qtext:
            prompt_lines.append(f"[{qid}] {qtext}")
        for c in choices:
            prompt_lines.append(f"  - {c['text']}")
        if prompt_lines and not prompt_lines[-1].strip().startswith("-"):
            prompt_lines.append("")
    out_txt = base / "survey_prompt_text.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(prompt_lines))
    print(f"Wrote {out_txt} (plain text for copy-paste into prompt).")


if __name__ == "__main__":
    main()
