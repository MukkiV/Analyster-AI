# ─────────────────────────────────────────────
# table.py
# KPI table and summary table generation
# Uses CODE_MODEL (deepseek-coder:6.7b) for code
# Debug here if KPI tables show wrong metrics,
# wrong row counts, or wrong values
# ─────────────────────────────────────────────

import re
import traceback

import pandas as pd
import numpy as np
import ollama
import tokenization

from config import CODE_MODEL, THINK_MODEL, DEEPSEEK_TOKENS
from analysis import clean_code


def get_table_data(
    question: str,
    df: pd.DataFrame,
    kpi_count: int = 0
) -> tuple[pd.DataFrame | None, str | None, str]:
    """
    Generates and executes pandas code to produce a summary table.
    Returns (dataframe, error, code_used).
    """
    col_info = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        sample = df[col].dropna().head(3).tolist()
        col_info.append(f"  - {col} ({dtype}): sample={sample}")

    count_rule = ""
    if kpi_count > 0:
        count_rule = f"\n- The user asked for exactly {kpi_count} KPI rows — result_table MUST have exactly {kpi_count} rows"

    system_prompt = f"""You are an expert Python data analyst.
Generate pandas code that produces a summary DataFrame answering the user's question.

STRICT RULES:
- The dataframe is ALREADY loaded as variable `df` — NEVER write df = ... or use pd.read_csv()
- Store the final result in a variable called `result_table`
- result_table must be a pandas DataFrame
- Round all numeric values to 2 decimal places
- Output Python code ONLY — no explanation, no markdown fences{count_rule}

KPI TABLE DATA — Generate exactly {kpi_count} distinct and relevant KPI rows.
For each row, use this exact pattern ON A SINGLE LINE:
kpis.append({{'KPI': 'Metric Name', 'Value': round(float(computed_value), 2)}})

CRITICAL RULES:
- NEVER use multi-line dictionaries or string splits. Each kpis.append(...) MUST be on ONE single line.
- NEVER recreate the dataframe inside the code. The dataframe is already loaded as 'df'.
- Generate EXACTLY {kpi_count} rows — brainstorm more if needed (Total X, Average Y, % Z, etc.)
- Use a LIST called kpis — NEVER use a dict
- result_table = pd.DataFrame(kpis) must be the last line
- For grouped summary tables ONLY (if question asks to compare):
  result_table = df.groupby('col')[['num1','num2']].agg(['sum','mean']).round(2).reset_index()"""

    user_msg = f"""DataFrame info:
Shape: {df.shape}
Columns:
{chr(10).join(col_info)}

Question: {question}

Python code only (store result in result_table):"""

    response = tokenization.chat(
        model=CODE_MODEL,
        category="analysis",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ]
    )

    code = clean_code(response["message"]["content"].strip())

    # Additional table-specific cleaning — fix dict-style kpis to list-append style
    if "kpis = {}" in code or ("kpis['" in code and "kpis.append" not in code):
        fixed_lines = []
        kpis_dict_mode = False
        for line in code.splitlines():
            if line.strip() == "kpis = {}":
                fixed_lines.append("kpis = []")
                kpis_dict_mode = True
            elif kpis_dict_mode and re.match(r"\s*kpis\['(.+?)'\]\s*=\s*(.+)", line):
                m = re.match(r"\s*kpis\['(.+?)'\]\s*=\s*(.+)", line)
                key, val = m.group(1), m.group(2).strip().rstrip(",")
                label = key.replace("_", " ").title()
                fixed_lines.append(f"kpis.append({{'KPI': '{label}', 'Value': {val}}})")
            else:
                fixed_lines.append(line)
        code = "\n".join(fixed_lines)

    return _execute_table_code(code, df, kpi_count)
 
 
def _execute_table_code(
    code: str,
    df: pd.DataFrame,
    kpi_count: int = 0
) -> tuple[pd.DataFrame | None, str | None, str]:
    """Execute table code and return (table, error, code)."""
    namespace = {"df": df.copy(), "pd": pd, "np": np}
    try:
        exec(code, namespace)  # noqa: S102
        tbl = namespace.get("result_table")
        if tbl is not None and isinstance(tbl, pd.DataFrame):
            final_count = kpi_count if kpi_count > 0 else 5
            tbl = tbl.head(final_count)
            return tbl.round(2).reset_index(drop=True), None, code
        return None, "result_table variable not found in generated code", code
    except Exception:
        first_error = traceback.format_exc()
 
        # Auto-retry once
        try:
            fix_response = tokenization.chat(
                model=CODE_MODEL,
                category="analysis",
                messages=[{
                    "role": "system",
                    "content": f"Fix the code so result_table is a valid pandas DataFrame with EXACTLY {kpi_count if kpi_count > 0 else 5} KPI rows. Use kpis=[] and kpis.append() style. Return fixed Python code only, no explanation."
                }, {
                    "role": "user",
                    "content": f"Original code:\n{code}\n\nError:\n{first_error}\n\nFixed code only:"
                }]
            )
            # FIX: use the already-imported clean_code from analysis (no inner import needed)
            fixed_code = clean_code(fix_response["message"]["content"].strip())
            namespace2 = {"df": df.copy(), "pd": pd, "np": np}
            exec(fixed_code, namespace2)  # noqa: S102
            tbl = namespace2.get("result_table")
            if tbl is not None and isinstance(tbl, pd.DataFrame):
                final_count = kpi_count if kpi_count > 0 else 5
                tbl = tbl.head(final_count)
                return tbl.round(2).reset_index(drop=True), None, fixed_code
            return None, "result_table not found after auto-fix", fixed_code
        except Exception:
            return None, traceback.format_exc(), code
