# analysis.py
# Code generation, execution, and chart interpretation
# Uses CODE_MODEL (deepseek-coder:6.7b) for code
# Uses THINK_MODEL (qwen2.5:7b) for interpretation

import re
import io
import traceback
import contextlib

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import seaborn as sns
import ollama
import tokenization

from config import CODE_MODEL, THINK_MODEL, DEEPSEEK_TOKENS


# ═══════════════════════════════════════════════
# CODE CLEANING PIPELINE
# ═══════════════════════════════════════════════

def strip_tokens(code: str) -> str:
    """Remove DeepSeek special tokens and bare <> artifacts."""
    for token in DEEPSEEK_TOKENS:
        code = re.sub(token, "", code, flags=re.DOTALL)
    code = re.sub(r'\s*<>\s*\n', '\n', code)
    code = re.sub(r'\s*<>\s*', ' ', code)
    return code


def extract_from_fences(code: str) -> str:
    """Extract code from markdown fences if present."""
    if "```" in code:
        blocks = code.split("```")
        if len(blocks) >= 2:
            lines = blocks[1].splitlines()
            if lines and not lines[0].strip().startswith(
                ("import", "from", "#", "df", "plt", "fig", "ax", "sns", "kpis")
            ):
                lines = lines[1:]
            code = "\n".join(lines)
    return code


def remove_english_lines(code: str) -> str:
    """Remove plain English lines that are not valid Python."""
    python_keywords = {
        "import", "from", "def", "class", "if", "else", "elif", "for", "while",
        "return", "with", "as", "try", "except", "finally", "raise", "pass",
        "break", "continue", "lambda", "and", "or", "not", "in", "is",
        "True", "False", "None"
    }
    bad_patterns = [
        "pd.read_csv", "pd.read_excel", "pd.read_json", "pd.read_table",
        "open(", "df = ...", "df = pd.DataFrame(", "# Your DataFrame",
        "# Assuming df", "print(kpis)",
    ]

    def is_valid(line):
        s = line.strip()
        if not s or s.startswith("#"): return True
        if any(ch in s for ch in "=()[],."):  return True
        first = s.split()[0] if s.split() else ""
        return first in python_keywords

    lines = [l for l in code.splitlines() if is_valid(l)]
    lines = [l for l in lines if not any(p in l for p in bad_patterns)]
    return "\n".join(lines)


def fix_groupby_tuple(code: str) -> str:
    """Fix df.groupby('x')['a','b'] → df.groupby('x')[['a','b']]"""
    def replace_tuple_subscript(m):
        inner = m.group(1)
        if inner.strip().startswith('['): return m.group(0)
        return f"[[{inner}]]"
    return re.sub(
        r'\[([\'"][^\[\]]+[\'"](?:,\s*[\'"][^\[\]]+[\'"]+))\]',
        replace_tuple_subscript, code
    )


def fix_double_bracket_groupby(code: str) -> str:
    """Fix groupby([['a','b']]) and [[['a','b','c']]] patterns."""
    code = re.sub(r'\.groupby\(\[\[([^\[\]]+)\]\]\)', r'.groupby([\1])', code)
    return code

def fix_sns_colors(code: str) -> str:
    """Fix seaborn colors=['red','blue'] → palette=['red','blue']"""
    code = re.sub(r'sns\.(barplot|lineplot|scatterplot|histplot)\((.*?),\s*colors=', r'sns.\1(\2, palette=', code)
    return code

def clean_code(code: str) -> str:
    """Main cleaning entry point."""
    code = strip_tokens(code)
    code = extract_from_fences(code)
    code = remove_english_lines(code)
    code = fix_groupby_tuple(code)
    code = fix_double_bracket_groupby(code)
    code = fix_sns_colors(code)
    return code.strip()


# ─────────────────────────────────────────────
# CODE GENERATION
# ─────────────────────────────────────────────

def generate_code(question: str, df: pd.DataFrame, intent: dict, tables: dict | None = None) -> str:
    """Ask CODE_MODEL to write the analysis/plotting code."""
    col_list_str = ", ".join([f"{c} ({df[c].dtype})" for c in df.columns])
    df_context = f"DataFrame `df` shape {df.shape}. Columns: {col_list_str}"

    extra_tables_context = ""
    if tables:
        extra_tables_context = "\nExtra tables available as variables {name}_df:\n"
        for name, sdf in tables.items():
            extra_tables_context += f"- {name}_df: {sdf.shape[0]} rows, columns: {list(sdf.columns)}\n"

    chart_hint = "For charts, use `plt` or `sns`. NO `plt.show()`."
    if "two axis" in question.lower() or "dual axis" in question.lower():
        chart_hint += "\nDUAL AXIS HINT: use `ax1 = ax.twinx()` for a second Y axis."

    system_prompt = f"""You are an expert Python data analyst.
{chart_hint}
- The dataframe is already loaded as variable `df`
- ALWAYS use exact column names provided
- NEVER write df = pd.read_csv(...)
- ALWAYS use specific chart types if mentioned in intent ({intent.get('chart_types', 'none')})
- ONLY respond with executable Python code
- NO explanation or markdown fences.

Your entire response must be valid Python passable directly to exec()."""

    user_msg = f"""{df_context}
{extra_tables_context}

AVAILABLE COLUMNS IN df: {col_list_str}

User question: {question}

Python code only:"""

    response = tokenization.chat(
        model=CODE_MODEL,
        category="analysis",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_msg}
        ]
    )
    return clean_code(response["message"]["content"].strip())


# ─────────────────────────────────────────────
# CODE EXECUTION
# ─────────────────────────────────────────────

def execute_code(code: str, df: pd.DataFrame,
                 tables: dict | None = None) -> tuple[list, str | None]:
    """
    Executes generated code safely.
    Returns (list of figure segments, error).
    """
    df_exec = df.copy()
    namespace = {
        "df": df_exec, "pd": pd, "np": np,
        "plt": plt, "sns": sns,
    }
    if tables:
        for tname, tdf in tables.items():
            namespace[f"{tname}_df"] = tdf.copy()
            namespace[tname] = tdf.copy()

    figures = []
    error = None
    try:
        exec(code, namespace)  # noqa: S102
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
            buf.seek(0)
            figures.append(buf.read())
        plt.close("all")
    except Exception:
        error = traceback.format_exc()
        plt.close("all")

    return figures, error

# ─────────────────────────────────────────────
# AUTO-FIX CODE
# ─────────────────────────────────────────────

def autofix_code(code: str, error: str, df: pd.DataFrame | None = None) -> str:
    """Request a fix for broken code."""
    col_info = ""
    if df is not None:
        col_info = f"Current columns: {', '.join([f'{c} ({df[c].dtype})' for c in df.columns])}. "
        
    fix_response = tokenization.chat(
        model=CODE_MODEL,
        category="analysis",
        messages=[
            {
                "role": "system",
                "content": f"You are a Python debugger. {col_info}Return only fixed executable Python code. No explanation. No markdown fences."
            },
            {
                "role": "user",
                "content": f"Fix this code:\n{code}\n\nError:\n{error}\n\nFixed Python code only:"
            }
        ]
    )
    return clean_code(fix_response["message"]["content"].strip())


# ─────────────────────────────────────────────
# CHART INTERPRETATION
# ─────────────────────────────────────────────

def interpret_chart(question: str, code: str, df: pd.DataFrame) -> str:
    """Generate insight from chart code results."""
    numeric_summary = df.describe().to_string()
    actual_values = ""
    try:
        ns = {"df": df.copy(), "pd": pd, "np": np, "plt": plt, "sns": sns}
        exec(code, ns)
        plt.close("all")
        captured = []
        priority = ["result", "summary", "data", "agg", "stats"]
        for var in priority:
            obj = ns.get(var)
            if obj is not None and isinstance(obj, (pd.DataFrame, pd.Series)) and 1 <= len(obj) <= 20:
                captured.append(f"{var}:\n{obj.to_string()}")
        if captured:
            actual_values = "\nActual values:\n" + "\n\n".join(captured[:2])
    except Exception:
        pass

    system_prompt = """You are a data analyst. ABSOLUTELY ALWAYS respond in English ONLY. 
    Never use any other language. Write a concise 3-4 sentence insight in English based on the data."""

    user_msg = f"""Question: {question}
{actual_values}
Summary:
{numeric_summary}

Insight:"""

    response = tokenization.chat(
        model=THINK_MODEL,
        category="output",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ]
    )
    return response["message"]["content"].strip()
