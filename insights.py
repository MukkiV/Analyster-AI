# insights.py — Theory, insight, followup and suggestion generation
# Uses THINK_MODEL (qwen2.5:7b) for all responses
# Debug here if answers are wrong, in wrong language, or hallucinated

import pandas as pd
import ollama
import tokenization
from config import THINK_MODEL


def get_theory_answer(question: str, df=None) -> str:
    """Plain text answer. Includes dataset context if df provided."""
    context = ""
    if df is not None:
        col_info = ", ".join([f"{c} ({df[c].dtype})" for c in df.columns])
        sample = df.head(3).to_string(index=False)
        context = f"""

The user has uploaded a dataset:
Columns: {col_info}
Shape: {df.shape[0]} rows x {df.shape[1]} columns
Sample:
{sample}

Use this context if the question is about the dataset."""

    system_prompt = f"""You are a data science tutor and helpful assistant. Always respond in English only.
Answer clearly and concisely. No code. Plain explanation only.{context}"""

    response = tokenization.chat(
        model=THINK_MODEL,
        category="one_shot",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": question}
        ]
    )
    return response["message"]["content"].strip()


def get_insight_answer(question: str, df: pd.DataFrame) -> str:
    """Direct data-driven answer for which/what/highest/lowest questions."""
    col_info = ", ".join([f"{c} ({df[c].dtype})" for c in df.columns])
    sample   = df.head(3).to_string(index=False)
    summary  = df.describe(include="all").to_string()

    system_prompt = """You are a data analyst. Always respond in English only.
Give a direct, concise answer in 2-3 sentences.
Mention actual column names, specific values, and clear findings.
No code. No charts. Just the direct answer with specific numbers."""

    user_msg = f"""Dataset columns: {col_info}
Sample data:
{sample}
Summary statistics:
{summary}
Question: {question}"""

    response = tokenization.chat(
        model=THINK_MODEL,
        category="one_shot",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_msg}
        ]
    )
    return response["message"]["content"].strip()


def get_followup_questions(question: str, columns: list[str]) -> list[str]:
    """Generate 3 relevant follow-up questions after a successful analysis."""
    response = tokenization.chat(
        model=THINK_MODEL,
        category="analysis",
        messages=[{
            "role": "user",
            "content": f"""Based on this data analysis question: "{question}"
And these dataset columns: {columns}
Suggest exactly 3 short follow-up analysis questions the user might want to ask next.
Respond in English only. Return ONLY 3 questions, one per line, no numbering, no explanation."""
        }]
    )
    text = response["message"]["content"].strip()
    return [q.strip() for q in text.splitlines() if q.strip() and len(q.strip()) > 10][:3]


def get_prompt_suggestions(failed_question: str, columns: list[str], error: str) -> list[str]:
    """
    When a prompt fails after 3 attempts, generate 3 clearer rephrased
    versions the user can click to retry. Each suggestion must be a complete,
    specific, self-contained question using exact column names.
    """
    col_str     = ', '.join(columns[:15])
    error_short = error.strip().splitlines()[-1][:120] if error else ""

    response = tokenization.chat(
        model=THINK_MODEL,
        category="analysis",
        messages=[{
            "role": "system",
            "content": """You are a data analysis assistant. A user's question failed to generate working code.
Generate 3 alternative versions of the same question that are clearer and more likely to work.

STRICT RULES:
- Each suggestion must be a COMPLETE, SPECIFIC question — not a fragment or vague phrase
- Use EXACT column names from the dataset (listed below) in your suggestions
- Each suggestion must be between 10 and 25 words
- Suggestion 1: rephrase with exact column names spelled out
- Suggestion 2: simplify to a bar chart or line chart version of the same idea
- Suggestion 3: simplest possible version — one column, one chart type, one groupby
- Return ONLY 3 lines, one suggestion per line, no numbering, no explanation, no bullet points
- Always respond in English
- NEVER return a one or two word answer — every suggestion must be a complete question""",
        }, {
            "role": "user",
            "content": f"""Failed question: {failed_question}
Available columns: {col_str}
Error that occurred: {error_short}

Write 3 complete alternative questions:"""
        }]
    )
    text = response["message"]["content"].strip()
    # Filter: keep only lines that are complete questions (>15 chars, contain a verb or column name)
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    valid = [l for l in lines if len(l) > 15 and not l[0].isdigit()]
    return valid[:3]


def get_dashboard_insights(df: pd.DataFrame) -> str:
    """4 bullet point insights from the dataset for the dashboard."""
    response = tokenization.chat(
        model=THINK_MODEL,
        category="one_shot",
        messages=[{
            "role": "system",
            "content": """You are a data analyst. Always respond in English only. Write exactly 4 bullet point insights.
- Use specific numbers and values from the data summary
- Cover: top performer, lowest performer, overall trend, one anomaly
- Each bullet = one sentence with a specific value
- Start each line with •
- No generic statements"""
        }, {
            "role": "user",
            "content": f"Data summary:\n{df.describe().to_string()}\nColumns: {df.columns.tolist()}\n\nWrite 4 insights:"
        }]
    )
    return response["message"]["content"].strip()
