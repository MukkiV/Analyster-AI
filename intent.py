# intent.py — Intent detection using THINK_MODEL (qwen2.5:7b)
# Routes: theory | analysis | insight | table | sql | hypothesis | ml
# Debug here if wrong route is being taken

import re
import ollama
import tokenization
from config import THINK_MODEL


def detect_intent(question: str, columns: list[str]) -> dict:
    """
    Returns dict with type and metadata for routing.
    """
    q_low = question.lower().strip()

    # ── Fast keyword bypasses ──────────────────

    # Hypothesis testing — check before sql/table
    hyp_keywords = ["h0:", "h1:", "null hypothesis", "alternate hypothesis",
                    "alternative hypothesis", "hypothesis test", "significance test",
                    "test if", "test whether", "p-value", "reject", "z-test",
                    "t-test", "chi-square", "anova", "ttest", "ztest"]
    # Exclude purely conceptual/definition questions — let LLM route those to theory
    theory_prefixes = ("what is", "what are", "explain", "define", "how does",
                       "how do", "describe", "tell me about", "what does")
    is_theory_question = any(q_low.startswith(p) for p in theory_prefixes)
    if any(k in q_low for k in hyp_keywords) and not is_theory_question:
        return {"type": "hypothesis", "chart_count": 0, "chart_types": [],
                "needs_groupby": False, "kpi_count": 0}

    # ML / machine learning route
    ml_keywords = [
        "train", "predict", "classifier", "regression", "model",
        "machine learning", "random forest", "logistic", "xgboost",
        "accuracy", "r2 score", "feature importance", "confusion matrix",
        "train a model", "build a model", "ml model", "fit a model",
        "classification", "clustering"
    ]
    if any(k in q_low for k in ml_keywords) and not is_theory_question:
        return {"type": "ml", "chart_count": 0, "chart_types": [],
                "needs_groupby": False, "kpi_count": 0}

    # SQL keywords
    sql_keywords = ["select ", "select*", "sql query", "sql for", "write sql",
                    "run sql", "using sql", "sql —", "sql-", "sql:",
                    "join ", "inner join", "left join",
                    "right join", "where clause", "group by", "order by",
                    "show all ", "show me all ", "fetch all", "get all records",
                    "get records where"]
    if any(k in q_low for k in sql_keywords):
        return {"type": "sql", "chart_count": 0, "chart_types": [],
                "needs_groupby": False, "kpi_count": 0}

    # KPI/table fast bypass
    if any(k in q_low for k in ["kpi points", "kpi metrics", "summary table",
                                  "give me kpi", "show kpi"]):
        m = re.search(r'(\d+)\s*kpi', q_low)
        count = int(m.group(1)) if m else 0
        return {"type": "table", "chart_count": 0, "chart_types": [],
                "needs_groupby": False, "kpi_count": count}

    # ── Model-based classification ─────────────
    system_prompt = """You are an intent classifier for a data analysis chatbot. Always respond in English only.
Given a user question and dataset columns, classify the intent.

Respond ONLY in this exact format (no extra text):
TYPE: theory|analysis|insight|table|sql|hypothesis|ml
CHART_COUNT: <number>
CHART_TYPES: <comma separated chart types or none>
NEEDS_GROUPBY: true|false
KPI_COUNT: <number or 0>

Rules:
- "theory"     = conceptual questions, definitions, general questions (what is, explain, how does)
- "analysis"   = requests to plot or visualize data (show chart, plot, visualize, draw, bar chart, line chart)
- "insight"    = specific data questions (which is highest, lowest, best, worst, top N, how many)
- "table"      = KPI values, summaries, comparisons (show KPIs, give stats, compare, summary table)
- "sql"        = SQL queries, JOIN across tables, SELECT, filter rows, show all records matching condition
- "hypothesis" = hypothesis testing, H0/H1, z-test, t-test, chi-square, ANOVA, p-value, significance
- "ml"         = machine learning, train model, predict, classification, regression, accuracy, feature importance
- CHART_COUNT is 0 for theory, table, sql, hypothesis, ml — else 1
- CHART_TYPES examples: bar, line, scatter, histogram, boxplot, pie, dual_axis, heatmap, grouped_bar
- NEEDS_GROUPBY = true if question involves grouping by a category
- KPI_COUNT = exact number requested (e.g. "10 KPIs" = 10), 0 if not specified"""

    response = tokenization.chat(
        model=THINK_MODEL,
        category="input",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"Question: {question}\nDataset columns: {', '.join(columns)}"}
        ]
    )

    raw = response["message"]["content"].strip()
    result = {"type": "analysis", "chart_count": 1, "chart_types": ["bar"],
              "needs_groupby": False, "kpi_count": 0}

    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("TYPE:"):
            val = line.split(":", 1)[1].strip().lower()
            if "theory" in val:        result["type"] = "theory"
            elif "insight" in val:     result["type"] = "insight"
            elif "table" in val:       result["type"] = "table"
            elif "sql" in val:         result["type"] = "sql"
            elif "hypothesis" in val:  result["type"] = "hypothesis"
            elif "ml" in val:          result["type"] = "ml"       # FIX: was missing
            else:                      result["type"] = "analysis"
        elif line.startswith("CHART_COUNT:"):
            try: result["chart_count"] = int(line.split(":")[1].strip())
            except: pass
        elif line.startswith("CHART_TYPES:"):
            val = line.split(":", 1)[1].strip()
            result["chart_types"] = [c.strip() for c in val.split(",") if c.strip() != "none"]
        elif line.startswith("NEEDS_GROUPBY:"):
            result["needs_groupby"] = "true" in line.lower()
        elif line.startswith("KPI_COUNT:"):
            try: result["kpi_count"] = int(line.split(":")[1].strip())
            except: pass

    return result
