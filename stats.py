# stats.py — Hypothesis testing module
# Auto-selects test type from H0 and H1
# Uses CODE_MODEL for code generation
# Uses THINK_MODEL for test selection and interpretation
# Debug here if wrong test is selected or output is wrong

import re
import io
import traceback
import contextlib

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ollama
import tokenization

from config import CODE_MODEL, THINK_MODEL


# ─────────────────────────────────────────────
# TEST SELECTION
# ─────────────────────────────────────────────

def detect_hypothesis_intent(question: str, df: pd.DataFrame) -> dict:
    """
    Parse H0 and H1 from the question and determine:
    - test_type: ztest | ttest | two_sample_ttest | paired_ttest |
                 anova | chi_square | proportion_ztest | correlation
    - tail: left | right | two
    - h0: null hypothesis string
    - h1: alternate hypothesis string
    - columns: relevant columns from df
    - alpha: significance level (default 0.05)
    """
    col_info = ", ".join([f"{c} ({df[c].dtype})" for c in df.columns])
    n = len(df)

    system_prompt = f"""You are a statistics expert. Parse the user's hypothesis test request.

Dataset info:
Columns: {col_info}
Sample size n = {n}

Respond ONLY in this exact format:
H0: <null hypothesis>
H1: <alternate hypothesis>
TEST: ztest|ttest|two_sample_ttest|paired_ttest|anova|chi_square|proportion_ztest|correlation
TAIL: left|right|two
ALPHA: <float, default 0.05>
COL1: <primary column name>
COL2: <second column or grouping column if needed, else none>
REASON: <one sentence why this test was chosen>

Test selection rules:
- One sample mean, n >= 30          → ztest
- One sample mean, n < 30           → ttest
- Two independent group means       → two_sample_ttest
- Paired/before-after means         → paired_ttest
- 3+ group means                    → anova
- Categorical relationship/independence → chi_square
- Proportion vs fixed value         → proportion_ztest
- Linear relationship strength      → correlation

Tail selection from H1:
- H1 contains > or "greater" or "more" or "higher" → right
- H1 contains < or "less" or "lower" or "fewer"   → left
- H1 contains ≠ or "different" or "not equal"     → two"""

    response = tokenization.chat(
        model=THINK_MODEL,
        category="analysis",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": question}
        ]
    )

    raw = response["message"]["content"].strip()
    result = {
        "h0": "", "h1": "", "test": "ttest", "tail": "two",
        "alpha": 0.05, "col1": None, "col2": None, "reason": ""
    }

    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("H0:"):      result["h0"]     = line.split(":", 1)[1].strip()
        elif line.startswith("H1:"):    result["h1"]     = line.split(":", 1)[1].strip()
        elif line.startswith("TEST:"):  result["test"]   = line.split(":", 1)[1].strip().lower()
        elif line.startswith("TAIL:"):  result["tail"]   = line.split(":", 1)[1].strip().lower()
        elif line.startswith("COL1:"):  result["col1"]   = line.split(":", 1)[1].strip()
        elif line.startswith("COL2:"):
            val = line.split(":", 1)[1].strip()
            result["col2"] = None if val.lower() == "none" else val
        elif line.startswith("REASON:"): result["reason"] = line.split(":", 1)[1].strip()
        elif line.startswith("ALPHA:"):
            try: result["alpha"] = float(line.split(":", 1)[1].strip())
            except: result["alpha"] = 0.05

    return result


# ─────────────────────────────────────────────
# CODE GENERATION
# ─────────────────────────────────────────────

def generate_stats_code(question: str, intent: dict, df: pd.DataFrame) -> str:
    """Ask CODE_MODEL to write the hypothesis test code."""
    col_info = []
    for col in df.columns:
        sample = df[col].dropna().head(3).tolist()
        nuniq  = df[col].nunique()
        col_info.append(f"  {col} ({df[col].dtype}, {nuniq} unique): e.g. {sample}")

    valid_cols = df.columns.tolist()
    col1 = intent.get("col1")
    col2 = intent.get("col2")

    if col1 and col1 not in valid_cols:
        matches = [c for c in valid_cols if col1.lower() in c.lower() or c.lower() in col1.lower()]
        col1 = matches[0] if matches else valid_cols[0]
        intent = dict(intent); intent["col1"] = col1

    if col2 and col2 not in valid_cols:
        matches = [c for c in valid_cols if col2.lower() in c.lower() or c.lower() in col2.lower()]
        col2 = matches[0] if matches else None
        intent = dict(intent); intent["col2"] = col2

    col2_values = ""
    group1_val = ""
    group2_val = ""
    if col2 and col2 in df.columns:
        unique_vals = df[col2].dropna().unique().tolist()[:10]
        col2_values = f"\nActual unique values in '{col2}': {unique_vals}"
        h0_text = (intent.get("h0") or "").lower()
        h1_text = (intent.get("h1") or "").lower()
        for val in unique_vals:
            if str(val).lower() in h0_text or str(val).lower() in h1_text:
                if not group1_val:
                    group1_val = str(val)
                elif not group2_val:
                    group2_val = str(val)
        if group1_val:
            col2_values += f"\nFilter group 1: df[df['{col2}'] == '{group1_val}']"
        if group2_val:
            col2_values += f"\nFilter group 2: df[df['{col2}'] == '{group2_val}']"
        elif group1_val:
            col2_values += f"\nFilter group 2: df[df['{col2}'] != '{group1_val}']"

    test_map = {
        "ztest":             "scipy.stats.norm — one sample z-test",
        "ttest":             "scipy.stats.ttest_1samp — one sample t-test",
        "two_sample_ttest":  "scipy.stats.ttest_ind — independent two-sample t-test",
        "paired_ttest":      "scipy.stats.ttest_rel — paired t-test",
        "anova":             "scipy.stats.f_oneway — one-way ANOVA",
        "chi_square":        "scipy.stats.chi2_contingency — chi-square test of independence",
        "proportion_ztest":  "statsmodels.stats.proportion.proportions_ztest",
        "correlation":       "scipy.stats.pearsonr — Pearson correlation",
    }

    system_prompt = f"""You are a statistics expert and Python programmer.
Write executable Python code for a hypothesis test.

STRICT RULES:
- Output Python code ONLY — no explanation, no markdown fences
- df is already loaded as variable `df`
- Import scipy.stats and numpy as needed
- Store results in these exact variables:
    test_name    = string name of test used
    stat         = float test statistic (z, t, F, chi2, r)
    p_value      = float p-value
    critical_val = float or tuple of critical value(s)
    alpha        = float significance level
    reject_h0    = bool (True if reject, False if fail to reject)
    effect_size  = float or None (Cohen's d, Cramer's V etc if applicable)
    extra_info   = dict with any extra relevant values (df, n, mean, std etc)
- Do NOT use plt.show()

CORRELATION RULES (when test is correlation):
- ALWAYS use col1 and col2 directly — NEVER use a 'primary_column' variable:
    mask = ~(pd.isna(df['{intent['col1']}']) | pd.isna(df['{intent['col2']}']))
    x = df.loc[mask, '{intent['col1']}'].values
    y = df.loc[mask, '{intent['col2']}'].values
    stat, p_value = scipy.stats.pearsonr(x, y)
- NEVER correlate a column with itself
- x and y MUST be different columns
- ALWAYS get groups dynamically from the data — NEVER hardcode group names:
    groups = [df[df["category_col"] == g]["value_col"].dropna().values
              for g in df["category_col"].unique()]
    stat, p_value = scipy.stats.f_oneway(*groups)
- Store dfn and dfd explicitly in extra_info:
    k = len(groups)
    n_total = sum(len(g) for g in groups)
    dfn = k - 1
    dfd = n_total - k
    critical_val = float(scipy.stats.f.ppf(1 - alpha, dfn, dfd))
    extra_info = {{"dfn": dfn, "dfd": dfd, "k": k, "n": n_total}}
- ANOVA is always right-tailed — critical_val is a single float not a tuple

Test to implement: {intent['test']} using {test_map.get(intent['test'], 'appropriate scipy test')}
Tail: {intent['tail']} ({'one-tailed' if intent['tail'] != 'two' else 'two-tailed'})
Alpha: {intent['alpha']}
H0: {intent['h0']}
H1: {intent['h1']}
Primary column (values to test): {intent['col1']}
Grouping column: {intent['col2'] or 'none'}{col2_values}

CRITICAL — USE EXACT COLUMN NAMES:
- ONLY use column names listed in the DataFrame info above
- NEVER invent or guess column names
- For grouping: use df['{intent['col2']}'] NOT df['service'] or any other column
- For filtering by group: use the EXACT values shown in "Actual unique values" above

DataFrame info:
{chr(10).join(col_info)}

Python code only:"""

    response = tokenization.chat(
        model=CODE_MODEL,
        category="analysis",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"Write the hypothesis test code for: {question}"}
        ]
    )

    code = response["message"]["content"].strip()
    if "```" in code:
        blocks = code.split("```")
        if len(blocks) >= 2:
            lines = blocks[1].splitlines()
            if lines and not lines[0].strip().startswith(("import", "from", "#")):
                lines = lines[1:]
            code = "\n".join(lines)
    code = "\n".join(l for l in code.splitlines() if "plt.show()" not in l)
    return code.strip()


# ─────────────────────────────────────────────
# CODE CLEANING
# ─────────────────────────────────────────────

def clean_stats_code(code: str, df: pd.DataFrame) -> str:
    """
    Fix common stats code errors:
    - Replace wrong/hardcoded column names with actual df columns
    - Fix reject_h0 logic bug
    - Remove file loading
    """
    valid_cols = set(df.columns.tolist())

    # ── Security Check ──────────────
    dangerous = ["import os", "import sys", "import subprocess", "import pty", "import shlex", "exec(", "eval(", "open(", "__builtins__"]
    for d in dangerous:
        if d in code:
            return f"raise Exception('Security Error: {d} is not allowed.')"

    def fix_col_ref(m):
        col = m.group(1)
        if col in valid_cols:
            return m.group(0)
        matches = [c for c in valid_cols if col.lower() in c.lower() or c.lower() in col.lower()]
        if matches:
            return f"df['{matches[0]}']"
        return m.group(0)

    code = re.sub(r"df\['([^']+)'\]", fix_col_ref, code)

    # Fix reject_h0 logic bug: True then immediately False
    code = re.sub(
        r"if p_value < alpha:\s*\n\s*reject_h0 = True\s*\n\s*reject_h0 = False",
        "reject_h0 = bool(p_value < alpha)",
        code
    )

    # Fix: primary_column = 'id_col' — replace with first non-ID numeric col
    id_like = {'patient_id', 'staff_id', 'id', 'index'}
    lines = code.splitlines()
    for line_i, line in enumerate(lines):
        m = re.match(r"\s*primary_column\s*=\s*['\"](\\w+)['\"]", line)
        if m and m.group(1).lower() in id_like:
            num_cols = [c for c in valid_cols
                        if df[c].dtype in ['int64', 'float64']
                        and not any(k in c.lower() for k in ['id', 'week', 'month'])]
            if num_cols:
                lines[line_i] = f"primary_column = '{num_cols[0]}'"
                code = "\n".join(lines)
            break

    # Remove file loading
    clean = []
    for line in code.splitlines():
        if any(p in line for p in ["pd.read_csv(", "pd.read_excel(", "open("]):
            clean.append(f"# removed: {line.strip()[:50]}")
        else:
            clean.append(line)

    return "\n".join(clean)


# ─────────────────────────────────────────────
# CODE EXECUTION
# ─────────────────────────────────────────────

def execute_stats_code(code: str, df: pd.DataFrame) -> tuple[dict | None, str | None]:
    """
    Execute hypothesis test code.
    Returns (results_dict, error).
    """
    # Clean first — fix wrong columns, logic bugs
    code = clean_stats_code(code, df)

    import scipy.stats as spstats
    try:
        import statsmodels.stats.proportion as sm_prop
    except ImportError:
        sm_prop = None

    namespace = {
        "df": df.copy(), "pd": pd, "np": np,
        "stats": spstats, "scipy": __import__("scipy"),
    }
    if sm_prop:
        namespace["sm_prop"] = sm_prop

    namespace.update({
        "test_name": "Unknown", "stat": None, "p_value": None,
        "critical_val": None, "alpha": 0.05, "reject_h0": False,
        "effect_size": None, "extra_info": {}
    })

    stdout_cap = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_cap):
            exec(code, namespace)  # noqa: S102
        results = {
            "test_name":    namespace.get("test_name", "Unknown"),
            "stat":         namespace.get("stat"),
            "p_value":      namespace.get("p_value"),
            "critical_val": namespace.get("critical_val"),
            "alpha":        namespace.get("alpha", 0.05),
            "reject_h0":    namespace.get("reject_h0", False),
            "effect_size":  namespace.get("effect_size"),
            "extra_info":   namespace.get("extra_info", {}),
        }
        if "result" in namespace and isinstance(namespace["result"], dict):
            r = namespace["result"]
            for key in results:
                if key in r and r[key] is not None:
                    results[key] = r[key]
        for k in ("stat", "p_value", "alpha", "effect_size"):
            if results[k] is not None:
                try: results[k] = float(results[k])
                except: pass
        if results["reject_h0"] is not None:
            results["reject_h0"] = bool(results["reject_h0"])
        return results, None
    except Exception:
        return None, traceback.format_exc()


# ─────────────────────────────────────────────
# DISTRIBUTION CHART
# ─────────────────────────────────────────────

def plot_hypothesis_chart(results: dict, intent: dict) -> bytes | None:
    """
    Draw the distribution curve with rejection region,
    test statistic, and critical value(s) marked.
    Returns PNG bytes or None if plotting fails.
    """
    try:
        from scipy import stats as spstats

        if results.get("stat") is None or results.get("p_value") is None:
            return None

        stat         = float(results["stat"])
        alpha        = float(results.get("alpha", 0.05))
        tail         = intent.get("tail", "two")
        test         = intent.get("test", "ttest")
        reject       = results.get("reject_h0", False)
        critical_val = results.get("critical_val")

        fig, ax = plt.subplots(figsize=(10, 5))

        if test in ("ztest", "proportion_ztest"):
            dist = spstats.norm
            x    = np.linspace(-4, 4, 400)
            xlabel = "Z statistic"
        elif test == "chi_square":
            df_val = results["extra_info"].get("df", 5)
            dist   = spstats.chi2(df=df_val)
            x      = np.linspace(0, max(20, stat * 2), 400)
            xlabel = "Chi-square statistic"
        elif test == "anova":
            ei = results.get("extra_info", {})
            dfn = ei.get("dfn", ei.get("k", 3) - 1)        # FIX: removed bare len(df) reference
            dfd = ei.get("dfd", ei.get("df", ei.get("n", 50) - dfn - 1))
            dfn = max(1, int(dfn))
            dfd = max(2, int(dfd))
            dist = spstats.f(dfn, dfd)
            tail = "right"
            stat_plot = min(float(stat), 20.0) if not (np.isinf(stat) or np.isnan(stat)) else 8.0
            x_max = max(10, stat_plot * 1.8, float(critical_val) * 2 if critical_val else 10)
            x = np.linspace(0.001, x_max, 400)
            xlabel = "F statistic"
        elif test == "correlation":
            n_val = results["extra_info"].get("n", 30)
            df_t  = n_val - 2
            dist  = spstats.t(df=df_t)
            x     = np.linspace(-4, 4, 400)
            xlabel = "t statistic (correlation)"
        else:
            df_val = results["extra_info"].get("df", 30)
            dist   = spstats.t(df=df_val)
            x      = np.linspace(-4, 4, 400)
            xlabel = "t statistic"

        y = dist.pdf(x)
        ax.plot(x, y, color="steelblue", linewidth=2, label="Distribution")
        ax.fill_between(x, y, alpha=0.1, color="steelblue")

        if tail == "two":
            if critical_val is not None:
                cv = abs(float(critical_val)) if not isinstance(critical_val, (list, tuple)) else abs(critical_val[0])
            else:
                cv = abs(dist.ppf(alpha / 2))
            mask_left  = x <= -cv
            mask_right = x >= cv
            ax.fill_between(x, y, where=mask_left,  color="red", alpha=0.4, label="Rejection region")
            ax.fill_between(x, y, where=mask_right, color="red", alpha=0.4)
            ax.axvline(-cv, color="red", linestyle="--", linewidth=1.5, label=f"Critical value ±{cv:.3f}")
            ax.axvline( cv, color="red", linestyle="--", linewidth=1.5)
        elif tail == "right":
            if critical_val is not None:
                cv = float(critical_val)
            else:
                cv = dist.ppf(1 - alpha)
            mask = x >= cv
            ax.fill_between(x, y, where=mask, color="red", alpha=0.4, label="Rejection region")
            ax.axvline(cv, color="red", linestyle="--", linewidth=1.5, label=f"Critical value {cv:.3f}")
        else:
            if critical_val is not None:
                cv = float(critical_val)
            else:
                cv = dist.ppf(alpha)
            mask = x <= cv
            ax.fill_between(x, y, where=mask, color="red", alpha=0.4, label="Rejection region")
            ax.axvline(cv, color="red", linestyle="--", linewidth=1.5, label=f"Critical value {cv:.3f}")

        stat_display = stat
        if np.isinf(stat) or np.isnan(stat):
            stat_display = x[-1] * 0.9
        stat_y = dist.pdf(min(stat_display, x[-1]))
        ax.axvline(stat_display, color="darkorange", linewidth=2.5,
                   label=f"Test statistic = {stat:.4f}" if not np.isinf(stat) else "Test statistic = ∞")
        try:
            ax.annotate(f"stat={stat:.3f}" if not np.isinf(stat) else "stat=∞",
                        xy=(stat_display, stat_y),
                        xytext=(stat_display - abs(x[-1] - x[0]) * 0.15, stat_y + max(y) * 0.1),
                        arrowprops=dict(arrowstyle="->", color="darkorange"),
                        color="darkorange", fontsize=10)
        except Exception:
            pass

        if results["p_value"] is not None:
            ax.text(0.02, 0.97, f"p-value = {results['p_value']:.4f}\nα = {alpha}",
                    transform=ax.transAxes, verticalalignment="top",
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
                    fontsize=10)

        decision = "REJECT H₀" if reject else "FAIL TO REJECT H₀"
        color    = "red" if reject else "green"
        ax.set_title(f"{results['test_name']} — {decision}", fontsize=13, color=color, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Probability Density")
        ax.legend(loc="upper right", fontsize=9)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
        buf.seek(0)
        plt.close("all")
        return buf.read()

    except Exception:
        plt.close("all")
        return None


# ─────────────────────────────────────────────
# CHART CODE GENERATOR
# ─────────────────────────────────────────────

def get_chart_code(results: dict, intent: dict) -> str:
    """
    Return a readable Python code string that reproduces the distribution chart.
    This is shown to the user as the "chart code" in the output.
    """
    test  = intent.get("test", "ttest")
    tail  = intent.get("tail", "two")
    stat  = results.get("stat", 0)
    alpha = results.get("alpha", 0.05)
    cv    = results.get("critical_val", "None")
    pval  = results.get("p_value", 0)
    reject = results.get("reject_h0", False)
    ei     = results.get("extra_info", {})

    if test in ("ztest", "proportion_ztest"):
        dist_line = "dist = scipy.stats.norm"
        x_line    = "x = np.linspace(-4, 4, 400)"
        xlabel    = "Z statistic"
    elif test == "chi_square":
        df_val = ei.get("df", 5)
        dist_line = f"dist = scipy.stats.chi2(df={df_val})"
        x_line    = f"x = np.linspace(0, max(20, {stat:.2f} * 2), 400)"
        xlabel    = "Chi-square statistic"
    elif test == "anova":
        dfn = ei.get("dfn", 2); dfd = ei.get("dfd", 50)
        dist_line = f"dist = scipy.stats.f({dfn}, {dfd})"
        x_line    = f"x = np.linspace(0.001, {max(10, float(stat)*1.8 if stat else 10):.1f}, 400)"
        xlabel    = "F statistic"
    elif test == "correlation":
        n = ei.get("n", 30)
        dist_line = f"dist = scipy.stats.t(df={n - 2})"
        x_line    = "x = np.linspace(-4, 4, 400)"
        xlabel    = "t statistic (correlation)"
    else:
        df_val = ei.get("df", 30)
        dist_line = f"dist = scipy.stats.t(df={df_val})"
        x_line    = "x = np.linspace(-4, 4, 400)"
        xlabel    = "t statistic"

    decision = "REJECT H₀" if reject else "FAIL TO REJECT H₀"

    if tail == "two":
        cv_val = abs(float(cv)) if cv not in (None, "None") else "dist.ppf(1 - alpha/2)"
        rejection_lines = f"""mask_l = x <= -{cv_val}
mask_r = x >= {cv_val}
ax.fill_between(x, y, where=mask_l, color="red", alpha=0.4, label="Rejection region")
ax.fill_between(x, y, where=mask_r, color="red", alpha=0.4)
ax.axvline(-{cv_val}, color="red", linestyle="--", linewidth=1.5, label=f"Critical ±{cv_val:.3f}" if isinstance({cv_val}, float) else "Critical value")
ax.axvline( {cv_val}, color="red", linestyle="--", linewidth=1.5)"""
    elif tail == "right":
        cv_val = float(cv) if cv not in (None, "None") else "dist.ppf(1 - alpha)"
        rejection_lines = f"""mask = x >= {cv_val}
ax.fill_between(x, y, where=mask, color="red", alpha=0.4, label="Rejection region")
ax.axvline({cv_val}, color="red", linestyle="--", linewidth=1.5, label=f"Critical value {cv_val:.3f}" if isinstance({cv_val}, float) else "Critical value")"""
    else:
        cv_val = float(cv) if cv not in (None, "None") else "dist.ppf(alpha)"
        rejection_lines = f"""mask = x <= {cv_val}
ax.fill_between(x, y, where=mask, color="red", alpha=0.4, label="Rejection region")
ax.axvline({cv_val}, color="red", linestyle="--", linewidth=1.5, label=f"Critical value {cv_val:.3f}" if isinstance({cv_val}, float) else "Critical value")"""

    return f"""import numpy as np
import matplotlib.pyplot as plt
import scipy.stats

# ── Distribution parameters ──────────────────
alpha = {alpha}
stat  = {stat:.4f}
{dist_line}
{x_line}
y = dist.pdf(x)

# ── Plot distribution curve ───────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(x, y, color="steelblue", linewidth=2, label="Distribution")
ax.fill_between(x, y, alpha=0.1, color="steelblue")

# ── Shade rejection region ────────────────────
{rejection_lines}

# ── Mark test statistic ───────────────────────
ax.axvline({stat:.4f}, color="darkorange", linewidth=2.5,
           label=f"Test statistic = {stat:.4f}")

# ── Annotate ─────────────────────────────────
ax.text(0.02, 0.97, f"p-value = {pval:.4f}\nalpha = {alpha}",
        transform=ax.transAxes, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

ax.set_title("{results.get('test_name', 'Hypothesis Test')} — {decision}",
             fontsize=13, fontweight="bold")
ax.set_xlabel("{xlabel}")
ax.set_ylabel("Probability Density")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()
"""


# ─────────────────────────────────────────────
# INTERPRETATION
# ─────────────────────────────────────────────

def interpret_hypothesis_result(question: str, results: dict, intent: dict) -> str:
    """Ask THINK_MODEL to explain the hypothesis test result in plain English."""
    response = tokenization.chat(
        model=THINK_MODEL,
        category="analysis",
        messages=[{
            "role": "system",
            "content": "You are a statistician. ABSOLUTELY ALWAYS respond in English ONLY. Never use any other language. Explain the statistical test results in 3-4 sentences of plain English."
        }, {
            "role": "user",
            "content": f"""Question: {question}

H0: {intent['h0']}
H1: {intent['h1']}
Test: {results['test_name']}
Tail: {intent['tail']}-tailed
Test statistic: {results['stat']:.4f}
p-value: {results['p_value']:.4f}
Critical value: {results['critical_val']}
Alpha: {results['alpha']}
Decision: {'REJECT H0' if results['reject_h0'] else 'FAIL TO REJECT H0'}

Explain what this means in plain English:"""
        }]
    )
    return response["message"]["content"].strip()
