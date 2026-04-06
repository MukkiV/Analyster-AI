# ml.py — Machine Learning Pipeline
# Handles classification and regression tasks
# Uses THINK_MODEL for problem detection
# Uses CODE_MODEL for sklearn pipeline generation
# Debug here if wrong model selected or accuracy is wrong

import io
import re
import json
import traceback
import contextlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ollama
import tokenization

from config import CODE_MODEL, THINK_MODEL


# ─────────────────────────────────────────────
# PROBLEM DETECTION
# ─────────────────────────────────────────────

def detect_ml_intent(question: str, df: pd.DataFrame,
                     previous_result: dict | None = None) -> dict:
    """
    Uses THINK_MODEL to detect:
    - target column
    - problem type: classification or regression
    - feature columns
    - best 3 models to try
    - whether this is an improvement request
    Returns dict with these keys.
    """
    col_info = []
    for col in df.columns:
        dtype  = str(df[col].dtype)
        nuniq  = df[col].nunique()
        sample = df[col].dropna().head(3).tolist()
        col_info.append(f"  {col} ({dtype}, {nuniq} unique values): {sample}")

    improve_keywords = [
        "improve", "enhance", "better", "boost", "increase accuracy",
        "tune", "optimize", "feature engineering", "scale", "perform better",
        "bad accuracy", "low accuracy", "not good", "try harder", "do better"
    ]
    is_improvement = previous_result is not None and any(
        k in question.lower() for k in improve_keywords
    )

    prev_context = ""
    if is_improvement and previous_result:
        prev_context = f"""
Previous model results:
- Best model: {previous_result.get('best_model_name')}
- Score: {previous_result.get('best_score', 0):.4f}
- Target: {previous_result.get('target')}
- Features used: {previous_result.get('feature_names', [])}
- Problem type: {previous_result.get('problem_type')}
The user wants to improve this model."""

    classifiers = [
        "LogisticRegression", "RandomForestClassifier",
        "GradientBoostingClassifier", "SVC", "KNeighborsClassifier",
        "MLPClassifier", "DecisionTreeClassifier", "ExtraTreesClassifier"
    ]
    regressors = [
        "LinearRegression", "RandomForestRegressor",
        "GradientBoostingRegressor", "SVR", "KNeighborsRegressor",
        "MLPRegressor", "Ridge", "Lasso"
    ]

    response = tokenization.chat(
        model=THINK_MODEL,
        category="analysis",
        messages=[{
            "role": "system",
            "content": f"""You are a machine learning expert. Analyze the question and dataset.
Return ONLY a JSON object with these exact keys:
{{
  "target": "column_name_to_predict",
  "problem_type": "classification" or "regression",
  "features": ["col1", "col2", ...],
  "models": ["Model1", "Model2", "Model3"],
  "is_improvement": true or false,
  "reason": "one sentence explanation"
}}
Rules:
- target: column the user wants to predict
- problem_type: classification if categorical target, regression if numeric continuous
- features: all useful columns except target and ID columns
- models: pick the 3 BEST models for this specific task from:
    Classification: {classifiers}
    Regression: {regressors}
  If user mentions a specific model (e.g. "random forest", "svm"), include that model first
  Otherwise pick the 3 most suitable for the data size and problem
- is_improvement: true if user is asking to improve a previous model
- Always respond in English only
- Return ONLY the JSON, no other text"""
        }, {
            "role": "user",
            "content": f"""Question: {question}

Columns:
{chr(10).join(col_info)}
{prev_context}

JSON only:"""
        }]
    )

    # Check if user explicitly specified a model type — override qwen's detection
    q_low = question.lower()
    explicit_type = None
    if any(k in q_low for k in ["regression model", "use regression", "linear regression",
                                  "predict the value", "continuous", "regressor"]):
        explicit_type = "regression"
    elif any(k in q_low for k in ["classification model", "use classification", "classify",
                                   "categorize", "predict the class", "predict if",
                                   "logistic", "classifier"]):
        explicit_type = "classification"

    text = response["message"]["content"].strip()
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group())
            if parsed.get("target") not in df.columns:
                parsed["target"] = df.columns[-1]
            parsed["features"] = [f for f in parsed.get("features", [])
                                   if f in df.columns and f != parsed["target"]]
            if not parsed["features"]:
                parsed["features"] = [c for c in df.columns if c != parsed["target"]]
            if explicit_type:
                parsed["problem_type"] = explicit_type
            if not parsed.get("models") or explicit_type:
                parsed["models"] = (
                    ["RandomForestClassifier", "GradientBoostingClassifier", "LogisticRegression"]
                    if parsed.get("problem_type") == "classification"
                    else ["RandomForestRegressor", "GradientBoostingRegressor", "LinearRegression"]
                )
            parsed["is_improvement"] = bool(parsed.get("is_improvement", is_improvement))
            parsed["previous_result"] = previous_result
            return parsed
        except Exception:
            pass

    # Fallback
    target = df.columns[-1]
    features = [c for c in df.columns if c != target]
    n_unique = df[target].nunique()
    prob_type = explicit_type or ("classification" if n_unique <= 20 else "regression")
    return {
        "target": target,
        "problem_type": prob_type,
        "features": features,
        "models": (
            ["RandomForestClassifier", "GradientBoostingClassifier", "LogisticRegression"]
            if prob_type == "classification"
            else ["RandomForestRegressor", "GradientBoostingRegressor", "LinearRegression"]
        ),
        "is_improvement": is_improvement,
        "previous_result": previous_result,
        "reason": "Auto-detected from data"
    }


# ─────────────────────────────────────────────
# ML CODE STRUCTURAL CLEANER
# ─────────────────────────────────────────────

def clean_ml_code(code: str, target: str = "") -> str:
    """
    Fix structural/syntax errors in ML code without calling the model.
    Runs before exec() and after every autofix attempt.
    """
    from config import DEEPSEEK_TOKENS

    # ── Security Check ──────────────
    dangerous = ["import os", "import sys", "import subprocess", "import pty", "import shlex", "exec(", "eval(", "open(", "__builtins__"]
    for d in dangerous:
        if d in code:
            return f"raise Exception('Security Error: {d} is not allowed.')"

    # 0. Strip DeepSeek special tokens first
    for token in DEEPSEEK_TOKENS:
        code = re.sub(token, "", code, flags=re.DOTALL)
    code = re.sub(r'<>\s*\n', '\n', code)
    code = re.sub(r'\s*<>\s*', ' ', code)

    # 1. Strip markdown fences
    if "```" in code:
        blocks = code.split("```")
        if len(blocks) >= 2:
            lines = blocks[1].splitlines()
            if lines and not lines[0].strip().startswith(("import", "from", "#", "df", "X", "y")):
                lines = lines[1:]
            code = "\n".join(lines)

    # 2. Remove any file loading lines — df is always pre-loaded
    # FIX: was duplicated in original (steps 1b and 2 were identical) — now a single pass
    bad_patterns = [
        "pd.read_csv", "pd.read_excel", "pd.read_json",
        "open(", "pd.read_table", "pd.read_parquet",
    ]
    code = "\n".join(
        f"# removed file load: {l.strip()[:60]}" if any(p in l for p in bad_patterns) else l
        for l in code.splitlines()
    )

    # 3. Fix literal 'target' column references
    if target:
        code = re.sub(r"df\[(['\"])target\1\]",   f"df['{target}']",  code)
        code = re.sub(r"X\[(['\"])target\1\]",    f"df['{target}']",  code)
        code = re.sub(r"drop\((['\"])target\1",   f"drop('{target}'", code)
        code = re.sub(r"!=\s*(['\"])target\1",    f"!= '{target}'",   code)
        code = re.sub(r"==\s*(['\"])target\1",    f"== '{target}'",   code)

    # 4. Fix unclosed braces
    opens = code.count('{') - code.count('}')
    if 0 < opens <= 5:
        code = code.rstrip() + "\n" + "}" * opens

    opens_sq = code.count('[') - code.count(']')
    if 0 < opens_sq <= 5:
        code = code.rstrip() + "\n" + "]" * opens_sq

    opens_p = code.count('(') - code.count(')')
    if 0 < opens_p <= 3:
        code = code.rstrip() + ")" * opens_p

    # 5. Fix missing ml_results — inject minimal fallback
    if "ml_results" not in code:
        tgt = target or "target"
        code += f"""

# Auto-injected fallback ml_results
try:
    _fi = getattr(best_model, 'feature_importances_', None) if 'best_model' in dir() else None
    ml_results = {{
        'best_model_name':    best_model_name if 'best_model_name' in dir() else 'Unknown',
        'best_score':         float(best_score) if 'best_score' in dir() else 0.0,
        'all_scores':         scores if 'scores' in dir() else {{}},
        'y_test':             y_test if 'y_test' in dir() else [],
        'y_pred':             y_pred if 'y_pred' in dir() else [],
        'feature_names':      feature_names if 'feature_names' in dir() else [],
        'feature_importances': _fi,
        'problem_type':       'classification',
        'target':             '{tgt}',
        'metric_name':        'Accuracy',
    }}
except Exception:
    ml_results = None
"""

    # 6. Align get_dummies train/test split
    if "get_dummies" in code and "reindex" not in code and "X_train" in code and "X_test" in code:
        code = re.sub(
            r"(X_train\s*,\s*X_test\s*,\s*y_train\s*,\s*y_test\s*=\s*train_test_split[^\n]+)",
            r"\1\nX_test = X_test.reindex(columns=X_train.columns, fill_value=0)",
            code
        )

    # 7. Remove plt.show() calls
    code = "\n".join(l for l in code.splitlines() if "plt.show()" not in l)

    # 8. Remove lines with unterminated strings
    clean_lines = []
    for line in code.splitlines():
        s = line.strip()
        sq = s.count("'") - s.count("\\'")
        dq = s.count('"') - s.count('\\"')
        if (sq % 2 != 0 or dq % 2 != 0) and not s.startswith('#'):
            clean_lines.append(f"# skipped malformed: {line[:50]}")
        else:
            clean_lines.append(line)
    code = "\n".join(clean_lines)

    # 9. Detect and fix data leakage — feature_names[:-1] slicing includes target
    if target:
        fixed_lines = []
        for line in code.splitlines():
            if "feature_names[" in line and re.search(r'\bX\b|=\s*df\[', line):
                fixed_lines.append(f"# fixed leakage: {line.strip()}")
                fixed_lines.append(
                    f"feature_names = [c for c in df.columns if c != '{target}']"
                )
                continue
            fixed_lines.append(line)
        code = "\n".join(fixed_lines)

    return code.strip()


# ─────────────────────────────────────────────
# ML CODE GENERATION
# ─────────────────────────────────────────────

def generate_ml_code(question: str, ml_intent: dict, df: pd.DataFrame) -> str:
    """Generate full sklearn pipeline code for the detected ML task."""
    target       = ml_intent["target"]
    features     = ml_intent["features"]
    problem_type = ml_intent["problem_type"]
    models       = ml_intent.get("models", [])
    is_improvement = ml_intent.get("is_improvement", False)
    prev_result  = ml_intent.get("previous_result")

    cat_features = [f for f in features if df[f].dtype == object]
    num_features = [f for f in features if df[f].dtype != object]
    metric       = "accuracy_score" if problem_type == "classification" else "r2_score"
    metric_name  = "Accuracy" if problem_type == "classification" else "R²"

    model_imports = {
        "LogisticRegression":           "from sklearn.linear_model import LogisticRegression",
        "RandomForestClassifier":       "from sklearn.ensemble import RandomForestClassifier",
        "GradientBoostingClassifier":   "from sklearn.ensemble import GradientBoostingClassifier",
        "SVC":                          "from sklearn.svm import SVC",
        "KNeighborsClassifier":         "from sklearn.neighbors import KNeighborsClassifier",
        "MLPClassifier":                "from sklearn.neural_network import MLPClassifier",
        "DecisionTreeClassifier":       "from sklearn.tree import DecisionTreeClassifier",
        "ExtraTreesClassifier":         "from sklearn.ensemble import ExtraTreesClassifier",
        "LinearRegression":             "from sklearn.linear_model import LinearRegression",
        "RandomForestRegressor":        "from sklearn.ensemble import RandomForestRegressor",
        "GradientBoostingRegressor":    "from sklearn.ensemble import GradientBoostingRegressor",
        "SVR":                          "from sklearn.svm import SVR",
        "KNeighborsRegressor":          "from sklearn.neighbors import KNeighborsRegressor",
        "MLPRegressor":                 "from sklearn.neural_network import MLPRegressor",
        "Ridge":                        "from sklearn.linear_model import Ridge",
        "Lasso":                        "from sklearn.linear_model import Lasso",
    }
    needed_imports = "\n".join(model_imports.get(m, "") for m in models if m in model_imports)

    model_inits = []
    for m in models:
        if m in ("RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier"):
            model_inits.append(f'"{m}": {m}(n_estimators=100, random_state=42)')
        elif m in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
            model_inits.append(f'"{m}": {m}(n_estimators=100, random_state=42)')
        elif m == "LogisticRegression":
            model_inits.append(f'"{m}": {m}(max_iter=1000, random_state=42)')
        elif m in ("SVC", "SVR"):
            model_inits.append(f'"{m}": {m}()')
        elif m in ("MLPClassifier", "MLPRegressor"):
            model_inits.append(f'"{m}": {m}(max_iter=500, random_state=42)')
        elif m in ("Ridge", "Lasso"):
            model_inits.append(f'"{m}": {m}()')
        else:
            model_inits.append(f'"{m}": {m}()')
    models_dict = "{\n    " + ",\n    ".join(model_inits) + "\n}"

    improvement_section = ""
    if is_improvement and prev_result:
        prev_score = prev_result.get("best_score", 0)
        prev_model = prev_result.get("best_model_name", "")
        improvement_section = f"""
IMPROVEMENT MODE — previous best: {prev_model} score={prev_score:.4f}
CRITICAL: df is ALREADY in memory. NEVER write pd.read_csv() or any file loading — instant crash.
Apply these techniques to beat {prev_score:.4f}:
1. StandardScaler on ALL numeric features
2. class_weight='balanced' on classifiers
3. n_estimators=300, max_depth tuning via cross-validation
4. Use cross_val_score(cv=5).mean() as final score — more reliable
5. Try StackingClassifier with best 2 base models + LogisticRegression meta
6. Feature selection: SelectKBest(f_classif, k='all') to rank, keep top 80%
Target: exceed {prev_score:.4f}"""

    system_prompt = f"""You are an expert ML engineer using scikit-learn.
Generate a complete, production-quality ML pipeline for a {problem_type} task.

ABSOLUTE RULES — NEVER BREAK THESE:
- Output Python code ONLY — no explanations, no markdown fences
- df is ALREADY loaded as a variable — NEVER use pd.read_csv(), open(), or any file loading
- NEVER write: df = pd.read_csv(...) or df = pd.read_excel(...) — this will crash
- Target column: '{target}'
- Feature columns: {features}
- Categorical features (need encoding): {cat_features}
- Numeric features: {num_features}
- Always do 80/20 train/test split with random_state=42
- Use ONLY these 3 models: {models}
{improvement_section}

CRITICAL — PREVENT DATA LEAKAGE:
- ALWAYS define y FIRST, then X EXCLUDING the target:
    y = df['{target}']
    le = LabelEncoder()
    y = le.fit_transform(y)
    X = pd.get_dummies(df[[col for col in df.columns
                            if col not in ['{target}', 'patient_id', 'id']]])
    feature_names = X.columns.tolist()
- NEVER use feature_names[:-1] or feature_names[1:] to select features
- NEVER include the target column inside X
- NEVER call get_dummies on the full df then use all columns as features

REQUIRED IMPORTS (already available, but import anyway):
{needed_imports}
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import {metric}
import warnings; warnings.filterwarnings('ignore')

MODELS TO TRAIN (use exactly these):
models = {models_dict}

CRITICAL FINAL STEP — end code with exactly this:
ml_results = {{
    'best_model_name': best_model_name,
    'best_score':      best_score,
    'all_scores':      scores,
    'y_test':          y_test,
    'y_pred':          y_pred,
    'feature_names':   feature_names,
    'feature_importances': feature_importances,
    'problem_type':    '{problem_type}',
    'target':          '{target}',
    'metric_name':     '{metric_name}',
}}"""

    response = tokenization.chat(
        model=CODE_MODEL,
        category="analysis",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_msg}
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

    # Fix literal 'target' references
    code = re.sub(r"df\[(['\"])target\1\]",    f"df['{target}']",    code)
    code = re.sub(r"X\[(['\"])target\1\]",     f"df['{target}']",    code)
    code = re.sub(r"drop\((['\"])target\1",    f"drop('{target}'",   code)
    code = re.sub(r"!=\s*(['\"])target\1",     f"!= '{target}'",     code)
    code = re.sub(r"==\s*(['\"])target\1",     f"== '{target}'",     code)

    return clean_ml_code(code, target=target)


# ─────────────────────────────────────────────
# ML CODE EXECUTION
# ─────────────────────────────────────────────

def execute_ml_code(code: str, df: pd.DataFrame) -> tuple[dict | None, str | None]:
    """
    Execute ML pipeline code.
    Returns (ml_results dict, error string or None).
    """
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression, LinearRegression
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        from sklearn.metrics import accuracy_score, r2_score, f1_score, mean_squared_error
        from sklearn.svm import SVC, SVR
        import warnings
        warnings.filterwarnings("ignore")
    except ImportError as e:
        return None, f"Missing dependency: {e}\nRun: pip install scikit-learn"

    namespace = {
        "df": df.copy(), "pd": pd, "np": np,
        "train_test_split": train_test_split,
        "LabelEncoder": LabelEncoder, "StandardScaler": StandardScaler,
        "OneHotEncoder": OneHotEncoder, "SimpleImputer": SimpleImputer,
        "Pipeline": Pipeline, "ColumnTransformer": ColumnTransformer,
        "LogisticRegression": LogisticRegression, "LinearRegression": LinearRegression,
        "RandomForestClassifier": RandomForestClassifier,
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingClassifier": GradientBoostingClassifier,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "SVC": SVC, "SVR": SVR,
        "accuracy_score": accuracy_score, "r2_score": r2_score,
        "f1_score": f1_score, "mean_squared_error": mean_squared_error,
        "warnings": __import__("warnings"),
        "ml_results": None,
    }

    stdout_cap = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_cap):
            exec(code, namespace)  # noqa: S102

        results = namespace.get("ml_results")

        if results is None:
            best_model = namespace.get("best_model")
            best_name  = namespace.get("best_model_name") or namespace.get("best_name") or "Unknown"
            best_score = namespace.get("best_score") or namespace.get("best_accuracy") or namespace.get("best_r2")
            all_scores = namespace.get("scores") or namespace.get("all_scores") or namespace.get("model_scores") or {}
            y_test     = namespace.get("y_test")
            y_pred     = namespace.get("y_pred")
            if y_pred is None: y_pred = namespace.get("best_predictions")
            feat_names = namespace.get("feature_names")
            if feat_names is None: feat_names = namespace.get("features") or []
            feat_imp   = namespace.get("feature_importances")
            if feat_imp is None and best_model is not None:
                feat_imp = getattr(best_model, "feature_importances_", None)
            prob_type  = namespace.get("problem_type") or "classification"
            target_col = namespace.get("target_col") or namespace.get("target") or "target"

            if best_score is not None and y_test is not None:
                results = {
                    "best_model_name":     str(best_name),
                    "best_score":          float(best_score),
                    "all_scores":          {str(k): float(v) for k, v in all_scores.items()} if all_scores else {},
                    "y_test":              y_test,
                    "y_pred":              y_pred if y_pred is not None else y_test,
                    "feature_names":       list(feat_names),
                    "feature_importances": feat_imp,
                    "problem_type":        prob_type,
                    "target":              target_col,
                    "metric_name":         "Accuracy" if prob_type == "classification" else "R²",
                }
            else:
                return None, "ml_results dict not found in generated code"

        results["best_score"] = float(results.get("best_score", 0))
        return results, None
    except Exception:
        return None, traceback.format_exc()


# ─────────────────────────────────────────────
# ML CHARTS
# ─────────────────────────────────────────────

def plot_ml_results(ml_results: dict) -> list[bytes]:
    """
    Generate charts from ML results:
    - Model comparison bar chart
    - Feature importance bar chart
    - Confusion matrix (classification) or residual plot (regression)
    Returns list of PNG bytes.
    """
    charts = []
    problem_type = ml_results.get("problem_type", "classification")

    # Chart 1: Model comparison
    try:
        scores = ml_results.get("all_scores", {})
        if scores:
            fig, ax = plt.subplots(figsize=(8, 4))
            models = list(scores.keys())
            vals   = [float(v) for v in scores.values()]
            colors = ['steelblue' if m != ml_results["best_model_name"] else 'seagreen' for m in models]
            bars = ax.barh(models, vals, color=colors)
            ax.set_xlabel(ml_results.get("metric_name", "Score"))
            ax.set_title(f'Model Comparison — Best: {ml_results["best_model_name"]}')
            ax.set_xlim(0, max(1.0, max(vals) * 1.1))
            for bar, val in zip(bars, vals):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                        f'{val:.4f}', va='center', fontsize=9)
            plt.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
            charts.append(buf.getvalue())
            plt.close(fig)
    except Exception:
        pass

    # Chart 2: Feature importance
    try:
        fi = ml_results.get("feature_importances")
        fn = ml_results.get("feature_names", [])
        if fi is not None and len(fn) > 0:
            fi_arr = np.array(fi)
            idx = np.argsort(fi_arr)[-15:]
            fig, ax = plt.subplots(figsize=(8, max(4, len(idx) * 0.4)))
            ax.barh([fn[i] for i in idx], fi_arr[idx], color='steelblue')
            ax.set_xlabel("Importance")
            ax.set_title(f"Feature Importance — {ml_results['best_model_name']}")
            plt.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
            charts.append(buf.getvalue())
            plt.close(fig)
    except Exception:
        pass

    # Chart 3: Confusion matrix or residual plot
    try:
        y_test = np.array(ml_results.get("y_test", []))
        y_pred = np.array(ml_results.get("y_pred", []))
        if len(y_test) > 0 and len(y_pred) > 0:
            if problem_type == "classification":
                from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
                cm  = confusion_matrix(y_test, y_pred)
                n_classes = len(np.unique(y_test))
                
                # Dynamic scaling to prevent cropping or overlap
                fig_w = min(20, max(6, n_classes * 0.4))
                fig_h = min(18, max(5, n_classes * 0.4))
                fig, ax = plt.subplots(figsize=(fig_w, fig_h))
                
                disp = ConfusionMatrixDisplay(confusion_matrix=cm)
                # Hide numbers inside squares if there's too many classes to prevent text overlap
                disp.plot(ax=ax, colorbar=True, cmap="Blues", include_values=(n_classes <= 15), xticks_rotation='vertical')
                ax.set_title(f"Confusion Matrix ({n_classes} Classes)")
                plt.tight_layout()
            else:
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.scatter(y_test, y_pred, alpha=0.5, color='steelblue')
                mn = min(y_test.min(), y_pred.min())
                mx = max(y_test.max(), y_pred.max())
                ax.plot([mn, mx], [mn, mx], 'r--', label='Perfect fit')
                ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
                ax.set_title("Actual vs Predicted")
                ax.legend()
                plt.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
            charts.append(buf.getvalue())
            plt.close(fig)
    except Exception:
        pass

    return charts


# ─────────────────────────────────────────────
# ML INTERPRETATION
# ─────────────────────────────────────────────

def interpret_ml_result(question: str, ml_results: dict) -> str:
    """Plain English summary of ML results."""
    scores_str = ", ".join([f"{k}: {v:.4f}" for k, v in ml_results.get("all_scores", {}).items()])
    n_classes  = len(set(ml_results.get("y_test", [])))
    baseline   = round(1.0 / n_classes, 4) if n_classes > 0 else 0.5
    best_score = ml_results.get("best_score", 0)
    low_note   = ""
    if best_score < baseline + 0.1:
        low_note = (
            f" NOTE: The best score ({best_score:.4f}) is close to the random baseline "
            f"({baseline:.4f} for {n_classes} classes), which suggests the available features "
            f"may not have strong predictive signal for this target in this dataset."
        )

    user_msg = f"""Question: {question}
Problem type: {ml_results.get('problem_type')}
Target column: {ml_results.get('target')}
Best model: {ml_results.get('best_model_name')} ({ml_results.get('metric_name')}: {best_score:.4f})
All models: {scores_str}
Random baseline for {n_classes} classes: {baseline:.4f}
{low_note}

Interpret these results honestly:"""

    response = tokenization.chat(
        model=THINK_MODEL,
        category="output",
        messages=[
            {"role": "system", "content": "You are a machine learning expert. ABSOLUTELY ALWAYS respond in English ONLY. Never use any other language. Summarize the ML metrics and model performance in 3-4 sentences of plain English."},
            {"role": "user",   "content": user_msg}
        ]
    )
    return response["message"]["content"].strip()
