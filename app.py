# app.py — AI Data Analysis Chatbot
# Routes: theory | analysis | insight | table | sql | hypothesis | ml
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import traceback
import json as _json
import streamlit.components.v1 as components
import tokenization

from config    import CODE_MODEL, THINK_MODEL
from cleaning  import auto_clean
from intent    import detect_intent
from insights  import get_theory_answer, get_insight_answer, get_followup_questions, get_prompt_suggestions
from analysis  import generate_code, execute_code, autofix_code, interpret_chart, clean_code
from table     import get_table_data
from database  import (make_table_name, get_connection, load_tables,
                        get_schema_info, generate_sql, execute_sql,
                        autofix_sql, interpret_sql_result)
from stats     import (detect_hypothesis_intent, generate_stats_code,
                        execute_stats_code, plot_hypothesis_chart,
                        interpret_hypothesis_result, clean_stats_code,
                        get_chart_code)
from ml        import (detect_ml_intent, generate_ml_code,
                        execute_ml_code, plot_ml_results, interpret_ml_result,
                        clean_ml_code)

st.set_page_config(page_title="Analyster AI", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

from ui import (inject_css, render_header, render_welcome, render_data_bar,
               render_user_bubble, render_sidebar_table_card, render_section_label,
               render_output_label, render_suggestion_label,
               render_live_status, get_status_steps)

inject_css()
render_header(CODE_MODEL, THINK_MODEL)


# ── Session state ─────────────────────────────
for k, v in {
    "messages":               [],
    "tables":                 {},
    "df_cleaned":             None,
    "sql_conn":               None,
    "stop_flag":              False,
    "is_processing":          False,
    "followup_questions":     [],
    # FIX 6: contextual status tracking
    "_current_status_steps":  [("Analysing your question…", "🔍")],
    "_current_step_idx":      0,
    "_current_intent_type":   "analysis",
    "_current_question_preview": "",
    "total_tokens":           {"input": 0, "analysis": 0, "output": 0},
    "_current_tokens":        {"input": 0, "analysis": 0, "output": 0},
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

def rebuild_sql_connection():
    """Reload all tables into a fresh SQLite connection."""
    if st.session_state.tables:
        conn = get_connection()
        load_tables(st.session_state.tables, conn)
        st.session_state.sql_conn = conn


def build_merged_df(tables: dict) -> pd.DataFrame:
    """
    When multiple tables are uploaded, try to auto-merge them
    by detecting common columns (foreign keys).
    Falls back to the largest table if no join keys found.
    """
    if not tables:
        return pd.DataFrame()
    if len(tables) == 1:
        return list(tables.values())[0]

    dfs = list(tables.items())
    result_name, result_df = dfs[0]
    merged_cols = set(result_df.columns)
    remaining = dfs[1:]
    any_merged = False

    for attempt in range(len(remaining)):
        for i, (name, df) in enumerate(remaining):
            common = merged_cols & set(df.columns)
            join_cols = [c for c in common if any(
                k in c.lower() for k in ["id", "key", "code", "no"]
            )]
            if join_cols:
                try:
                    result_df = pd.merge(result_df, df, on=join_cols, how="left", suffixes=("", f"_{name}"))
                    merged_cols = set(result_df.columns)
                    remaining = [(n, d) for j, (n, d) in enumerate(remaining) if j != i]
                    any_merged = True
                    break
                except Exception:
                    continue

    if not any_merged:
        return max(tables.values(), key=len)
    return result_df


def get_best_df(tables: dict, question: str) -> pd.DataFrame:
    """
    Pick the most relevant table for a question using a two-pass scoring:
    Pass 1 — exact full column name match (5pts each)
    Pass 2 — individual underscore-split word match (1pt each, min 4 chars)
    Ties broken by number of rows (prefer larger/richer tables).
    Falls back to build_merged_df when no column names match at all.
    """
    if not tables:
        return pd.DataFrame()
    if len(tables) == 1:
        return list(tables.values())[0]

    q_low = question.lower()
    # Tokenise question into words for word-level matching
    import re as _re
    q_words = set(_re.findall(r"[a-z]+", q_low))

    scores = {}
    for name, df in tables.items():
        score = 0
        for col in df.columns:
            col_lower = col.lower()
            col_no_under = col_lower.replace("_", " ")
            # Full exact column name in question (highest signal)
            if col_lower in q_low or col_no_under in q_low:
                score += 5
            # Individual meaningful words from column name
            for word in col_lower.split("_"):
                if len(word) >= 4 and word in q_words:
                    score += 1
        scores[name] = score

    best_score = max(scores.values())
    if best_score >= 2:
        # Among tied tables, prefer the one with more rows (richer data)
        top_names = [n for n, s in scores.items() if s == best_score]
        best_name = max(top_names, key=lambda n: len(tables[n]))
        return tables[best_name]

    # No clear column match — fall back to merged or largest
    return build_merged_df(tables)


# ── Sidebar ───────────────────────────────────
with st.sidebar:
    render_section_label("Upload Data", margin_top=0)
    uploaded_files = st.file_uploader(
        "CSV or Excel files",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        new_tables_loaded = False
        for uploaded_file in uploaded_files:
            ext        = uploaded_file.name.split(".")[-1].lower()
            table_name = make_table_name(uploaded_file.name)
            if table_name in st.session_state.tables:
                continue
            try:
                raw_df = pd.read_csv(uploaded_file) if ext == "csv" else pd.read_excel(uploaded_file)
            except Exception as e:
                st.error(f"Could not read {uploaded_file.name}: {e}")
                continue
            cleaned_df, clean_log = auto_clean(raw_df)
            st.session_state.tables[table_name] = cleaned_df
            if "clean_logs" not in st.session_state:
                st.session_state.clean_logs = {}
            st.session_state.clean_logs[table_name] = clean_log
            if st.session_state.df_cleaned is None:
                st.session_state.df_cleaned = cleaned_df
            new_tables_loaded = True

        if new_tables_loaded:
            rebuild_sql_connection()

    # Cleaning logs hidden from sidebar — shown inline on upload only
    if st.session_state.get("clean_logs") and st.session_state.get("_show_clean_log"):
        for tname, clog in st.session_state.clean_logs.items():
            with st.expander(f"🧹 {tname} — cleaning log", expanded=False):
                for e in clog: st.caption(f"• {e}")

    # Show all loaded tables
    if st.session_state.tables:
        with st.expander("📚 Loaded Context", expanded=True):
            for tname, tdf in st.session_state.tables.items():
                render_sidebar_table_card(tname, tdf)

        with st.expander("🗄️ Active Schema", expanded=False):
            st.code(get_schema_info(st.session_state.tables), language="sql")

        tokenization.render_token_panel()

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑  Clear Terminal Session", use_container_width=True):
            st.session_state.tables     = {}
            st.session_state.df_cleaned = None
            st.session_state.sql_conn   = None
            st.session_state.messages   = []
            st.session_state.clean_logs = {}
            st.session_state.total_tokens = {"input": 0, "analysis": 0, "output": 0}
            st.session_state._current_tokens = {"input": 0, "analysis": 0, "output": 0}
            st.rerun()
    else:
        st.markdown("""
        <div style="padding:24px 16px;border:1.5px dashed rgba(255,255,255,0.1);border-radius:14px;
                    text-align:center;margin-top:8px;background:rgba(255,255,255,0.02);">
          <div style="font-size:28px;margin-bottom:8px;">⬆️</div>
          <div style="font-size:11px;color:rgba(255,255,255,0.3);line-height:1.7;">
            Upload a CSV or Excel file<br>to begin your analysis
          </div>
        </div>
        """, unsafe_allow_html=True)

# ── Main: data snapshot ──
if st.session_state.df_cleaned is not None:
    render_data_bar(st.session_state.tables)
    # Table preview — collapsible with clear heading
    if st.session_state.tables:
        st.markdown("""
        <div style="font-size:10px;color:rgba(255,255,255,0.28);text-transform:uppercase;
                    letter-spacing:2px;font-weight:700;margin:4px 0 6px;">
            🔍 Table Preview
        </div>
        """, unsafe_allow_html=True)
        with st.expander("📋 Preview — first 5 rows of each loaded table", expanded=False):
            if len(st.session_state.tables) > 1:
                tab_names = list(st.session_state.tables.keys())
                tabs = st.tabs(tab_names)
                for i, (tname, tdf) in enumerate(st.session_state.tables.items()):
                    with tabs[i]:
                        st.dataframe(tdf.head(5), use_container_width=True)
            else:
                tname = list(st.session_state.tables.keys())[0]
                tdf = st.session_state.df_cleaned
                st.caption(f"{tname} — first 5 rows")
                st.dataframe(tdf.head(5), use_container_width=True)

# ── Chat history ──────────────────────────────
turns = []
current_turn = []
for msg in st.session_state.messages:
    if msg["role"] == "user":
        if current_turn:
            turns.append(current_turn)
        current_turn = [msg]
    else:
        current_turn.append(msg)
if current_turn:
    turns.append(current_turn)

is_processing = st.session_state.get("is_processing", False)


def _render_assistant_msgs(asst_msgs):
    """Render assistant message blocks inside an expander."""
    for msg in asst_msgs:
        if msg["type"] == "text":
            st.markdown(msg["content"])
        elif msg["type"] == "code":
            with st.expander("📋 Generated code", expanded=False):
                st.code(msg["content"], language=msg.get("lang", "python"))
        elif msg["type"] == "image":
            c1, c2, c3 = st.columns([1, 4, 1])
            with c2: st.image(msg["content"], use_container_width=True)
        elif msg["type"] == "interpretation":
            st.info(msg["content"])
        elif msg["type"] == "table":
            st.dataframe(pd.read_json(msg["content"]), use_container_width=True)
        elif msg["type"] == "stats_result":
            # Parse the summary string back into components for a clean display
            st.info(msg["content"])
        elif msg["type"] == "ml_metrics":
            d = _json.loads(msg["content"])
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Best Model",   d.get("best_model_name", "—"))
            col2.metric(d.get("metric_name", "Score"), f"{d.get('best_score',0):.4f}")
            col3.metric("Problem Type", d.get("problem_type", "—").title())
            col4.metric("Target",       d.get("target", "—"))
        elif msg["type"] == "token_usage":
            tokenization.render_inline_tokens(
                msg.get("input", 0), 
                msg.get("analysis", 0), 
                msg.get("output", 0)
            )


def _get_summary(asst_msgs, user_question: str = "") -> str:
    """Build a meaningful summary string for the expander label based on output type."""
    # First pass: try to build a type-specific label
    for m in asst_msgs:
        if m["type"] == "ml_metrics":
            d = _json.loads(m["content"])
            return f"🤖 ML Result — {d.get('best_model_name','—')} | {d.get('metric_name','Score')}: {d.get('best_score',0):.4f}"
        elif m["type"] == "stats_result":
            content = m["content"]
            if "REJECT" in content:
                return f"🔬 Hypothesis Test — {content[:70]}"
            return f"🔬 Hypothesis Test Result"
        elif m["type"] == "table":
            q_short = user_question[:45].strip() if user_question else "Summary"
            return f"📋 Table — {q_short}"
        elif m["type"] == "image":
            q_short = user_question[:50].strip() if user_question else "Chart"
            return f"📊 Chart — {q_short}"

    # Second pass: use text/interpretation content
    for m in asst_msgs:
        if m["type"] == "interpretation" and m["content"].strip():
            txt = m["content"][:75].replace("\n", " ").replace("**", "")
            return f"💡 {txt}"
        elif m["type"] == "text" and m["content"].strip():
            txt = m["content"][:75].replace("\n", " ").replace("**", "")
            # Detect failed responses
            if txt.startswith("❌"):
                return f"❌ Failed — {user_question[:45]}"
            return f"💬 {txt}"
        elif m["type"] == "code":
            lang = m.get("lang", "python")
            q_short = user_question[:45].strip() if user_question else ""
            if lang == "sql":
                return f"🗄️ SQL Query — {q_short}"
            return f"📝 Generated Code — {q_short}"

    q_short = user_question[:50].strip() if user_question else "Analysis result"
    return f"📊 {q_short}"


for t_idx, turn in enumerate(turns):
    user_msgs = [m for m in turn if m["role"] == "user"]
    asst_msgs = [m for m in turn if m["role"] == "assistant"]
    is_latest  = (t_idx == len(turns) - 1)

    if is_latest and is_processing:
        # ── CURRENT PROMPT LOADING ────────────────
        for msg in user_msgs:
            render_user_bubble(msg["content"])
        # FIX 6: Show contextual status. Use st.empty() so it's replaced cleanly on rerun.
        _status_steps = st.session_state.get("_current_status_steps", [("Analysing your question…", "🔍")])
        _step_idx     = min(
            st.session_state.get("_current_step_idx", 0),
            len(_status_steps) - 1
        )
        _label, _icon = _status_steps[_step_idx]
        _status_slot = st.empty()
        st.session_state["_status_slot"] = _status_slot
        _status_slot.markdown(f"""
<div class="analyser-status-box">
  <div class="analyser-status-dot"></div>
  <span class="analyser-status-text">{_label}</span>
  <span class="analyser-status-icon">{_icon}</span>
</div>
""", unsafe_allow_html=True)

    else:
        # ── COMPLETED TURNS ───────────────────────
        # User prompt always visible, response in collapsed expander below.
        # Only the most recent completed turn starts expanded.
        # When a new prompt is loading, ALL previous turns are collapsed.
        is_latest_completed = is_latest and not is_processing
        # Also collapse the previous latest when processing starts
        # (it's now turns[-2] if processing, turns[-1] if not)
        expand = is_latest_completed

        for msg in user_msgs:
            render_user_bubble(msg["content"])

        if asst_msgs:
            user_q_text = user_msgs[0]["content"] if user_msgs else ""
            summary = _get_summary(asst_msgs, user_q_text)
            with st.expander(f"{summary}", expanded=expand):
                _render_assistant_msgs(asst_msgs)

# ── Follow-up suggestions ─────────────────────
if st.session_state.followup_questions and not st.session_state.get("is_processing"):
    render_suggestion_label("💡 Continue exploring", color="#acc7ff")
    cols = st.columns(len(st.session_state.followup_questions))
    for i, q in enumerate(st.session_state.followup_questions):
        with cols[i]:
            st.markdown('<div class="followup-btn">', unsafe_allow_html=True)
            if st.button(q, key=f"fup_{i}_{hash(q)}", use_container_width=True):
                st.session_state.followup_questions = []
                st.session_state["_pending_q"] = q
                st.session_state["_msg_added"] = True
                st.session_state.is_processing = True
                st.session_state.messages.append({"role": "user", "type": "text", "content": q})
                # FIX 6: initial status steps for follow-up
                st.session_state["_current_question_preview"] = q
                st.session_state["_current_status_steps"] = get_status_steps(q, "analysis")
                st.session_state["_current_step_idx"] = 0
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

# ── PROCESS ANALYSIS (Stop Button Hijacker) ──────────────────
if st.session_state.get("is_processing"):
    if st.button("⏹", key="stop_hijack", type="primary"):
        st.session_state.stop_flag = True
        st.session_state.is_processing = False
        st.rerun()
        
    components.html("""
    <script>
        const parent = window.parent.document;
        let lastKnownTarget = null;
        function lockStopButton() {
            const stopBtn = parent.querySelector('button[kind="primary"]');
            const targetArrow = parent.querySelector('[data-testid="stChatInputSubmitButton"]');
            if (stopBtn) {
                if (targetArrow) {
                    const rect = targetArrow.getBoundingClientRect();
                    stopBtn.style.display = 'block';
                    stopBtn.style.position = 'fixed';
                    stopBtn.style.top = rect.top + 'px';
                    stopBtn.style.left = rect.left + 'px';
                    stopBtn.style.width = rect.width + 'px';
                    stopBtn.style.height = rect.height + 'px';
                    stopBtn.style.margin = '0';
                    stopBtn.style.padding = '0';
                    stopBtn.style.zIndex = '99999999';
                    lastKnownTarget = rect;
                } else {
                    stopBtn.style.display = 'none';
                }
            }
            requestAnimationFrame(lockStopButton);
        }
        lockStopButton();
    </script>
    """, height=0, width=0)

# ── Process question ──────────────────────────
if st.session_state.df_cleaned is not None and "_pending_q" in st.session_state and not st.session_state.get("stop_flag", False):
    try:
        user_question = st.session_state.pop("_pending_q")
        tables        = st.session_state.tables
        st.session_state.stop_flag = False
        st.session_state.is_processing = True
        st.session_state.followup_questions = []

        df = get_best_df(tables, user_question) if len(tables) > 1 else st.session_state.df_cleaned

        msg_already_added = st.session_state.pop("_msg_added", False)
        if not msg_already_added:
            st.session_state.messages.append({"role": "user", "type": "text", "content": user_question})

        all_cols = []
        for tdf in tables.values():
            all_cols.extend(tdf.columns.tolist())
        all_cols = list(dict.fromkeys(all_cols))

        intent = detect_intent(user_question, all_cols)

        # Update session status steps
        _intent_steps = get_status_steps(user_question, intent["type"])
        st.session_state["_current_status_steps"] = _intent_steps
        st.session_state["_current_intent_type"]  = intent["type"]
        st.session_state["_current_step_idx"]     = 0

        def _advance_status(step_idx: int):
            st.session_state["_current_step_idx"] = min(step_idx, len(st.session_state["_current_status_steps"]) - 1)

        result = {
            "type": intent["type"], "text": None, "code": None, "sql": None, "figures": [],
            "interpretation": None, "error": None, "auto_fixed": False, "table": None,
            "stats_results": None, "stats_intent": None, "stats_chart": None,
        }

        class _SilentStatus:
            def update(self, label="", state=""): pass
            def __enter__(self): return self
            def __exit__(self, *a): pass

        with _SilentStatus() as status:
            # ── THEORY ────────────────────────────
            if intent["type"] == "theory":
                _advance_status(0)
                result["text"] = get_theory_answer(user_question, df)
                _advance_status(1)

            # ── TABLE ─────────────────────────────
            elif intent["type"] == "table":
                _advance_status(0); status.update(label="Detecting KPI metrics…")
                tbl, err, code = get_table_data(user_question, df, kpi_count=intent.get("kpi_count", 0))
                result.update({"table": tbl, "code": code, "error": err})
                _advance_status(1)

            # ── SQL ───────────────────────────────
            elif intent["type"] == "sql":
                _advance_status(0); status.update(label="Analysing schema…")
                sql = generate_sql(user_question, tables)
                result["sql"] = sql
                if st.session_state.sql_conn is None: rebuild_sql_connection()
                conn = st.session_state.sql_conn
                if conn is not None:
                    _advance_status(1); status.update(label="Executing SQL…")
                    result_df, sql_err = execute_sql(sql, conn)
                    for attempt in range(3):
                        if not sql_err: break
                        sql = autofix_sql(sql, sql_err, tables)
                        result["sql"] = sql
                        result_df, sql_err = execute_sql(sql, conn)
                    if sql_err: result["error"] = sql_err
                    else:
                        result["table"] = result_df
                        _advance_status(2); status.update(label="Interpreting…")
                        result["interpretation"] = interpret_sql_result(user_question, sql, result_df)
                else: result["error"] = "No database connection."

            # ── HYPOTHESIS ────────────────────────
            elif intent["type"] == "hypothesis":
                _advance_status(0); status.update(label="Identifying hypothesis…")
                hyp_intent = detect_hypothesis_intent(user_question, df)
                _advance_status(1); status.update(label=f"Generating {hyp_intent['test']} code…")
                stats_code = generate_stats_code(user_question, hyp_intent, df)
                stats_code = clean_code(stats_code)
                result["code"] = stats_code
                _advance_status(2); status.update(label="Running stats test…")
                stats_res, stats_err = execute_stats_code(stats_code, df)
                if stats_err: result["error"] = stats_err
                else:
                    result.update({"stats_results": stats_res, "stats_intent": hyp_intent})
                    _advance_status(3); result["stats_chart"] = plot_hypothesis_chart(stats_res, hyp_intent)
                    _advance_status(4); result["interpretation"] = interpret_hypothesis_result(user_question, stats_res, hyp_intent)

            # ── ML ────────────────────────────────
            elif intent["type"] == "ml":
                _advance_status(0); status.update(label="Detecting ML task…")
                prev_ml = st.session_state.get("last_ml_result")
                ml_intent = detect_ml_intent(user_question, df, previous_result=prev_ml)
                target_col = ml_intent.get("target", "")
                result["text"] = f"Detected: **{ml_intent['problem_type'].title()}** — predicting `{target_col}`"
                _advance_status(1); status.update(label="Generating ML code…")
                ml_code = generate_ml_code(user_question, ml_intent, df)
                result["code"] = ml_code
                _advance_status(2); status.update(label="Training models…")
                ml_res, ml_err = execute_ml_code(ml_code, df)
                if ml_err: result["error"] = ml_err
                else:
                    result["stats_results"] = ml_res
                    st.session_state["last_ml_result"] = ml_res
                    _advance_status(3); result["figures"] = plot_ml_results(ml_res)
                    _advance_status(4); result["interpretation"] = interpret_ml_result(user_question, ml_res)

            # ── INSIGHT ───────────────────────────
            elif intent["type"] == "insight":
                _advance_status(0); status.update(label="Finding answer…")
                result["text"] = get_insight_answer(user_question, df)
                _advance_status(1); status.update(label="Generating supporting chart…")
                ins_intent = dict(intent)
                code = generate_code(user_question, df, ins_intent, tables=tables)
                result["code"] = code
                figures, err = execute_code(code, df, tables=tables)
                _advance_status(2); result["figures"] = figures
                result["interpretation"] = interpret_chart(user_question, result["code"], df)
                _advance_status(3)

            # ── ANALYSIS (Default) ────────────────
            else:
                _advance_status(0); status.update(label="Generating analysis code…")
                code = generate_code(user_question, df, intent, tables=tables)
                result["code"] = code
                _advance_status(1); status.update(label="Running analysis…")
                figures, err = execute_code(code, df, tables=tables)
                if err: result["error"] = err
                else:
                    result["figures"] = figures
                    _advance_status(2); result["interpretation"] = interpret_chart(user_question, result["code"], df)
                    _advance_status(3)

            try:
                qs = get_followup_questions(user_question, all_cols)
                st.session_state.followup_questions = qs
            except Exception: pass

    finally:
        # State cleanup
        st.session_state.is_processing = False
        if "_status_slot" in st.session_state: st.session_state["_status_slot"].empty()

    # ── Append results to history ──
    if result["type"] == "theory":
        st.session_state.messages.append({"role": "assistant", "type": "text", "content": result["text"]})
    elif result["type"] == "table":
        if result["table"] is not None: st.session_state.messages.append({"role": "assistant", "type": "table", "content": result["table"].to_json()})
        if result["code"]: st.session_state.messages.append({"role": "assistant", "type": "code", "content": result["code"], "lang": "python"})
        if result["error"]: st.session_state.messages.append({"role": "assistant", "type": "text", "content": f"❌ Error: {result['error']}"})
    elif result["type"] == "sql":
        if result["table"] is not None: st.session_state.messages.append({"role": "assistant", "type": "table", "content": result["table"].to_json()})
        if result["interpretation"]: st.session_state.messages.append({"role": "assistant", "type": "interpretation", "content": result["interpretation"]})
        if result["error"]: st.session_state.messages.append({"role": "assistant", "type": "text", "content": f"❌ Error: {result['error']}"})
        if result["sql"]: st.session_state.messages.append({"role": "assistant", "type": "code", "content": result["sql"], "lang": "sql"})
    elif result["type"] == "hypothesis":
        if result["stats_results"]:
            sr = result["stats_results"]
            st.session_state.messages.append({"role": "assistant", "type": "stats_result", "content": f"Test: {sr.get('test_name')} | Stat: {sr['stat']:.4f} | p={sr['p_value']:.4f}"})
        if result["stats_chart"]: st.session_state.messages.append({"role": "assistant", "type": "image", "content": result["stats_chart"]})
        if result["interpretation"]: st.session_state.messages.append({"role": "assistant", "type": "interpretation", "content": result["interpretation"]})
        if result["code"]: st.session_state.messages.append({"role": "assistant", "type": "code", "content": result["code"], "lang": "python"})
    elif result["type"] == "ml":
        if result.get("text"): st.session_state.messages.append({"role": "assistant", "type": "text", "content": result["text"]})
        if result["stats_results"]:
            ml_res = result["stats_results"]
            metrics = {"best_model_name": ml_res.get("best_model_name", "—"), "best_score": float(ml_res.get("best_score", 0)), "metric_name": ml_res.get("metric_name", "Score"), "problem_type": ml_res.get("problem_type", "—"), "target": ml_res.get("target", "—")}
            st.session_state.messages.append({"role": "assistant", "type": "ml_metrics", "content": _json.dumps(metrics)})
        if result["figures"]:
            for fb in result["figures"]: st.session_state.messages.append({"role": "assistant", "type": "image", "content": fb})
        if result["interpretation"]: st.session_state.messages.append({"role": "assistant", "type": "interpretation", "content": result["interpretation"]})
        if result["code"]: st.session_state.messages.append({"role": "assistant", "type": "code", "content": result["code"], "lang": "python"})
    elif result["type"] in ("insight", "analysis"):
        if result.get("text"): st.session_state.messages.append({"role": "assistant", "type": "text", "content": result["text"]})
        if result["figures"]:
            for fb in result["figures"]: st.session_state.messages.append({"role": "assistant", "type": "image", "content": fb})
        if result["interpretation"]: st.session_state.messages.append({"role": "assistant", "type": "interpretation", "content": result["interpretation"]})
        if result["code"]: st.session_state.messages.append({"role": "assistant", "type": "code", "content": result["code"], "lang": "python"})
        if result["error"]: st.session_state.messages.append({"role": "assistant", "type": "text", "content": f"❌ Error: {result['error']}"})

    # ── Append Token Usage (ABSOLUTE LAST) ──
    tok_dict = tokenization.get_current_tokens_dict()
    if (tok_dict["input"] + tok_dict["analysis"] + tok_dict["output"]) > 0:
        st.session_state.messages.append({
            "role": "assistant", "type": "token_usage",
            "input": tok_dict["input"], "analysis": tok_dict["analysis"], "output": tok_dict["output"]
        })
        tokenization.reset_current_tokens()

    st.rerun()

# ── Error suggestions — above chat input ─────
if st.session_state.get("_error_suggestions") and not st.session_state.get("is_processing"):
    suggestions = st.session_state["_error_suggestions"]
    render_suggestion_label("⚡ Try one of these instead", color="#e9c46a")
    sug_cols = st.columns(len(suggestions))
    for i, sug in enumerate(suggestions):
        with sug_cols[i]:
            st.markdown('<div class="suggestion-btn">', unsafe_allow_html=True)
            if st.button(sug, key=f"errsug_{i}_{hash(sug)}", use_container_width=True):
                st.session_state.pop("_error_suggestions", None)
                st.session_state.followup_questions = []
                st.session_state["_pending_q"] = sug
                st.session_state["_msg_added"] = True
                st.session_state.is_processing = True
                st.session_state.messages.append({"role": "user", "type": "text", "content": sug})
                # FIX 6: initial status steps for error suggestion retry
                st.session_state["_current_question_preview"] = sug
                st.session_state["_current_status_steps"] = get_status_steps(sug, "analysis")
                st.session_state["_current_step_idx"] = 0
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

# ── Chat input — ALWAYS rendered at top level ──
# When no data is loaded: disabled with upload prompt.
_data_loaded = st.session_state.df_cleaned is not None
_busy = st.session_state.get("is_processing", False)

# ── Chat input — ALWAYS rendered at top level ──
_data_loaded = st.session_state.df_cleaned is not None
_busy = st.session_state.get("is_processing", False)

_placeholder = (
    "Ask Analyster AI to compute, visualize, or predict..."
    if _data_loaded
    else "Upload a CSV or Excel file from the sidebar first..."
)

typed = st.chat_input(
    _placeholder,
    disabled=_busy or not _data_loaded,
)

if typed and _data_loaded and not _busy:
    # Normal analysis submission
    st.session_state.followup_questions = []
    st.session_state.pop("_error_suggestions", None)
    st.session_state["_pending_q"] = typed
    st.session_state["_msg_added"] = True
    st.session_state.is_processing = True
    st.session_state.messages.append({"role": "user", "type": "text", "content": typed})
    st.session_state["_current_question_preview"] = typed
    st.session_state["_current_intent_type"] = "analysis"
    st.session_state["_current_status_steps"] = get_status_steps(typed, "analysis")
    st.session_state["_current_step_idx"] = 0
    st.rerun()
