# ui.py — Analyster AI Design System
# ─────────────────────────────────────────────────────────────────────────────
# All CSS, HTML components, and UI helper functions live here.
# To change colors, fonts, animations or layout — edit this file only.
# app.py calls inject_css() once at startup and uses the render_* helpers.
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st

# ─────────────────────────────────────────────
# DESIGN TOKENS — change values here to restyle
# ─────────────────────────────────────────────
COLORS = {
    "bg":            "#0D1117",
    "sidebar_bg":    "#0D1117",
    "card":          "rgba(255,255,255,0.025)",
    "card_border":   "rgba(255,255,255,0.07)",
    "accent":        "#2F81F7",
    "accent_light":  "#ACC7FF",
    "success":       "#3FB950",
    "warning":       "#E9C46A",
    "error":         "#E53E3E",
    "text":          "#F0F6FC",
    "text_muted":    "rgba(255,255,255,0.35)",
    "text_dim":      "rgba(255,255,255,0.18)",
    "user_bubble":   "#1F3A5F",
}


# ─────────────────────────────────────────────
# MAIN CSS INJECTION
# ─────────────────────────────────────────────
def inject_css():
    """Call once at app startup to inject the full Analyster AI design system."""
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,1,0&display=block');

/* ════════════════════════════════════════
   BASE
   ════════════════════════════════════════ */
*, *::before, *::after {{
    box-sizing: border-box;
}}
body, button:not([class*="icon"]):not([class*="material"]), 
input, select, textarea, label {{
    font-family: 'Inter', sans-serif;
}}
code, pre, .stCode *, [data-testid="stCode"] * {{
    font-family: 'JetBrains Mono', monospace !important;
}}

/* ════════════════════════════════════════
   ANTI-BLUR / ANTI-FADE
   ════════════════════════════════════════ */
div[data-stale="true"], [data-testid="stChatMessage"],
[data-testid="stAppViewContainer"] {{
    opacity: 1 !important; filter: none !important; transition: none !important;
}}
[data-testid="stDecoration"] {{ display: none !important; }}

/* ════════════════════════════════════════
   BACKGROUNDS
   ════════════════════════════════════════ */
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {{ background: {COLORS['bg']} !important; }}
.main .block-container {{
    background: {COLORS['bg']} !important;
    padding: 0 2rem 140px !important;
    max-width: 840px !important;
}}
/* Ensure bottom bar respects the 840px grid */
[data-testid="stBottom"] > div:first-child {{
    max-width: 840px !important;
    margin: 0 auto !important;
}}

/* ════════════════════════════════════════
   SIDEBAR
   ════════════════════════════════════════ */
[data-testid="stSidebar"] {{
    background: {COLORS['sidebar_bg']} !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
}}
[data-testid="stSidebar"] > div:first-child {{ padding: 24px 16px !important; }}

/* Upload zone */
[data-testid="stFileUploader"] > div {{
    background: rgba(255,255,255,0.03) !important;
    border: 1.5px dashed rgba(255,255,255,0.1) !important;
    border-radius: 14px !important;
    transition: border-color 0.3s, background 0.3s, box-shadow 0.3s !important;
    padding: 20px 12px !important;
}}
[data-testid="stFileUploader"] > div:hover {{
    border-color: rgba(47,129,247,0.55) !important;
    background: rgba(47,129,247,0.04) !important;
    box-shadow: 0 0 24px rgba(47,129,247,0.1) !important;
}}
[data-testid="stFileUploaderDropzone"] > div > span {{ display: none !important; }}
[data-testid="stFileUploaderDropzoneInstructions"] {{ display: none !important; }}

/* Sidebar buttons (clear session) */
[data-testid="stSidebar"] button {{
    background: rgba(229,62,62,0.05) !important;
    border: 1px solid rgba(229,62,62,0.18) !important;
    color: #e53e3e !important; border-radius: 10px !important;
    font-size: 12px !important; font-weight: 500 !important;
    transition: background 0.2s, border-color 0.2s !important;
}}
[data-testid="stSidebar"] button:hover {{
    background: rgba(229,62,62,0.1) !important;
    border-color: rgba(229,62,62,0.35) !important;
}}

/* ════════════════════════════════════════
   MAIN HEADER
   ════════════════════════════════════════ */
.analyster-header-wrap {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 28px 0 20px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 24px;
}}
.analyster-brand {{ display: flex; align-items: center; gap: 14px; }}
.analyster-logo-box {{
    width: 42px; height: 42px; border-radius: 11px;
    background: linear-gradient(135deg, rgba(47,129,247,0.18), rgba(172,199,255,0.06));
    border: 1px solid rgba(47,129,247,0.28);
    box-shadow: 0 0 20px rgba(47,129,247,0.14), inset 0 1px 0 rgba(255,255,255,0.07);
    display: flex; align-items: center; justify-content: center;
    font-size: 22px; flex-shrink: 0; transition: box-shadow 0.3s;
}}
.analyster-logo-box:hover {{ box-shadow: 0 0 32px rgba(47,129,247,0.3); }}
.analyster-app-name {{
    font-size: 20px; font-weight: 800; color: #f0f6fc;
    letter-spacing: -0.5px; line-height: 1;
}}
.analyster-app-sub {{
    font-size: 9px; color: rgba(255,255,255,0.28);
    text-transform: uppercase; letter-spacing: 3px; margin-top: 3px;
}}
.model-badge {{
    display: flex; align-items: center; gap: 8px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 24px; padding: 6px 14px 6px 10px;
    font-size: 11px; color: rgba(255,255,255,0.38);
    font-family: 'JetBrains Mono', monospace; white-space: nowrap;
}}
.model-badge-dot {{
    width: 7px; height: 7px; border-radius: 50%;
    background: #3fb950; flex-shrink: 0;
    animation: badge-pulse 2.5s ease-in-out infinite;
}}
@keyframes badge-pulse {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(63,185,80,0.5); }}
    50%       {{ box-shadow: 0 0 0 5px rgba(63,185,80,0); }}
}}

/* ════════════════════════════════════════
   DATA BAR
   ════════════════════════════════════════ */
.data-bar {{
    display: flex; align-items: center; justify-content: space-between;
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px; padding: 10px 16px; margin-bottom: 20px;
    transition: border-color 0.25s, background 0.25s;
}}
.data-bar:hover {{ border-color: rgba(47,129,247,0.2); background: rgba(47,129,247,0.03); }}
.data-bar-name {{ font-size: 12px; font-weight: 600; color: #acc7ff; }}
.data-bar-meta {{ font-size: 10px; color: rgba(255,255,255,0.25); font-family: 'JetBrains Mono', monospace; }}
.data-bar-cols {{ font-size: 10px; color: rgba(255,255,255,0.22); margin-top: 3px; }}

/* ════════════════════════════════════════
   WELCOME SCREEN
   ════════════════════════════════════════ */
.welcome-wrap {{
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; min-height: 55vh;
    text-align: center; padding: 40px 20px;
}}
.welcome-icon-box {{
    width: 68px; height: 68px; border-radius: 20px;
    background: linear-gradient(135deg, rgba(47,129,247,0.2), rgba(172,199,255,0.06));
    border: 1px solid rgba(47,129,247,0.3);
    box-shadow: 0 0 32px rgba(47,129,247,0.15);
    display: flex; align-items: center; justify-content: center;
    font-size: 30px; margin: 0 auto 22px;
    animation: icon-float 3.5s ease-in-out infinite;
}}
@keyframes icon-float {{
    0%, 100% {{ transform: translateY(0px); }}
    50%       {{ transform: translateY(-7px); }}
}}
.welcome-h {{ font-size: 30px; font-weight: 800; color: #f0f6fc; letter-spacing: -0.8px; margin-bottom: 10px; }}
.welcome-p {{ font-size: 14px; color: rgba(255,255,255,0.32); margin-bottom: 32px; line-height: 1.7; }}
.chips-row {{ display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-bottom: 12px; }}
.chip {{
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px; padding: 6px 14px;
    font-size: 11px; color: rgba(255,255,255,0.45);
    transition: background 0.2s, border-color 0.2s, color 0.2s; cursor: default;
}}
.chip:hover {{ background: rgba(47,129,247,0.1); border-color: rgba(47,129,247,0.3); color: #acc7ff; }}

/* ════════════════════════════════════════
   USER MESSAGE BUBBLE
   ════════════════════════════════════════ */
.user-bubble-row {{ display: flex; justify-content: flex-end; margin: 14px 0 4px; }}
.user-bubble {{
    background: linear-gradient(135deg, #1F3A5F, #193150);
    border: 1px solid rgba(47,129,247,0.22);
    border-radius: 20px 20px 4px 20px;
    padding: 12px 18px; color: #dfe2eb;
    font-size: 14px; line-height: 1.65;
    max-width: 78%; word-wrap: break-word;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
}}

/* ════════════════════════════════════════
   FIX 3: RESPONSE EXPANDERS — always show label
   ════════════════════════════════════════ */
[data-testid="stExpander"] {{
    background: rgba(255,255,255,0.025) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 14px !important;
    margin-bottom: 6px !important; overflow: hidden !important;
    transition: border-color 0.25s, box-shadow 0.25s !important;
}}
[data-testid="stExpander"]:hover {{
    border-color: rgba(47,129,247,0.25) !important;
    box-shadow: 0 0 22px rgba(47,129,247,0.07) !important;
}}
[data-testid="stExpander"] summary {{
    color: rgba(255,255,255,0.72) !important;
    font-size: 13px !important; font-weight: 500 !important;
    padding: 13px 16px 13px 14px !important; list-style: none !important;
    cursor: pointer !important; transition: color 0.2s !important;
    display: flex !important; align-items: center !important;
    gap: 6px !important; min-height: 46px !important;
}}
[data-testid="stExpander"] summary:hover {{ color: #acc7ff !important; }}
/* Target and style the NATIVE icon to avoid doubles, then apply our custom looks */
[data-testid="stExpanderIcon"] {{
    color: rgba(255,255,255,0.35) !important;
    transition: transform 0.2s, color 0.2s !important;
    margin-right: 4px !important;
}}
[data-testid="stExpander"][open] [data-testid="stExpanderIcon"] {{
    transform: rotate(90deg) !important;
    color: #acc7ff !important;
}}
[data-testid="stExpander"] > div {{ padding: 0 18px 16px !important; }}

/* ════════════════════════════════════════
   FIX 4: TABLE PREVIEW heading inside collapsed box
   ════════════════════════════════════════ */
.table-preview-section [data-testid="stExpander"] summary {{
    color: rgba(172,199,255,0.8) !important;
}}

/* ════════════════════════════════════════
   ALERTS / INFO BOXES
   ════════════════════════════════════════ */
[data-testid="stAlert"] {{
    background: rgba(31,58,95,0.22) !important; border: none !important;
    border-left: 3px solid #2f81f7 !important;
    border-radius: 0 12px 12px 0 !important;
    color: rgba(255,255,255,0.68) !important;
    font-size: 13px !important; line-height: 1.75 !important; padding: 14px 18px !important;
}}
[data-testid="stAlert"][kind="error"] {{
    background: rgba(229,62,62,0.07) !important;
    border-left-color: #e53e3e !important; color: #ffa8a0 !important;
}}
[data-testid="stAlert"][kind="success"] {{
    background: rgba(63,185,80,0.06) !important;
    border-left-color: #3fb950 !important; color: #7ee787 !important;
}}

/* ════════════════════════════════════════
   CODE BLOCKS
   ════════════════════════════════════════ */
[data-testid="stCode"] {{
    background: rgba(0,0,0,0.38) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-left: 3px solid rgba(47,129,247,0.5) !important;
    border-radius: 0 12px 12px 0 !important;
}}
[data-testid="stCode"] code {{ font-size: 12px !important; line-height: 1.7 !important; color: #c9d1d9 !important; }}

/* ════════════════════════════════════════
   METRICS
   ════════════════════════════════════════ */
[data-testid="stMetric"] {{
    background: rgba(255,255,255,0.025) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-top: 2px solid rgba(47,129,247,0.6) !important;
    border-radius: 12px !important; padding: 16px 14px !important;
    transition: border-color 0.2s, transform 0.2s !important;
}}
[data-testid="stMetric"]:hover {{
    border-top-color: #2f81f7 !important; transform: translateY(-1px) !important;
}}
[data-testid="stMetricLabel"] {{
    color: rgba(255,255,255,0.32) !important; font-size: 9px !important;
    text-transform: uppercase !important; letter-spacing: 1.5px !important; font-weight: 700 !important;
}}
[data-testid="stMetricValue"] {{
    color: #f0f6fc !important; font-size: 22px !important;
    font-family: 'JetBrains Mono', monospace !important; font-weight: 600 !important;
}}

/* ════════════════════════════════════════
   STATUS SPINNER
   ════════════════════════════════════════ */
[data-testid="stStatus"] {{
    background: rgba(255,255,255,0.025) !important;
    border: 1px solid rgba(47,129,247,0.2) !important;
    border-radius: 12px !important;
    color: rgba(255,255,255,0.5) !important; font-size: 12px !important;
}}
[data-testid="stStatus"] > div {{ padding: 14px 16px !important; }}

/* ════════════════════════════════════════
   FIX 6: LIVE STATUS BOX — contextual progress indicator
   ════════════════════════════════════════ */
.analyser-status-box {{
    background: rgba(47,129,247,0.06);
    border: 1px solid rgba(47,129,247,0.15);
    border-radius: 12px; padding: 14px 18px; margin: 6px 0;
    display: flex; align-items: center; gap: 12px;
}}
.analyser-status-dot {{
    width: 8px; height: 8px; border-radius: 50%; background: #2f81f7;
    flex-shrink: 0; animation: dot-pulse 1.2s ease-in-out infinite;
}}
.analyser-status-text {{
    font-size: 13px; color: rgba(255,255,255,0.6);
    font-family: 'Inter', sans-serif; flex: 1;
}}
.analyser-status-icon {{
    font-size: 16px; flex-shrink: 0;
}}
@keyframes dot-pulse {{
    0%,100%{{opacity:0.3;transform:scale(0.8);}}
    50%{{opacity:1;transform:scale(1.2);}}
}}

/* ════════════════════════════════════════
   DATAFRAME
   ════════════════════════════════════════ */
[data-testid="stDataFrame"] {{
    border-radius: 10px !important; overflow: hidden !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
}}

/* ════════════════════════════════════════
   FIX 5: FIXED BOTTOM BAR & CHAT INPUT LAYOUT
   ════════════════════════════════════════ */
[data-testid="stBottom"] {{
    background: linear-gradient(to top, {COLORS['bg']} 65%, transparent) !important;
    padding: 12px 0 22px !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
}}

/* Chat input styling */
[data-testid="stChatInputContainer"] {{
    margin-left: 95px !important; /* Make room for stop button */
    background: rgba(17,22,29,0.96) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 18px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 1px rgba(255,255,255,0.03) !important;
    transition: border-color 0.25s, box-shadow 0.25s !important;
}}
[data-testid="stChatInputContainer"]:focus-within {{
    border-color: rgba(47,129,247,0.5) !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 3px rgba(47,129,247,0.09) !important;
}}
[data-testid="stChatInput"] textarea {{
    color: #dfe2eb !important; font-size: 14px !important;
    line-height: 1.6 !important; background: transparent !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{ color: rgba(255,255,255,0.18) !important; }}
[data-testid="stChatInputSubmitButton"] button {{
    background: #2f81f7 !important; border-radius: 12px !important;
    transition: background 0.2s, transform 0.15s, box-shadow 0.2s !important;
}}
[data-testid="stChatInputSubmitButton"] button:hover {{
    background: #388bfd !important; transform: scale(1.07) !important;
    box-shadow: 0 0 18px rgba(47,129,247,0.45) !important;
}}

/* ════════════════════════════════════════
   CHAT INPUT & STOP BUTTON LAYOUT
   ════════════════════════════════════════ */
/* 1. Chat input styling */
[data-testid="stChatInputContainer"], [data-testid="stChatInput"] {{
    max-width: calc(100% - 110px) !important;
    margin-left: auto !important; /* Pushes it to the right, leaving exactly enough room on left */
    background: rgba(17,22,29,0.96) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 18px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 1px rgba(255,255,255,0.03) !important;
    transition: border-color 0.25s, box-shadow 0.25s !important;
}}
[data-testid="stChatInputContainer"]:focus-within, [data-testid="stChatInput"]:focus-within {{
    border-color: rgba(47,129,247,0.5) !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 3px rgba(47,129,247,0.09) !important;
}}

</style>
""", unsafe_allow_html=True)

    # 3. Dynamic Stop Button HIJACKER (Inside-Input-Box)
    _is_busy = st.session_state.get("is_processing", False)
    st.markdown(f"""
<style>
/* Anchor native Send arrow visually but retain DOM layout for JS tracking */
[data-testid="stChatInputSubmitButton"] {{
    opacity: {"0" if _is_busy else "1"} !important;
    pointer-events: {"none" if _is_busy else "auto"} !important;
}}

/* Base transparent styling for the Stop Square (Positioning handled purely via JS) */
button[kind="primary"], button[data-testid="baseButton-primary"] {{
    background: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    color: rgba(239, 68, 68, 0.9) !important; /* Red square */
    box-shadow: none !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: all 0.2s ease !important;
    padding: 0 !important;
}}

button[kind="primary"] p {{
    font-size: 26px !important; /* Sized exactly to mimic the arrow */
    margin: 0 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
}}

button[kind="primary"]:hover, button[data-testid="baseButton-primary"]:hover {{
    background: rgba(239, 68, 68, 0.15) !important;
    transform: scale(1.1) !important;
    color: #dc2626 !important;
    box-shadow: none !important;
}}

/* Standard Input Styling */
[data-testid="stChatInputContainer"] {{
    background: rgba(17,22,29,0.96) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 18px !important;
}}
</style>
""", unsafe_allow_html=True)

    # 4. Final Chat Input Adjustments
    st.markdown("""
<style>
[data-testid="stChatInputContainer"] {
    background: rgba(17,22,29,0.96) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 18px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 1px rgba(255,255,255,0.03) !important;
}
[data-testid="stChatInput"] textarea {
    color: #dfe2eb !important; font-size: 14px !important;
    line-height: 1.6 !important; background: transparent !important;
}
</style>
""", unsafe_allow_html=True)

    # 5. Supplementary UI Styles
    st.markdown(f"""
<style>
/* ════════════════════════════════════════
   SUGGESTION / FOLLOWUP BUTTONS
   ════════════════════════════════════════ */
.suggestion-btn button, .suggestion-btn [data-testid="stButton"] button {{
    background: rgba(233,196,106,0.04) !important;
    border: 1px solid rgba(233,196,106,0.14) !important;
    color: rgba(233,196,106,0.75) !important;
    border-radius: 20px !important; font-size: 11px !important;
    font-weight: 500 !important; padding: 5px 13px !important;
    transition: background 0.2s, border-color 0.2s, color 0.2s !important;
}}
.suggestion-btn button:hover, .suggestion-btn [data-testid="stButton"] button:hover {{
    background: rgba(233,196,106,0.1) !important;
    border-color: rgba(233,196,106,0.35) !important; color: #e9c46a !important;
}}
.followup-btn button, .followup-btn [data-testid="stButton"] button {{
    background: rgba(172,199,255,0.04) !important;
    border: 1px solid rgba(172,199,255,0.12) !important;
    color: rgba(172,199,255,0.65) !important;
    border-radius: 20px !important; font-size: 11px !important;
    font-weight: 500 !important; padding: 5px 13px !important;
    transition: background 0.2s, border-color 0.2s, color 0.2s !important;
}}
.followup-btn button:hover, .followup-btn [data-testid="stButton"] button:hover {{
    background: rgba(172,199,255,0.1) !important;
    border-color: rgba(172,199,255,0.3) !important; color: #acc7ff !important;
}}

/* ════════════════════════════════════════
   MISC
   ════════════════════════════════════════ */
hr {{ border-color: rgba(255,255,255,0.06) !important; margin: 18px 0 !important; }}
[data-testid="stCaptionContainer"] {{ color: rgba(255,255,255,0.28) !important; font-size: 11px !important; }}
[data-testid="stJson"] {{
    background: rgba(0,0,0,0.3) !important; border-radius: 10px !important;
    border: 1px solid rgba(255,255,255,0.07) !important; font-size: 11px !important;
}}
::-webkit-scrollbar {{ width: 4px; height: 4px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: rgba(255,255,255,0.1); border-radius: 10px; }}
::-webkit-scrollbar-thumb:hover {{ background: rgba(255,255,255,0.18); }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HTML COMPONENT HELPERS
# ─────────────────────────────────────────────

def render_header(code_model: str, think_model: str):
    """Render the Analyster AI top header bar."""
    st.markdown(f"""
<div class="analyster-header-wrap">
  <div class="analyster-brand">
    <div class="analyster-logo-box">📊</div>
    <div>
      <div class="analyster-app-name">Analyster AI</div>
      <div class="analyster-app-sub">Intelligent Data Terminal</div>
    </div>
  </div>
  <div class="model-badge">
    <div class="model-badge-dot"></div>
    {code_model}&nbsp;·&nbsp;{think_model}
  </div>
</div>
""", unsafe_allow_html=True)


def render_welcome():
    """Render the centered welcome screen shown before any data is uploaded."""
    st.markdown("""
<div class="welcome-wrap">
  <div class="welcome-icon-box">📊</div>
  <div class="welcome-h">Analyster AI</div>
  <div class="welcome-p">
    Upload a dataset from the sidebar to begin.<br>
    Ask questions in plain English — charts, SQL, stats &amp; ML.
  </div>
  <div class="chips-row">
    <span class="chip">📊 Bar &amp; line charts</span>
    <span class="chip">🔬 Hypothesis tests</span>
    <span class="chip">🤖 ML models</span>
    <span class="chip">🗄 SQL queries</span>
    <span class="chip">📋 KPI tables</span>
    <span class="chip">💡 Data insights</span>
  </div>
</div>
""", unsafe_allow_html=True)


def render_data_bar(tables: dict):
    """Render the data snapshot info bar above the chat area."""
    if not tables:
        return
    if len(tables) > 1:
        all_cols = []
        total_rows = 0
        for df in tables.values():
            all_cols.extend(df.columns.tolist())
            total_rows = max(total_rows, len(df))
        unique_cols = list(dict.fromkeys(all_cols))
        cols_str = "  ·  ".join(unique_cols[:5]) + ("  ···" if len(unique_cols) > 5 else "")
        label = f"🗄&nbsp; {len(tables)} tables loaded"
        meta = f"{total_rows:,} rows &nbsp;·&nbsp; {len(unique_cols)} cols"
    else:
        tname = list(tables.keys())[0]
        df = list(tables.values())[0]
        cols_str = "  ·  ".join(df.columns.tolist()[:5]) + ("  ···" if len(df.columns) > 5 else "")
        label = f"🗄&nbsp; {tname}"
        meta = f"{len(df):,} rows &nbsp;·&nbsp; {df.shape[1]} cols"

    st.markdown(f"""
<div class="data-bar">
  <div>
    <div class="data-bar-name">{label}</div>
    <div class="data-bar-cols">{cols_str}</div>
  </div>
  <div class="data-bar-meta">{meta}</div>
</div>
""", unsafe_allow_html=True)


def render_user_bubble(text: str):
    """Render a right-aligned user message bubble."""
    safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(f"""
<div class="user-bubble-row">
  <div class="user-bubble">{safe}</div>
</div>
""", unsafe_allow_html=True)


def render_sidebar_table_card(tname: str, df):
    """Render a table info card in the sidebar."""
    cols_preview = ", ".join(df.columns.tolist()[:4]) + ("..." if len(df.columns) > 4 else "")
    st.markdown(f"""
<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
            border-radius:10px;padding:11px 13px;margin-bottom:8px;
            transition:border-color 0.2s;cursor:default;">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:5px;">
    <span style="font-size:12px;font-weight:600;color:#dfe2eb;">🗄 {tname}</span>
    <span style="font-size:10px;color:rgba(255,255,255,0.25);font-family:monospace;">
      {len(df):,} × {df.shape[1]}
    </span>
  </div>
  <div style="font-size:10px;color:rgba(255,255,255,0.25);line-height:1.5;">{cols_preview}</div>
</div>
""", unsafe_allow_html=True)


def render_section_label(text: str, margin_top: int = 16):
    """Render a small uppercase section label."""
    st.markdown(
        f'<p style="font-size:10px;color:rgba(255,255,255,0.3);text-transform:uppercase;'
        f'letter-spacing:2px;font-weight:700;margin:{margin_top}px 0 8px 0;">{text}</p>',
        unsafe_allow_html=True
    )


def render_output_label(text: str):
    """Render a small label above output sections (chart, interpretation etc)."""
    st.markdown(
        f'<div style="font-size:9px;color:rgba(255,255,255,0.28);text-transform:uppercase;'
        f'letter-spacing:2px;font-weight:700;margin:18px 0 8px;">{text}</div>',
        unsafe_allow_html=True
    )


def render_suggestion_label(text: str, color: str = "#e9c46a"):
    """Render a small label above suggestion buttons."""
    st.markdown(
        f'<p style="font-size:10px;color:{color};text-transform:uppercase;'
        f'letter-spacing:2px;font-weight:700;margin:12px 0 6px 0;">{text}</p>',
        unsafe_allow_html=True
    )


def render_live_status(label: str, icon: str = "⚙️"):
    """
    FIX 6: Render a contextual animated status box while processing.
    Replaces the old generic 'Analysing your question...' loading indicator.
    """
    st.markdown(f"""
<div class="analyser-status-box">
  <div class="analyser-status-dot"></div>
  <span class="analyser-status-text">{label}</span>
  <span class="analyser-status-icon">{icon}</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FIX 6: INTENT → STATUS STEPS MAPPING
# Returns a list of (label, icon) tuples for contextual progress display.
# ─────────────────────────────────────────────

def get_status_steps(question: str, intent_type: str) -> list:
    """
    Given the user's question and detected intent, return a list of
    (label, icon) tuples representing the processing steps shown to the user.
    Used by app.py to show contextual progress during analysis.
    """
    q = question.lower()

    if intent_type == "theory":
        return [
            ("Thinking about your question…", "🧠"),
            ("Formulating explanation…", "✍️"),
        ]

    elif intent_type == "sql":
        return [
            ("Analysing schema and tables…", "🗄️"),
            ("Generating SQL query…", "📝"),
            ("Running query on database…", "⚙️"),
            ("Interpreting result…", "💡"),
        ]

    elif intent_type == "table":
        return [
            ("Detecting KPI metrics from data…", "📋"),
            ("Generating Python code for table…", "📝"),
            ("Computing summary statistics…", "🔢"),
            ("Building KPI table…", "✅"),
        ]

    elif intent_type == "hypothesis":
        return [
            ("Identifying hypothesis type…", "🔬"),
            ("Selecting statistical test (t-test / z-test / ANOVA / chi-square)…", "📐"),
            ("Generating test code…", "📝"),
            ("Running statistical test…", "⚙️"),
            ("Computing p-value and effect size…", "🔢"),
            ("Generating distribution chart…", "📊"),
            ("Interpreting hypothesis result…", "💡"),
        ]

    elif intent_type == "ml":
        return [
            ("Detecting ML problem type…", "🤖"),
            ("Identifying target column and features…", "🎯"),
            ("Generating sklearn pipeline…", "📝"),
            ("Training models…", "🏋️"),
            ("Comparing model scores…", "📊"),
            ("Generating feature importance & confusion matrix…", "📈"),
            ("Interpreting model results…", "💡"),
        ]

    elif intent_type == "insight":
        return [
            ("Analysing question against data…", "🔍"),
            ("Finding direct answer from dataset…", "📊"),
            ("Generating supporting chart…", "📈"),
        ]

    else:  # analysis / chart
        if any(w in q for w in ["dual axis", "two axis", "twinx", "overlay", "twin"]):
            return [
                ("Planning dual-axis chart layout…", "📐"),
                ("Generating dual-axis chart code…", "📝"),
                ("Executing and rendering chart…", "📊"),
                ("Interpreting chart insights…", "💡"),
            ]
        elif "scatter" in q or "correlation" in q:
            return [
                ("Planning scatter plot…", "📐"),
                ("Generating scatter plot code…", "📝"),
                ("Rendering scatter chart…", "🔵"),
                ("Interpreting correlation…", "💡"),
            ]
        elif "heatmap" in q:
            return [
                ("Building pivot table for heatmap…", "📐"),
                ("Generating heatmap code…", "📝"),
                ("Rendering heatmap…", "🔥"),
                ("Interpreting patterns…", "💡"),
            ]
        elif "histogram" in q or "distribution" in q:
            return [
                ("Analysing data distribution…", "📊"),
                ("Generating histogram code…", "📝"),
                ("Rendering distribution chart…", "📊"),
            ]
        elif "pie" in q:
            return [
                ("Computing category proportions…", "🥧"),
                ("Generating pie chart code…", "📝"),
                ("Rendering pie chart…", "📊"),
            ]
        elif any(w in q for w in ["line", "trend", "over time", "weekly", "monthly", "yearly", "52 week", "daily"]):
            return [
                ("Aggregating time-series data…", "📅"),
                ("Generating line/trend chart code…", "📝"),
                ("Rendering trend chart…", "📈"),
                ("Interpreting trend…", "💡"),
            ]
        elif "bar" in q or "column" in q:
            return [
                ("Grouping and aggregating data…", "📊"),
                ("Generating bar chart code…", "📝"),
                ("Rendering bar chart…", "📊"),
                ("Interpreting chart…", "💡"),
            ]
        elif "boxplot" in q or "box plot" in q or "whisker" in q:
            return [
                ("Computing quartile statistics…", "📐"),
                ("Generating boxplot code…", "📝"),
                ("Rendering boxplot…", "📦"),
            ]
        else:
            return [
                ("Analysing your question…", "🔍"),
                ("Generating Python chart code…", "📝"),
                ("Executing chart code…", "⚙️"),
                ("Interpreting chart…", "💡"),
            ]
