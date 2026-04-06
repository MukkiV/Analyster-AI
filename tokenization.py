import ollama
import streamlit as st

def chat(model, messages, category="analysis", **kwargs):
    """
    Wrapper around ollama.chat that tracks token usage per turn and per session.
    Categories: 'input', 'analysis', 'output'
    """
    response = ollama.chat(model=model, messages=messages, **kwargs)
    
    # Extract token statistics natively provided by Ollama
    prompt_tokens = response.get('prompt_eval_count', 0)
    completion_tokens = response.get('eval_count', 0)
    
    # Initialize session state dictionaries if missing
    if "total_tokens" not in st.session_state:
        st.session_state.total_tokens = {"input": 0, "analysis": 0, "output": 0}
    if "_current_tokens" not in st.session_state:
        st.session_state._current_tokens = {"input": 0, "analysis": 0, "output": 0}
        
    # Logic for categorization:
    # 1. 'input' category: adds entire prompt to 'input', completion to 'analysis'
    # 2. 'analysis' category: adds everything to 'analysis'
    # 3. 'output' category: adds prompt to 'analysis', completion to 'output'
    
    if category == "input":
        st.session_state.total_tokens["input"] += prompt_tokens
        st.session_state.total_tokens["analysis"] += completion_tokens
        st.session_state._current_tokens["input"] += prompt_tokens
        st.session_state._current_tokens["analysis"] += completion_tokens
    elif category == "output":
        st.session_state.total_tokens["analysis"] += prompt_tokens
        st.session_state.total_tokens["output"] += completion_tokens
        st.session_state._current_tokens["analysis"] += prompt_tokens
        st.session_state._current_tokens["output"] += completion_tokens
    elif category == "one_shot":
        st.session_state.total_tokens["input"] += prompt_tokens
        st.session_state.total_tokens["output"] += completion_tokens
        st.session_state._current_tokens["input"] += prompt_tokens
        st.session_state._current_tokens["output"] += completion_tokens
    else: # Default: analysis
        st.session_state.total_tokens["analysis"] += (prompt_tokens + completion_tokens)
        st.session_state._current_tokens["analysis"] += (prompt_tokens + completion_tokens)
    
    return response

def get_current_tokens_dict():
    """Return the current token usage dict for attaching to message history."""
    if "_current_tokens" not in st.session_state:
        return {"input": 0, "analysis": 0, "output": 0}
    return st.session_state._current_tokens.copy()

def reset_current_tokens():
    """Clear token trackers for a new query."""
    st.session_state._current_tokens = {"input": 0, "analysis": 0, "output": 0}

def render_token_panel():
    """Render a premium, professional glassmorphism dashboard for tokenization."""
    stats = st.session_state.get("total_tokens", {"input": 0, "analysis": 0, "output": 0})
    in_tok = stats.get("input", 0)
    ana_tok = stats.get("analysis", 0)
    out_tok = stats.get("output", 0)
    total = in_tok + ana_tok + out_tok
    
    with st.expander("🪙 Tokenization", expanded=False):
        st.markdown(f"""
        <style>
        .token-card {{
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 14px;
            margin-bottom: 10px;
            text-align: center;
            backdrop-filter: blur(8px);
        }}
        .token-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 8px;
            margin-top: 10px;
        }}
        .token-metric {{
            background: rgba(0, 0, 0, 0.2);
            border-radius: 8px;
            padding: 8px 4px;
            border-top: 2px solid transparent;
        }}
        .metric-val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 14px;
            font-weight: 700;
            color: #ffffff;
            display: block;
        }}
        .metric-label {{
            font-size: 9px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: rgba(255, 255, 255, 0.4);
            margin-top: 2px;
        }}
        .total-glow {{
            font-size: 22px;
            font-weight: 800;
            background: linear-gradient(90deg, #4cc9f0, #4361ee, #4cc9f0);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-size: 200% auto;
            animation: shine 3s linear infinite;
        }}
        @keyframes shine {{
            to {{ background-position: 200% center; }}
        }}
        </style>
        <div class="token-card">
            <div style="font-size: 10px; color: rgba(255,255,255,0.3); text-transform: uppercase; letter-spacing: 2px; margin-bottom: 4px;">Session Total</div>
            <div class="total-glow">{total:,}</div>
            <div class="token-grid">
                <div class="token-metric" style="border-top-color: #4cc9f0;">
                    <span class="metric-val">{in_tok:,}</span>
                    <span class="metric-label">Input</span>
                </div>
                <div class="token-metric" style="border-top-color: #ffb703;">
                    <span class="metric-val">{ana_tok:,}</span>
                    <span class="metric-label">Analysis</span>
                </div>
                <div class="token-metric" style="border-top-color: #06d6a0;">
                    <span class="metric-val">{out_tok:,}</span>
                    <span class="metric-label">Output</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def render_inline_tokens(input_count: int, analysis_count: int, output_count: int):
    """Render a professional, hover-to-reveal minimalist pill for chat tokens."""
    total = input_count + analysis_count + output_count
    if total > 0:
        st.markdown(f'''
        <style>
        .token-tooltip-container {{
            position: relative;
            display: inline-block;
            cursor: default;
        }}
        .token-pill {{
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 100px;
            padding: 4px 10px;
            font-size: 10px;
            color: rgba(255,255,255,0.35);
            display: flex;
            align-items: center;
            gap: 6px;
            transition: all 0.2s ease;
        }}
        .token-pill:hover {{
            background: rgba(255, 255, 255, 0.08);
            color: rgba(255,255,255,0.8);
            border-color: rgba(255, 255, 255, 0.2);
        }}
        .tooltip-text {{
            visibility: hidden;
            width: 180px;
            background: #1a1c1e;
            color: #fff;
            text-align: center;
            border-radius: 8px;
            padding: 8px;
            position: absolute;
            z-index: 9999;
            bottom: 125%;
            right: 0;
            opacity: 0;
            transition: opacity 0.3s;
            border: 1px solid rgba(255,255,255,0.15);
            box-shadow: 0 4px 15px rgba(0,0,0,0.4);
            font-size: 11px;
            backdrop-filter: blur(10px);
        }}
        .token-tooltip-container:hover .tooltip-text {{
            visibility: visible;
            opacity: 1;
        }}
        </style>
        <div style="display: flex; justify-content: flex-end; margin-top: 14px;">
            <div class="token-tooltip-container">
                <div class="token-pill">
                    <span>⚙️ Tokens: <b>{total:,}</b></span>
                </div>
                <div class="tooltip-text">
                    <div style="margin-bottom: 4px; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 4px; color: rgba(255,255,255,0.5); text-transform: uppercase; font-size: 9px; letter-spacing: 1px;">Usage Breakdown</div>
                    <div style="display: flex; justify-content: space-around;">
                        <div style="color: #4cc9f0;">{input_count:,}<br><small>IN</small></div>
                        <div style="color: #ffb703;">{analysis_count:,}<br><small>MID</small></div>
                        <div style="color: #06d6a0;">{output_count:,}<br><small>OUT</small></div>
                    </div>
                </div>
            </div>
        </div>
        ''', unsafe_allow_html=True)
