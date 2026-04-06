# ─────────────────────────────────────────────
# config.py
# Shared constants — models, colors, keywords
# Change model names here if needed
# ─────────────────────────────────────────────

# Coding model — used for code generation, table code, auto-fix
CODE_MODEL = "deepseek-coder:6.7b"

# Thinking model — used for intent, theory, insights, interpretation
THINK_MODEL = "qwen2.5:7b"

# Dashboard color palette
COLORS = ['#636EFA','#EF553B','#00CC96','#AB63FA','#FFA15A','#19D3F3','#FF6692']

# Column keyword lists used across schema detection and KPI logic
METRIC_KEYWORDS = [
    "sales","revenue","amount","total","price","value","profit","loss",
    "income","expense","cost","balance","salary","score","rate",
    "quantity","qty","units","transactions","volume","spend","earning",
    "loan","credit","payment","premium","claim","deposit","withdraw",
    "transaction","lasttransaction","transactioncount"
]

DEMOGRAPHIC_EXCLUDE = [
    "age","height","weight","bmi","year","month","day","count","id"
]

CATEGORY_KEYWORDS = [
    "product","category","type","name","segment","status","gender",
    "department","job","role","class","group","tier","level","grade",
    "accounttype","loanstatus","branch","location","region","country"
]

GEO_KEYWORDS = [
    "region","state","country","city","location","territory",
    "zone","area","district","province","continent","branch","geography"
]

DATE_KEYWORDS = [
    "date","time","year","month","day","period","week","quarter","timestamp"
]

ID_KEYWORDS = [
    "id","_id","customerid","userid","accountid","orderid","transactionid",
    "empid","employeeid","serialno","serial","index","code","no","num","number"
]

SUM_KEYWORDS = [
    "sales","revenue","amount","balance","profit","income","cost",
    "expense","salary","loan","transaction","spend"
]

AVG_KEYWORDS = [
    "score","rate","age","price","percent","ratio","index"
]

# DeepSeek special tokens to strip from generated code
# Note: bare <> is handled directly in strip_tokens() via regex — not listed here
DEEPSEEK_TOKENS = [
    r"｜begin▁of▁sentence｜",
    r"｜end▁of▁sentence｜",
    r"<｜begin▁of▁sentence｜>",
    r"<｜end▁of▁sentence｜>",
    r"<\|begin_of_sentence\|>",
    r"<\|end_of_sentence\|>",
    r"<think>.*?</think>",
    r"<>:\d+<",
    r"<\|.*?\|>",
    r"<\d+>",   # numbered tokens like <37>
]
