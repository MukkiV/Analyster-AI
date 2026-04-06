# database.py — SQLite multi-table management
# Each uploaded file becomes a SQLite table
# Debug here if SQL queries fail or tables don't load

import re
import sqlite3
import pandas as pd
import numpy as np
import ollama
import tokenization
import traceback

from config import CODE_MODEL, THINK_MODEL


def make_table_name(filename: str) -> str:
    """Convert filename to a clean SQL table name."""
    name = filename.rsplit(".", 1)[0]           # remove extension
    name = re.sub(r"[^\w]", "_", name)          # replace non-word chars
    name = re.sub(r"_+", "_", name).strip("_")  # collapse underscores
    name = name.lower()
    if name[0].isdigit():
        name = "t_" + name                      # can't start with digit
    return name


def get_connection() -> sqlite3.Connection:
    """Create a fresh in-memory SQLite connection."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def load_tables(tables: dict[str, pd.DataFrame], conn: sqlite3.Connection) -> list[str]:
    """
    Load multiple dataframes into SQLite.
    tables = {"customers": df1, "loans": df2, ...}
    Returns list of table names loaded.
    """
    loaded = []
    for table_name, df in tables.items():
        df_copy = df.copy()
        # Convert Period columns to strings
        for col in df_copy.columns:
            if hasattr(df_copy[col], "dt"):
                try:
                    if str(df_copy[col].dtype).startswith("period"):
                        df_copy[col] = df_copy[col].astype(str)
                except Exception:
                    pass
        df_copy.to_sql(table_name, conn, if_exists="replace", index=False)
        loaded.append(table_name)
    return loaded


def get_schema_info(tables: dict) -> str:
    """
    Build a schema string describing all tables, columns, types and samples.
    Flags name/label columns so the model uses them in output instead of IDs.
    """
    lines = []
    for table_name, df in tables.items():
        lines.append(f"Table: {table_name} ({len(df)} rows)")
        for col in df.columns:
            dtype  = str(df[col].dtype)
            sample = df[col].dropna().head(2).tolist()
            flag   = " ← use for display (not the ID)" if any(
                k in col.lower() for k in ["name","title","label","description","product"]
            ) else ""
            lines.append(f"  {col} ({dtype}) — e.g. {sample}{flag}")
        lines.append("")
    return "\n".join(lines)


def generate_sql(question: str, tables: dict[str, pd.DataFrame]) -> str:
    """
    Ask CODE_MODEL to write a SQL query for the question.
    Returns clean SQL string.
    """
    schema = get_schema_info(tables)
    table_names = list(tables.keys())

    system_prompt = f"""You are an expert SQL analyst.
Write a single SQL SELECT query to answer the user's question.

STRICT RULES:
- Output SQL code ONLY — no explanation, no markdown fences
- Use only the tables and columns listed in the schema below
- Use standard SQLite syntax
- Always alias columns clearly in SELECT
- For aggregations always use GROUP BY
- Limit results to 100 rows max unless user asks for more
- NEVER use CREATE, DROP, INSERT, UPDATE or DELETE
- For TOP N per group (top 3 products per city, top 5 customers per region etc.) — ALWAYS use this exact pattern:
    SELECT city, product_name, total_revenue
    FROM (
        SELECT
            c.city,
            i.product_name,
            SUM(i.price * i.quantity) AS total_revenue,
            RANK() OVER (PARTITION BY c.city ORDER BY SUM(i.price * i.quantity) DESC) AS rnk
        FROM order_items i
        JOIN orders o ON i.order_id = o.order_id
        JOIN customers c ON o.customer_id = c.customer_id
        GROUP BY c.city, i.product_name
    ) ranked
    WHERE rnk <= 3
    ORDER BY city, total_revenue DESC
  CRITICAL: The outer SELECT must use plain column names (city, product_name) not aliased (c.city, i.product_name) — table aliases don't exist outside the subquery
  NEVER use simple ORDER BY + LIMIT for per-group top N — that returns global top N only
- When joining tables always use readable label columns (name, title, description) in output

Available tables and columns:
{schema}

Table names to use: {', '.join(table_names)}"""

    response = tokenization.chat(
        model=CODE_MODEL,
        category="analysis",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"Question: {question}\n\nSQL query only:"}
        ]
    )

    sql = response["message"]["content"].strip()
    # Strip markdown fences if model added them
    if "```" in sql:
        blocks = sql.split("```")
        for block in blocks[1:]:
            lines = block.splitlines()
            if lines and lines[0].strip().lower() in ("sql", ""):
                lines = lines[1:]
            candidate = "\n".join(lines).strip()
            if candidate.upper().startswith("SELECT"):
                return candidate
    # Strip inline sql prefix
    sql = re.sub(r"(?i)^sql\s*", "", sql).strip()
    return sql


def execute_sql(sql: str, conn: sqlite3.Connection) -> tuple[pd.DataFrame | None, str | None]:
    """
    Execute SQL query on the connection.
    Returns (dataframe, error).
    """
    upper_sql = sql.upper()
    for bad in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER"]:
        if bad in upper_sql:
            return None, f"Security Error: {bad} statements are not allowed."
            
    try:
        df = pd.read_sql_query(sql, conn)
        return df, None
    except Exception:
        return None, traceback.format_exc()


def autofix_sql(sql: str, error: str, tables: dict[str, pd.DataFrame]) -> str:
    """Ask CODE_MODEL to fix broken SQL."""
    schema = get_schema_info(tables)
    response = tokenization.chat(
        model=CODE_MODEL,
        category="analysis",
        messages=[{
            "role": "system",
            "content": "Fix this SQL query. Return only corrected SQL, no explanation."
        }, {
            "role": "user",
            "content": f"Schema:\n{schema}\n\nBroken SQL:\n{sql}\n\nError:\n{error}\n\nFixed SQL only:"
        }]
    )
    fixed = response["message"]["content"].strip()
    if "```" in fixed:
        blocks = fixed.split("```")
        for block in blocks[1:]:
            lines = block.splitlines()
            if lines and lines[0].strip().lower() in ("sql", ""):
                lines = lines[1:]
            candidate = "\n".join(lines).strip()
            if candidate.upper().startswith("SELECT"):
                return candidate
    return re.sub(r"(?i)^sql\s*", "", fixed).strip()


def interpret_sql_result(question: str, sql: str, result_df: pd.DataFrame) -> str:
    """Ask THINK_MODEL to explain the SQL result."""
    preview = result_df.head(10).to_string(index=False)
    response = tokenization.chat(
        model=THINK_MODEL,
        category="output",
        messages=[{
            "role": "system",
            "content": "You are a data analyst. Always respond in English. Given a SQL query result, write 2-3 sentences explaining what the data shows. Be specific — mention actual values."
        }, {
            "role": "user",
            "content": f"Question: {question}\n\nSQL used:\n{sql}\n\nResult (first 10 rows):\n{preview}\n\nTotal rows: {len(result_df)}\n\nExplain the result:"
        }]
    )
    return response["message"]["content"].strip()
