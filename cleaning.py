# ─────────────────────────────────────────────
# cleaning.py
# Auto data cleaning — runs on CSV/Excel upload
# Debug here if cleaning log shows wrong output
# ─────────────────────────────────────────────

import pandas as pd
import numpy as np


def auto_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Cleans the uploaded dataframe and returns
    the cleaned df + a log of what was changed.
    """
    log = []
    df = df.copy()

    # Strip whitespace from column names and lowercase
    original_cols = df.columns.tolist()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    renamed = [f"{o} → {n}" for o, n in zip(original_cols, df.columns) if o != n]
    if renamed:
        log.append(f"Renamed columns: {', '.join(renamed)}")

    # Drop fully empty rows and columns
    before = df.shape
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    if df.shape != before:
        log.append(f"Dropped empty rows/cols: {before} → {df.shape}")

    # Drop duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df.drop_duplicates(inplace=True)
        log.append(f"Removed {dup_count} duplicate rows")

    # Infer better dtypes carefully (only if mostly numeric)
    for col in df.select_dtypes(include="object").columns:
        # Check if the column is actually numeric but typed as object
        # (Skip if it contains mostly letters)
        sample = df[col].dropna().head(10).astype(str)
        if any(s.isalpha() for s in sample):
            continue
            
        try:
            converted = pd.to_numeric(df[col], errors='coerce')
            if converted.notnull().mean() > 0.8: # Only apply if 80%+ is numeric
                df[col] = converted
                log.append(f"Converted '{col}' to numeric")
        except:
            pass

    # Try parsing date columns by name
    for col in df.select_dtypes(include="object").columns:
        if any(kw in col for kw in ["date", "time", "year", "month", "day"]):
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                log.append(f"Parsed '{col}' as datetime")
            except Exception:
                pass

    # Fill missing numeric values with column median
    # Use direct assignment (not inplace) for pandas 2.x compatibility
    for col in df.select_dtypes(include=[np.number]).columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            df[col] = df[col].fillna(df[col].median())
            log.append(f"Filled {null_count} nulls in '{col}' with median")

    # Fill missing categorical values with mode
    for col in df.select_dtypes(include="object").columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val[0])
                log.append(f"Filled {null_count} nulls in '{col}' with mode")

    if not log:
        log.append("Data looks clean — no issues found.")

    return df, log
