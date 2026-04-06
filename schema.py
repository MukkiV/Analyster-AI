# ─────────────────────────────────────────────
# schema.py
# Schema detection and adaptive dashboard renderer
# Debug here if:
# - Wrong columns detected as metrics (e.g. Age instead of Balance)
# - Dashboard shows wrong charts
# - Filters not working
# - KPI cards showing wrong values
# ─────────────────────────────────────────────

import traceback
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

from config import (
    COLORS, METRIC_KEYWORDS, DEMOGRAPHIC_EXCLUDE,
    CATEGORY_KEYWORDS, GEO_KEYWORDS, DATE_KEYWORDS, ID_KEYWORDS,
    SUM_KEYWORDS, AVG_KEYWORDS
)


# ─────────────────────────────────────────────
# SCHEMA DETECTION
# ─────────────────────────────────────────────

def detect_schema(df: pd.DataFrame) -> dict:
    """
    Analyses the dataframe columns and returns a schema dict
    describing what's available for charting.
    """
    schema = {
        "date_cols": [],
        "numeric_cols": [],
        "categorical_cols": [],
        "geo_cols": [],
        "id_cols": [],
        "has_date": False,
        "has_geo": False,
        "primary_metric": None,
        "secondary_metrics": [],
        "primary_category": None,
        "secondary_category": None,
        "primary_date": None,
    }

    n_rows = len(df)

    for col in df.columns:
        col_lower = col.lower().replace(" ", "").replace("_", "")
        dtype = str(df[col].dtype)
        n_unique = df[col].nunique()

        # ID columns — high cardinality numeric or known ID keywords
        is_id = (
            any(col_lower == k.replace("_", "") for k in ID_KEYWORDS) or
            (df[col].dtype in [np.int64, np.int32] and n_unique > n_rows * 0.7)
        )
        if is_id:
            schema["id_cols"].append(col)
            continue

        # Date columns
        if "datetime" in dtype or any(k in col_lower for k in DATE_KEYWORDS):
            schema["date_cols"].append(col)
        # Numeric metric columns
        elif df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
            schema["numeric_cols"].append(col)
        # Categorical
        elif df[col].dtype == object or "category" in dtype:
            schema["categorical_cols"].append(col)
            if any(k in col_lower for k in GEO_KEYWORDS):
                schema["geo_cols"].append(col)

    schema["has_date"] = len(schema["date_cols"]) > 0
    schema["has_geo"] = len(schema["geo_cols"]) > 0

    # Pick primary metric — prefer known metric keywords, exclude demographics
    for col in schema["numeric_cols"]:
        col_lower = col.lower().replace("_", "")
        if (any(k in col_lower for k in METRIC_KEYWORDS) and
                not any(d == col_lower for d in DEMOGRAPHIC_EXCLUDE)):
            schema["primary_metric"] = col
            break
    # Fallback — first non-demographic numeric
    if not schema["primary_metric"]:
        for col in schema["numeric_cols"]:
            if not any(d == col.lower().replace("_", "") for d in DEMOGRAPHIC_EXCLUDE):
                schema["primary_metric"] = col
                break
    if not schema["primary_metric"] and schema["numeric_cols"]:
        schema["primary_metric"] = schema["numeric_cols"][0]

    # Secondary metrics
    schema["secondary_metrics"] = [
        c for c in schema["numeric_cols"] if c != schema["primary_metric"]
    ][:3]

    # Pick primary category
    for col in schema["categorical_cols"]:
        if any(k in col.lower() for k in CATEGORY_KEYWORDS):
            schema["primary_category"] = col
            break
    if not schema["primary_category"] and schema["categorical_cols"]:
        schema["primary_category"] = schema["categorical_cols"][0]

    # Secondary category — for heatmap cross-tab
    other_cats = [c for c in schema["categorical_cols"] if c != schema["primary_category"]]
    schema["secondary_category"] = other_cats[0] if other_cats else None
    if schema["geo_cols"] and schema["geo_cols"][0] != schema["primary_category"]:
        schema["secondary_category"] = schema["geo_cols"][0]

    if schema["date_cols"]:
        schema["primary_date"] = schema["date_cols"][0]

    return schema


# ─────────────────────────────────────────────
# ADAPTIVE DASHBOARD RENDERER
# ─────────────────────────────────────────────

def render_adaptive_dashboard(df: pd.DataFrame, question: str, schema: dict):
    """
    Renders a full interactive Streamlit dashboard.
    Adapts layout based on detected schema.
    Returns filtered_df for insight generation.
    """
    metric   = schema.get("primary_metric")
    category = schema.get("primary_category")
    date_col = schema.get("primary_date")
    num_cols = schema.get("numeric_cols", [])
    cat_cols = schema.get("categorical_cols", [])
    geo_col  = schema.get("geo_cols", [None])[0]
    sec_cat  = schema.get("secondary_category")
    sec_nums = schema.get("secondary_metrics", [])

    if not metric:
        st.warning("Could not detect a numeric metric column in this dataset.")
        return df

    df = df.copy()

    # Convert date column
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # ── FILTER PANEL ──────────────────────────
    st.markdown("### 🔽 Filters")
    filter_cols = st.columns(4)
    filtered_df = df.copy()

    # Category filter
    if category:
        cat_vals = ["All"] + sorted(df[category].dropna().unique().tolist())
        with filter_cols[0]:
            selected_cat = st.selectbox(
                f"Filter by {category.replace('_',' ').title()}",
                cat_vals, key="dash_cat"
            )
        if selected_cat != "All":
            filtered_df = filtered_df[filtered_df[category] == selected_cat]

    # Geo/secondary category filter
    filter_geo = geo_col if geo_col and geo_col != category else sec_cat
    if filter_geo and filter_geo != category:
        geo_vals = ["All"] + sorted(df[filter_geo].dropna().unique().tolist())
        with filter_cols[1]:
            selected_geo = st.selectbox(
                f"Filter by {filter_geo.replace('_',' ').title()}",
                geo_vals, key="dash_geo"
            )
        if selected_geo != "All":
            filtered_df = filtered_df[filtered_df[filter_geo] == selected_geo]

    # Metric slicer
    with filter_cols[2]:
        if len(num_cols) > 1:
            metric = st.selectbox(
                "Metric", num_cols, key="dash_metric"
            )
        else:
            st.markdown(f"**Metric:** {metric.replace('_',' ').title()}")

    # Date range filter
    if date_col and df[date_col].notna().any():
        min_date = df[date_col].min().date()
        max_date = df[date_col].max().date()
        with filter_cols[3]:
            date_range = st.date_input("Date range", [min_date, max_date], key="dash_date")
        if len(date_range) == 2:
            filtered_df = filtered_df[
                (filtered_df[date_col].dt.date >= date_range[0]) &
                (filtered_df[date_col].dt.date <= date_range[1])
            ]

    st.divider()

    # ── KPI CARDS ─────────────────────────────
    st.markdown("### 📊 Key Metrics")
    kpi_cols_ui = st.columns(4)
    kpi_metrics = []

    is_summable   = any(k in metric.lower() for k in SUM_KEYWORDS)
    is_avg_metric = any(k in metric.lower() for k in AVG_KEYWORDS)
    metric_label  = metric.replace("_", " ").title()

    if is_summable:
        kpi_metrics.append((f"Total {metric_label}", f"{filtered_df[metric].sum():,.0f}"))
        kpi_metrics.append((f"Avg {metric_label}",   f"{filtered_df[metric].mean():,.2f}"))
    elif is_avg_metric:
        kpi_metrics.append((f"Avg {metric_label}",   f"{filtered_df[metric].mean():,.2f}"))
        kpi_metrics.append((f"Max {metric_label}",   f"{filtered_df[metric].max():,.2f}"))
    else:
        kpi_metrics.append((f"Total {metric_label}", f"{filtered_df[metric].sum():,.0f}"))
        kpi_metrics.append((f"Avg {metric_label}",   f"{filtered_df[metric].mean():,.2f}"))

    kpi_metrics.append(("Total Records", f"{len(filtered_df):,}"))

    if category and metric:
        try:
            if is_summable:
                top_cat = filtered_df.groupby(category)[metric].sum().idxmax()
            else:
                top_cat = filtered_df.groupby(category)[metric].mean().idxmax()
            kpi_metrics.append((
                f"Top {category.replace('_',' ').title()}", str(top_cat)
            ))
        except Exception:
            pass

    # Add one secondary metric KPI if slot available
    if sec_nums and len(kpi_metrics) < 4:
        sec = sec_nums[0]
        sec_label = sec.replace("_", " ").title()
        if any(k in sec.lower() for k in SUM_KEYWORDS):
            kpi_metrics.append((f"Total {sec_label}", f"{filtered_df[sec].sum():,.0f}"))
        else:
            kpi_metrics.append((f"Avg {sec_label}", f"{filtered_df[sec].mean():,.2f}"))

    for i, (label, value) in enumerate(kpi_metrics[:4]):
        with kpi_cols_ui[i]:
            st.metric(label=label, value=value)

    st.divider()

    # ── CHARTS ROW 1 ──────────────────────────
    chart_col1, chart_col2 = st.columns([3, 2])

    # Chart 1: Trend (if date) or Distribution
    with chart_col1:
        if date_col and filtered_df[date_col].notna().any():
            st.markdown("**📈 Trend Analysis**")
            drill_level = st.radio(
                "Date level", ["Monthly", "Quarterly", "Yearly"],
                horizontal=True, key="dash_drill"
            )
            if drill_level == "Yearly":
                filtered_df["_period"] = filtered_df[date_col].dt.year.astype(str)
            elif drill_level == "Quarterly":
                filtered_df["_period"] = (
                    filtered_df[date_col].dt.year.astype(str) + " Q" +
                    filtered_df[date_col].dt.quarter.astype(str)
                )
            else:
                filtered_df["_period"] = filtered_df[date_col].dt.to_period("M").astype(str)

            trend_data = filtered_df.groupby("_period")[metric].sum().reset_index()
            trend_data = trend_data.sort_values("_period")
            fig_trend = px.area(
                trend_data, x="_period", y=metric,
                title=f"{metric_label} Trend ({drill_level})",
                color_discrete_sequence=[COLORS[0]], markers=True
            )
            fig_trend.update_layout(
                template="plotly_white", height=320,
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis_title=drill_level, yaxis_title=metric_label
            )
            fig_trend.update_xaxes(tickangle=45)
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            if metric:
                st.markdown(f"**📊 {metric_label} Distribution**")
                fig_dist = px.histogram(
                    filtered_df, x=metric, nbins=20,
                    color_discrete_sequence=[COLORS[0]],
                    title=f"{metric_label} Distribution"
                )
                fig_dist.update_layout(
                    template="plotly_white", height=320,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_dist, use_container_width=True)

    # Chart 2: Category breakdown
    with chart_col2:
        if category and metric:
            st.markdown(f"**🌳 {category.replace('_',' ').title()} Breakdown**")
            cat_data = (
                filtered_df.groupby(category)[metric]
                .sum().reset_index()
                .sort_values(metric, ascending=False)
            )
            if len(cat_data) <= 8:
                fig_cat = px.pie(
                    cat_data, names=category, values=metric,
                    color_discrete_sequence=COLORS, hole=0.4,
                    title=f"{metric_label} by {category.replace('_',' ').title()}"
                )
                fig_cat.update_layout(
                    template="plotly_white", height=320,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
            else:
                fig_cat = px.bar(
                    cat_data.head(10), x=metric, y=category,
                    orientation="h",
                    color_discrete_sequence=[COLORS[1]],
                    title=f"Top 10 {category.replace('_',' ').title()} by {metric_label}"
                )
                fig_cat.update_layout(
                    template="plotly_white", height=320,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
            st.plotly_chart(fig_cat, use_container_width=True)

    # ── CHARTS ROW 2 ──────────────────────────
    chart_col3, chart_col4 = st.columns([2, 3])

    # Chart 3: Geo bar or Scatter
    with chart_col3:
        if geo_col and metric and geo_col != category:
            st.markdown(f"**🗺️ {geo_col.replace('_',' ').title()} Performance**")
            geo_data = (
                filtered_df.groupby(geo_col)[metric]
                .sum().reset_index()
                .sort_values(metric, ascending=True)
            )
            fig_geo = px.bar(
                geo_data, x=metric, y=geo_col, orientation="h",
                color=metric, color_continuous_scale="Blues",
                title=f"{metric_label} by {geo_col.replace('_',' ').title()}"
            )
            fig_geo.update_layout(
                template="plotly_white", height=320,
                margin=dict(l=20, r=20, t=40, b=20),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_geo, use_container_width=True)
        elif len(num_cols) >= 2:
            st.markdown("**🔵 Scatter Analysis**")
            fig_scatter = px.scatter(
                filtered_df, x=num_cols[0], y=num_cols[1],
                color=category if category else None,
                color_discrete_sequence=COLORS, opacity=0.6,
                title=f"{num_cols[0].replace('_',' ').title()} vs {num_cols[1].replace('_',' ').title()}"
            )
            fig_scatter.update_layout(
                template="plotly_white", height=320,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    # Chart 4: Heatmap or comparison bar
    with chart_col4:
        cat2 = (
            sec_cat if sec_cat and sec_cat != category else
            (geo_col if geo_col and geo_col != category else
             (cat_cols[1] if len(cat_cols) > 1 else None))
        )
        if category and cat2 and metric and cat2 != category:
            st.markdown(f"**🔥 {category.replace('_',' ').title()} × {cat2.replace('_',' ').title()} Heatmap**")
            try:
                pivot = filtered_df.pivot_table(
                    values=metric, index=category,
                    columns=cat2, aggfunc="sum", fill_value=0
                )
                fig_heat = px.imshow(
                    pivot, color_continuous_scale="RdYlGn",
                    aspect="auto", text_auto=".0f",
                    title=f"{metric_label} Heatmap"
                )
                fig_heat.update_layout(
                    template="plotly_white", height=320,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_heat, use_container_width=True)
            except Exception:
                pass
        elif category and metric:
            st.markdown(f"**📊 {category.replace('_',' ').title()} Comparison**")
            cat_data2 = (
                filtered_df.groupby(category)[metric]
                .sum().reset_index()
                .sort_values(metric, ascending=False)
            )
            fig_bar = px.bar(
                cat_data2, x=category, y=metric,
                color=category, color_discrete_sequence=COLORS,
                title=f"{metric_label} by {category.replace('_',' ').title()}"
            )
            fig_bar.update_layout(
                template="plotly_white", height=320,
                margin=dict(l=20, r=20, t=40, b=20),
                showlegend=False
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ── CHARTS ROW 3 — additional metrics ─────
    if sec_nums:
        st.divider()
        st.markdown("### 📉 Additional Metrics")
        extra_cols_ui = st.columns(min(len(sec_nums), 3))
        for i, ncol in enumerate(sec_nums[:3]):
            with extra_cols_ui[i]:
                if category:
                    extra_data = (
                        filtered_df.groupby(category)[ncol]
                        .mean().reset_index()
                        .sort_values(ncol, ascending=False)
                    )
                    fig_extra = px.bar(
                        extra_data,
                        x=category, y=ncol,
                        color_discrete_sequence=[COLORS[i % len(COLORS)]],
                        title=f"Avg {ncol.replace('_',' ').title()} by {category.replace('_',' ').title()}"
                    )
                    fig_extra.update_layout(
                        template="plotly_white", height=250,
                        margin=dict(l=10, r=10, t=40, b=20),
                        showlegend=False
                    )
                    st.plotly_chart(fig_extra, use_container_width=True)

    return filtered_df
