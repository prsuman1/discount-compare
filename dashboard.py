import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="MRP Discount Analysis", layout="wide")
st.title("MRP Selling - Discount Analysis Dashboard")

# ── Load Data (cached) ────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("groupwise data - 2017.csv")
    df["month"] = pd.to_datetime(df["month"])
    df["year"] = df["month"].dt.year
    df["month_str"] = df["month"].dt.strftime("%Y-%m")
    return df

df = load_data()

# ── Sidebar Controls ──────────────────────────────────────────
st.sidebar.header("Filters")
volume_threshold = st.sidebar.slider(
    "Volume Threshold %",
    min_value=10, max_value=100, value=80, step=5,
    help="Include groups contributing to top X% of overall volume"
)

view_mode = st.sidebar.radio("View", ["Month on Month", "Year on Year"])

# ── Compute Volume Ranking ────────────────────────────────────
@st.cache_data
def compute_group_volumes(data):
    group_vol = data.groupby("group")["total_qty"].sum().reset_index()
    group_vol.columns = ["group", "overall_qty"]
    group_vol = group_vol.sort_values("overall_qty", ascending=False).reset_index(drop=True)
    total_volume = group_vol["overall_qty"].sum()
    group_vol["cumulative_qty"] = group_vol["overall_qty"].cumsum()
    group_vol["cumulative_pct"] = group_vol["cumulative_qty"] / total_volume * 100
    group_vol["rank"] = range(1, len(group_vol) + 1)
    return group_vol

group_vol = compute_group_volumes(df)

def get_top_groups(group_vol, threshold):
    mask = group_vol["cumulative_pct"] <= threshold
    # include the first group that crosses threshold
    first_over = group_vol[~mask]
    if len(first_over) > 0:
        mask.iloc[first_over.index[0]] = True
    return set(group_vol[mask]["group"])

top_groups = get_top_groups(group_vol, volume_threshold)

# ── Sidebar Stats ─────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.metric("Total Groups", f"{len(group_vol):,}")
st.sidebar.metric(f"Groups in Top {volume_threshold}%", f"{len(top_groups):,}")
st.sidebar.metric("% of Groups Selected", f"{len(top_groups)/len(group_vol)*100:.1f}%")

# ── Helper ────────────────────────────────────────────────────
def weighted_avg(data, value_col, weight_col):
    d = data.dropna(subset=[value_col, weight_col])
    w = d[weight_col].values
    v = d[value_col].values
    total_w = w.sum()
    if total_w == 0 or np.isnan(total_w):
        return np.nan
    return float(np.nansum(v * w) / total_w)

# ── Prepare Ethical & Generic ─────────────────────────────────
ethical = df[df["type"] == "Ethical"].copy()
ethical = ethical[ethical["average_mrp_exc_tax"] > 0].copy()
ethical["ethical_discount_pct"] = (
    (ethical["average_mrp_exc_tax"] - ethical["total_sales"])
    / ethical["average_mrp_exc_tax"] * 100
)
ethical["ethical_discount_pct"] = ethical["ethical_discount_pct"].replace([np.inf, -np.inf], np.nan)

generic = df[df["type"] == "Generic"].copy()

# Ethical-to-Generic merged
ethical_mrp = ethical[["group", "month", "month_str", "year", "average_mrp_exc_tax", "total_qty", "total_sales"]].rename(
    columns={"average_mrp_exc_tax": "ethical_mrp_total", "total_qty": "ethical_qty", "total_sales": "ethical_sales"}
)
ethical_mrp["ethical_mrp_per_unit"] = ethical_mrp["ethical_mrp_total"] / ethical_mrp["ethical_qty"]

generic_data = generic[["group", "month", "total_sales", "total_qty"]].rename(
    columns={"total_sales": "generic_total_sales", "total_qty": "generic_qty"}
)
generic_data["generic_sp_per_unit"] = generic_data["generic_total_sales"] / generic_data["generic_qty"]

merged = pd.merge(ethical_mrp, generic_data, on=["group", "month"], how="inner")
merged = merged[(merged["ethical_mrp_per_unit"] > 0) & (merged["generic_sp_per_unit"] > 0)]
merged["eth_to_gen_discount_pct"] = (
    (merged["ethical_mrp_per_unit"] - merged["generic_sp_per_unit"])
    / merged["ethical_mrp_per_unit"] * 100
)
merged["eth_to_gen_discount_pct"] = merged["eth_to_gen_discount_pct"].replace([np.inf, -np.inf], np.nan)

# Ethical Selling vs Generic Selling (customer savings from switching)
merged["ethical_sp_per_unit"] = merged["ethical_sales"] / merged["ethical_qty"]
merged["eth_sell_to_gen_sell_pct"] = (
    (merged["ethical_sp_per_unit"] - merged["generic_sp_per_unit"])
    / merged["ethical_sp_per_unit"] * 100
)
merged["eth_sell_to_gen_sell_pct"] = merged["eth_sell_to_gen_sell_pct"].replace([np.inf, -np.inf], np.nan)

# ── Aggregation Functions ─────────────────────────────────────
def agg_ethical_discount(data, period_col):
    return data.groupby(period_col).apply(
        lambda x: pd.Series({
            "Wtd Avg Discount %": weighted_avg(x, "ethical_discount_pct", "total_qty"),
            "Simple Avg Discount %": x["ethical_discount_pct"].mean(),
            "Total Qty": x["total_qty"].sum(),
            "Total Sales": x["total_sales"].sum(),
            "Total MRP Value": (x["average_mrp_exc_tax"]).sum(),
        })
    ).reset_index()

def agg_eth_to_gen(data, period_col):
    return data.groupby(period_col).apply(
        lambda x: pd.Series({
            "Wtd Avg Discount %": weighted_avg(x, "eth_to_gen_discount_pct", "generic_qty"),
            "Simple Avg Discount %": x["eth_to_gen_discount_pct"].mean(),
            "Total Generic Qty": x["generic_qty"].sum(),
            "Total Ethical Qty": x["ethical_qty"].sum(),
        })
    ).reset_index()

def agg_eth_sell_to_gen_sell(data, period_col):
    return data.groupby(period_col).apply(
        lambda x: pd.Series({
            "Wtd Avg Saving %": weighted_avg(x, "eth_sell_to_gen_sell_pct", "generic_qty"),
            "Simple Avg Saving %": x["eth_sell_to_gen_sell_pct"].mean(),
            "Total Generic Qty": x["generic_qty"].sum(),
            "Total Ethical Qty": x["ethical_qty"].sum(),
        })
    ).reset_index()

# ── Compute based on view mode ────────────────────────────────
if view_mode == "Month on Month":
    period_col = "month_str"
    period_label = "Month"
else:
    period_col = "year"
    period_label = "Year"

# All groups
eth_all = agg_ethical_discount(ethical, period_col)
eth_top = agg_ethical_discount(ethical[ethical["group"].isin(top_groups)], period_col)
eg_all = agg_eth_to_gen(merged, period_col)
eg_top = agg_eth_to_gen(merged[merged["group"].isin(top_groups)], period_col)
es_all = agg_eth_sell_to_gen_sell(merged, period_col)
es_top = agg_eth_sell_to_gen_sell(merged[merged["group"].isin(top_groups)], period_col)

# ── Display ───────────────────────────────────────────────────
st.markdown("---")

tab1, tab2, tab3 = st.tabs([
    "Ethical Discount (MRP vs Selling)",
    "Ethical MRP vs Generic Selling",
    "Customer Saving (Ethical Selling vs Generic Selling)",
])

# ── Tab 1: Ethical Discount ───────────────────────────────────
with tab1:
    st.header("Ethical Discount % (MRP vs Selling Price)")
    st.caption("How much discount are we giving on Ethical medicines from MRP?")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("All Groups")
        if not eth_all.empty:
            chart_data_all = eth_all.set_index(period_col)[["Wtd Avg Discount %", "Simple Avg Discount %"]]
            st.line_chart(chart_data_all)
            st.dataframe(eth_all.rename(columns={period_col: period_label}).style.format({
                "Wtd Avg Discount %": "{:.2f}",
                "Simple Avg Discount %": "{:.2f}",
                "Total Qty": "{:,.0f}",
                "Total Sales": "{:,.0f}",
                "Total MRP Value": "{:,.0f}",
            }), use_container_width=True, hide_index=True)

    with col2:
        st.subheader(f"Top {volume_threshold}% Volume Groups ({len(top_groups):,} groups)")
        if not eth_top.empty:
            chart_data_top = eth_top.set_index(period_col)[["Wtd Avg Discount %", "Simple Avg Discount %"]]
            st.line_chart(chart_data_top)
            st.dataframe(eth_top.rename(columns={period_col: period_label}).style.format({
                "Wtd Avg Discount %": "{:.2f}",
                "Simple Avg Discount %": "{:.2f}",
                "Total Qty": "{:,.0f}",
                "Total Sales": "{:,.0f}",
                "Total MRP Value": "{:,.0f}",
            }), use_container_width=True, hide_index=True)

# ── Tab 2: Ethical MRP to Generic Selling ─────────────────────
with tab2:
    st.header("Ethical MRP to Generic Selling Price Discount %")
    st.caption("How much cheaper is the Generic selling price vs Ethical MRP per unit? (This is the discount pitch to customers)")

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("All Groups")
        if not eg_all.empty:
            chart_data_eg_all = eg_all.set_index(period_col)[["Wtd Avg Discount %", "Simple Avg Discount %"]]
            st.line_chart(chart_data_eg_all)
            st.dataframe(eg_all.rename(columns={period_col: period_label}).style.format({
                "Wtd Avg Discount %": "{:.2f}",
                "Simple Avg Discount %": "{:.2f}",
                "Total Generic Qty": "{:,.0f}",
                "Total Ethical Qty": "{:,.0f}",
            }), use_container_width=True, hide_index=True)

    with col4:
        st.subheader(f"Top {volume_threshold}% Volume Groups ({len(top_groups):,} groups)")
        if not eg_top.empty:
            chart_data_eg_top = eg_top.set_index(period_col)[["Wtd Avg Discount %", "Simple Avg Discount %"]]
            st.line_chart(chart_data_eg_top)
            st.dataframe(eg_top.rename(columns={period_col: period_label}).style.format({
                "Wtd Avg Discount %": "{:.2f}",
                "Simple Avg Discount %": "{:.2f}",
                "Total Generic Qty": "{:,.0f}",
                "Total Ethical Qty": "{:,.0f}",
            }), use_container_width=True, hide_index=True)

# ── Tab 3: Customer Saving (Ethical Selling vs Generic Selling)
with tab3:
    st.header("Customer Saving % (Ethical Selling vs Generic Selling)")
    st.caption("How much does a customer save by switching from Ethical to Generic? Compares actual selling prices per unit, not MRP.")

    col5, col6 = st.columns(2)

    with col5:
        st.subheader("All Groups")
        if not es_all.empty:
            chart_data_es_all = es_all.set_index(period_col)[["Wtd Avg Saving %", "Simple Avg Saving %"]]
            st.line_chart(chart_data_es_all)
            st.dataframe(es_all.rename(columns={period_col: period_label}).style.format({
                "Wtd Avg Saving %": "{:.2f}",
                "Simple Avg Saving %": "{:.2f}",
                "Total Generic Qty": "{:,.0f}",
                "Total Ethical Qty": "{:,.0f}",
            }), use_container_width=True, hide_index=True)

    with col6:
        st.subheader(f"Top {volume_threshold}% Volume Groups ({len(top_groups):,} groups)")
        if not es_top.empty:
            chart_data_es_top = es_top.set_index(period_col)[["Wtd Avg Saving %", "Simple Avg Saving %"]]
            st.line_chart(chart_data_es_top)
            st.dataframe(es_top.rename(columns={period_col: period_label}).style.format({
                "Wtd Avg Saving %": "{:.2f}",
                "Simple Avg Saving %": "{:.2f}",
                "Total Generic Qty": "{:,.0f}",
                "Total Ethical Qty": "{:,.0f}",
            }), use_container_width=True, hide_index=True)

st.markdown("---")

# ── Section 3: Group Detail ──────────────────────────────────
with st.expander("Group Volume Detail (click to expand)"):
    display_vol = group_vol.copy()
    display_vol["In Selected Top %"] = display_vol["group"].isin(top_groups)
    st.dataframe(
        display_vol.rename(columns={
            "group": "Group",
            "overall_qty": "Overall Qty",
            "cumulative_pct": "Cumulative Volume %",
            "rank": "Rank",
        }).style.format({
            "Overall Qty": "{:,.0f}",
            "Cumulative Volume %": "{:.2f}",
        }),
        use_container_width=True, hide_index=True
    )
