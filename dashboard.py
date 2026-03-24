import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="MRP Discount Analysis", layout="wide")
st.title("MRP Selling - Discount Analysis Dashboard")

# ── Load Data (cached) ────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_parquet("data.parquet")
    df["month"] = pd.to_datetime(df["month"])
    df["year"] = df["month"].dt.year
    df["month_str"] = df["month"].dt.strftime("%Y-%m")
    return df

df = load_data()

# ── Sidebar Controls ──────────────────────────────────────────
st.sidebar.header("Filters")
volume_threshold = st.sidebar.slider(
    "Volume Threshold % (Groups)",
    min_value=10, max_value=100, value=80, step=5,
    help="Include groups contributing to top X% of overall volume"
)
company_threshold = st.sidebar.slider(
    "Company Sales Threshold %",
    min_value=10, max_value=100, value=70, step=5,
    help="Within selected groups, include companies contributing to top Y% of sales"
)
view_mode = st.sidebar.radio("View", ["Month on Month", "Year on Year"])

# ── Compute Volume Ranking (Groups) ──────────────────────────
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

def get_top_entries(ranking_df, threshold, name_col):
    mask = ranking_df["cumulative_pct"] <= threshold
    first_over = ranking_df[~mask]
    if len(first_over) > 0:
        mask.iloc[first_over.index[0]] = True
    return set(ranking_df[mask][name_col])

top_groups = get_top_entries(group_vol, volume_threshold, "group")

# ── Compute Company Ranking (within top groups) ──────────────
@st.cache_data
def compute_company_sales(data, top_groups_tuple):
    top_groups_set = set(top_groups_tuple)
    filtered = data[data["group"].isin(top_groups_set)]
    comp_vol = filtered.groupby("company")["total_sales"].sum().reset_index()
    comp_vol.columns = ["company", "overall_sales"]
    comp_vol = comp_vol.sort_values("overall_sales", ascending=False).reset_index(drop=True)
    total_sales = comp_vol["overall_sales"].sum()
    comp_vol["cumulative_sales"] = comp_vol["overall_sales"].cumsum()
    comp_vol["cumulative_pct"] = comp_vol["cumulative_sales"] / total_sales * 100
    comp_vol["rank"] = range(1, len(comp_vol) + 1)
    return comp_vol

company_vol = compute_company_sales(df, tuple(sorted(top_groups)))
top_companies = get_top_entries(company_vol, company_threshold, "company")

# ── Sidebar Stats ─────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("Groups")
st.sidebar.metric("Total Groups", f"{len(group_vol):,}")
st.sidebar.metric(f"Groups in Top {volume_threshold}%", f"{len(top_groups):,}")

st.sidebar.subheader("Companies")
total_companies = df["company"].nunique()
st.sidebar.metric("Total Companies", f"{total_companies:,}")
st.sidebar.metric(f"Companies in Top {company_threshold}%", f"{len(top_companies):,}")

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
ethical_mrp = ethical[["group", "company", "month", "month_str", "year", "average_mrp_exc_tax", "total_qty", "total_sales"]].rename(
    columns={"average_mrp_exc_tax": "ethical_mrp_total", "total_qty": "ethical_qty", "total_sales": "ethical_sales"}
)
ethical_mrp["ethical_mrp_per_unit"] = ethical_mrp["ethical_mrp_total"] / ethical_mrp["ethical_qty"]

generic_data = generic[["group", "company", "month", "total_sales", "total_qty"]].rename(
    columns={"total_sales": "generic_total_sales", "total_qty": "generic_qty"}
)
generic_data["generic_sp_per_unit"] = generic_data["generic_total_sales"] / generic_data["generic_qty"]

merged = pd.merge(ethical_mrp, generic_data, on=["group", "company", "month"], how="inner")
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
            "Total MRP Value": x["average_mrp_exc_tax"].sum(),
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

# Filter masks
mask_grp_eth = ethical["group"].isin(top_groups)
mask_both_eth = mask_grp_eth & ethical["company"].isin(top_companies)
mask_grp_merged = merged["group"].isin(top_groups)
mask_both_merged = mask_grp_merged & merged["company"].isin(top_companies)

# All / Top Groups / Top Groups + Top Companies
eth_all = agg_ethical_discount(ethical, period_col)
eth_grp = agg_ethical_discount(ethical[mask_grp_eth], period_col)
eth_both = agg_ethical_discount(ethical[mask_both_eth], period_col)

eg_all = agg_eth_to_gen(merged, period_col)
eg_grp = agg_eth_to_gen(merged[mask_grp_merged], period_col)
eg_both = agg_eth_to_gen(merged[mask_both_merged], period_col)

es_all = agg_eth_sell_to_gen_sell(merged, period_col)
es_grp = agg_eth_sell_to_gen_sell(merged[mask_grp_merged], period_col)
es_both = agg_eth_sell_to_gen_sell(merged[mask_both_merged], period_col)

# ── Display helpers ───────────────────────────────────────────
COL_LABELS = [
    "All",
    f"Top {volume_threshold}% Groups ({len(top_groups):,} groups)",
    f"Top {volume_threshold}% Groups + Top {company_threshold}% Companies ({len(top_companies):,} cos)",
]

def render_section(col, label, data, period_col, period_label, fmt_dict):
    with col:
        st.subheader(label)
        if not data.empty:
            chart_cols = [c for c in data.columns if "%" in c]
            st.line_chart(data.set_index(period_col)[chart_cols])
            st.dataframe(
                data.rename(columns={period_col: period_label}).style.format(fmt_dict),
                use_container_width=True, hide_index=True
            )

# ── Display ───────────────────────────────────────────────────
st.markdown("---")

tab1, tab2, tab3 = st.tabs([
    "Ethical Discount (MRP vs Selling)",
    "Ethical MRP vs Generic Selling",
    "Customer Saving (Ethical Selling vs Generic Selling)",
])

eth_fmt = {
    "Wtd Avg Discount %": "{:.2f}", "Simple Avg Discount %": "{:.2f}",
    "Total Qty": "{:,.0f}", "Total Sales": "{:,.0f}", "Total MRP Value": "{:,.0f}",
}
eg_fmt = {
    "Wtd Avg Discount %": "{:.2f}", "Simple Avg Discount %": "{:.2f}",
    "Total Generic Qty": "{:,.0f}", "Total Ethical Qty": "{:,.0f}",
}
es_fmt = {
    "Wtd Avg Saving %": "{:.2f}", "Simple Avg Saving %": "{:.2f}",
    "Total Generic Qty": "{:,.0f}", "Total Ethical Qty": "{:,.0f}",
}

with tab1:
    st.header("Ethical Discount % (MRP vs Selling Price)")
    st.caption("How much discount are we giving on Ethical medicines from MRP?")
    cols = st.columns(3)
    for col, label, data in zip(cols, COL_LABELS, [eth_all, eth_grp, eth_both]):
        render_section(col, label, data, period_col, period_label, eth_fmt)

with tab2:
    st.header("Ethical MRP to Generic Selling Price Discount %")
    st.caption("How much cheaper is the Generic selling price vs Ethical MRP per unit? (This is the discount pitch to customers)")
    cols = st.columns(3)
    for col, label, data in zip(cols, COL_LABELS, [eg_all, eg_grp, eg_both]):
        render_section(col, label, data, period_col, period_label, eg_fmt)

with tab3:
    st.header("Customer Saving % (Ethical Selling vs Generic Selling)")
    st.caption("How much does a customer save by switching from Ethical to Generic? Compares actual selling prices per unit, not MRP.")
    cols = st.columns(3)
    for col, label, data in zip(cols, COL_LABELS, [es_all, es_grp, es_both]):
        render_section(col, label, data, period_col, period_label, es_fmt)

st.markdown("---")

# ── Detail Expanders ──────────────────────────────────────────
with st.expander("Group Volume Detail"):
    display_vol = group_vol.copy()
    display_vol["In Top %"] = display_vol["group"].isin(top_groups)
    st.dataframe(
        display_vol.rename(columns={
            "group": "Group", "overall_qty": "Overall Qty",
            "cumulative_pct": "Cumulative Volume %", "rank": "Rank",
        }).style.format({"Overall Qty": "{:,.0f}", "Cumulative Volume %": "{:.2f}"}),
        use_container_width=True, hide_index=True
    )

with st.expander("Company Sales Detail (within selected groups)"):
    display_comp = company_vol.copy()
    display_comp["In Top %"] = display_comp["company"].isin(top_companies)
    st.dataframe(
        display_comp.rename(columns={
            "company": "Company", "overall_sales": "Overall Sales",
            "cumulative_pct": "Cumulative Sales %", "rank": "Rank",
        }).style.format({"Overall Sales": "{:,.0f}", "Cumulative Sales %": "{:.2f}"}),
        use_container_width=True, hide_index=True
    )
