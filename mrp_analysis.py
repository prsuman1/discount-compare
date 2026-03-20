import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side, numbers
from openpyxl.utils import get_column_letter
import sys

# ── Configuration ──────────────────────────────────────────────
VOLUME_THRESHOLD = 80  # default top X% — changeable in Config sheet
INPUT_FILE = "groupwise data - 2017.csv"
OUTPUT_FILE = "MRP_Discount_Analysis.xlsx"

if len(sys.argv) > 1:
    try:
        VOLUME_THRESHOLD = float(sys.argv[1])
    except ValueError:
        pass

# ── Load Data ──────────────────────────────────────────────────
df = pd.read_csv(INPUT_FILE)
df["month"] = pd.to_datetime(df["month"])
df["year"] = df["month"].dt.year
# ── Volume Ranking (overall total_qty per group) ───────────────
group_vol = df.groupby("group")["total_qty"].sum().reset_index()
group_vol.columns = ["group", "overall_qty"]
group_vol = group_vol.sort_values("overall_qty", ascending=False).reset_index(drop=True)
total_volume = group_vol["overall_qty"].sum()
group_vol["cumulative_qty"] = group_vol["overall_qty"].cumsum()
group_vol["cumulative_pct"] = group_vol["cumulative_qty"] / total_volume * 100
group_vol["rank"] = range(1, len(group_vol) + 1)

# Mark groups within top X%
group_vol["in_top_pct"] = group_vol["cumulative_pct"] <= VOLUME_THRESHOLD
# Include the first group that crosses the threshold
first_over = group_vol[~group_vol["in_top_pct"]]
if len(first_over) > 0:
    first_over_idx = first_over.index[0]
    if first_over_idx > 0:
        group_vol.loc[first_over_idx, "in_top_pct"] = True

top_groups = set(group_vol[group_vol["in_top_pct"]]["group"])

# ── Split Ethical & Generic ────────────────────────────────────
ethical = df[df["type"] == "Ethical"].copy()
generic = df[df["type"] == "Generic"].copy()

# ── 1. Ethical Discount % ──────────────────────────────────────
# average_mrp_exc_tax is total MRP value (not per-unit), compare directly with total_sales
# Filter out rows with zero/negative MRP to avoid inf values
ethical = ethical[ethical["average_mrp_exc_tax"] > 0].copy()
ethical["ethical_discount_pct"] = (
    (ethical["average_mrp_exc_tax"] - ethical["total_sales"])
    / ethical["average_mrp_exc_tax"]
    * 100
)
ethical["ethical_discount_pct"] = ethical["ethical_discount_pct"].replace([np.inf, -np.inf], np.nan)

# ── 2. Ethical MRP to Generic Discount % ───────────────────────
# Per-unit comparison: ethical MRP/unit vs generic selling price/unit
ethical_mrp = ethical[["group", "month", "average_mrp_exc_tax", "total_qty", "total_sales"]].rename(
    columns={"average_mrp_exc_tax": "ethical_mrp_total", "total_qty": "ethical_qty", "total_sales": "ethical_sales"}
)
ethical_mrp["ethical_mrp_per_unit"] = ethical_mrp["ethical_mrp_total"] / ethical_mrp["ethical_qty"]

generic_data = generic[["group", "month", "total_sales", "total_qty"]].rename(
    columns={"total_sales": "generic_total_sales", "total_qty": "generic_qty"}
)
generic_data["generic_sp_per_unit"] = generic_data["generic_total_sales"] / generic_data["generic_qty"]

merged = pd.merge(ethical_mrp, generic_data, on=["group", "month"], how="inner")
# Filter out invalid rows (zero MRP or qty)
merged = merged[(merged["ethical_mrp_per_unit"] > 0) & (merged["generic_sp_per_unit"] > 0)]
merged["eth_to_gen_discount_pct"] = (
    (merged["ethical_mrp_per_unit"] - merged["generic_sp_per_unit"])
    / merged["ethical_mrp_per_unit"]
    * 100
)
merged["eth_to_gen_discount_pct"] = merged["eth_to_gen_discount_pct"].replace([np.inf, -np.inf], np.nan)

# ── Helper: weighted average ──────────────────────────────────
def weighted_avg(data, value_col, weight_col):
    d = data.dropna(subset=[value_col, weight_col])
    w = d[weight_col].values
    v = d[value_col].values
    total_w = w.sum()
    if total_w == 0 or np.isnan(total_w):
        return np.nan
    return float(np.nansum(v * w) / total_w)


# ── MoM Ethical Discount ──────────────────────────────────────
def compute_mom_ethical_discount(data, label_suffix=""):
    mom = data.groupby("month").apply(
        lambda x: pd.Series({
            f"weighted_avg_discount_pct{label_suffix}": weighted_avg(x, "ethical_discount_pct", "total_qty"),
            f"simple_avg_discount_pct{label_suffix}": x["ethical_discount_pct"].mean(),
            f"total_qty{label_suffix}": x["total_qty"].sum(),
            f"total_sales{label_suffix}": x["total_sales"].sum(),
            f"total_mrp_value{label_suffix}": (x["average_mrp_exc_tax"] * x["total_qty"]).sum() if len(x) > 0 else 0,
        })
    ).reset_index()
    mom["month"] = mom["month"].dt.strftime("%Y-%m")
    return mom


mom_eth_all = compute_mom_ethical_discount(ethical, "_all")
mom_eth_top = compute_mom_ethical_discount(ethical[ethical["group"].isin(top_groups)], "_top")
mom_ethical = pd.merge(mom_eth_all, mom_eth_top, on="month", how="outer").sort_values("month")

# ── MoM Ethical-to-Generic Discount ───────────────────────────
def compute_mom_eth_to_gen(data, label_suffix=""):
    mom = data.groupby("month").apply(
        lambda x: pd.Series({
            f"weighted_avg_discount_pct{label_suffix}": weighted_avg(x, "eth_to_gen_discount_pct", "generic_qty"),
            f"simple_avg_discount_pct{label_suffix}": x["eth_to_gen_discount_pct"].mean(),
            f"total_generic_qty{label_suffix}": x["generic_qty"].sum(),
            f"total_ethical_qty{label_suffix}": x["ethical_qty"].sum(),
        })
    ).reset_index()
    mom["month"] = mom["month"].dt.strftime("%Y-%m")
    return mom


mom_eg_all = compute_mom_eth_to_gen(merged, "_all")
mom_eg_top = compute_mom_eth_to_gen(merged[merged["group"].isin(top_groups)], "_top")
mom_eth_gen = pd.merge(mom_eg_all, mom_eg_top, on="month", how="outer").sort_values("month")

# ── YoY Ethical Discount ──────────────────────────────────────
ethical["year"] = ethical["month"].dt.year

def compute_yoy_ethical_discount(data, label_suffix=""):
    yoy = data.groupby("year").apply(
        lambda x: pd.Series({
            f"weighted_avg_discount_pct{label_suffix}": weighted_avg(x, "ethical_discount_pct", "total_qty"),
            f"simple_avg_discount_pct{label_suffix}": x["ethical_discount_pct"].mean(),
            f"total_qty{label_suffix}": x["total_qty"].sum(),
            f"total_sales{label_suffix}": x["total_sales"].sum(),
        })
    ).reset_index()
    return yoy


yoy_eth_all = compute_yoy_ethical_discount(ethical, "_all")
yoy_eth_top = compute_yoy_ethical_discount(ethical[ethical["group"].isin(top_groups)], "_top")
yoy_ethical = pd.merge(yoy_eth_all, yoy_eth_top, on="year", how="outer").sort_values("year")

# ── YoY Ethical-to-Generic Discount ───────────────────────────
merged["year"] = merged["month"].dt.year

def compute_yoy_eth_to_gen(data, label_suffix=""):
    yoy = data.groupby("year").apply(
        lambda x: pd.Series({
            f"weighted_avg_discount_pct{label_suffix}": weighted_avg(x, "eth_to_gen_discount_pct", "generic_qty"),
            f"simple_avg_discount_pct{label_suffix}": x["eth_to_gen_discount_pct"].mean(),
            f"total_generic_qty{label_suffix}": x["generic_qty"].sum(),
            f"total_ethical_qty{label_suffix}": x["ethical_qty"].sum(),
        })
    ).reset_index()
    return yoy


yoy_eg_all = compute_yoy_eth_to_gen(merged, "_all")
yoy_eg_top = compute_yoy_eth_to_gen(merged[merged["group"].isin(top_groups)], "_top")
yoy_eth_gen = pd.merge(yoy_eg_all, yoy_eg_top, on="year", how="outer").sort_values("year")

# ── Group Detail ──────────────────────────────────────────────
group_detail = group_vol[["group", "overall_qty", "cumulative_pct", "rank", "in_top_pct"]].copy()
group_detail.columns = ["Group", "Overall Qty", "Cumulative Volume %", "Rank", f"In Top {VOLUME_THRESHOLD}%"]

# ── Write Excel ───────────────────────────────────────────────
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    # Config sheet
    config_df = pd.DataFrame({
        "Parameter": ["Volume Threshold %"],
        "Value": [VOLUME_THRESHOLD],
        "Description": ["Groups contributing top X% of overall volume are included in 'Top' columns"]
    })
    config_df.to_excel(writer, sheet_name="Config", index=False)

    # Rename columns for readability
    mom_ethical_out = mom_ethical.rename(columns={
        "month": "Month",
        "weighted_avg_discount_pct_all": "Wtd Avg Discount % (All)",
        "simple_avg_discount_pct_all": "Simple Avg Discount % (All)",
        "total_qty_all": "Total Qty (All)",
        "total_sales_all": "Total Sales (All)",
        "total_mrp_value_all": "Total MRP Value (All)",
        "weighted_avg_discount_pct_top": f"Wtd Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "simple_avg_discount_pct_top": f"Simple Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "total_qty_top": f"Total Qty (Top {VOLUME_THRESHOLD}%)",
        "total_sales_top": f"Total Sales (Top {VOLUME_THRESHOLD}%)",
        "total_mrp_value_top": f"Total MRP Value (Top {VOLUME_THRESHOLD}%)",
    })
    mom_ethical_out.to_excel(writer, sheet_name="MoM - Ethical Discount", index=False)

    mom_eth_gen_out = mom_eth_gen.rename(columns={
        "month": "Month",
        "weighted_avg_discount_pct_all": "Wtd Avg Discount % (All)",
        "simple_avg_discount_pct_all": "Simple Avg Discount % (All)",
        "total_generic_qty_all": "Total Generic Qty (All)",
        "total_ethical_qty_all": "Total Ethical Qty (All)",
        "weighted_avg_discount_pct_top": f"Wtd Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "simple_avg_discount_pct_top": f"Simple Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "total_generic_qty_top": f"Total Generic Qty (Top {VOLUME_THRESHOLD}%)",
        "total_ethical_qty_top": f"Total Ethical Qty (Top {VOLUME_THRESHOLD}%)",
    })
    mom_eth_gen_out.to_excel(writer, sheet_name="MoM - Ethical to Generic", index=False)

    yoy_ethical_out = yoy_ethical.rename(columns={
        "year": "Year",
        "weighted_avg_discount_pct_all": "Wtd Avg Discount % (All)",
        "simple_avg_discount_pct_all": "Simple Avg Discount % (All)",
        "total_qty_all": "Total Qty (All)",
        "total_sales_all": "Total Sales (All)",
        "weighted_avg_discount_pct_top": f"Wtd Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "simple_avg_discount_pct_top": f"Simple Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "total_qty_top": f"Total Qty (Top {VOLUME_THRESHOLD}%)",
        "total_sales_top": f"Total Sales (Top {VOLUME_THRESHOLD}%)",
    })
    yoy_ethical_out.to_excel(writer, sheet_name="YoY - Ethical Discount", index=False)

    yoy_eth_gen_out = yoy_eth_gen.rename(columns={
        "year": "Year",
        "weighted_avg_discount_pct_all": "Wtd Avg Discount % (All)",
        "simple_avg_discount_pct_all": "Simple Avg Discount % (All)",
        "total_generic_qty_all": "Total Generic Qty (All)",
        "total_ethical_qty_all": "Total Ethical Qty (All)",
        "weighted_avg_discount_pct_top": f"Wtd Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "simple_avg_discount_pct_top": f"Simple Avg Discount % (Top {VOLUME_THRESHOLD}%)",
        "total_generic_qty_top": f"Total Generic Qty (Top {VOLUME_THRESHOLD}%)",
        "total_ethical_qty_top": f"Total Ethical Qty (Top {VOLUME_THRESHOLD}%)",
    })
    yoy_eth_gen_out.to_excel(writer, sheet_name="YoY - Ethical to Generic", index=False)

    group_detail.to_excel(writer, sheet_name="Group Detail", index=False)

# ── Format Excel ──────────────────────────────────────────────
wb = load_workbook(OUTPUT_FILE)

header_font = Font(bold=True, color="FFFFFF", size=11)
header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
header_alignment = Alignment(horizontal="center", wrap_text=True)
thin_border = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)

for sheet_name in wb.sheetnames:
    ws = wb[sheet_name]
    # Format headers
    for col in range(1, ws.max_column + 1):
        cell = ws.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border

    # Auto-width columns
    for col in range(1, ws.max_column + 1):
        max_len = 0
        col_letter = get_column_letter(col)
        for row in range(1, ws.max_row + 1):
            val = ws.cell(row=row, column=col).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws.column_dimensions[col_letter].width = min(max_len + 4, 30)

    # Format number cells
    for row in range(2, ws.max_row + 1):
        for col in range(1, ws.max_column + 1):
            cell = ws.cell(row=row, column=col)
            cell.border = thin_border
            header_val = ws.cell(row=1, column=col).value or ""
            if "%" in header_val and "Qty" not in header_val:
                cell.number_format = "0.00"
            elif any(k in header_val for k in ["Qty", "Sales", "MRP Value"]):
                cell.number_format = "#,##0"

# Highlight Config sheet
ws_config = wb["Config"]
ws_config["B2"].font = Font(bold=True, size=14, color="FF0000")
ws_config["B2"].fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
ws_config["A4"] = "Instructions:"
ws_config["A5"] = "Change the Volume Threshold % value above and re-run the script:"
ws_config["A6"] = f'python mrp_analysis.py <threshold>'
ws_config["A7"] = f'Example: python mrp_analysis.py 70'
ws_config["A4"].font = Font(bold=True)

wb.save(OUTPUT_FILE)
print(f"Analysis complete! Output saved to: {OUTPUT_FILE}")
print(f"Volume threshold used: {VOLUME_THRESHOLD}%")
print(f"Total groups: {len(group_vol)}")
print(f"Groups in top {VOLUME_THRESHOLD}%: {len(top_groups)}")
print(f"Sheets: {wb.sheetnames}")
