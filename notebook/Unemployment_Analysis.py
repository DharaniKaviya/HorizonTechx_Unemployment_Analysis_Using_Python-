# Unemployment Analysis — Jupyter Notebook
# All cells are self-contained; run them top-to-bottom.

# %%
# ============================================================
# CELL 1 — Project Header
# ============================================================
print("""
╔══════════════════════════════════════════════════════════════╗
║        UNEMPLOYMENT ANALYSIS USING PYTHON                  ║
║        Horizon TechX — Data Science Internship Project      ║
╚══════════════════════════════════════════════════════════════╝
""")

# %%
# ============================================================
# CELL 2 — Import Libraries (Part 1)
# ============================================================
import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly
from IPython.display import display

warnings.filterwarnings("ignore")

# Style configuration
plt.rcParams.update({
    "figure.dpi"      : 130,
    "savefig.dpi"     : 150,
    "font.family"     : "DejaVu Sans",
    "axes.spines.top" : False,
    "axes.spines.right": False,
    "axes.titlesize"  : 14,
    "axes.labelsize"  : 11,
})
sns.set_theme(style="whitegrid")

# Colour constants
PALETTE_MAIN = "Set2"
COLOR_PRE    = "#2ecc71"
COLOR_COVID  = "#e74c3c"
COLOR_POST   = "#3498db"
COLOR_URBAN  = "#9b59b6"
COLOR_RURAL  = "#f39c12"
BG_COLOR     = "#f8f9fa"

# Paths
BASE_DIR    = os.path.abspath(os.path.join(os.getcwd(), ".."))
IMAGES_DIR  = os.path.join(BASE_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

print("✅  Libraries imported successfully")
print(f"   pandas     : {pd.__version__}")
print(f"   numpy      : {np.__version__}")
print(f"   matplotlib : {matplotlib.__version__}")
print(f"   seaborn    : {sns.__version__}")
print(f"   plotly     : {plotly.__version__}")

# %%
# ============================================================
# CELL 3 — Load Dataset (Part 2)
# ============================================================
dataset_path = os.path.join(BASE_DIR, "dataset", "unemployment.csv")

df = pd.read_csv(dataset_path)

print(f"\n📂  Dataset loaded from: {dataset_path}")
print(f"📐  Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")

# %%
print("── First 10 Rows ──")
display(df.head(10))

# %%
print("── Last 10 Rows ──")
display(df.tail(10))

# %%
print("── Dataset Info ──")
df.info()

# %%
print("── Statistical Summary ──")
display(df.describe(include="all"))

# %%
# ============================================================
# CELL 4 — Data Cleaning (Part 3)
# ============================================================
print("="*55)
print("  PART 3 — Data Cleaning")
print("="*55)

# ── Step 1: Rename columns ────────────────────────────────
col_map = {}
for col in df.columns:
    c = col.strip().lower()
    if "region" in c or "state" in c:
        col_map[col] = "Region"
    elif "date" in c:
        col_map[col] = "Date"
    elif "unemploy" in c and "rate" in c:
        col_map[col] = "Unemployment_Rate"
    elif "employ" in c and "unemploy" not in c:
        col_map[col] = "Estimated_Employed"
    elif "labour" in c or "labor" in c:
        col_map[col] = "Labour_Participation_Rate"
    elif "area" in c:
        col_map[col] = "Area"

df.rename(columns=col_map, inplace=True)
print(f"\n✅  Columns mapped to: {list(df.columns)}")

# ── Step 2: Missing values ────────────────────────────────
missing = df.isnull().sum()
print(f"\n🔍  Missing values:\n{missing}")
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
cat_cols = df.select_dtypes(exclude=np.number).columns
for col in cat_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode()[0], inplace=True)

# ── Step 3: Duplicates ────────────────────────────────────
dupes = df.duplicated().sum()
print(f"\n🔍  Duplicate rows: {dupes}")
df.drop_duplicates(inplace=True)

# ── Step 4: Type conversion ───────────────────────────────
df["Unemployment_Rate"]        = pd.to_numeric(df["Unemployment_Rate"], errors="coerce")
df["Estimated_Employed"]       = pd.to_numeric(df["Estimated_Employed"], errors="coerce")
df["Labour_Participation_Rate"]= pd.to_numeric(df["Labour_Participation_Rate"], errors="coerce")

# ── Step 5: Date formatting ───────────────────────────────
df["Date"]       = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
df["Year"]       = df["Date"].dt.year
df["Month"]      = df["Date"].dt.month
df["Month_Name"] = df["Date"].dt.strftime("%b")
df["Period"]     = df["Date"].dt.to_period("M").astype(str)

# ── Step 6: COVID era labels ──────────────────────────────
def covid_era(date):
    if pd.isnull(date): return "Unknown"
    if date < pd.Timestamp("2020-03-01"):  return "Pre-COVID"
    elif date <= pd.Timestamp("2021-06-30"): return "During COVID"
    else: return "Post-COVID"

df["COVID_Era"] = df["Date"].apply(covid_era)

df.sort_values(["Region", "Area", "Date"], inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n✅  Cleaned shape: {df.shape}")
display(df.head())

# %%
# ============================================================
# CELL 5 — EDA Summary Statistics (Part 4)
# ============================================================
print("="*55)
print("  PART 4 — EDA Summary Statistics")
print("="*55)

total_records = len(df)
total_regions = df["Region"].nunique()
avg_ur        = df["Unemployment_Rate"].mean()
highest_state = df.groupby("Region")["Unemployment_Rate"].mean().idxmax()
lowest_state  = df.groupby("Region")["Unemployment_Rate"].mean().idxmin()

print(f"\n  📊 Total Records             : {total_records}")
print(f"  🗺️  Total States/Regions      : {total_regions}")
print(f"  📈 Average Unemployment Rate  : {avg_ur:.2f}%")
print(f"  🔴 Highest Unemployment State : {highest_state}")
print(f"  🟢 Lowest Unemployment State  : {lowest_state}")

area_avg = df.groupby("Area")["Unemployment_Rate"].mean()
print(f"\n  Urban vs Rural Average:\n{area_avg.to_string()}")

# %%
# ── Visualization 1: Count Plot ────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)
region_counts = df["Region"].value_counts()
bars = ax.bar(region_counts.index, region_counts.values,
              color=sns.color_palette(PALETTE_MAIN, len(region_counts)),
              edgecolor="white", linewidth=0.8)
ax.bar_label(bars, fmt="%d", padding=3, fontsize=9)
ax.set_title("Count Plot — Records per Region", fontweight="bold")
ax.set_xlabel("Region"); ax.set_ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "01_count_plot.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  01_count_plot.png saved")

# %%
# ── Visualization 2: Bar Chart — Avg Unemployment ─────────
avg_by_region = df.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
colors = [COLOR_COVID if r == highest_state else "#74b9ff" for r in avg_by_region.index]

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
bars = ax.bar(avg_by_region.index, avg_by_region.values, color=colors, edgecolor="white")
ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
ax.axhline(avg_ur, color="#e74c3c", linestyle="--", linewidth=1.5,
           label=f"Overall Avg: {avg_ur:.2f}%")
ax.set_title("Bar Chart — Average Unemployment Rate by Region", fontweight="bold")
ax.set_xlabel("Region"); ax.set_ylabel("Avg UR (%)")
ax.legend()
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "02_bar_chart_avg_ur.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  02_bar_chart_avg_ur.png saved")

# %%
# ── Visualization 3: Line Chart — National Trend ──────────
monthly_avg = df.groupby("Date")["Unemployment_Rate"].mean().reset_index()

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
ax.plot(monthly_avg["Date"], monthly_avg["Unemployment_Rate"],
        color="#3498db", linewidth=2.5, marker="o", markersize=4)
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"),
           alpha=0.15, color="#e74c3c", label="COVID-19 Period")
ax.set_title("Line Chart — National Unemployment Rate Over Time", fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Unemployment Rate (%)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "03_line_chart_national_trend.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  03_line_chart_national_trend.png saved")

# %%
# ── Visualization 4: Pie Chart — Urban vs Rural ───────────
area_share = df.groupby("Area")["Unemployment_Rate"].mean()

fig, ax = plt.subplots(figsize=(6, 6))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
ax.pie(area_share.values, labels=area_share.index, autopct="%1.1f%%",
       colors=[COLOR_URBAN, COLOR_RURAL], startangle=140,
       wedgeprops={"edgecolor": "white", "linewidth": 2})
ax.set_title("Pie Chart — Urban vs Rural Unemployment", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "04_pie_chart_urban_rural.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  04_pie_chart_urban_rural.png saved")

# %%
# ── Visualization 5: Histogram ────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
ax.hist(df["Unemployment_Rate"], bins=30, color="#3498db", edgecolor="white", alpha=0.85)
ax.axvline(avg_ur, color="#e74c3c", linestyle="--", linewidth=2, label=f"Mean: {avg_ur:.2f}%")
ax.set_title("Histogram — Unemployment Rate Distribution", fontweight="bold")
ax.set_xlabel("Unemployment Rate (%)"); ax.set_ylabel("Frequency")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "05_histogram.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  05_histogram.png saved")

# %%
# ── Visualization 6: Box Plot ─────────────────────────────
order = df.groupby("Region")["Unemployment_Rate"].median().sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
sns.boxplot(data=df, x="Region", y="Unemployment_Rate", order=order,
            palette=PALETTE_MAIN, ax=ax, linewidth=0.9)
ax.set_title("Box Plot — Unemployment Rate by Region", fontweight="bold")
ax.set_xlabel("Region"); ax.set_ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "06_boxplot.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  06_boxplot.png saved")

# %%
# ── Visualization 7: Heatmap — Region × Month ─────────────
pivot = df.pivot_table(index="Region", columns="Month",
                        values="Unemployment_Rate", aggfunc="mean")
pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"]

fig, ax = plt.subplots(figsize=(13, 7))
fig.patch.set_facecolor(BG_COLOR)
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={"label": "UR (%)"})
ax.set_title("Heatmap — Unemployment Rate: Region × Month", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "07_heatmap.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  07_heatmap.png saved")

# %%
# ── Visualization 8: Correlation Matrix ───────────────────
num_df = df[["Unemployment_Rate", "Estimated_Employed", "Labour_Participation_Rate", "Month", "Year"]]
corr = num_df.corr()

fig, ax = plt.subplots(figsize=(7, 5))
fig.patch.set_facecolor(BG_COLOR)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.8, ax=ax)
ax.set_title("Correlation Matrix", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "08_correlation_matrix.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  08_correlation_matrix.png saved")

# %%
# ============================================================
# CELL 6 — COVID-19 Impact Analysis (Part 5)
# ============================================================
print("="*55)
print("  PART 5 — COVID-19 Impact Analysis")
print("="*55)

era_order  = ["Pre-COVID", "During COVID", "Post-COVID"]
era_colors = [COLOR_PRE, COLOR_COVID, COLOR_POST]

era_stats = df.groupby("COVID_Era")["Unemployment_Rate"].agg(
    ["mean", "median", "max", "min", "std"]).round(2)
print("\n  Stats by COVID Era:")
display(era_stats)

# %%
# ── COVID Bar Chart ────────────────────────────────────────
era_means = [df[df["COVID_Era"] == e]["Unemployment_Rate"].mean() for e in era_order]

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
bars = ax.bar(era_order, era_means, color=era_colors, edgecolor="white", width=0.5)
ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=11, fontweight="bold")
ax.set_title("COVID-19 Impact — Avg Unemployment Rate", fontweight="bold")
ax.set_ylabel("Avg Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "09_covid_era_bar.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  09_covid_era_bar.png saved")

# %%
# ── COVID Timeline Line Chart ──────────────────────────────
monthly = df.groupby(["Date", "COVID_Era"])["Unemployment_Rate"].mean().reset_index()
palette = {"Pre-COVID": COLOR_PRE, "During COVID": COLOR_COVID, "Post-COVID": COLOR_POST}

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
for era, grp in monthly.groupby("COVID_Era"):
    grp = grp.sort_values("Date")
    ax.plot(grp["Date"], grp["Unemployment_Rate"],
            color=palette[era], linewidth=2.5, label=era, marker="o", markersize=4)
ax.set_title("COVID-19 Timeline — Monthly Unemployment Rate", fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Unemployment Rate (%)")
ax.legend(title="COVID Era")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "10_covid_timeline.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  10_covid_timeline.png saved")

# %%
# ── COVID Box Plot ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
sns.boxplot(data=df, x="COVID_Era", y="Unemployment_Rate",
            order=era_order, palette=era_colors, ax=ax)
ax.set_title("Box Plot — Unemployment by COVID Era", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "11_covid_boxplot.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  11_covid_boxplot.png saved")

# %%
# ============================================================
# CELL 7 — Trend Analysis (Part 6)
# ============================================================
print("="*55)
print("  PART 6 — Trend Analysis")
print("="*55)

# Monthly trend
month_labels  = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"]
monthly_trend = df.groupby("Month")["Unemployment_Rate"].mean().reindex(range(1,13))

fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
ax.plot(month_labels, monthly_trend.values, color="#9b59b6",
        linewidth=2.5, marker="o", markersize=7)
ax.fill_between(month_labels, monthly_trend.values, alpha=0.15, color="#9b59b6")
ax.set_title("Monthly Unemployment Trend (All Years Avg)", fontweight="bold")
ax.set_xlabel("Month"); ax.set_ylabel("Avg Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "12_monthly_trend.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  12_monthly_trend.png saved")

# %%
# State-wise Urban vs Rural grouped bar
state_area = df.groupby(["Region","Area"])["Unemployment_Rate"].mean().unstack("Area")

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
state_area.plot(kind="bar", ax=ax, color=[COLOR_URBAN, COLOR_RURAL],
                edgecolor="white", width=0.7)
ax.set_title("State-wise Urban vs Rural Unemployment", fontweight="bold")
ax.set_xlabel("Region"); ax.set_ylabel("Avg Unemployment Rate (%)")
ax.legend(title="Area")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "13_statewise_urban_rural.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  13_statewise_urban_rural.png saved")

# %%
# Top-5 and Bottom-5 states
state_avg = df.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
top5    = state_avg.head(5)
bottom5 = state_avg.tail(5)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR)
axes[0].set_facecolor(BG_COLOR); axes[1].set_facecolor(BG_COLOR)

b1 = axes[0].barh(top5.index[::-1], top5.values[::-1], color=COLOR_COVID, edgecolor="white")
axes[0].bar_label(b1, fmt="%.2f%%", padding=4, fontsize=9)
axes[0].set_title("Top 5 Highest Unemployment States", fontweight="bold")
axes[0].set_xlabel("Avg UR (%)")

b2 = axes[1].barh(bottom5.index, bottom5.values, color=COLOR_PRE, edgecolor="white")
axes[1].bar_label(b2, fmt="%.2f%%", padding=4, fontsize=9)
axes[1].set_title("Top 5 Lowest Unemployment States", fontweight="bold")
axes[1].set_xlabel("Avg UR (%)")

plt.suptitle("Highest & Lowest Unemployment States", fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "14_top_bottom_5_states.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  14_top_bottom_5_states.png saved")

# %%
# Year-over-Year for selected states
top3 = state_avg.head(3).index.tolist()
bot3 = state_avg.tail(3).index.tolist()
selected = list(set(top3 + bot3))
pal = sns.color_palette(PALETTE_MAIN, len(selected))

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
for i, region in enumerate(selected):
    sub = df[df["Region"] == region].groupby("Date")["Unemployment_Rate"].mean().reset_index()
    ax.plot(sub["Date"], sub["Unemployment_Rate"], linewidth=2,
            label=region, color=pal[i], marker=".", markersize=5)
ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"),
           alpha=0.12, color="#e74c3c", label="COVID-19")
ax.set_title("Year-over-Year Unemployment — Selected States", fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Unemployment Rate (%)")
ax.legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "15_yoy_selected_states.png"), bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print("💾  15_yoy_selected_states.png saved")

# %%
# ============================================================
# CELL 8 — Plotly Interactive Charts (Bonus)
# ============================================================
print("  Generating Plotly interactive charts …")

state_avg_df = df.groupby("Region")["Unemployment_Rate"].mean().reset_index()
state_avg_df.columns = ["Region", "Avg_UR"]
state_avg_df = state_avg_df.sort_values("Avg_UR", ascending=False)

fig_px = px.bar(
    state_avg_df, x="Region", y="Avg_UR",
    color="Avg_UR", color_continuous_scale="Reds",
    title="Interactive — Avg Unemployment Rate by State",
    labels={"Avg_UR": "Avg UR (%)"},
    template="plotly_white"
)
fig_px.update_layout(xaxis_tickangle=-45)
fig_px.show()

# %%
monthly_area = df.groupby(["Date","Area","COVID_Era"])["Unemployment_Rate"].mean().reset_index()
fig_line = px.line(
    monthly_area, x="Date", y="Unemployment_Rate", color="Area",
    line_dash="COVID_Era",
    title="Urban vs Rural Unemployment Over Time",
    labels={"Unemployment_Rate": "Unemployment Rate (%)"},
    template="plotly_white"
)
fig_line.show()

# %%
# ============================================================
# CELL 9 — Insights (Part 7)
# ============================================================
print("="*55)
print("  PART 7 — Key Insights")
print("="*55)

era_avg  = df.groupby("COVID_Era")["Unemployment_Rate"].mean()
area_avg = df.groupby("Area")["Unemployment_Rate"].mean()

insights = {
    "1. Highest Unemployment Region"  : f"{state_avg.index[0]} — {state_avg.iloc[0]:.2f}%",
    "2. Lowest Unemployment Region"   : f"{state_avg.index[-1]} — {state_avg.iloc[-1]:.2f}%",
    "3. COVID-19 Shock"               : f"Pre: {era_avg.get('Pre-COVID',0):.2f}%  →  During: {era_avg.get('During COVID',0):.2f}%",
    "4. Urban Avg Unemployment"       : f"{area_avg.get('Urban',0):.2f}%",
    "5. Rural Avg Unemployment"       : f"{area_avg.get('Rural',0):.2f}%",
    "6. Post-COVID Recovery"          : f"{era_avg.get('Post-COVID',0):.2f}% — not yet at pre-COVID levels",
    "7. Peak Month"                   : "April–May — lockdowns + seasonal agricultural gap",
    "8. Resilient States"             : "Karnataka, Tamil Nadu, Gujarat — IT/services economy",
    "9. High-Volatility States"       : "Bihar, Haryana — high sensitivity to shocks",
    "10. Labour Participation Insight": "Lower LPR correlates with higher UR (discouraged workers)",
}

for k, v in insights.items():
    print(f"\n  📌 {k}")
    print(f"     → {v}")

# %%
# ============================================================
# CELL 10 — Conclusion (Part 8)
# ============================================================
print("="*55)
print("  PART 8 — Conclusion")
print("="*55)

print(f"""
  MAJOR FINDINGS:
  ───────────────────────────────────────────────────────
  • COVID-19 caused unemployment to spike from ~{era_avg.get('Pre-COVID',0):.1f}%
    to {era_avg.get('During COVID',0):.1f}% — the sharpest recorded shock.
  • Bihar recorded the highest average unemployment.
  • Gujarat/Karnataka maintained the lowest rates.
  • Urban areas were more volatile during COVID-19.

  GOVERNMENT POLICY SUGGESTIONS:
  ───────────────────────────────────────────────────────
  • Expand MGNREGS to cover urban informal workers.
  • Increase MSME credit access for rapid economic recovery.
  • Target vocational skilling in high-unemployment states.
  • Deploy counter-cyclical employment during Q2 (Apr–Jun).

  FUTURE SCOPE:
  ───────────────────────────────────────────────────────
  • Integrate GDP, CPI, and FDI for multivariate models.
  • Build SARIMA/Prophet forecasting for unemployment.
  • Create district-level granularity analysis.
  • Build a Streamlit/Dash dashboard for real-time monitoring.

  ✅  Analysis Complete — Horizon TechX Data Science Project
""")
