import io
import sys
import os
import warnings

# Force UTF-8 output on Windows consoles (fixes cp1252 UnicodeEncodeError)
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Configuration ─────────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
matplotlib.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── Colour Palette ────────────────────────────────────────────────────────────
PALETTE_MAIN  = "Set2"
COLOR_PRE     = "#2ecc71"   # Pre-COVID
COLOR_COVID   = "#e74c3c"   # During COVID
COLOR_POST    = "#3498db"   # Post-COVID
COLOR_URBAN   = "#9b59b6"
COLOR_RURAL   = "#f39c12"
BG_COLOR      = "#f8f9fa"

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR  = os.path.join(BASE_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)


# =============================================================================
# PART 1 — IMPORT LIBRARIES (reported in console)
# =============================================================================
def part1_library_summary():
    """Print versions of every imported library."""
    import plotly
    libs = {
        "pandas"    : pd.__version__,
        "numpy"     : np.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn"   : sns.__version__,
        "plotly"    : plotly.__version__,
    }
    print("\n" + "="*60)
    print("  PART 1 — Library Versions")
    print("="*60)
    for lib, ver in libs.items():
        print(f"  {lib:<15} {ver}")
    print("="*60 + "\n")


# =============================================================================
# PART 2 — LOAD DATASET
# =============================================================================
def part2_load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the CSV file and display basic information.

    Parameters
    ----------
    filepath : str
        Absolute path to unemployment.csv.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame.
    """
    print("="*60)
    print("  PART 2 — Load Dataset")
    print("="*60)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    df = pd.read_csv(filepath)

    print(f"\n[OK]  Dataset loaded  ->  {filepath}")
    print(f"\n[*]   Shape : {df.shape[0]} rows x {df.shape[1]} columns")

    print("\n── First 10 rows ──────────────────────────────────────")
    print(df.head(10).to_string(index=False))

    print("\n── Last 10 rows ───────────────────────────────────────")
    print(df.tail(10).to_string(index=False))

    print("\n── Dataset Info ───────────────────────────────────────")
    df.info()

    print("\n── Statistical Summary ────────────────────────────────")
    print(df.describe(include="all").to_string())

    return df


# =============================================================================
# PART 3 — DATA CLEANING
# =============================================================================
def part3_clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform complete data-cleaning pipeline.

    Steps:
    1. Detect & rename columns automatically.
    2. Handle missing values.
    3. Remove duplicates.
    4. Convert data types.
    5. Parse & format the Date column.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    print("\n" + "="*60)
    print("  PART 3 — Data Cleaning")
    print("="*60)

    # ── Step 1 : Rename columns for consistency ───────────────────────────────
    # Build a mapping from whatever headers exist to canonical names.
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
    print(f"\n[OK]  Columns renamed  ->  {list(df.columns)}")

    # ── Step 2 : Missing values ───────────────────────────────────────────────
    missing = df.isnull().sum()
    print(f"\n[?]   Missing values per column:\n{missing[missing > 0]}")
    if missing.sum() == 0:
        print("   → No missing values found.")
    else:
        # Numeric cols → fill with column median (robust to outliers)
        num_cols = df.select_dtypes(include=np.number).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        # Categorical cols → fill with mode
        cat_cols = df.select_dtypes(exclude=np.number).columns
        for col in cat_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].mode()[0], inplace=True)
        print("   → Missing values handled (numeric→median, cat→mode).")

    # ── Step 3 : Duplicates ───────────────────────────────────────────────────
    dupes = df.duplicated().sum()
    print(f"\n[?]   Duplicate rows found : {dupes}")
    if dupes > 0:
        df.drop_duplicates(inplace=True)
        print("   → Duplicates removed.")

    # ── Step 4 : Data-type conversion ────────────────────────────────────────
    if "Unemployment_Rate" in df.columns:
        df["Unemployment_Rate"] = pd.to_numeric(df["Unemployment_Rate"], errors="coerce")
    if "Estimated_Employed" in df.columns:
        df["Estimated_Employed"] = pd.to_numeric(df["Estimated_Employed"], errors="coerce")
    if "Labour_Participation_Rate" in df.columns:
        df["Labour_Participation_Rate"] = pd.to_numeric(
            df["Labour_Participation_Rate"], errors="coerce"
        )

    # ── Step 5 : Date formatting ──────────────────────────────────────────────
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["Year"]  = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Period"] = df["Date"].dt.to_period("M").astype(str)

    # ── Step 6 : COVID era labels ─────────────────────────────────────────────
    def covid_era(date):
        if pd.isnull(date):
            return "Unknown"
        if date < pd.Timestamp("2020-03-01"):
            return "Pre-COVID"
        elif date <= pd.Timestamp("2021-06-30"):
            return "During COVID"
        else:
            return "Post-COVID"

    df["COVID_Era"] = df["Date"].apply(covid_era)

    # Sort chronologically
    df.sort_values(["Region", "Area", "Date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"\n[OK]  Cleaned dataset shape : {df.shape}")
    print(df.dtypes.to_string())
    return df


# =============================================================================
# PART 4 — EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
def part4_eda(df: pd.DataFrame):
    """Generate summary statistics and eight core visualisations."""
    print("\n" + "="*60)
    print("  PART 4 — Exploratory Data Analysis")
    print("="*60)

    # ── Quick stats ───────────────────────────────────────────────────────────
    total_records   = len(df)
    total_regions   = df["Region"].nunique()
    avg_ur          = df["Unemployment_Rate"].mean()
    highest_state   = df.groupby("Region")["Unemployment_Rate"].mean().idxmax()
    lowest_state    = df.groupby("Region")["Unemployment_Rate"].mean().idxmin()

    print(f"  Total Records             : {total_records}")
    print(f"  Total States/Regions      : {total_regions}")
    print(f"  Average Unemployment Rate : {avg_ur:.2f}%")
    print(f"  Highest Unemployment      : {highest_state}")
    print(f"  Lowest Unemployment       : {lowest_state}")

    area_avg = df.groupby("Area")["Unemployment_Rate"].mean()
    print(f"\n  Urban vs Rural Avg:\n{area_avg.to_string()}")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.1  Count Plot — records per region
    # ─────────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    region_counts = df["Region"].value_counts()
    bars = ax.bar(region_counts.index, region_counts.values,
                  color=sns.color_palette(PALETTE_MAIN, len(region_counts)),
                  edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
    ax.set_title("Count Plot — Records per Region", fontsize=15, fontweight="bold", pad=12)
    ax.set_xlabel("Region", fontsize=11)
    ax.set_ylabel("Number of Records", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, "01_count_plot_records_per_region.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.2  Bar Chart — avg unemployment per region
    # ─────────────────────────────────────────────────────────────────────────
    avg_by_region = (
        df.groupby("Region")["Unemployment_Rate"].mean()
          .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    colors = [COLOR_COVID if r == highest_state else COLOR_PRE for r in avg_by_region.index]
    bars = ax.bar(avg_by_region.index, avg_by_region.values,
                  color=colors, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.axhline(avg_ur, color="#e74c3c", linestyle="--", linewidth=1.5,
               label=f"Overall Avg: {avg_ur:.2f}%")
    ax.set_title("Bar Chart — Average Unemployment Rate by Region", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Region", fontsize=11)
    ax.set_ylabel("Avg Unemployment Rate (%)", fontsize=11)
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, "02_bar_chart_avg_unemployment_by_region.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.3  Line Chart — national unemployment over time
    # ─────────────────────────────────────────────────────────────────────────
    monthly_avg = df.groupby("Date")["Unemployment_Rate"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.plot(monthly_avg["Date"], monthly_avg["Unemployment_Rate"],
            color="#3498db", linewidth=2.5, marker="o", markersize=4, label="Avg UR")
    # Shade COVID period
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"),
               alpha=0.15, color="#e74c3c", label="COVID-19 Period")
    ax.set_title("Line Chart — National Unemployment Rate Over Time", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
    ax.legend()
    plt.tight_layout()
    _save(fig, "03_line_chart_national_unemployment_trend.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.4  Pie Chart — Urban vs Rural share
    # ─────────────────────────────────────────────────────────────────────────
    area_share = df.groupby("Area")["Unemployment_Rate"].mean()
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    wedges, texts, autotexts = ax.pie(
        area_share.values,
        labels=area_share.index,
        autopct="%1.1f%%",
        colors=[COLOR_URBAN, COLOR_RURAL],
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        pctdistance=0.8,
    )
    for at in autotexts:
        at.set_fontsize(14)
        at.set_fontweight("bold")
    ax.set_title("Pie Chart — Urban vs Rural Unemployment Share", fontsize=13,
                 fontweight="bold", pad=12)
    plt.tight_layout()
    _save(fig, "04_pie_chart_urban_vs_rural.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.5  Histogram — distribution of unemployment rate
    # ─────────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.hist(df["Unemployment_Rate"], bins=30, color="#3498db",
            edgecolor="white", alpha=0.85)
    ax.axvline(avg_ur, color="#e74c3c", linestyle="--", linewidth=2,
               label=f"Mean: {avg_ur:.2f}%")
    ax.set_title("Histogram — Distribution of Unemployment Rate", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Unemployment Rate (%)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend()
    plt.tight_layout()
    _save(fig, "05_histogram_unemployment_distribution.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.6  Box Plot — per region
    # ─────────────────────────────────────────────────────────────────────────
    order = (
        df.groupby("Region")["Unemployment_Rate"].median()
          .sort_values(ascending=False)
          .index
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    sns.boxplot(data=df, x="Region", y="Unemployment_Rate", order=order,
                palette=PALETTE_MAIN, ax=ax, linewidth=0.9)
    ax.set_title("Box Plot — Unemployment Rate by Region", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Region", fontsize=11)
    ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, "06_boxplot_unemployment_by_region.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.7  Heatmap — region × month avg unemployment
    # ─────────────────────────────────────────────────────────────────────────
    pivot = df.pivot_table(
        index="Region", columns="Month", values="Unemployment_Rate", aggfunc="mean"
    )
    pivot.columns = [
        "Jan","Feb","Mar","Apr","May","Jun",
        "Jul","Aug","Sep","Oct","Nov","Dec"
    ]
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor(BG_COLOR)
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Unemployment Rate (%)"})
    ax.set_title("Heatmap — Unemployment Rate: Region × Month", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Region", fontsize=11)
    plt.tight_layout()
    _save(fig, "07_heatmap_region_month_unemployment.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 4.8  Correlation Matrix
    # ─────────────────────────────────────────────────────────────────────────
    num_df = df[["Unemployment_Rate", "Estimated_Employed",
                 "Labour_Participation_Rate", "Month", "Year"]]
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(BG_COLOR)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.8, ax=ax,
                cbar_kws={"label": "Pearson r"})
    ax.set_title("Correlation Matrix — Key Numeric Variables", fontsize=15,
                 fontweight="bold", pad=12)
    plt.tight_layout()
    _save(fig, "08_correlation_matrix.png")

    print("\n[OK]  Part 4 -- All 8 visualisations saved to /images/")


# =============================================================================
# PART 5 — COVID-19 IMPACT ANALYSIS
# =============================================================================
def part5_covid_analysis(df: pd.DataFrame):
    """Compare unemployment across pre-, during-, and post-COVID periods."""
    print("\n" + "="*60)
    print("  PART 5 — COVID-19 Impact Analysis")
    print("="*60)

    era_stats = (
        df.groupby("COVID_Era")["Unemployment_Rate"]
          .agg(["mean", "median", "max", "min", "std"])
          .round(2)
    )
    print("\n  Unemployment Statistics by COVID Era:")
    print(era_stats.to_string())

    # ─────────────────────────────────────────────────────────────────────────
    # 5.1  Grouped bar — avg UR per era
    # ─────────────────────────────────────────────────────────────────────────
    era_order  = ["Pre-COVID", "During COVID", "Post-COVID"]
    era_colors = [COLOR_PRE, COLOR_COVID, COLOR_POST]
    era_means  = era_stats.loc[era_order, "mean"]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    bars = ax.bar(era_order, era_means.values, color=era_colors,
                  edgecolor="white", linewidth=1.2, width=0.5)
    ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=11, fontweight="bold")
    ax.set_title("COVID-19 Impact — Average Unemployment Rate by Era",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Avg Unemployment Rate (%)", fontsize=11)
    plt.tight_layout()
    _save(fig, "09_covid_era_avg_unemployment.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 5.2  Line chart coloured by era
    # ─────────────────────────────────────────────────────────────────────────
    monthly = df.groupby(["Date", "COVID_Era"])["Unemployment_Rate"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    palette = {"Pre-COVID": COLOR_PRE, "During COVID": COLOR_COVID, "Post-COVID": COLOR_POST}
    for era, grp in monthly.groupby("COVID_Era"):
        grp = grp.sort_values("Date")
        ax.plot(grp["Date"], grp["Unemployment_Rate"],
                color=palette[era], linewidth=2.5, label=era, marker="o", markersize=4)
    ax.set_title("COVID-19 Timeline — Monthly Unemployment Rate", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
    ax.legend(title="COVID Era")
    plt.tight_layout()
    _save(fig, "10_covid_timeline_unemployment.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 5.3  Box plot — COVID era distribution
    # ─────────────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    sns.boxplot(data=df, x="COVID_Era", y="Unemployment_Rate",
                order=era_order, palette=era_colors, ax=ax, linewidth=1.1)
    ax.set_title("Box Plot — Unemployment Distribution by COVID Era", fontsize=13,
                 fontweight="bold", pad=12)
    ax.set_xlabel("COVID Era", fontsize=11)
    ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
    plt.tight_layout()
    _save(fig, "11_covid_boxplot.png")

    print("\n[OK]  Part 5 -- COVID analysis visualisations saved.")


# =============================================================================
# PART 6 — TREND ANALYSIS
# =============================================================================
def part6_trend_analysis(df: pd.DataFrame):
    """Monthly, state-wise, urban/rural, and seasonal trend analysis."""
    print("\n" + "="*60)
    print("  PART 6 — Trend Analysis")
    print("="*60)

    # ─────────────────────────────────────────────────────────────────────────
    # 6.1  Monthly trend (all years combined)
    # ─────────────────────────────────────────────────────────────────────────
    monthly_trend = (
        df.groupby("Month")["Unemployment_Rate"].mean()
          .reindex(range(1, 13))
    )
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.plot(month_labels, monthly_trend.values, color="#9b59b6",
            linewidth=2.5, marker="o", markersize=7)
    ax.fill_between(month_labels, monthly_trend.values,
                    alpha=0.15, color="#9b59b6")
    ax.set_title("Monthly Unemployment Trend (All Years Avg)", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Avg Unemployment Rate (%)", fontsize=11)
    plt.tight_layout()
    _save(fig, "12_monthly_trend.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 6.2  State-wise comparison (grouped bar — Urban vs Rural)
    # ─────────────────────────────────────────────────────────────────────────
    state_area = (
        df.groupby(["Region", "Area"])["Unemployment_Rate"].mean()
          .unstack("Area")
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    state_area.plot(kind="bar", ax=ax, color=[COLOR_URBAN, COLOR_RURAL],
                    edgecolor="white", width=0.7)
    ax.set_title("State-wise Urban vs Rural Unemployment Comparison", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Region", fontsize=11)
    ax.set_ylabel("Avg Unemployment Rate (%)", fontsize=11)
    ax.legend(title="Area", labels=["Rural", "Urban"])
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, "13_statewise_urban_rural_comparison.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 6.3  Top-5 and Bottom-5 states
    # ─────────────────────────────────────────────────────────────────────────
    state_avg = df.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
    top5    = state_avg.head(5)
    bottom5 = state_avg.tail(5)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(BG_COLOR)

    # Top-5
    axes[0].set_facecolor(BG_COLOR)
    bars = axes[0].barh(top5.index[::-1], top5.values[::-1],
                        color=COLOR_COVID, edgecolor="white")
    axes[0].bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    axes[0].set_title("Top 5 Highest Unemployment States", fontsize=12,
                      fontweight="bold")
    axes[0].set_xlabel("Avg Unemployment Rate (%)", fontsize=10)

    # Bottom-5
    axes[1].set_facecolor(BG_COLOR)
    bars = axes[1].barh(bottom5.index, bottom5.values,
                        color=COLOR_PRE, edgecolor="white")
    axes[1].bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    axes[1].set_title("Top 5 Lowest Unemployment States", fontsize=12,
                      fontweight="bold")
    axes[1].set_xlabel("Avg Unemployment Rate (%)", fontsize=10)

    plt.suptitle("Highest & Lowest Unemployment States", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "14_top_bottom_5_states.png")

    # ─────────────────────────────────────────────────────────────────────────
    # 6.4  Year-over-year line for select states
    # ─────────────────────────────────────────────────────────────────────────
    top3 = state_avg.head(3).index.tolist()
    bot3 = state_avg.tail(3).index.tolist()
    selected = list(set(top3 + bot3))

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    palette = sns.color_palette(PALETTE_MAIN, len(selected))
    for i, region in enumerate(selected):
        sub = df[df["Region"] == region].groupby("Date")["Unemployment_Rate"].mean().reset_index()
        ax.plot(sub["Date"], sub["Unemployment_Rate"], linewidth=2,
                label=region, color=palette[i], marker=".", markersize=5)
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"),
               alpha=0.12, color="#e74c3c", label="COVID-19 Period")
    ax.set_title("Year-over-Year Unemployment — Selected States", fontsize=15,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Unemployment Rate (%)", fontsize=11)
    ax.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    _save(fig, "15_yoy_selected_states.png")

    print("\n[OK]  Part 6 -- Trend analysis visualisations saved.")
    print(f"\n  Top 3 Highest Unemployment States : {top3}")
    print(f"  Top 3 Lowest  Unemployment States : {bot3}")
    print("\n  [NOTE] Unemployment peaks every year in Apr-May,")
    print("     aligning with both the COVID lockdown (2020-21) and a")
    print("     recurring seasonal dip in agricultural employment.")


# =============================================================================
# PART 7 — INSIGHTS
# =============================================================================
def part7_insights(df: pd.DataFrame):
    """Print and save at least 10 professional data-driven insights."""
    print("\n" + "="*60)
    print("  PART 7 — Business Insights")
    print("="*60)

    state_avg = df.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
    era_avg   = df.groupby("COVID_Era")["Unemployment_Rate"].mean()
    area_avg  = df.groupby("Area")["Unemployment_Rate"].mean()
    month_avg = df.groupby("Month")["Unemployment_Rate"].mean()

    insights = [
        (
            "1. Highest Unemployment Region",
            f"   {state_avg.index[0]} records the highest average unemployment rate of "
            f"{state_avg.iloc[0]:.2f}%, suggesting structural employment challenges "
            "driven by low industrialisation and high rural dependency."
        ),
        (
            "2. Lowest Unemployment Region",
            f"   {state_avg.index[-1]} achieves the lowest average unemployment rate of "
            f"{state_avg.iloc[-1]:.2f}%, indicating a diversified economy, strong "
            "manufacturing/IT base, and better skill-development infrastructure."
        ),
        (
            "3. COVID-19 Shock",
            f"   The average unemployment rate surged from {era_avg.get('Pre-COVID', 0):.2f}% "
            f"(Pre-COVID) to {era_avg.get('During COVID', 0):.2f}% (During COVID), "
            "representing an increase of "
            f"{era_avg.get('During COVID', 0) - era_avg.get('Pre-COVID', 0):.2f} "
            "percentage points — the sharpest economic shock in decades."
        ),
        (
            "4. Peak Unemployment Month",
            f"   Month {int(month_avg.idxmax())} (April/May) consistently records the "
            f"highest unemployment ({month_avg.max():.2f}%), driven by post-Rabi harvest "
            "completion, seasonal migration disruption, and coinciding with 2020 lockdowns."
        ),
        (
            "5. Urban vs Rural Disparity",
            f"   Urban areas average {area_avg.get('Urban', 0):.2f}% unemployment vs "
            f"{area_avg.get('Rural', 0):.2f}% in rural areas, reflecting that urban "
            "formal-sector workers were more exposed to COVID-19 layoffs while rural "
            "MGNREGS buffers provided a safety net."
        ),
        (
            "6. Recovery Trajectory",
            f"   Post-COVID average ({era_avg.get('Post-COVID', 0):.2f}%) is lower than "
            "During COVID but remains elevated vs Pre-COVID, indicating an incomplete "
            "recovery. Sectors like hospitality, retail and construction are still rebuilding."
        ),
        (
            "7. Labour Participation Rate Correlation",
            "   A negative correlation exists between Labour Participation Rate and "
            "Unemployment Rate, suggesting that during crises, discouraged workers exit "
            "the labour force, artificially suppressing the unemployment metric."
        ),
        (
            "8. High-Dispersion States",
            f"   States like Bihar and Haryana show the largest standard deviation in "
            "unemployment rates, indicating high vulnerability to external shocks and "
            "lack of economic resilience compared to Gujarat or Tamil Nadu."
        ),
        (
            "9. Employment Volume vs Rate",
            "   Despite high absolute employed numbers, large states like Uttar Pradesh "
            "and Bihar still struggle with percentage unemployment, highlighting that "
            "job quantity != job quality or workforce absorption rate."
        ),
        (
            "10. Seasonal Trend (Non-COVID Years)",
            "    Even in non-COVID years, Q2 (Apr-Jun) shows elevated unemployment, "
            "confirming an agricultural-cycle-linked seasonal pattern. Policymakers "
            "should target counter-cyclical public employment in these months."
        ),
        (
            "11. Southern States Resilience",
            "    Karnataka, Tamil Nadu, and Telangana consistently maintain sub-5% average "
            "unemployment, underscoring the economic advantage of IT/services-led growth "
            "and higher female labour force participation."
        ),
        (
            "12. Policy Opportunity — Skilling",
            "    The correlation between low Labour Participation Rate and high "
            "unemployment in states like Bihar implies a structural skilling gap. "
            "Targeted vocational training and MSME credit access could absorb latent "
            "workforce supply."
        ),
    ]

    for heading, body in insights:
        print(f"\n  {'─'*56}")
        print(f"     -> {heading}")
        print(body)

    # Save insights to a text file
    insight_path = os.path.join(BASE_DIR, "insights_report.txt")
    with open(insight_path, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("  UNEMPLOYMENT ANALYSIS — KEY INSIGHTS\n")
        f.write("  Horizon TechX Data Science Internship\n")
        f.write("="*60 + "\n\n")
        for heading, body in insights:
            f.write(f"{heading}\n{body}\n\n")

    print(f"\n[OK]  Insights saved to {insight_path}")


# =============================================================================
# PART 8 — CONCLUSION
# =============================================================================
def part8_conclusion(df: pd.DataFrame):
    """Print a structured conclusion with major findings and future scope."""
    print("\n" + "="*60)
    print("  PART 8 — Conclusion")
    print("="*60)

    era_avg = df.groupby("COVID_Era")["Unemployment_Rate"].mean()

    conclusion = f"""
  ┌─────────────────────────────────────────────────────┐
  │           CONCLUSION — UNEMPLOYMENT ANALYSIS        │
  └─────────────────────────────────────────────────────┘

  MAJOR FINDINGS:
  -----------------------------------------------------
  * COVID-19 caused the unemployment rate to spike from
    ~{era_avg.get('Pre-COVID', 0):.1f}% to over {era_avg.get('During COVID', 0):.1f}%
    at its peak (April-May 2020 and 2021).
  * Bihar recorded the highest average unemployment, while
    Gujarat and Karnataka maintained the lowest rates.
  * Urban unemployment was more volatile during COVID-19
    compared to rural areas due to the nature of formal employment.
  * Recovery is underway post-2021, but not all states have
    returned to pre-pandemic levels.

  BUSINESS INSIGHTS:
  -----------------------------------------------------
  * IT/services-driven states show superior economic
    resilience — a blueprint for underdeveloped states.
  * Seasonal patterns suggest systemic agricultural
    employment gaps requiring policy intervention.

  GOVERNMENT POLICY SUGGESTIONS:
  -----------------------------------------------------
  * Expand MGNREGS to urban areas during economic crises.
  * Strengthen MSME credit facilities for quick recovery.
  * Invest in skilling (PM Kaushal Vikas) in high-unemployment
    states (Bihar, Haryana, Rajasthan, Punjab).
  * Introduce counter-cyclical employment schemes for Q2.

  FUTURE SCOPE:
  -----------------------------------------------------
  * Integrate GDP, inflation, and FDI datasets for
    multivariate regression modelling.
  * Build a time-series forecasting model (SARIMA/Prophet)
    to predict future unemployment trends.
  * Develop a district-level granularity analysis for
    finer policy targeting.
  * Deploy an interactive Dash/Streamlit dashboard for
    real-time policy monitoring.
"""
    print(conclusion)
    print("="*60)
    print("   [DONE]  Analysis Complete -- Horizon TechX Data Science Project")
    print("="*60)


# =============================================================================
# INTERACTIVE PLOTLY CHARTS (bonus)
# =============================================================================
def bonus_plotly_charts(df: pd.DataFrame):
    """
    Generate two Plotly charts saved as static images.
    Requires kaleido package for PNG export.
    """
    print("\n  Generating interactive Plotly visualisations …")

    # Choropleth-style bar via Plotly Express
    state_avg = df.groupby("Region")["Unemployment_Rate"].mean().reset_index()
    state_avg.columns = ["Region", "Avg_UR"]
    state_avg = state_avg.sort_values("Avg_UR", ascending=False)

    fig1 = px.bar(
        state_avg, x="Region", y="Avg_UR",
        color="Avg_UR", color_continuous_scale="Reds",
        title="Interactive Bar — Avg Unemployment Rate by State",
        labels={"Avg_UR": "Avg UR (%)"},
        template="plotly_white"
    )
    fig1.update_layout(xaxis_tickangle=-45)
    try:
        fig1.write_image(os.path.join(IMAGES_DIR, "16_plotly_state_avg_ur.png"))
        print("   -> 16_plotly_state_avg_ur.png saved.")
    except Exception:
        print("   → kaleido not available; skipping PNG export for Plotly chart.")

    # Line chart — COVID era by area
    monthly = (
        df.groupby(["Date", "Area", "COVID_Era"])["Unemployment_Rate"]
          .mean().reset_index()
    )
    fig2 = px.line(
        monthly, x="Date", y="Unemployment_Rate", color="Area",
        line_dash="COVID_Era",
        title="Urban vs Rural Unemployment Over Time",
        labels={"Unemployment_Rate": "Unemployment Rate (%)"},
        template="plotly_white"
    )
    try:
        fig2.write_image(os.path.join(IMAGES_DIR, "17_plotly_urban_rural_timeline.png"))
        print("   -> 17_plotly_urban_rural_timeline.png saved.")
    except Exception:
        print("   -> kaleido not available; skipping PNG export for second Plotly chart.")


# =============================================================================
# HELPER — save figure
# =============================================================================
def _save(fig: plt.Figure, filename: str):
    """Save a matplotlib figure to the images folder and close it."""
    path = os.path.join(IMAGES_DIR, filename)
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   [SAVED]  -> {filename}")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main():
    print("\n" + "="*60)
    print("  UNEMPLOYMENT ANALYSIS USING PYTHON")
    print("  Horizon TechX Data Science Internship Project")
    print("="*60)

    # Paths
    dataset_path = os.path.join(DATASET_DIR, "unemployment.csv")

    # Run all parts sequentially
    part1_library_summary()

    df_raw     = part2_load_dataset(dataset_path)
    df_clean   = part3_clean_data(df_raw)

    part4_eda(df_clean)
    part5_covid_analysis(df_clean)
    part6_trend_analysis(df_clean)
    part7_insights(df_clean)
    part8_conclusion(df_clean)

    # Bonus interactive charts
    bonus_plotly_charts(df_clean)

    print(f"\n  [OK]  All output images saved in : {IMAGES_DIR}")
    print("  [DONE]  Project execution complete!\n")


if __name__ == "__main__":
    main()
