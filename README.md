# 📊 Unemployment Analysis Using Python

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-1.5%2B-150458?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.6%2B-11557c)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12%2B-76b900)
![Plotly](https://img.shields.io/badge/Plotly-5.11%2B-3f4f75?logo=plotly)
![License](https://img.shields.io/badge/License-MIT-green)

> **Horizon TechX Data Science Internship Project**
> A professional end-to-end analysis of unemployment trends in India, with a special focus on the COVID-19 economic impact.

</div>

---

## 📌 Project Overview

This project performs a **comprehensive unemployment analysis** using publicly available Indian state-wise data. It covers the period **January 2020 to December 2021**, spanning pre-, during-, and post-COVID-19 phases.

The project demonstrates the complete data science workflow:
1. Data ingestion and preprocessing
2. Exploratory Data Analysis (EDA)
3. COVID-19 impact quantification
4. Trend and seasonal analysis
5. Business insight generation and policy recommendations

---

## 🎯 Objectives

- Analyse unemployment trends across Indian states and union territories
- Quantify the impact of COVID-19 on the labour market
- Compare Urban vs Rural unemployment patterns
- Identify high-risk states requiring targeted policy intervention
- Generate actionable business insights for policymakers and economists

---

## 🛠️ Technologies Used

| Technology    | Purpose                              |
|---------------|--------------------------------------|
| **Python 3.9+** | Core programming language          |
| **Pandas**    | Data manipulation and analysis       |
| **NumPy**     | Numerical computations               |
| **Matplotlib**| Static visualisation                 |
| **Seaborn**   | Statistical visualisation            |
| **Plotly**    | Interactive charts                   |
| **Jupyter**   | Interactive notebook environment     |
| **VS Code**   | Development IDE                      |

---

## 📁 Folder Structure

```text
Unemployment-Analysis/
│
├── dataset/
│   └── unemployment.csv          ← Raw dataset (12 states, 2020–2021)
│
├── images/                       ← All generated visualisations (17 PNGs)
│   ├── 01_count_plot_records_per_region.png
│   ├── 02_bar_chart_avg_unemployment_by_region.png
│   ├── 03_line_chart_national_unemployment_trend.png
│   ├── 04_pie_chart_urban_vs_rural.png
│   ├── 05_histogram_unemployment_distribution.png
│   ├── 06_boxplot_unemployment_by_region.png
│   ├── 07_heatmap_region_month_unemployment.png
│   ├── 08_correlation_matrix.png
│   ├── 09_covid_era_avg_unemployment.png
│   ├── 10_covid_timeline_unemployment.png
│   ├── 11_covid_boxplot.png
│   ├── 12_monthly_trend.png
│   ├── 13_statewise_urban_rural_comparison.png
│   ├── 14_top_bottom_5_states.png
│   ├── 15_yoy_selected_states.png
│   ├── 16_plotly_state_avg_ur.png
│   └── 17_plotly_urban_rural_timeline.png
│
├── notebook/
│   └── Unemployment_Analysis.ipynb   ← Jupyter Notebook (full analysis)
│
├── analysis.py                   ← Standalone Python script (all 8 parts)
├── requirements.txt              ← Python dependencies
├── README.md                     ← Project documentation (this file)
└── .gitignore                    ← Git ignore rules
```

---

## ⚙️ Installation Steps

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/unemployment-analysis.git
cd unemployment-analysis
```

### 2. Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Analysis Script
```bash
python analysis.py
```

### 5. Open the Jupyter Notebook
```bash
jupyter notebook notebook/Unemployment_Analysis.ipynb
```

---

## 📊 Dataset Description

**File:** `dataset/unemployment.csv`

| Column | Description |
|--------|-------------|
| `Region` | Indian state/union territory name |
| `Date` | Monthly date (DD-MM-YYYY format) |
| `Estimated Unemployment Rate (%)` | % of unemployed in the labour force |
| `Estimated Employed` | Absolute number of employed persons |
| `Estimated Labour Participation Rate (%)` | % of working-age population in labour force |
| `Area` | Urban or Rural classification |

**Coverage:**
- **12 States:** Andhra Pradesh, Bihar, Delhi, Gujarat, Haryana, Karnataka, Kerala, Madhya Pradesh, Maharashtra, Punjab, Rajasthan, Tamil Nadu, Telangana, Uttar Pradesh, West Bengal
- **Period:** January 2020 – December 2021
- **Total Records:** ~560 rows (12 months × 2 years × ~12 states × 2 areas)

---

## ✨ Features

- ✅ **Automated column detection** — adapts to different CSV header names
- ✅ **Complete data cleaning** — missing values, duplicates, type conversion
- ✅ **COVID-19 era labelling** — Pre / During / Post classification
- ✅ **17 visualisations** — count plot, bar, line, pie, histogram, box, heatmap, correlation, and more
- ✅ **Interactive Plotly charts** — with zoom, hover, and filter
- ✅ **12 business insights** — data-driven with policy recommendations
- ✅ **Modular code** — each analysis section is an independent function
- ✅ **Auto image saving** — all charts saved to `/images/`
- ✅ **Insights report** — written to `insights_report.txt`

---

## 📈 Visualisations Generated

| # | Chart | Description |
|---|-------|-------------|
| 1 | Count Plot | Records per region |
| 2 | Bar Chart | Average unemployment by region |
| 3 | Line Chart | National unemployment trend over time |
| 4 | Pie Chart | Urban vs Rural share |
| 5 | Histogram | Unemployment rate distribution |
| 6 | Box Plot | Unemployment spread by region |
| 7 | Heatmap | Region × Month unemployment grid |
| 8 | Correlation Matrix | Numeric feature correlations |
| 9 | COVID Bar | Average unemployment per era |
| 10 | COVID Timeline | Monthly UR coloured by COVID era |
| 11 | COVID Box | Distribution spread across eras |
| 12 | Monthly Trend | Seasonal pattern across months |
| 13 | Urban vs Rural | State-wise area comparison |
| 14 | Top/Bottom States | Highest & lowest unemployment |
| 15 | YoY State Lines | Year-over-year selected states |
| 16 | Plotly Bar | Interactive state average UR |
| 17 | Plotly Timeline | Interactive Urban vs Rural line |

---

## 🔑 Results & Key Insights

1. **COVID-19 caused a ~15–30 percentage point spike** in unemployment (Apr–May 2020)
2. **Bihar and Haryana** recorded the highest average unemployment
3. **Gujarat and Karnataka** maintained the lowest unemployment rates
4. **Urban unemployment** was more volatile than rural during COVID-19
5. **Seasonal peak** observed every April–May (agricultural + lockdown overlap)
6. **Post-COVID recovery** is underway but remains incomplete as of 2021
7. **Labour Participation Rate** dropped alongside unemployment — discouraged worker effect
8. **Southern IT-hub states** showed superior economic resilience

---

## 🏁 Conclusion

This project successfully demonstrates:
- **Data wrangling** with Pandas and NumPy
- **Visual storytelling** with Matplotlib, Seaborn, and Plotly
- **Statistical reasoning** through EDA and correlation analysis
- **Domain knowledge** application in labour economics

The COVID-19 pandemic created an unprecedented unemployment shock in India. States with diversified economies (IT, manufacturing, services) showed faster recovery, while agrarian-dependent states continue to face structural unemployment challenges.

---

## 🔮 Future Improvements

- [ ] Integrate real CMIE / PLFS national dataset
- [ ] Build SARIMA or Facebook Prophet unemployment forecasting model
- [ ] Create a Streamlit interactive dashboard
- [ ] Extend to district-level granularity
- [ ] Add GDP and inflation multivariate regression model
- [ ] Deploy on Heroku/Streamlit Cloud for public access

---

## 👨‍💻 Author

**Data Science Intern**
Horizon TechX | 2024

---

## 📄 License

This project is licensed under the **MIT License** — free to use, modify, and distribute.

---

<div align="center">

⭐ **Star this repository** if you found it useful!

Made with ❤️ for the Horizon TechX Data Science Internship

</div>
