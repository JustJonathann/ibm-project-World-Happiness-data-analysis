"""
World Happiness Report 2015–2019 — Full Data Analysis
Outputs: JSON data files + PNG charts consumed by the HTML report.
"""

import os, json, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ── output directory ──────────────────────────────────────────────────────────
OUT = "output"
os.makedirs(OUT, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & NORMALISE
# ══════════════════════════════════════════════════════════════════════════════

def load_year(path, year):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # unify column names across the five different schemas
    rename = {
        # country
        "Country or region": "Country",
        # rank
        "Happiness Rank": "Rank", "Overall rank": "Rank",
        "Happiness.Rank": "Rank",
        # score
        "Happiness Score": "Score", "Happiness.Score": "Score",
        # GDP
        "Economy (GDP per Capita)": "GDP",
        "Economy..GDP.per.Capita.": "GDP",
        "GDP per capita": "GDP",
        # family / social support
        "Family": "Social_Support", "Social support": "Social_Support",
        # health
        "Health (Life Expectancy)": "Health",
        "Health..Life.Expectancy.": "Health",
        "Healthy life expectancy": "Health",
        # freedom
        "Freedom": "Freedom",
        "Freedom to make life choices": "Freedom",
        # generosity
        "Generosity": "Generosity",
        # corruption
        "Trust (Government Corruption)": "Corruption",
        "Trust..Government.Corruption.": "Corruption",
        "Perceptions of corruption": "Corruption",
    }
    df = df.rename(columns=rename)

    keep = ["Country", "Rank", "Score", "GDP", "Social_Support",
            "Health", "Freedom", "Generosity", "Corruption"]
    # 2016 also has Region; 2015 has Region
    if "Region" in df.columns:
        keep = ["Country", "Region", "Rank", "Score", "GDP",
                "Social_Support", "Health", "Freedom", "Generosity", "Corruption"]

    df = df[[c for c in keep if c in df.columns]].copy()
    df["Year"] = year
    return df

frames = []
for yr in range(2015, 2020):
    frames.append(load_year(f"{yr}.csv", yr))

raw = pd.concat(frames, ignore_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# 2. CLEAN
# ══════════════════════════════════════════════════════════════════════════════

numeric_cols = ["Rank", "Score", "GDP", "Social_Support",
                "Health", "Freedom", "Generosity", "Corruption"]
for c in numeric_cols:
    if c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

before = len(raw)
raw = raw.dropna(subset=["Country", "Score"])
after  = len(raw)
dropped = before - after

# standardise a few country name spellings across years
name_fix = {
    "United States": "USA",
    "United Kingdom": "UK",
    "Taiwan Province of China": "Taiwan",
    "Hong Kong S.A.R., China": "Hong Kong",
    "Trinidad & Tobago": "Trinidad and Tobago",
    "Somaliland region": "Somaliland",
    "Palestinian Territories": "Palestine",
}
raw["Country"] = raw["Country"].replace(name_fix)

print(f"✓ Loaded {after} rows across 2015–2019  (dropped {dropped} incomplete rows)")
print(f"  Unique countries: {raw['Country'].nunique()}")
print(f"  Columns: {list(raw.columns)}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 3. DESCRIPTIVE STATISTICS
# ══════════════════════════════════════════════════════════════════════════════

factors = ["Score", "GDP", "Social_Support", "Health",
           "Freedom", "Generosity", "Corruption"]
factors = [f for f in factors if f in raw.columns]

desc = raw[factors].describe().round(3)
print("── Descriptive Statistics ──────────────────────────────")
print(desc.to_string())
print()

# per-year averages
yearly_avg = (raw.groupby("Year")[factors]
                 .mean()
                 .round(3)
                 .reset_index())
print("── Yearly Averages ─────────────────────────────────────")
print(yearly_avg.to_string(index=False))
print()

# top 10 happiest countries (average score 2015-2019)
top10 = (raw.groupby("Country")["Score"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .round(3)
            .reset_index())
top10.columns = ["Country", "Avg_Score"]
print("── Top 10 Happiest Countries (5-year avg) ───────────────")
print(top10.to_string(index=False))
print()

# bottom 10
bot10 = (raw.groupby("Country")["Score"]
            .mean()
            .sort_values()
            .head(10)
            .round(3)
            .reset_index())
bot10.columns = ["Country", "Avg_Score"]

# correlation matrix (2019 data, most complete)
df19 = raw[raw["Year"] == 2019][factors].dropna()
corr = df19.corr().round(3)
print("── Correlation Matrix (2019) ───────────────────────────")
print(corr.to_string())
print()

# ══════════════════════════════════════════════════════════════════════════════
# 4. CHARTS
# ══════════════════════════════════════════════════════════════════════════════

PALETTE = ["#3b82d4", "#7c5cd8", "#10b981", "#f59e0b", "#ef4444",
           "#6366f1", "#ec4899", "#14b8a6", "#f97316", "#84cc16"]

# helper
def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ saved {OUT}/{name}")

# ── 4a. Average Happiness Score by Year (line chart) ─────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(yearly_avg["Year"], yearly_avg["Score"],
        marker="o", linewidth=2.5, color=PALETTE[0], markersize=8)
for _, row in yearly_avg.iterrows():
    ax.annotate(f'{row["Score"]:.3f}',
                (row["Year"], row["Score"]),
                textcoords="offset points", xytext=(0, 10),
                ha="center", fontsize=9)
ax.set_title("Global Average Happiness Score 2015–2019", fontsize=13, fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("Average Score")
ax.set_xticks(yearly_avg["Year"])
ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
ax.grid(axis="y", linestyle="--", alpha=0.4)
save(fig, "chart_yearly_trend.png")

# ── 4b. Top 10 Countries Bar Chart ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(top10["Country"][::-1], top10["Avg_Score"][::-1],
               color=PALETTE[:10])
ax.set_title("Top 10 Happiest Countries (5-Year Average)", fontsize=13, fontweight="bold")
ax.set_xlabel("Average Happiness Score")
for bar, val in zip(bars, top10["Avg_Score"][::-1]):
    ax.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=9)
ax.set_xlim(0, top10["Avg_Score"].max() + 0.6)
ax.grid(axis="x", linestyle="--", alpha=0.4)
save(fig, "chart_top10.png")

# ── 4c. Bottom 10 Countries Bar Chart ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(bot10["Country"][::-1], bot10["Avg_Score"][::-1],
               color="#ef4444")
ax.set_title("Bottom 10 Least Happy Countries (5-Year Average)", fontsize=13, fontweight="bold")
ax.set_xlabel("Average Happiness Score")
for bar, val in zip(bars, bot10["Avg_Score"][::-1]):
    ax.text(bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=9)
ax.set_xlim(0, bot10["Avg_Score"].max() + 0.6)
ax.grid(axis="x", linestyle="--", alpha=0.4)
save(fig, "chart_bottom10.png")

# ── 4d. Correlation Heatmap (2019) ───────────────────────────────────────────
import matplotlib.colors as mcolors
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(corr.index)));  ax.set_yticklabels(corr.index, fontsize=9)
for i in range(len(corr)):
    for j in range(len(corr.columns)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}",
                ha="center", va="center", fontsize=8,
                color="black" if abs(corr.values[i, j]) < 0.7 else "white")
ax.set_title("Factor Correlation Matrix (2019)", fontsize=13, fontweight="bold")
save(fig, "chart_correlation.png")

# ── 4e. GDP vs Happiness Scatter (2019) ──────────────────────────────────────
if "GDP" in df19.columns:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df19["GDP"], df19["Score"], alpha=0.65, color=PALETTE[0],
               edgecolors="white", linewidth=0.5, s=60)
    # trend line
    m, b = np.polyfit(df19["GDP"].dropna(), df19["Score"].dropna(), 1)
    xs = np.linspace(df19["GDP"].min(), df19["GDP"].max(), 200)
    ax.plot(xs, m * xs + b, color=PALETTE[1], linewidth=2, linestyle="--", label="Trend")
    ax.set_title("GDP per Capita vs Happiness Score (2019)", fontsize=13, fontweight="bold")
    ax.set_xlabel("GDP per Capita (normalised)"); ax.set_ylabel("Happiness Score")
    ax.legend(); ax.grid(linestyle="--", alpha=0.4)
    save(fig, "chart_gdp_scatter.png")

# ── 4f. Factor contribution bar (2019 mean) ──────────────────────────────────
factor_cols = [f for f in ["GDP", "Social_Support", "Health",
                            "Freedom", "Generosity", "Corruption"]
               if f in df19.columns]
factor_means = df19[factor_cols].mean().sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(factor_means.index, factor_means.values, color=PALETTE[:len(factor_means)])
ax.set_title("Average Contribution of Each Factor (2019)", fontsize=13, fontweight="bold")
ax.set_xlabel("Average Value")
ax.grid(axis="x", linestyle="--", alpha=0.4)
save(fig, "chart_factor_contribution.png")

# ── 4g. Score distribution histogram (all years) ─────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(raw["Score"], bins=30, color=PALETTE[0], edgecolor="white", alpha=0.85)
ax.axvline(raw["Score"].mean(), color=PALETTE[4], linewidth=2,
           linestyle="--", label=f'Mean {raw["Score"].mean():.2f}')
ax.set_title("Distribution of Happiness Scores (2015–2019)", fontsize=13, fontweight="bold")
ax.set_xlabel("Happiness Score"); ax.set_ylabel("Frequency")
ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.4)
save(fig, "chart_distribution.png")

print("\n✓ All charts saved to ./output/")

# ══════════════════════════════════════════════════════════════════════════════
# 5. EXPORT JSON SUMMARIES  (consumed by the HTML page)
# ══════════════════════════════════════════════════════════════════════════════

summary = {
    "total_rows": int(after),
    "unique_countries": int(raw["Country"].nunique()),
    "years": list(map(int, sorted(raw["Year"].unique()))),
    "dropped_rows": int(dropped),
    "global_mean_score": round(float(raw["Score"].mean()), 3),
    "global_max_score":  round(float(raw["Score"].max()), 3),
    "global_min_score":  round(float(raw["Score"].min()), 3),
    "yearly_avg": yearly_avg.to_dict(orient="records"),
    "top10": top10.to_dict(orient="records"),
    "bottom10": bot10.to_dict(orient="records"),
    "correlation_2019": corr.to_dict(),
    "descriptive_stats": desc.to_dict(),
}

with open(f"{OUT}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"✓ summary.json written to ./{OUT}/")
print("\n── Analysis complete ──────────────────────────────────────")
