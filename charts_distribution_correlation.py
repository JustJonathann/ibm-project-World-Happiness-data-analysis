"""
Generate distribution + correlation charts for the report.
Outputs all PNGs to ./output/
"""
import os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

warnings.filterwarnings("ignore")
OUT = "output"

# ── reload cleaned data (same logic as analysis.py) ──────────────────────────
def load_year(path, year):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    rename = {
        "Country or region":"Country","Happiness Rank":"Rank","Overall rank":"Rank","Happiness.Rank":"Rank",
        "Happiness Score":"Score","Happiness.Score":"Score",
        "Economy (GDP per Capita)":"GDP","Economy..GDP.per.Capita.":"GDP","GDP per capita":"GDP",
        "Family":"Social_Support","Social support":"Social_Support",
        "Health (Life Expectancy)":"Health","Health..Life.Expectancy.":"Health","Healthy life expectancy":"Health",
        "Freedom":"Freedom","Freedom to make life choices":"Freedom",
        "Generosity":"Generosity",
        "Trust (Government Corruption)":"Corruption","Trust..Government.Corruption.":"Corruption",
        "Perceptions of corruption":"Corruption",
    }
    df = df.rename(columns=rename)
    keep = ["Country","Rank","Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]
    if "Region" in df.columns:
        keep = ["Country","Region","Rank","Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df["Year"] = year
    return df

frames = [load_year(f"{y}.csv", y) for y in range(2015, 2020)]
raw = pd.concat(frames, ignore_index=True)
for c in ["Rank","Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]:
    if c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

FACTORS = ["Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]
LABELS  = {"Score":"Happiness Score","GDP":"GDP per Capita","Social_Support":"Social Support",
           "Health":"Health (Life Exp.)","Freedom":"Freedom","Generosity":"Generosity","Corruption":"Corruption"}

COLORS = ["#3b82d4","#7c5cd8","#10b981","#f59e0b","#ef4444","#6366f1","#ec4899"]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {OUT}/{name}")

# ══════════════════════════════════════════════════════════════════════════════
# DISTRIBUTION CHARTS
# ══════════════════════════════════════════════════════════════════════════════

# ── 1. Individual histograms (2 rows × 4 cols grid) ──────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()
for i, col in enumerate(FACTORS):
    ax = axes[i]
    data = raw[col].dropna()
    # histogram
    n, bins, patches = ax.hist(data, bins=25, color=COLORS[i], edgecolor="white", alpha=0.85)
    # KDE overlay
    kde_x = np.linspace(data.min(), data.max(), 300)
    kde = stats.gaussian_kde(data)
    ax2 = ax.twinx()
    ax2.plot(kde_x, kde(kde_x), color="black", linewidth=1.5, linestyle="--", alpha=0.6)
    ax2.set_yticks([])
    # mean + median lines
    ax.axvline(data.mean(),   color="#dc2626", linewidth=1.5, linestyle="-",  label=f"Mean {data.mean():.2f}")
    ax.axvline(data.median(), color="#15803d", linewidth=1.5, linestyle="--", label=f"Median {data.median():.2f}")
    ax.set_title(LABELS[col], fontsize=11, fontweight="bold")
    ax.set_xlabel("Value", fontsize=8)
    ax.set_ylabel("Frequency", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

axes[-1].set_visible(False)  # hide the 8th (empty) subplot
fig.suptitle("Distribution of All Factors (2015–2019) — Histogram + KDE", fontsize=13, fontweight="bold", y=1.01)
save(fig, "dist_histograms_grid.png")

# ── 2. Individual boxplots — all 7 factors in one figure ─────────────────────
fig, ax = plt.subplots(figsize=(13, 5))
plot_data = [raw[col].dropna().values for col in FACTORS]
bp = ax.boxplot(plot_data, patch_artist=True, notch=False,
                medianprops=dict(color="black", linewidth=2),
                whiskerprops=dict(linewidth=1.5),
                capprops=dict(linewidth=1.5),
                flierprops=dict(marker="o", markersize=3, alpha=0.4))
for patch, color in zip(bp["boxes"], COLORS):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.set_xticks(range(1, len(FACTORS)+1))
ax.set_xticklabels([LABELS[c] for c in FACTORS], fontsize=10)
ax.set_title("Boxplot Comparison — All Factors (2015–2019)", fontsize=13, fontweight="bold")
ax.set_ylabel("Value")
ax.grid(axis="y", linestyle="--", alpha=0.4)
save(fig, "dist_boxplots_all.png")

# ── 3. Per-factor boxplot split by year (Score) ───────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
years = sorted(raw["Year"].unique())
plot_data_yr = [raw[raw["Year"]==yr]["Score"].dropna().values for yr in years]
bp = ax.boxplot(plot_data_yr, patch_artist=True, notch=False,
                medianprops=dict(color="black", linewidth=2),
                whiskerprops=dict(linewidth=1.5),
                capprops=dict(linewidth=1.5),
                flierprops=dict(marker="o", markersize=4, alpha=0.5))
for patch, color in zip(bp["boxes"], ["#3b82d4","#7c5cd8","#10b981","#f59e0b","#ef4444"]):
    patch.set_facecolor(color); patch.set_alpha(0.75)
ax.set_xticks(range(1, 6))
ax.set_xticklabels([str(y) for y in years], fontsize=11)
ax.set_title("Happiness Score Distribution by Year — Boxplot", fontsize=13, fontweight="bold")
ax.set_ylabel("Happiness Score")
ax.grid(axis="y", linestyle="--", alpha=0.4)
save(fig, "dist_score_by_year_box.png")

# ── 4. Skewness + Kurtosis bar chart ─────────────────────────────────────────
skews = {col: raw[col].dropna().skew()     for col in FACTORS}
kurts = {col: raw[col].dropna().kurtosis() for col in FACTORS}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
names = [LABELS[c] for c in FACTORS]
colors_skew = ["#ef4444" if v > 0.5 or v < -0.5 else "#3b82d4" for v in skews.values()]
ax1.bar(names, list(skews.values()), color=colors_skew, edgecolor="white", alpha=0.85)
ax1.axhline(0, color="black", linewidth=0.8)
ax1.axhline( 0.5, color="#f59e0b", linewidth=1, linestyle="--", alpha=0.7)
ax1.axhline(-0.5, color="#f59e0b", linewidth=1, linestyle="--", alpha=0.7)
ax1.set_title("Skewness by Factor", fontsize=12, fontweight="bold")
ax1.set_ylabel("Skewness"); ax1.tick_params(axis="x", rotation=30, labelsize=9)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
for bar, v in zip(ax1.patches, skews.values()):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03 if v>=0 else bar.get_height()-0.12,
             f"{v:.2f}", ha="center", fontsize=8)

colors_kurt = ["#ef4444" if abs(v) > 1 else "#3b82d4" for v in kurts.values()]
ax2.bar(names, list(kurts.values()), color=colors_kurt, edgecolor="white", alpha=0.85)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_title("Excess Kurtosis by Factor", fontsize=12, fontweight="bold")
ax2.set_ylabel("Excess Kurtosis"); ax2.tick_params(axis="x", rotation=30, labelsize=9)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
for bar, v in zip(ax2.patches, kurts.values()):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03 if v>=0 else bar.get_height()-0.2,
             f"{v:.2f}", ha="center", fontsize=8)

fig.suptitle("Distribution Shape — Skewness & Kurtosis", fontsize=13, fontweight="bold")
save(fig, "dist_skew_kurt.png")

print("\n✓ Distribution charts done\n")

# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION CHARTS
# ══════════════════════════════════════════════════════════════════════════════

df_corr = raw[FACTORS].dropna()
corr = df_corr.corr()

# ── 5. Full correlation heatmap (all years, annotated) ────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
import matplotlib.colors as mcolors
cmap = plt.get_cmap("RdYlGn")
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Pearson r", fontsize=10)
labels = [LABELS[c] for c in FACTORS]
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
for i in range(len(corr)):
    for j in range(len(corr.columns)):
        v = corr.values[i, j]
        txt_col = "white" if abs(v) > 0.65 else "black"
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                fontweight="bold" if abs(v) > 0.6 else "normal", color=txt_col)
ax.set_title("Full Correlation Heatmap — All Years (2015–2019)", fontsize=13, fontweight="bold")
save(fig, "corr_heatmap_full.png")

# ── 6. Correlation with Score — horizontal bar ───────────────────────────────
score_corr = corr["Score"].drop("Score").sort_values()
bar_colors = ["#ef4444" if v < 0 else ("#10b981" if v >= 0.6 else ("#f59e0b" if v >= 0.3 else "#94a3b8"))
              for v in score_corr.values]
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh([LABELS[c] for c in score_corr.index], score_corr.values,
               color=bar_colors, edgecolor="white", height=0.55)
ax.axvline(0, color="black", linewidth=0.8)
ax.axvline( 0.6, color="#10b981", linewidth=1, linestyle="--", alpha=0.6, label="Strong (0.6)")
ax.axvline( 0.3, color="#f59e0b", linewidth=1, linestyle="--", alpha=0.6, label="Moderate (0.3)")
for bar, v in zip(bars, score_corr.values):
    ax.text(v + (0.01 if v >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
            f"{v:.3f}", va="center", ha="left" if v>=0 else "right", fontsize=9, fontweight="bold")
ax.set_xlabel("Pearson r with Happiness Score")
ax.set_title("How Each Factor Correlates with Happiness Score", fontsize=13, fontweight="bold")
ax.legend(fontsize=9); ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.set_xlim(-0.3, 1.0)
save(fig, "corr_score_bar.png")

# ── 7. Scatter plots: Score vs each factor (3×2 grid) ────────────────────────
factor_cols = [c for c in FACTORS if c != "Score"]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, col in enumerate(factor_cols):
    ax = axes[i]
    x = df_corr[col].values
    y = df_corr["Score"].values
    r, p = stats.pearsonr(x, y)
    ax.scatter(x, y, alpha=0.45, s=25, color=COLORS[i+1], edgecolors="white", linewidth=0.3)
    # trend line
    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, m*xs+b, color="#1f2328", linewidth=1.8, linestyle="--")
    ax.set_xlabel(LABELS[col], fontsize=9)
    ax.set_ylabel("Happiness Score", fontsize=9)
    ax.set_title(f"{LABELS[col]} vs Score\nr = {r:.3f}  |  p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}", fontsize=10, fontweight="bold")
    ax.grid(linestyle="--", alpha=0.3)
    ax.tick_params(labelsize=8)
fig.suptitle("Scatter Plots: Happiness Score vs Each Factor", fontsize=13, fontweight="bold", y=1.01)
save(fig, "corr_scatter_grid.png")

# ── 8. Pairwise correlation matrix — upper triangle only ─────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
mask_upper = np.triu(np.ones_like(corr.values, dtype=bool), k=1)
display = corr.values.copy()
display[~mask_upper] = np.nan  # blank lower triangle + diagonal

cmap2 = plt.get_cmap("coolwarm")
im = ax.imshow(display, cmap=cmap2, vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Pearson r", fontsize=10)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
for i in range(len(corr)):
    for j in range(len(corr.columns)):
        if mask_upper[i, j]:
            v = corr.values[i, j]
            strength = "Strong" if abs(v)>=0.6 else ("Mod." if abs(v)>=0.3 else "Weak")
            ax.text(j, i, f"{v:.2f}\n{strength}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v)>0.65 else "black")
ax.set_title("Pairwise Correlation — Upper Triangle", fontsize=13, fontweight="bold")
save(fig, "corr_pairwise_triangle.png")

# ── print stats summary ───────────────────────────────────────────────────────
print("── Distribution Stats ───────────────────────────────")
for col in FACTORS:
    d = raw[col].dropna()
    sk = d.skew()
    ku = d.kurtosis()
    shape = "Symmetric" if abs(sk)<0.5 else ("Right-skewed" if sk>0 else "Left-skewed")
    print(f"  {col:15s}  mean={d.mean():.3f}  std={d.std():.3f}  skew={sk:.3f} ({shape})  kurt={ku:.3f}")

print("\n── Correlation with Score ───────────────────────────")
for col, v in score_corr.sort_values(ascending=False).items():
    strength = "Strong" if abs(v)>=0.6 else ("Moderate" if abs(v)>=0.3 else "Weak")
    print(f"  {col:15s}  r={v:.3f}  ({strength})")

print("\n✓ All distribution + correlation charts saved.")
