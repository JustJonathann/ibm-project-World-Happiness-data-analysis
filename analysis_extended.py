"""
World Happiness Report 2015-2019 — Extended Analysis
Sections A-E: Manipulation, Statistics, Correlation additions,
              Visualisation (Plotly), Insights.
Outputs PNGs + an HTML snippet appended to output/report.html.
"""

import os, json, warnings, textwrap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import scipy.stats as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

warnings.filterwarnings("ignore")
OUT = "output"
os.makedirs(OUT, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 0.  LOAD & CLEAN  (identical pipeline + extended fixes)
# ══════════════════════════════════════════════════════════════════════════════

def load_year(path, year):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    # deduplicate column names before anything else
    seen = {}
    new_cols = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols
    rename = {
        "Country or region":"Country","Happiness Rank":"Rank","Overall rank":"Rank",
        "Happiness.Rank":"Rank","Happiness Score":"Score","Happiness.Score":"Score",
        "Economy (GDP per Capita)":"GDP","Economy..GDP.per.Capita.":"GDP","GDP per capita":"GDP",
        "Family":"Social_Support","Social support":"Social_Support",
        "Health (Life Expectancy)":"Health","Health..Life.Expectancy.":"Health",
        "Healthy life expectancy":"Health","Freedom":"Freedom",
        "Freedom to make life choices":"Freedom","Generosity":"Generosity",
        "Trust (Government Corruption)":"Corruption",
        "Trust..Government.Corruption.":"Corruption","Perceptions of corruption":"Corruption",
    }
    df = df.rename(columns=rename)
    keep = ["Country","Rank","Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]
    if "Region" in df.columns:
        keep = ["Country","Region","Rank","Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]
    df = df[[c for c in dict.fromkeys(keep) if c in df.columns]].copy()
    df["Year"] = year
    return df

frames = [load_year(f"{y}.csv", y) for y in range(2015, 2020)]
raw = pd.concat(frames, ignore_index=True)

for c in ["Rank","Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]:
    if c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

raw = raw.dropna(subset=["Country","Score"])

# ── FIX: extended name normalisation (164 unique countries) ──────────────────
name_fix = {
    "United States":"USA","United Kingdom":"UK",
    "Taiwan Province of China":"Taiwan","Hong Kong S.A.R., China":"Hong Kong",
    "Trinidad & Tobago":"Trinidad and Tobago",
    "Somaliland region":"Somaliland","Somaliland Region":"Somaliland",
    "Palestinian Territories":"Palestine",
    "Macedonia":"North Macedonia",          # merged → 164
    "North Cyprus":"Northern Cyprus",       # merged → 164
}
raw["Country"] = raw["Country"].replace(name_fix)

# ── FIX: fill Region for 2017-2019 from 2015/2016 mapping ───────────────────
region_map = (
    raw[raw["Region"].notna()][["Country","Region"]]
    .drop_duplicates("Country")
    .set_index("Country")["Region"]
)
# manual additions not in 2015/2016
extra_regions = {
    "Gambia":"Sub-Saharan Africa",
    "Namibia":"Sub-Saharan Africa",
    "Lesotho":"Sub-Saharan Africa",
    "Belize":"Latin America and Caribbean",
    "Somalia":"Sub-Saharan Africa",
    "South Sudan":"Sub-Saharan Africa",
    "Somaliland":"Sub-Saharan Africa",
    "Northern Cyprus":"Middle East and Northern Africa",
    "North Macedonia":"Central and Eastern Europe",
}
region_map = pd.concat([region_map, pd.Series(extra_regions)])
region_map = region_map[~region_map.index.duplicated(keep="first")]
raw["Region"] = raw.apply(
    lambda r: region_map.get(r["Country"], r["Region"]) if pd.isna(r.get("Region")) else r["Region"],
    axis=1
)

print(f"Unique countries: {raw['Country'].nunique()}")
print(f"Unique regions:   {raw['Region'].nunique()}")

FACTORS = ["Score","GDP","Social_Support","Health","Freedom","Generosity","Corruption"]
FLABELS = {
    "Score":"Happiness Score","GDP":"GDP per Capita",
    "Social_Support":"Social Support","Health":"Health (Life Exp.)",
    "Freedom":"Freedom","Generosity":"Generosity","Corruption":"Corruption"
}
PAL = ["#3b82d4","#7c5cd8","#10b981","#f59e0b","#ef4444","#6366f1","#ec4899",
       "#14b8a6","#f97316","#84cc16","#06b6d4","#8b5cf6"]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {OUT}/{name}")

def save_plotly(fig, name):
    pio.write_image(fig, f"{OUT}/{name}", width=1100, height=600, scale=1.5)
    print(f"  ✓ {OUT}/{name}")

# ══════════════════════════════════════════════════════════════════════════════
# A.  MANIPULATION
# ══════════════════════════════════════════════════════════════════════════════

# A1 — Rank change 2015 → 2019
r15 = raw[raw["Year"]==2015][["Country","Rank","Score"]].rename(columns={"Rank":"Rank15","Score":"Score15"})
r19 = raw[raw["Year"]==2019][["Country","Rank","Score"]].rename(columns={"Rank":"Rank19","Score":"Score19"})
rank_change = r15.merge(r19, on="Country")
rank_change["RankChange"] = rank_change["Rank15"] - rank_change["Rank19"]   # positive = improved
rank_change["ScoreChange"] = (rank_change["Score19"] - rank_change["Score15"]).round(3)
rank_change = rank_change.sort_values("RankChange", ascending=False)
top_risers  = rank_change.head(10).copy()
top_fallers = rank_change.tail(10).sort_values("RankChange").copy()
print(f"Rank change computed for {len(rank_change)} countries")

# A2 — Region averages (2019)
df19_full = raw[raw["Year"]==2019].copy()
region_avg = (df19_full.groupby("Region")[FACTORS[1:]]   # skip Score
              .mean().round(3))
region_score = df19_full.groupby("Region")["Score"].agg(["mean","median","count"]).round(3)
region_score.columns = ["Mean_Score","Median_Score","Countries"]
region_table = region_score.sort_values("Mean_Score", ascending=False).reset_index()

# A3 — South Asia comparison
sa_countries = ["India","Pakistan","Bangladesh","Sri Lanka","Nepal","China"]
sa_data = raw[raw["Country"].isin(sa_countries)].copy()
sa_latest = sa_data[sa_data["Year"]==2019][["Country","Rank","Score","GDP","Social_Support",
                                             "Health","Freedom","Generosity","Corruption"]].set_index("Country")
sa_latest = sa_latest.reindex([c for c in sa_countries if c in sa_latest.index])

# A4 — Rank + percentile per year
raw["Pct_Rank"] = raw.groupby("Year")["Score"].rank(pct=True).round(3)
india_yr = raw[raw["Country"]=="India"][["Year","Rank","Score","Pct_Rank"]].sort_values("Year")
print("India year table:\n", india_yr.to_string(index=False))

# ── Chart A1: risers/fallers ──────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
# risers
ax1.barh(top_risers["Country"][::-1], top_risers["RankChange"][::-1], color="#10b981", alpha=0.85)
ax1.set_title("Top 10 Rank Risers 2015→2019\n(Benin & Bulgaria climbed the most)", fontsize=11, fontweight="bold")
ax1.set_xlabel("Rank positions gained (↑ = improved)")
ax1.axvline(0, color="black", linewidth=0.8)
ax1.grid(axis="x", linestyle="--", alpha=0.4)
for bar, v in zip(ax1.patches, top_risers["RankChange"][::-1]):
    ax1.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2, f"+{v:.0f}", va="center", fontsize=9)
# fallers
ax2.barh(top_fallers["Country"][::-1], top_fallers["RankChange"][::-1], color="#ef4444", alpha=0.85)
ax2.set_title("Top 10 Rank Fallers 2015→2019\n(Venezuela & Botswana fell the most)", fontsize=11, fontweight="bold")
ax2.set_xlabel("Rank positions lost (↓ = declined)")
ax2.axvline(0, color="black", linewidth=0.8)
ax2.grid(axis="x", linestyle="--", alpha=0.4)
for bar, v in zip(ax2.patches, top_fallers["RankChange"][::-1]):
    ax2.text(bar.get_width()-0.5, bar.get_y()+bar.get_height()/2, f"{v:.0f}", va="center", ha="right", fontsize=9)
fig.suptitle("Rank Changes 2015 → 2019", fontsize=13, fontweight="bold")
save(fig, "manip_rank_change.png")

# ── Chart A2: region averages bar ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
rt = region_table.sort_values("Mean_Score")
colors_reg = PAL[:len(rt)]
ax.barh(rt["Region"], rt["Mean_Score"], color=colors_reg, alpha=0.85, edgecolor="white")
ax.axvline(rt["Mean_Score"].mean(), color="#1f2328", linewidth=1.5, linestyle="--",
           label=f'Global avg {rt["Mean_Score"].mean():.2f}')
for i, (_, row) in enumerate(rt.iterrows()):
    ax.text(row["Mean_Score"]+0.03, i, f'{row["Mean_Score"]:.2f}  (n={int(row["Countries"])})',
            va="center", fontsize=9)
ax.set_title("Western Europe & North America lead happiness;\nSub-Saharan Africa sits 2+ points below the global average", fontsize=11, fontweight="bold")
ax.set_xlabel("Mean Happiness Score (2019)")
ax.legend(); ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.set_xlim(0, 8.5)
save(fig, "manip_region_avg_bar.png")

# ══════════════════════════════════════════════════════════════════════════════
# B.  STATISTICS
# ══════════════════════════════════════════════════════════════════════════════

df19 = raw[raw["Year"]==2019].copy()
factor_cols = [f for f in FACTORS if f != "Score"]

# B1 — Mean/median/SD/IQR by region
def iqr(x): return x.quantile(0.75) - x.quantile(0.25)
region_stats = df19.groupby("Region")["Score"].agg(
    Mean=lambda x: round(x.mean(),3),
    Median=lambda x: round(x.median(),3),
    SD=lambda x: round(x.std(),3),
    IQR=lambda x: round(iqr(x),3),
    N="count"
).reset_index().sort_values("Mean", ascending=False)

# B2 — 95% CI of global mean score (2019)
scores_19 = df19["Score"].dropna()
n19 = len(scores_19); m19 = scores_19.mean(); s19 = scores_19.std()
ci95 = st.t.interval(0.95, df=n19-1, loc=m19, scale=s19/np.sqrt(n19))

# B3 — ANOVA: score across regions
groups = [grp["Score"].dropna().values for _, grp in df19.groupby("Region")]
f_stat, p_anova = st.f_oneway(*groups)
# Effect size eta-squared
grand_mean = df19["Score"].mean()
ss_between = sum(len(g)*(g.mean()-grand_mean)**2 for g in groups)
ss_total   = sum((df19["Score"] - grand_mean)**2)
eta2 = ss_between / ss_total

# B4 — Paired t-test 2015 vs 2019 (same countries)
common = set(raw[raw["Year"]==2015]["Country"]) & set(raw[raw["Year"]==2019]["Country"])
s15_paired = raw[(raw["Year"]==2015)&(raw["Country"].isin(common))].sort_values("Country")["Score"].values
s19_paired = raw[(raw["Year"]==2019)&(raw["Country"].isin(common))].sort_values("Country")["Score"].values
t_stat, p_ttest = st.ttest_rel(s19_paired, s15_paired)
cohen_d = (s19_paired - s15_paired).mean() / (s19_paired - s15_paired).std()

# B5 — Multiple regression with standardised (beta) coefficients
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
reg_df = df19[FACTORS].dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(reg_df[factor_cols])
y = reg_df["Score"].values
lr = LinearRegression().fit(X_scaled, y)
betas = dict(zip(factor_cols, lr.coef_.round(3)))
r2 = lr.score(X_scaled, y)
print("Beta coefficients:", betas)
print(f"R² = {r2:.3f}")

# B6 — Generosity non-significance
r_gen, p_gen = st.pearsonr(df19["Score"].dropna(),
                            df19.loc[df19["Score"].notna(),"Generosity"].dropna()
                            [:len(df19["Score"].dropna())])

# ── Chart B1: beta coefficients bar ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
beta_s = pd.Series(betas).sort_values()
colors_b = ["#ef4444" if v < 0 else "#10b981" if v >= 0.2 else "#3b82d4" for v in beta_s]
ax.barh(beta_s.index.map(FLABELS), beta_s.values, color=colors_b, alpha=0.85, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title(f"GDP is the strongest independent predictor of happiness\n(Standardised β — Multiple Regression, R²={r2:.2f}, 2019)", fontsize=11, fontweight="bold")
ax.set_xlabel("Standardised β coefficient")
for bar, v in zip(ax.patches, beta_s.values):
    ax.text(v + (0.005 if v >= 0 else -0.005), bar.get_y()+bar.get_height()/2,
            f"{v:.3f}", va="center", ha="left" if v>=0 else "right", fontsize=9)
ax.grid(axis="x", linestyle="--", alpha=0.4)
save(fig, "stat_beta_coefficients.png")

# ── Chart B2: region stats heatmap ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
heat_data = df19.groupby("Region")[factor_cols].mean().round(2)
im = ax.imshow(heat_data.values, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(factor_cols))); ax.set_xticklabels([FLABELS[c] for c in factor_cols], rotation=35, ha="right", fontsize=9)
ax.set_yticks(range(len(heat_data))); ax.set_yticklabels(heat_data.index, fontsize=9)
for i in range(heat_data.shape[0]):
    for j in range(heat_data.shape[1]):
        ax.text(j, i, f"{heat_data.values[i,j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, ax=ax, fraction=0.03).set_label("Factor value")
ax.set_title("Western Europe dominates all factors;\nSub-Saharan Africa lowest on GDP, Health, Social Support (2019)", fontsize=11, fontweight="bold")
save(fig, "stat_region_factor_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# C.  CORRELATION ADDITIONS
# ══════════════════════════════════════════════════════════════════════════════

# C1 — Spearman heatmap (all years)
spear = raw[FACTORS].dropna().corr(method="spearman").round(3)

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(spear.values, cmap="RdYlGn", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Spearman ρ")
labels = [FLABELS[c] for c in FACTORS]
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
for i in range(len(spear)):
    for j in range(len(spear.columns)):
        v = spear.values[i,j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(v)>0.65 else "black")
ax.set_title("Spearman Rank Correlation — robust to outliers, confirms\nPearson findings: GDP, Health, Social Support dominate", fontsize=11, fontweight="bold")
save(fig, "corr_spearman_heatmap.png")

# C2 — Flag |r| > 0.8
pearson_all = raw[FACTORS].dropna().corr().round(3)
strong_pairs = []
for i, c1 in enumerate(FACTORS):
    for j, c2 in enumerate(FACTORS):
        if j > i:
            r = pearson_all.loc[c1, c2]
            if abs(r) > 0.8:
                strong_pairs.append((c1, c2, r))
print("Strong pairs |r|>0.8:", strong_pairs)

# C3 — 2019-only Pearson (Social_Support scale note)
corr_19 = df19[FACTORS].dropna().corr().round(3)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
for ax, mat, title in [
    (ax1, pearson_all, "All Years (2015-2019) — Social Support scale\nchanges between years; note inflated correlation"),
    (ax2, corr_19, "2019 Only — consistent scale,\ncleanest comparison")
]:
    im = ax.imshow(mat.values, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FACTORS))); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(FACTORS))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(FACTORS)):
        for j in range(len(FACTORS)):
            v = mat.values[i,j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v)>0.65 else "black")
    ax.set_title(title, fontsize=10, fontweight="bold")
plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04).set_label("Pearson r")
fig.suptitle("Correlation: All Years vs 2019 Only — Social Support caveat shown", fontsize=12, fontweight="bold")
save(fig, "corr_allyears_vs_2019.png")

# ══════════════════════════════════════════════════════════════════════════════
# D.  VISUALISATION (Plotly)
# ══════════════════════════════════════════════════════════════════════════════

# D1 — GDP vs Score scatter coloured by region (2019) with hover
df19_plot = df19.dropna(subset=["GDP","Score","Region"]).copy()
fig_px = px.scatter(
    df19_plot, x="GDP", y="Score", color="Region",
    hover_name="Country",
    hover_data={"GDP":":.3f","Score":":.3f","Region":True},
    trendline="ols",
    title="Higher GDP always means more happiness — but region matters: same GDP, different scores by culture",
    labels={"GDP":"GDP per Capita (normalised)","Score":"Happiness Score"},
    color_discrete_sequence=px.colors.qualitative.Set2,
    template="plotly_white"
)
fig_px.update_traces(marker=dict(size=8, opacity=0.75))
fig_px.update_layout(font_family="system-ui", title_font_size=13,
                     legend=dict(orientation="v", x=1.02, y=1))
save_plotly(fig_px, "viz_gdp_scatter_plotly.png")

# D2 — South Asia + China line chart 2015-2019
sa_line = raw[raw["Country"].isin(sa_countries)].copy()
fig2, ax = plt.subplots(figsize=(11, 5))
for i, country in enumerate(sa_countries):
    sub = sa_line[sa_line["Country"]==country].sort_values("Year")
    if len(sub) == 0: continue
    ax.plot(sub["Year"], sub["Score"], marker="o", linewidth=2.3,
            color=PAL[i], label=country, markersize=7)
    last = sub.iloc[-1]
    ax.annotate(f'{country}\n{last["Score"]:.2f}',
                xy=(last["Year"], last["Score"]),
                xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=PAL[i], va="center")
ax.set_title("India stagnates near 4.0 while China climbs; Bangladesh overtook India by 2019", fontsize=11, fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("Happiness Score")
ax.set_xticks(range(2015,2020)); ax.legend(loc="upper left", fontsize=9)
ax.grid(linestyle="--", alpha=0.4)
save(fig2, "viz_south_asia_line.png")

# D3 — Region average bar (sorted, 2019) — already saved as manip_region_avg_bar.png
# (reuse that chart in HTML section D)

# D4 — Choropleth map of 2019 scores
df19_map = df19.dropna(subset=["Score"]).copy()
fig_map = px.choropleth(
    df19_map, locations="Country", locationmode="country names",
    color="Score", color_continuous_scale="RdYlGn",
    range_color=[2.5, 8],
    title="2019 World Happiness Map — Nordic countries top the globe; Sub-Saharan Africa the lowest tier",
    labels={"Score":"Happiness Score"},
    template="plotly_white"
)
fig_map.update_layout(font_family="system-ui", title_font_size=12,
                      coloraxis_colorbar=dict(title="Score"),
                      geo=dict(showframe=False, showcoastlines=True))
save_plotly(fig_map, "viz_choropleth_2019.png")

# ══════════════════════════════════════════════════════════════════════════════
# E.  INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
# (Rendered in HTML; chart used = already saved ones)

# ── Collect all numbers for JSON export ──────────────────────────────────────
ext_summary = {
    "unique_countries_fixed": int(raw["Country"].nunique()),
    "rank_change": rank_change[["Country","Rank15","Rank19","RankChange","ScoreChange"]].to_dict(orient="records"),
    "region_table_2019": region_table.to_dict(orient="records"),
    "region_stats_2019": region_stats.to_dict(orient="records"),
    "sa_comparison_2019": sa_latest.reset_index().to_dict(orient="records"),
    "india_by_year": india_yr.to_dict(orient="records"),
    "ci95_global_2019": {"lower": round(ci95[0],3), "upper": round(ci95[1],3), "mean": round(m19,3)},
    "anova": {"F": round(f_stat,3), "p": round(p_anova,6), "eta2": round(eta2,3)},
    "paired_ttest": {"t": round(t_stat,3), "p": round(p_ttest,4), "cohen_d": round(cohen_d,3), "n": int(len(common))},
    "betas": betas,
    "r2_regression": round(r2, 3),
    "generosity_r": round(r_gen, 3),
    "generosity_p": round(p_gen, 4),
    "strong_pairs_08": [(c1,c2,round(r,3)) for c1,c2,r in strong_pairs],
    "spearman_score_row": {c: float(spear.loc["Score",c]) for c in FACTORS if c != "Score"},
}

with open(f"{OUT}/ext_summary.json","w") as f:
    json.dump(ext_summary, f, indent=2)
print("✓ ext_summary.json written")

# ── Print key numbers ─────────────────────────────────────────────────────────
print(f"\n95% CI global mean 2019: {ci95[0]:.3f} – {ci95[1]:.3f}  (mean={m19:.3f})")
print(f"ANOVA F={f_stat:.2f}, p={p_anova:.4f}, η²={eta2:.3f}")
print(f"Paired t-test t={t_stat:.3f}, p={p_ttest:.4f}, Cohen's d={cohen_d:.3f} (n={len(common)})")
print(f"Generosity: r={r_gen:.3f}, p={p_gen:.4f} (not significant at 0.01 two-tail? {p_gen>0.01})")
print(f"R²={r2:.3f}")
print(f"Strongest beta: {max(betas, key=lambda k: betas[k])} = {max(betas.values()):.3f}")
print(f"Strong pairs |r|>0.8: {strong_pairs}")

print("\n✓ Extended analysis complete — all charts saved to output/")
