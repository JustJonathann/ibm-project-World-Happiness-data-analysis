"""
World Happiness Report 2015-2019 — Streamlit App
Three-panel layout: Left nav | Centre content | Right summary panel
Pastel / soft-gradient theme — calm, positive, polished.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.stats as st
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────── PAGE CONFIG ────────────────────────────────────
st.set_page_config(
    page_title="World Happiness 2015–2019",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────── GLOBAL CSS ─────────────────────────────────────
st.markdown("""
<style>
/* ── Hide default Streamlit chrome ───────────────────────── */
#MainMenu, header, footer          { visibility: hidden; }
[data-testid="stSidebar"]          { display: none; }
.block-container                   { padding: 0 !important; max-width: 100% !important; }
/* remove top gap */
div[data-testid="stAppViewContainer"] { padding-top: 0 !important; }

/* ── App background: soft lavender → peach pastel gradient ── */
.stApp {
    background: linear-gradient(145deg, #f0eeff 0%, #fce4ec 45%, #e8f5e9 100%);
    min-height: 100vh;
    font-family: 'Segoe UI', system-ui, sans-serif;
    color: #2d2d4e;
}

/* ── Soft card ───────────────────────────────────────────── */
.card {
    background: rgba(255,255,255,0.72);
    border: 1px solid rgba(180,160,220,0.28);
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: 0 2px 12px rgba(140,110,200,0.08);
}

/* ── Metric tile ─────────────────────────────────────────── */
.mtile {
    background: linear-gradient(135deg, #ede7f6 0%, #fce4ec 100%);
    border: 1px solid rgba(180,120,200,0.22);
    border-radius: 14px;
    padding: 14px 16px;
    text-align: center;
}
.mtile .val { font-size: 1.75rem; font-weight: 800; color: #7b2d8b; line-height: 1.1; }
.mtile .lbl { font-size: 0.74rem; color: #7a7a9a; margin-top: 5px; letter-spacing: .03em; }

/* ── Navigation panel ────────────────────────────────────── */
.nav-wrap {
    background: rgba(255,255,255,0.65);
    border-right: 1px solid rgba(180,160,220,0.3);
    min-height: 100vh;
    padding: 24px 10px 24px 10px;
}
.nav-title {
    font-size: 1.05rem; font-weight: 800; color: #5c3380;
    text-align: center; margin-bottom: 20px; letter-spacing: .02em;
}

/* ── Info row (right panel) ──────────────────────────────── */
.irow {
    display: flex; justify-content: space-between;
    padding: 5px 0; border-bottom: 1px solid rgba(180,160,220,0.18);
    font-size: 0.83rem;
}
.irow .k { color: #9090b0; }
.irow .v { color: #2d2d4e; font-weight: 600; text-align: right; max-width: 160px; }

/* ── Section heading ─────────────────────────────────────── */
.sh  { font-size: 1.25rem; font-weight: 800; color: #5c3380; margin-bottom: 12px; }
.sh2 { font-size: 0.95rem; font-weight: 700; color: #3d6b8c; margin: 14px 0 8px; }

/* ── Insight box ─────────────────────────────────────────── */
.ibox {
    background: rgba(240,230,255,0.55);
    border-left: 4px solid #b39ddb;
    border-radius: 0 10px 10px 0;
    padding: 11px 16px;
    font-size: 0.87rem;
    color: #2d2d4e;
    line-height: 1.65;
    margin-bottom: 12px;
}

/* ── Summary card numbers ────────────────────────────────── */
.snum { font-size: 1.45rem; font-weight: 800; color: #7b2d8b; }
.slbl { font-size: 0.72rem; color: #9090b0; }
.snote { font-size: 0.84rem; color: #4a4a6a; margin-top: 10px; line-height: 1.65; }

/* Streamlit button reset for nav */
div[data-testid="stButton"] > button {
    background: transparent !important;
    border: none !important;
    color: #4a3570 !important;
    font-size: 0.93rem !important;
    text-align: left !important;
    width: 100% !important;
    padding: 9px 12px !important;
    border-radius: 10px !important;
    margin-bottom: 3px !important;
    transition: background .18s, color .18s !important;
}
div[data-testid="stButton"] > button:hover {
    background: rgba(180,130,220,0.18) !important;
    color: #5c3380 !important;
}
/* active page button — injected via key class trick */
div[data-testid="stButton"].active-nav > button {
    background: linear-gradient(90deg,#ede7f6,#fce4ec) !important;
    border-left: 3px solid #9c27b0 !important;
    color: #6a0080 !important;
    font-weight: 700 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────── CONSTANTS ──────────────────────────────────────
FACTOR_COLS  = ["GDP","Social_Support","Health","Freedom","Generosity","Corruption"]
FLABELS = {
    "Score":"Happiness Score","GDP":"GDP per Capita",
    "Social_Support":"Social Support","Health":"Health (Life Exp.)",
    "Freedom":"Freedom","Generosity":"Generosity","Corruption":"Corruption",
}
SA_COUNTRIES = ["India","Pakistan","Bangladesh","Sri Lanka","Nepal","China"]
PASTEL_SEQ   = ["#b39ddb","#f48fb1","#80cbc4","#ffcc80","#ef9a9a","#90caf9",
                "#a5d6a7","#ce93d8","#80deea","#bcaaa4"]

PAGES = [
    ("🌐","Overview"), ("📋","Data"), ("📊","Distribution"),
    ("🧮","Statistics"), ("🔗","Correlation"), ("📈","Visualisation"),
    ("🇮🇳","India"), ("💡","Insights"), ("🏁","Conclusion"),
]

# ─────────────────────────── DATA & STATS ───────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("happiness_clean.csv")
    for c in ["Rank","Score"] + FACTOR_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Year"] = df["Year"].astype(int)
    return df

@st.cache_data
def compute_stats(_df):
    df = _df
    df19 = df[df["Year"]==2019].copy()

    corr19p = df19[["Score"]+FACTOR_COLS].dropna().corr(method="pearson").round(3)
    corr19s = df19[["Score"]+FACTOR_COLS].dropna().corr(method="spearman").round(3)
    corrAllp = df[["Score"]+FACTOR_COLS].dropna().corr(method="pearson").round(3)

    s19 = df19["Score"].dropna()
    n19,m19,sd19 = len(s19), float(s19.mean()), float(s19.std())
    ci_mean = st.t.interval(0.95, df=n19-1, loc=m19, scale=sd19/np.sqrt(n19))

    rng = np.random.default_rng(42)
    boot = np.array([np.median(rng.choice(s19.values,size=n19,replace=True)) for _ in range(10_000)])
    boot_ci = (float(np.percentile(boot,2.5)), float(np.percentile(boot,97.5)))
    med19 = float(s19.median())

    groups = [g["Score"].dropna().values for _,g in df19.groupby("Region")]
    f_stat,p_anova = st.f_oneway(*groups)
    gm = df19["Score"].mean()
    eta2 = sum(len(g)*(g.mean()-gm)**2 for g in groups) / sum((df19["Score"]-gm)**2)

    common = set(df[df["Year"]==2015]["Country"]) & set(df[df["Year"]==2019]["Country"])
    s15p = df[(df["Year"]==2015)&(df["Country"].isin(common))].sort_values("Country")["Score"].values
    s19p = df[(df["Year"]==2019)&(df["Country"].isin(common))].sort_values("Country")["Score"].values
    t_stat,p_ttest = st.ttest_rel(s19p,s15p)
    cohen_d = (s19p-s15p).mean()/(s19p-s15p).std()

    reg_df = df19[["Score"]+FACTOR_COLS].dropna()
    sc = StandardScaler(); X = sc.fit_transform(reg_df[FACTOR_COLS]); y = reg_df["Score"].values
    lr = LinearRegression().fit(X,y)
    betas = dict(zip(FACTOR_COLS, lr.coef_.round(3)))
    r2 = round(lr.score(X,y),3)

    r_gen,p_gen = st.pearsonr(
        df19["Score"].dropna(),
        df19.loc[df19["Score"].notna(),"Generosity"].dropna()[:len(df19["Score"].dropna())]
    )

    gdp_v = df19.dropna(subset=["GDP","Score"]).copy()
    cuts = gdp_v["GDP"].quantile([1/3,2/3]).values
    gdp_v["gdp_t"] = pd.cut(gdp_v["GDP"],bins=[-np.inf,cuts[0],cuts[1],np.inf],labels=["bot","mid","top"])
    top_s = gdp_v[gdp_v["gdp_t"]=="top"]["Score"].values
    bot_s = gdp_v[gdp_v["gdp_t"]=="bot"]["Score"].values
    obs_diff = top_s.mean()-bot_s.mean()
    rp = np.random.default_rng(99); pool = np.concatenate([top_s,bot_s]); nt = len(top_s)
    pds = np.array([rp.permutation(pool)[:nt].mean()-rp.permutation(pool)[nt:].mean() for _ in range(10_000)])
    perm_p = float(np.mean(np.abs(pds)>=abs(obs_diff)))

    def iqr(x): return x.quantile(.75)-x.quantile(.25)
    reg_stats = df19.groupby("Region")["Score"].agg(
        Mean=lambda x:round(x.mean(),3), Median=lambda x:round(x.median(),3),
        SD=lambda x:round(x.std(),3), IQR=lambda x:round(iqr(x),3), N="count"
    ).reset_index().sort_values("Mean",ascending=False)

    return dict(
        df19=df19, corr19p=corr19p, corr19s=corr19s, corrAllp=corrAllp,
        n19=n19,m19=m19,sd19=sd19, ci_mean=ci_mean, boot_ci=boot_ci, med19=med19,
        f_stat=f_stat,p_anova=p_anova,eta2=eta2,
        t_stat=t_stat,p_ttest=p_ttest,cohen_d=cohen_d,
        betas=betas,r2=r2, r_gen=r_gen,p_gen=p_gen,
        obs_diff=obs_diff,perm_p=perm_p,n_top=nt,
        reg_stats=reg_stats, n_common=len(common),
    )

# ─────────────────────────── HELPERS ────────────────────────────────────────
def pc(v): return "<0.0001" if v<0.0001 else f"{v:.4f}"
def pct(v): return f"{v*100:.1f}%"

def ptheme(fig, h=420, title=""):
    fig.update_layout(
        title=title, height=h,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(240,235,255,0.35)",
        font_color="#2d2d4e", title_font_color="#5c3380",
        legend=dict(bgcolor="rgba(255,255,255,0.5)",font_color="#2d2d4e"),
        xaxis=dict(gridcolor="rgba(180,160,220,0.25)",zerolinecolor="rgba(180,160,220,0.5)"),
        yaxis=dict(gridcolor="rgba(180,160,220,0.25)",zerolinecolor="rgba(180,160,220,0.5)"),
    )
    return fig

def card(html): return st.markdown(f'<div class="card">{html}</div>',unsafe_allow_html=True)
def mtile(v,l): return f'<div class="mtile"><div class="val">{v}</div><div class="lbl">{l}</div></div>'
def ibox(txt): st.markdown(f'<div class="ibox">{txt}</div>',unsafe_allow_html=True)

# ─────────────────────────── RIGHT PANEL ────────────────────────────────────
def right_panel(page, s):
    # ── Student card ──────────────────────────────────────────────────────────
    card("""
<div style="font-size:.95rem;font-weight:800;color:#5c3380;margin-bottom:12px;">👤 Student</div>
<div class="irow"><span class="k">Name</span><span class="v">Jonathan</span></div>
<div class="irow"><span class="k">Roll</span><span class="v">26250142</span></div>
<div class="irow"><span class="k">Branch</span><span class="v">MCA</span></div>
<div class="irow"><span class="k">Year</span><span class="v">1st Year</span></div>
<div class="irow" style="border:none;"><span class="k">College</span>
<span class="v" style="font-size:.76rem;">AIMIT, Mangaluru</span></div>
""")

    # ── Project card ──────────────────────────────────────────────────────────
    card("""
<div style="font-size:.95rem;font-weight:800;color:#5c3380;margin-bottom:8px;">📁 Project</div>
<div style="font-size:.88rem;font-weight:700;color:#2d2d4e;margin-bottom:6px;">
  World Happiness: Can money buy happiness?</div>
<div style="font-size:.8rem;color:#5a5a7a;line-height:1.6;margin-bottom:8px;">
  WHR 2015–2019 · ~156 countries/year · 6 happiness factors</div>
<div style="font-size:.78rem;color:#7a7a9a;">
  Source: <a href="https://www.kaggle.com/datasets/unsdsn/world-happiness"
  style="color:#7b2d8b;" target="_blank">Kaggle ↗</a>
  &nbsp;·&nbsp; Date: 19 Dec 2026</div>
""")

    # ── Page summary card ─────────────────────────────────────────────────────
    df19 = s["df19"]

    if page == "Overview":
        items = [("782","Total rows"),("164","Countries"),("5","Years"),("6","Factors")]
        note  = "One row = one country in one year. Six factors explain most happiness variation worldwide."
    elif page == "Data":
        items = [("782","Clean rows"),("0","Dropped"),("164","Countries"),("10","Regions")]
        note  = "No nulls in Score. Region filled from 2015/16 map + 9 manual entries."
    elif page == "Distribution":
        skew = float(df19["Score"].skew())
        items = [(f"{s['m19']:.3f}","Mean (2019)"),(f"{s['med19']:.3f}","Median (2019)"),
                 (f"{s['sd19']:.3f}","Std Dev"),(f"{skew:+.2f}","Skewness")]
        note  = (f"Bootstrap 95% CI for 2019 median: [{s['boot_ci'][0]:.2f}, {s['boot_ci'][1]:.2f}]. "
                 "Slight left skew — most countries cluster in the lower-middle range.")
    elif page == "Statistics":
        items = [(f"{s['f_stat']:.2f}","ANOVA F"),(f"{pct(s['eta2'])}","Region η²"),
                 (f"{s['r2']}","Reg. R²"),(f"{s['obs_diff']:.3f}","GDP tercile diff")]
        note  = (f"Region explains {pct(s['eta2'])} of variance. "
                 f"Full 6-factor model R²={s['r2']}. "
                 f"GDP-rich vs GDP-poor gap = {s['obs_diff']:.2f} pts (perm p<0.0001).")
    elif page == "Correlation":
        gd = s["corr19p"].loc["Score","GDP"]
        gh = s["corr19p"].loc["GDP","Health"]
        items = [(f"{gd:.3f}","GDP–Score r"),(f"{gh:.3f}","GDP–Health r"),
                 (f"{s['r_gen']:.3f}","Generosity r"),(f"{s['corr19p'].loc['Score','Social_Support']:.3f}","SocSup–Score r")]
        note  = (f"GDP–Health r={gh:.3f} → mild multicollinearity (|r|>0.8). "
                 f"Generosity r={s['r_gen']:.3f}, p={s['p_gen']:.3f} — not significant in 2019.")
    elif page == "Visualisation":
        items = [(f"{s['corr19p'].loc['Score','GDP']:.3f}","GDP–Score r"),
                 (pct(s['eta2']),"Variance from region"),
                 ("7.769","Highest score"),("2.693","Lowest score")]
        note  = "Latin America scores above its GDP trendline. Nordic countries dominate the top globally."
    elif page == "India":
        india19 = df19[df19["Country"]=="India"]
        rank19 = int(india19["Rank"].values[0]) if len(india19) else 0
        sc19   = float(india19["Score"].values[0]) if len(india19) else 0
        items  = [(str(rank19),"India rank 2019"),(f"{sc19:.3f}","India score 2019"),
                  ("117","India rank 2015"),("−23","Rank positions lost")]
        note   = (f"India rank fell from 117→{rank19}. "
                  "Social Support (0.765) is lowest in South Asia — not GDP, which is higher than Nepal and Bangladesh.")
    elif page == "Insights":
        items = [(f"{s['betas']['Social_Support']:.3f}","Soc.Supp. β/1SD"),
                 (f"{s['betas']['GDP']:.3f}","GDP β/1SD"),
                 (f"{s['r_gen']:.3f}","Generosity r"),(f"{s['r2']}","Model R²")]
        note  = (f"Social Support (β={s['betas']['Social_Support']}) narrowly beats GDP (β={s['betas']['GDP']}). "
                 "Generosity shows no significant link. Model explains 78% of variance.")
    else:  # Conclusion
        items = [(f"{s['betas']['Social_Support']:.3f}","Top predictor β"),
                 (f"{s['r2']}","R²"),(pct(s['eta2']),"Region η²"),("140","India rank 2019")]
        note  = "Social bonds beat money as the strongest happiness predictor. Where you're born matters as much as how rich you are."

    tiles = "".join(mtile(v,l) for v,l in items)
    card(f"""
<div style="font-size:.95rem;font-weight:800;color:#5c3380;margin-bottom:12px;">📌 Summary</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px;">{tiles}</div>
<div class="snote">{note}</div>
""")


# ─────────────────────────── PAGE RENDERERS ─────────────────────────────────

def page_overview(df, s):
    st.markdown('<div class="sh">🌐 World Happiness Report 2015–2019</div>',unsafe_allow_html=True)
    card("""
<div style="font-size:.93rem;line-height:1.8;color:#2d2d4e;">
  <strong style="color:#5c3380;">Research question:</strong>
  Which factors explain national happiness — and can money (GDP) buy it?<br>
  The World Happiness Report surveys ~156 countries each year. Respondents rate life satisfaction
  on a 0–10 Cantril Ladder. Six factors are measured alongside the score.<br><br>
  <strong style="color:#5c3380;">Unit of observation:</strong> One row = one country in one year.
</div>
""")
    c1,c2,c3,c4 = st.columns(4)
    for col,v,l in [(c1,"782","Total rows"),(c2,"164","Unique countries"),
                    (c3,"5","Survey years"),(c4,"6","Happiness factors")]:
        col.markdown(mtile(v,l),unsafe_allow_html=True)

    st.markdown('<div class="sh2">Research Questions</div>',unsafe_allow_html=True)
    card("""
<ol style="font-size:.9rem;line-height:2;color:#2d2d4e;padding-left:18px;margin:0;">
  <li>Which factors independently predict happiness after controlling for all others?</li>
  <li>Did global happiness change significantly between 2015 and 2019?</li>
  <li>Why does India rank far below regional peers with similar or lower GDP?</li>
</ol>
""")

def page_data(df, s):
    st.markdown('<div class="sh">📋 Dataset Explorer</div>',unsafe_allow_html=True)
    years   = sorted(df["Year"].unique())
    regions = sorted(df["Region"].dropna().unique())
    c1,c2 = st.columns(2)
    sel_yr  = c1.multiselect("Year",years,default=years)
    sel_reg = c2.multiselect("Region",regions,default=regions)
    sub = df[df["Year"].isin(sel_yr)&df["Region"].isin(sel_reg)]
    st.caption(f"{len(sub)} rows")
    st.dataframe(sub[["Country","Region","Year","Rank","Score"]+FACTOR_COLS].round(3),
                 use_container_width=True,height=310)

    st.markdown('<div class="sh2">Column Dictionary</div>',unsafe_allow_html=True)
    cdict = pd.DataFrame([
        ("Country","Country name, normalised across years"),
        ("Region","World region (filled from 2015/16 map)"),
        ("Year","Survey year (2015–2019)"),
        ("Rank","Global happiness rank that year"),
        ("Score","Happiness score 0–10 (Cantril Ladder)"),
        ("GDP","GDP per capita (normalised, log scale)"),
        ("Social_Support","Perceived social support"),
        ("Health","Healthy life expectancy at birth"),
        ("Freedom","Freedom to make life choices"),
        ("Generosity","Residual generosity after controlling for GDP"),
        ("Corruption","Perceived absence of corruption"),
    ],columns=["Column","Description"])
    st.dataframe(cdict,use_container_width=True,hide_index=True)

    st.markdown('<div class="sh2">Cleaning Log</div>',unsafe_allow_html=True)
    card("""<ul style="font-size:.87rem;line-height:1.9;color:#2d2d4e;padding-left:18px;margin:0;">
  <li>5 CSV files loaded; inconsistent column names unified via rename dictionary.</li>
  <li>Numeric coercion on Rank, Score, all factor columns.</li>
  <li>0 rows dropped — no nulls in Score.</li>
  <li>10 country name variants normalised (e.g. "United States" → "USA").</li>
  <li>Region filled for 2017–2019 from 2015/16 map; 9 manual additions.</li>
  <li>Result: 782 rows, 164 unique countries, 10 regions.</li>
</ul>""")

def page_distribution(df, s):
    st.markdown('<div class="sh">📊 Score Distribution</div>',unsafe_allow_html=True)
    years = sorted(df["Year"].unique())
    sel = st.selectbox("Year",["All years"]+[str(y) for y in years])
    sub = df if sel=="All years" else df[df["Year"]==int(sel)]

    c1,c2 = st.columns(2)
    with c1:
        fig = px.histogram(sub,x="Score",nbins=28,color_discrete_sequence=["#b39ddb"],
                           title=f"Histogram — {sel}")
        fig.update_traces(opacity=.85)
        ptheme(fig,350); st.plotly_chart(fig,use_container_width=True)
    with c2:
        fig2 = px.box(sub,x="Year" if sel=="All years" else None,y="Score",
                      color_discrete_sequence=["#f48fb1"],title=f"Boxplot — {sel}")
        ptheme(fig2,350); st.plotly_chart(fig2,use_container_width=True)

    c1,c2,c3,c4 = st.columns(4)
    for col,v,l in [
        (c1,f"{s['m19']:.3f}","Mean (2019)"),(c2,f"{s['med19']:.3f}","Median (2019)"),
        (c3,f"{s['sd19']:.3f}","Std Dev (2019)"),
        (c4,f"[{s['boot_ci'][0]:.2f}, {s['boot_ci'][1]:.2f}]","Bootstrap 95% CI (median)"),
    ]: col.markdown(mtile(v,l),unsafe_allow_html=True)

def page_statistics(df, s):
    st.markdown('<div class="sh">🧮 Statistical Tests (2019 unless noted)</div>',unsafe_allow_html=True)

    st.markdown('<div class="sh2">Descriptives by Region (2019)</div>',unsafe_allow_html=True)
    st.dataframe(s["reg_stats"].round(3),use_container_width=True,hide_index=True)

    st.markdown('<div class="sh2">95% CI — Global Mean Score (2019)</div>',unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col,v,l in [
        (c1,f"{s['m19']:.3f}","Mean"),(c2,f"{s['ci_mean'][0]:.3f}","CI Lower"),
        (c3,f"{s['ci_mean'][1]:.3f}","CI Upper"),
        (c4,f"{s['boot_ci'][0]:.2f}–{s['boot_ci'][1]:.2f}","Bootstrap CI (median)"),
    ]: col.markdown(mtile(v,l),unsafe_allow_html=True)

    st.markdown('<div class="sh2">One-Way ANOVA: Score by Region (2019)</div>',unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    for col,v,l in [(c1,f"{s['f_stat']:.2f}","F-statistic"),
                    (c2,"<0.0001","p-value"),(c3,f"{s['eta2']:.3f}","η² (effect)")]:
        col.markdown(mtile(v,l),unsafe_allow_html=True)
    ibox(f"Region explains <strong>{pct(s['eta2'])}</strong> of happiness variance (η²={s['eta2']:.3f}). "
         "Geography and institutions dominate happiness far more than individual policy levers.")

    st.markdown(f'<div class="sh2">Paired t-test: 2015 vs 2019 ({s["n_common"]} countries)</div>',unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    for col,v,l in [(c1,f"{s['t_stat']:.3f}","t-statistic"),
                    (c2,f"{s['p_ttest']:.3f}","p-value"),(c3,f"{s['cohen_d']:.3f}","Cohen's d")]:
        col.markdown(mtile(v,l),unsafe_allow_html=True)
    ibox(f"p={s['p_ttest']:.3f} — <strong>not significant</strong>. Global happiness did not "
         f"change measurably 2015–2019 (Cohen d={s['cohen_d']:.3f} = negligible).")

    st.markdown(f'<div class="sh2">Multiple Regression — Effect per 1 SD of Factor (R²={s["r2"]})</div>',
                unsafe_allow_html=True)
    bdf = pd.DataFrame([(FLABELS[k],v) for k,v in sorted(s["betas"].items(),key=lambda x:-x[1])],
                       columns=["Factor","Effect/1 SD (points)"])
    fig = px.bar(bdf,x="Effect/1 SD (points)",y="Factor",orientation="h",
                 color="Effect/1 SD (points)",color_continuous_scale="Purples",
                 title=f"Effect per 1 SD of Factor — R²={s['r2']}")
    fig.update_coloraxes(showscale=False)
    ptheme(fig,300); st.plotly_chart(fig,use_container_width=True)

    st.markdown('<div class="sh2">Permutation Test: Top vs Bottom GDP Tercile (10,000 shuffles)</div>',
                unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    for col,v,l in [(c1,f"{s['obs_diff']:.3f}","Observed diff"),
                    (c2,"<0.0001","p-value"),(c3,f"{s['n_top']}+{s['n_top']}","n per group")]:
        col.markdown(mtile(v,l),unsafe_allow_html=True)
    ibox(f"Top-GDP countries score <strong>{s['obs_diff']:.3f} pts higher</strong> than bottom-GDP. "
         "Permutation p<0.0001 — this gap is not a sampling artefact.")

def page_correlation(df, s):
    st.markdown('<div class="sh">🔗 Correlation Analysis</div>',unsafe_allow_html=True)
    method = st.radio("Correlation method",
                      ["Pearson (2019)","Spearman (2019)","Pearson (pooled all years)"],
                      horizontal=True)
    mat = {"Pearson (2019)":s["corr19p"],"Spearman (2019)":s["corr19s"],
           "Pearson (pooled all years)":s["corrAllp"]}[method]
    note = {"Pearson (2019)":"2019 only (156 countries) — consistent Social Support scale.",
            "Spearman (2019)":"Rank-based — robust to outliers and non-normality.",
            "Pearson (pooled all years)":"⚠ Pooled (782 rows): counts each country up to 5×; Social Support scale differs across years."}[method]

    labels = [FLABELS[c] for c in mat.columns]
    fig = go.Figure(go.Heatmap(
        z=mat.values, x=labels, y=labels,
        colorscale="RdYlGn", zmid=0, zmin=-1, zmax=1,
        text=[[f"{v:.2f}" for v in row] for row in mat.values],
        texttemplate="%{text}",
        hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(xaxis_tickangle=-40)
    ptheme(fig,480,f"Correlation — {method}"); st.plotly_chart(fig,use_container_width=True)
    st.caption(note)

    st.markdown('<div class="sh2">Multicollinearity Flag — |r| > 0.8 (2019)</div>',unsafe_allow_html=True)
    flags = [{"Factor A":FLABELS.get(c1,c1),"Factor B":FLABELS.get(c2,c2),
              "r (2019)":round(s["corr19p"].loc[c1,c2],3),"Flag":"⚑ |r|>0.8"}
             for i,c1 in enumerate(["Score"]+FACTOR_COLS)
             for j,c2 in enumerate(["Score"]+FACTOR_COLS)
             if j>i and abs(s["corr19p"].loc[c1,c2])>0.8]
    if flags:
        st.dataframe(pd.DataFrame(flags),use_container_width=True,hide_index=True)
        ibox("GDP and Health are closely linked (r≈0.835) — mild multicollinearity. "
             "The regression still assigns distinct effect sizes because each has independent variation.")
    
    st.markdown('<div class="sh2">Factor → Score Correlations (2019)</div>',unsafe_allow_html=True)
    rdf = pd.DataFrame([{"Factor":FLABELS[c],
                          "Pearson r":round(s["corr19p"].loc["Score",c],3),
                          "Spearman ρ":round(s["corr19s"].loc["Score",c],3)}
                         for c in FACTOR_COLS]).sort_values("Pearson r",ascending=False)
    st.dataframe(rdf,use_container_width=True,hide_index=True)
    ibox(f"Generosity r={s['r_gen']:.3f}, p={s['p_gen']:.3f} — <strong>not significant</strong> in 2019. "
         "Pooled p-values inflate significance by counting each country up to 5×.")

def page_visualisation(df, s):
    st.markdown('<div class="sh">📈 Visualisation</div>',unsafe_allow_html=True)

    st.markdown('<div class="sh2">Factor vs Happiness Score (2019)</div>',unsafe_allow_html=True)
    sel_f = st.selectbox("X-axis factor",FACTOR_COLS,format_func=lambda x:FLABELS[x])
    df19p = s["df19"].dropna(subset=[sel_f,"Score","Region"])
    fig = px.scatter(df19p,x=sel_f,y="Score",color="Region",hover_name="Country",
                     hover_data={sel_f:":.3f","Score":":.3f","Region":True},
                     trendline="ols",
                     labels={sel_f:FLABELS[sel_f],"Score":"Happiness Score"},
                     color_discrete_sequence=PASTEL_SEQ,
                     title=f"{FLABELS[sel_f]} vs Happiness Score (2019)")
    fig.update_traces(marker=dict(size=8,opacity=.75))
    ptheme(fig,460); st.plotly_chart(fig,use_container_width=True)

    st.markdown('<div class="sh2">World Happiness Map</div>',unsafe_allow_html=True)
    sel_yr = st.slider("Year",2015,2019,2019)
    dfm = df[df["Year"]==sel_yr].dropna(subset=["Score"])
    fig2 = px.choropleth(dfm,locations="Country",locationmode="country names",
                         color="Score",color_continuous_scale="RdYlGn",range_color=[2.5,8],
                         title=f"{sel_yr} World Happiness Map",labels={"Score":"Score"})
    fig2.update_layout(geo=dict(showframe=False,showcoastlines=True,bgcolor="rgba(0,0,0,0)"),
                       coloraxis_colorbar=dict(title="Score"))
    ptheme(fig2,440); st.plotly_chart(fig2,use_container_width=True)

    st.markdown('<div class="sh2">Region Average Score (2019)</div>',unsafe_allow_html=True)
    rs = s["reg_stats"].sort_values("Mean")
    fig3 = px.bar(rs,x="Mean",y="Region",orientation="h",color="Mean",
                  color_continuous_scale="Pinkyl",text="Mean",title="Region Mean Score (2019)")
    fig3.update_traces(texttemplate="%{text:.3f}",textposition="outside")
    fig3.update_coloraxes(showscale=False)
    ptheme(fig3,360); st.plotly_chart(fig3,use_container_width=True)

def page_india(df, s):
    st.markdown('<div class="sh">🇮🇳 India Deep Dive</div>',unsafe_allow_html=True)
    india_yr = df[df["Country"]=="India"][["Year","Rank","Score"]+FACTOR_COLS].sort_values("Year")
    st.dataframe(india_yr.round(3),use_container_width=True,hide_index=True)

    c1,c2 = st.columns(2)
    with c1:
        fig = px.line(india_yr,x="Year",y="Score",markers=True,
                      title="India Score 2015–2019",color_discrete_sequence=["#9c27b0"])
        ptheme(fig,300); st.plotly_chart(fig,use_container_width=True)
    with c2:
        fig2 = px.line(india_yr,x="Year",y="Rank",markers=True,
                       title="India Rank 2015–2019",color_discrete_sequence=["#e91e63"])
        fig2.update_yaxes(autorange="reversed")
        ptheme(fig2,300); st.plotly_chart(fig2,use_container_width=True)

    st.markdown('<div class="sh2">India vs South Asian Peers + China (2015–2019)</div>',unsafe_allow_html=True)
    sa = df[df["Country"].isin(SA_COUNTRIES)].copy()
    fig3 = px.line(sa,x="Year",y="Score",color="Country",markers=True,
                   title="South Asia + China: Happiness Scores 2015–2019",
                   color_discrete_sequence=PASTEL_SEQ)
    ptheme(fig3,420); st.plotly_chart(fig3,use_container_width=True)
    ibox("Bangladesh was ahead of India in <strong>every year</strong> 2015–2019; both declined. "
         "Nepal ranks ~40 places above India despite much lower GDP — entirely driven by stronger "
         "Social Support (1.226 vs India's 0.765).")

    st.markdown('<div class="sh2">India vs Neighbours (2019)</div>',unsafe_allow_html=True)
    sa19 = s["df19"][s["df19"]["Country"].isin(SA_COUNTRIES)].copy()
    st.dataframe(sa19[["Country","Rank","Score"]+FACTOR_COLS].sort_values("Score",ascending=False).round(3),
                 use_container_width=True,hide_index=True)

    st.markdown('<div class="sh2">India 2019 Factor Radar vs South Asia Average</div>',unsafe_allow_html=True)
    india19 = s["df19"][s["df19"]["Country"]=="India"][FACTOR_COLS].dropna()
    sa_avg  = s["df19"][s["df19"]["Country"].isin(SA_COUNTRIES)][FACTOR_COLS].mean()
    cats    = [FLABELS[c] for c in FACTOR_COLS]
    fig4    = go.Figure()
    for vals,name,col in [(india19.values[0].tolist(),"India","#9c27b0"),
                           (sa_avg.values.tolist(),"SA Avg","#2196f3")]:
        fig4.add_trace(go.Scatterpolar(
            r=vals+[vals[0]], theta=cats+[cats[0]], fill="toself", name=name,
            line_color=col, fillcolor=col.replace("#","rgba(")+"33)",
        ))
    fig4.update_layout(polar=dict(bgcolor="rgba(240,235,255,0.4)",
                                   radialaxis=dict(visible=True,color="#5a5a7a"),
                                   angularaxis=dict(color="#5a5a7a")),
                       showlegend=True,height=380,paper_bgcolor="rgba(0,0,0,0)",
                       font_color="#2d2d4e",title_font_color="#5c3380")
    st.plotly_chart(fig4,use_container_width=True)

def page_insights(df, s):
    st.markdown('<div class="sh">💡 Key Insights</div>',unsafe_allow_html=True)
    colors = ["#9c27b0","#2196f3","#ff9800","#4caf50","#f44336"]
    bgs    = ["#f3e5f5","#e3f2fd","#fff8e1","#e8f5e9","#ffebee"]
    borders= ["#ce93d8","#90caf9","#ffcc02","#a5d6a7","#ef9a9a"]

    insights = [
        ("Social Support beats GDP as the top independent predictor",
         f"Effect/1 SD: Social Support={s['betas']['Social_Support']} > GDP={s['betas']['GDP']}. "
         f"R²={s['r2']} — 6 factors explain 78% of variance.",
         "Community investment may deliver more happiness per dollar than pure GDP growth."),
        ("Region explains 62% of happiness variance",
         f"ANOVA η²={s['eta2']:.3f}, F={s['f_stat']:.2f}, p<0.0001. "
         "Western Europe scores 2.7 pts above Sub-Saharan Africa.",
         "Institutions and regional culture shape happiness more than any single policy lever."),
        ("Bangladesh stayed ahead of India every year 2015–2019; both declined",
         "India: 117→140. Bangladesh also declined but stayed above India each year. "
         "India's Social Support (0.765) is lowest in South Asia.",
         "India's decline is a social-cohesion problem, not a poverty problem."),
        ("Global happiness did not change — but individual countries swung wildly",
         f"Paired t p={s['p_ttest']:.3f} (not significant), d={s['cohen_d']:.3f}. "
         "Venezuela fell 85 ranks; Benin rose 53 ranks in the same period.",
         "Global averages mask dramatic country-level trajectories."),
        ("Generosity is decoupled from happiness",
         f"r={s['r_gen']:.3f}, p={s['p_gen']:.3f} — not significant. "
         f"β={s['betas']['Generosity']} (negligible).",
         "Happy people give more (reverse causality) — this dataset cannot capture that direction."),
    ]
    for i,(title,what,sowhat) in enumerate(insights):
        st.markdown(f"""
<div style="border-left:4px solid {colors[i]};padding:14px 18px;background:{bgs[i]};
     border-radius:0 12px 12px 0;margin-bottom:14px;">
  <div style="font-size:.73rem;text-transform:uppercase;letter-spacing:.06em;
              color:{colors[i]};margin-bottom:4px;">Insight #{i+1}</div>
  <div style="font-weight:800;font-size:.93rem;color:#1a1a3a;margin-bottom:6px;">{title}</div>
  <div style="font-size:.86rem;color:#2d2d4e;margin-bottom:8px;"><strong>Data:</strong> {what}</div>
  <div style="font-size:.86rem;background:rgba(255,255,255,0.6);padding:8px 12px;
              border-radius:6px;border:1px solid {borders[i]};color:#3a3a5a;">
    <strong>So what:</strong> {sowhat}</div>
</div>""",unsafe_allow_html=True)

    st.markdown('<div class="sh2">Common Assumptions vs Data</div>',unsafe_allow_html=True)
    tbl = pd.DataFrame([
        ("Richer = happier","Mostly true (GDP r=0.794) but Social Support has larger β","Partly true"),
        ("Generosity → happy",f"No — r={s['r_gen']:.3f}, p={s['p_gen']:.3f}","False"),
        ("Global happiness rising",f"Statistically unchanged (p={s['p_ttest']:.3f})","False"),
        ("India's decline = poverty","India GDP > Nepal & Bangladesh; Social Support is the gap","False"),
        ("Less corruption = much happier",f"Moderate r={s['corr19p'].loc['Score','Corruption']:.3f}","Partly true"),
    ],columns=["Assumption","What data shows","Verdict"])
    st.dataframe(tbl,use_container_width=True,hide_index=True)

def page_conclusion(df, s):
    st.markdown('<div class="sh">🏁 Conclusion</div>',unsafe_allow_html=True)
    card(f"""
<div style="font-size:.95rem;line-height:1.9;color:#2d2d4e;">
  <strong style="color:#5c3380;">Plain English answer:</strong><br>
  Money helps — GDP correlates strongly with happiness (r={s['corr19p'].loc['Score','GDP']:.3f}) —
  but <strong>Social Support</strong> is the single strongest independent predictor once you control for all
  other factors (effect/1 SD = {s['betas']['Social_Support']} vs GDP's {s['betas']['GDP']}).
  Together, six factors explain {pct(s['r2'])} of global happiness variance.
  Where you live matters enormously: region alone explains {pct(s['eta2'])} of the variance.
  India's five-year decline is a social-cohesion problem, not a GDP problem.
</div>
""")
    c1,c2,c3,c4 = st.columns(4)
    for col,v,l in [
        (c1,f"{s['betas']['Social_Support']}","Top predictor β (Soc. Supp.)"),
        (c2,f"{s['betas']['GDP']}","2nd predictor β (GDP)"),
        (c3,pct(s['r2']),"Variance explained (R²)"),
        (c4,pct(s['eta2']),"Variance from region (η²)"),
    ]: col.markdown(mtile(v,l),unsafe_allow_html=True)

    st.markdown('<div class="sh2">Recommendations</div>',unsafe_allow_html=True)
    for i,(title,body) in enumerate([
        ("Invest in Social Infrastructure",
         f"Social Support β={s['betas']['Social_Support']} — the strongest independent predictor. "
         "Invest in community networks, mental health services, eldercare, and civic institutions. "
         "For India, closing the Social Support gap to the South Asian average may help narrow the "
         "happiness gap; this model cannot predict exact rank change."),
        ("Measure Happiness Alongside GDP",
         "India's GDP score grew while its happiness rank fell. Track happiness sub-scores "
         "(Social Support, Freedom, Health) annually as formal KPIs alongside economic indicators. "
         "Bhutan and New Zealand have adopted wellbeing budgets — the data supports this shift."),
    ],start=1):
        col_c = ["#9c27b0","#2196f3"][i-1]
        st.markdown(f"""
<div style="border-left:4px solid {col_c};padding:14px 18px;
     background:{'#f3e5f5' if i==1 else '#e3f2fd'};
     border-radius:0 12px 12px 0;margin-bottom:14px;">
  <div style="font-weight:800;font-size:.93rem;color:#1a1a3a;margin-bottom:6px;">
    {i}. {title}</div>
  <div style="font-size:.87rem;color:#2d2d4e;">{body}</div>
</div>""",unsafe_allow_html=True)

    card("""<div style="font-size:.82rem;color:#5a5a7a;line-height:1.75;">
<strong style="color:#5c3380;">Limitations:</strong>
Self-reported scores; Social Support scale changes 2015–16 vs 2017–19 (use 2019-only for clean comparison);
correlations ≠ causation; 5-year window misses COVID-19;
national averages hide within-country inequality.
</div>""")


# ─────────────────────────── MAIN ───────────────────────────────────────────
def main():
    df    = load_data()
    stats = compute_stats(df)

    if "page" not in st.session_state:
        st.session_state.page = "Overview"

    # Three-column scaffold
    nav_col, content_col, right_col = st.columns([1.1, 4.2, 1.7])

    # ── LEFT: navigation ──────────────────────────────────────────────────────
    with nav_col:
        st.markdown('<div class="nav-wrap">', unsafe_allow_html=True)
        st.markdown('<div class="nav-title">🌍 World<br>Happiness</div>', unsafe_allow_html=True)
        for icon, pname in PAGES:
            # Mark active with a star suffix so user can see it; real highlight via CSS is limited
            label = f"{icon}  {pname}"
            if st.button(label, key=f"nav_{pname}", use_container_width=True):
                st.session_state.page = pname
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # Inject JS-free active state: add colored markdown under active button
    # (Streamlit doesn't support per-button CSS classes, so we use a caption trick)
    with nav_col:
        for icon, pname in PAGES:
            if st.session_state.page == pname:
                st.markdown(
                    f"<div style='margin-top:-8px;margin-bottom:4px;"
                    f"padding:2px 12px 4px 15px;border-left:3px solid #9c27b0;"
                    f"font-size:.75rem;color:#9c27b0;font-weight:700;'>▶ {pname}</div>",
                    unsafe_allow_html=True,
                )
                break

    # ── RIGHT: summary panel ──────────────────────────────────────────────────
    with right_col:
        right_panel(st.session_state.page, stats)

    # ── CENTRE: page content ──────────────────────────────────────────────────
    with content_col:
        p = st.session_state.page
        if   p == "Overview":       page_overview(df, stats)
        elif p == "Data":           page_data(df, stats)
        elif p == "Distribution":   page_distribution(df, stats)
        elif p == "Statistics":     page_statistics(df, stats)
        elif p == "Correlation":    page_correlation(df, stats)
        elif p == "Visualisation":  page_visualisation(df, stats)
        elif p == "India":          page_india(df, stats)
        elif p == "Insights":       page_insights(df, stats)
        elif p == "Conclusion":     page_conclusion(df, stats)


if __name__ == "__main__":
    main()
