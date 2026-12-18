# World Happiness Report 2015–2019 — Streamlit App

**Student:** Jonathan · Roll 26250142 · MCA 1st Year · AIMIT, Mangaluru

---

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## Layout

Three-panel layout: **Left nav** | **Centre content** | **Right summary**

| Page | Content |
|---|---|
| Overview | Research questions, 4 metric tiles, dataset summary |
| Data | Filterable table, column dictionary, cleaning log |
| Distribution | Histogram + boxplot with year filter, 2019 descriptives |
| Statistics | ANOVA, CI, paired t-test, regression β, permutation test |
| Correlation | Pearson / Spearman heatmap toggle, multicollinearity flag |
| Visualisation | Factor scatter (selector), choropleth (year slider), region bar |
| India | Rank/score by year, peer comparison, factor radar |
| Insights | 5 insight cards, assumptions vs data |
| Conclusion | Plain-English answer, 2 recommendations, limitations |

Data loaded from `happiness_clean.csv` (782 rows, 164 countries, 10 regions).
