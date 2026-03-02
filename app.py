import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =========================================================
# CONFIG
# =========================================================

st.set_page_config(page_title="Assistant Data Pro", layout="wide")

st.markdown("""
<style>

/* ================================
GLOBAL BUTTON STYLE
================================ */

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    height: 45px;
    border: none;
    transition: 0.2s ease;
}

/* ================================
SIDEBAR NAVIGATION BUTTONS
================================ */

section[data-testid="stSidebar"] div.stButton > button {
    background-color: #1f2937;
    color: white;
    border: 1px solid #374151;
}

section[data-testid="stSidebar"] div.stButton > button:hover {
    background-color: #2563eb;
    color: white;
    border: 1px solid #2563eb;
}

/* ================================
PRIMARY ACTION BUTTON
================================ */

button[kind="primary"] {
    background-color: #22c55e !important;
    color: white !important;
}

button[kind="primary"]:hover {
    background-color: #16a34a !important;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SESSION STATE
# =========================================================

if "df" not in st.session_state:
    st.session_state.df = None

if "active_page" not in st.session_state:
    st.session_state.active_page = "Explorateur"

# =========================================================
# NAVIGATION
# =========================================================

GROUP_DONNEES = ["Explorateur", "Qualité", "Visualiseur"]
GROUP_ANALYSE = ["Avancée", "Statistiques", "Audit Features"]
GROUP_MODELES = ["Modélisation"]

def change_page(p):
    st.session_state.active_page = p

with st.sidebar:
    st.title("▦ Assistant Data")

    st.markdown("### Données")
    for p in GROUP_DONNEES:
        if st.button(p, use_container_width=True):
            change_page(p)

    st.markdown("### Analyse")
    for p in GROUP_ANALYSE:
        if st.button(p, use_container_width=True):
            change_page(p)

    st.markdown("### Modèles")
    for p in GROUP_MODELES:
        if st.button(p, use_container_width=True):
            change_page(p)

page = st.session_state.active_page

# =========================================================
# BLOQUER SI PAS DE DATA
# =========================================================

if st.session_state.df is None and page != "Explorateur":
    st.warning("Veuillez charger un dataset dans Explorateur.")
    st.stop()

df = st.session_state.df

# =========================================================
# EXPLORATEUR
# =========================================================

if page == "Explorateur":

    st.title("Exploration dataset")

    file = st.file_uploader("CSV ou Excel", type=["csv", "xlsx"])
    sep = st.text_input("Séparateur CSV", ",")

    if st.button("Charger"):
        if file:
            if file.name.endswith(".csv"):
                st.session_state.df = pd.read_csv(file, sep=sep)
            else:
                st.session_state.df = pd.read_excel(file)
            st.rerun()

    if df is not None:
        st.subheader("Aperçu")
        st.dataframe(df.head())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", df.shape[0])
        c2.metric("Colonnes", df.shape[1])
        c3.metric("Numériques", df.select_dtypes(np.number).shape[1])
        c4.metric("Catégorielles", df.select_dtypes(exclude=np.number).shape[1])

# =========================================================
# QUALITÉ
# =========================================================

elif page == "Qualité":

    st.title("Qualité des données")

    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if len(missing) > 0:

        q = pd.DataFrame({
            "colonne": missing.index,
            "manquants": missing.values,
            "taux %": (missing.values / len(df)) * 100
        }).sort_values("taux %", ascending=False)

        st.dataframe(q)

        fig = px.bar(q, x="taux %", y="colonne", orientation="h")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Nettoyage")

        if st.button("Supprimer lignes avec NaN"):
            st.session_state.df = df.dropna()
            st.rerun()

        strategy = st.selectbox("Imputation", ["median", "mean", "zero"])
        if st.button("Imputer"):
            num = df.select_dtypes(np.number).columns
            if strategy == "median":
                df[num] = df[num].fillna(df[num].median())
            elif strategy == "mean":
                df[num] = df[num].fillna(df[num].mean())
            else:
                df[num] = df[num].fillna(0)
            st.session_state.df = df
            st.rerun()

    else:
        st.success("Aucune valeur manquante")

    st.subheader("Doublons")
    dups = df.duplicated().sum()
    st.metric("Nombre", dups)

    if dups and st.button("Supprimer doublons"):
        st.session_state.df = df.drop_duplicates()
        st.rerun()

# =========================================================
# VISUALISEUR
# =========================================================

elif page == "Visualiseur":

    st.title("Analyse univariée")

    num = df.select_dtypes(np.number).columns
    if len(num) == 0:
        st.warning("Pas de variables numériques")
        st.stop()

    col = st.selectbox("Variable", num)

    c1, c2 = st.columns(2)

    with c1:
        st.plotly_chart(px.histogram(df, x=col, nbins=50), use_container_width=True)

    with c2:
        st.plotly_chart(px.box(df, y=col), use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.plotly_chart(px.violin(df, y=col, box=True), use_container_width=True)

    with c4:
        st.plotly_chart(px.ecdf(df, x=col), use_container_width=True)

    st.subheader("Statistiques")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Moyenne", f"{df[col].mean():.2f}")
    m2.metric("Médiane", f"{df[col].median():.2f}")
    m3.metric("Skew", f"{df[col].skew():.2f}")
    m4.metric("Kurtosis", f"{df[col].kurtosis():.2f}")

# =========================================================
# AVANCÉE
# =========================================================

elif page == "Avancée":

    st.title("Tests statistiques")

    num = df.select_dtypes(np.number).columns
    col = st.selectbox("Variable", num)

    stat, p = stats.shapiro(df[col].dropna())
    st.metric("p-value Shapiro", f"{p:.4f}")

    z = np.abs(stats.zscore(df[col].dropna()))
    outliers = np.sum(z > 3)
    st.metric("Outliers z-score > 3", int(outliers))

# =========================================================
# STATISTIQUES
# =========================================================

elif page == "Statistiques":

    st.title("Statistiques avancées")

    st.dataframe(df.describe().T)

    num = df.select_dtypes(np.number)

    if num.shape[1] > 1:

        st.subheader("Comparaison des corrélations")

        tab1, tab2, tab3 = st.tabs([
            "Pearson (linéaire)",
            "Spearman (monotone)",
            "Kendall (rang robuste)"
        ])

        with tab1:
            corr_p = num.corr(method="pearson")
            st.plotly_chart(px.imshow(corr_p, text_auto=".2f", color_continuous_scale="RdBu_r"), use_container_width=True)
            st.dataframe(corr_p)

        with tab2:
            corr_s = num.corr(method="spearman")
            st.plotly_chart(px.imshow(corr_s, text_auto=".2f", color_continuous_scale="RdBu_r"), use_container_width=True)
            st.dataframe(corr_s)

        with tab3:
            corr_k = num.corr(method="kendall")
            st.plotly_chart(px.imshow(corr_k, text_auto=".2f", color_continuous_scale="RdBu_r"), use_container_width=True)
            st.dataframe(corr_k)

        st.subheader("Comparaison numérique globale")

        compare = pd.DataFrame({
            "Pearson mean abs corr": [np.mean(np.abs(corr_p.values[np.triu_indices_from(corr_p, 1)]))],
            "Spearman mean abs corr": [np.mean(np.abs(corr_s.values[np.triu_indices_from(corr_s, 1)]))],
            "Kendall mean abs corr": [np.mean(np.abs(corr_k.values[np.triu_indices_from(corr_k, 1)]))]
        })

        st.dataframe(compare)

    else:
        st.warning("Il faut au moins 2 variables numériques.")

# =========================================================
# MODÉLISATION
# =========================================================

elif page == "Modélisation":

    st.title("Régression OLS")

    num = df.select_dtypes(np.number).columns

    if len(num) < 2:
        st.error("Pas assez de variables")
        st.stop()

    y_col = st.selectbox("Cible Y", num)
    X_cols = st.multiselect("Variables X", [c for c in num if c != y_col])

    if st.button("Entrainer") and X_cols:

        data = df[[y_col] + X_cols].dropna()

        if data.shape[0] == 0:
            st.error("Aucune ligne exploitable après suppression des valeurs manquantes.")
            st.stop()

        if data.shape[0] < len(X_cols) + 1:
            st.error("Pas assez d'observations pour estimer le modèle.")
            st.stop()

        constant_cols = [c for c in X_cols if data[c].nunique() <= 1]
        if constant_cols:
            st.error(f"Variables constantes détectées : {constant_cols}")
            st.stop()

        X = sm.add_constant(data[X_cols])
        y = data[y_col]

        model = sm.OLS(y, X).fit()
        st.write(model.summary())

        st.subheader("VIF")

        try:
            vif = pd.DataFrame({
                "var": X_cols,
                "VIF": [
                    variance_inflation_factor(data[X_cols].values, i)
                    for i in range(len(X_cols))
                ]
            })
            st.dataframe(vif)
        except Exception:
            st.error("Impossible de calculer le VIF (multicolinéarité parfaite ou matrice invalide).")

# =========================================================
# AUDIT FEATURES
# =========================================================

elif page == "Audit Features":

    st.title("Audit features")

    cat = df.select_dtypes(["object", "category", "bool"]).columns

    if len(cat) >= 2:

        c1, c2 = st.columns(2)
        v1 = c1.selectbox("Variable 1", cat)
        v2 = c2.selectbox("Variable 2", cat)

        table = pd.crosstab(df[v1], df[v2])
        chi2, p, _, _ = stats.chi2_contingency(table)

        st.metric("p-value", f"{p:.4f}")
        st.dataframe(table)

    else:
        st.warning("Pas assez de variables catégorielles")
