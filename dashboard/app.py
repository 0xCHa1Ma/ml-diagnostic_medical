"""
Dashboard de démonstration — Aide au diagnostic médical (Breast Cancer Wisconsin Diagnostic).

Lancement, depuis la racine du dépôt :
    streamlit run dashboard/app.py

Les trois fonctions demandées par le sujet :
  1. projection des patientes sur les axes principaux (code couleur bénin/malin) ;
  2. saisie ou sélection d'un cas → classe prédite + distances de Mahalanobis aux centres ;
  3. exploration des corrélations (cercle des corrélations interactif et matrice de corrélation).
Pages complémentaires : vue d'ensemble, clustering, limites.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))   # imports locaux, quel que soit le dossier de lancement

import explore_views as ev  # noqa: E402
import prediction_form  # noqa: E402
import theme as th  # noqa: E402

st.set_page_config(page_title="Aide au diagnostic · Tumeurs mammaires", page_icon=":material/biotech:",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(th.CSS, unsafe_allow_html=True)

pages = {
    "Synthèse": [
        st.Page(ev.page_overview, title="Vue d'ensemble", icon=":material/dashboard:", url_path="vue-ensemble", default=True),
    ],
    "Explorer": [
        st.Page(ev.page_projection, title="Projection ACP", icon=":material/scatter_plot:", url_path="projection"),
        st.Page(ev.page_correlations, title="Corrélations", icon=":material/grid_on:", url_path="correlations"),
        st.Page(ev.page_clustering, title="Clustering", icon=":material/bubble_chart:", url_path="clustering"),
    ],
    "Décider": [
        st.Page(prediction_form.render, title="Prédiction", icon=":material/monitor_heart:", url_path="prediction"),
        st.Page(ev.page_limites, title="Limites", icon=":material/report:", url_path="limites"),
    ],
}

with st.sidebar:
    st.markdown('<div class="brand" style="margin-top:.4rem"><div class="t">Aide au diagnostic<br>des tumeurs mammaires</div>'
                '<div class="s">Breast Cancer Wisconsin (Diagnostic)<br>569 patientes · 30 mesures</div></div>',
                unsafe_allow_html=True)

st.navigation(pages, position="sidebar").run()

with st.sidebar:
    st.markdown('<div class="side-foot">Projet M1 Informatique · Université Sorbonne Paris Nord.<br>'
                'Prototype pédagogique : ne remplace pas un avis médical.</div>', unsafe_allow_html=True)
