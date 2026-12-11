"""
Pages d'exploration du dashboard : vue d'ensemble, projection ACP, corrélations, clustering, limites.

Toutes les données viennent des exports des notebooks (data/processed/) :
le dashboard ne recalcule aucun modèle, il affiche exactement ce qui est dans le rapport.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import theme as th

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

MEASURES_FR = {
    "radius": "rayon", "texture": "texture", "perimeter": "périmètre", "area": "aire",
    "smoothness": "régularité", "compactness": "compacité", "concavity": "concavité",
    "concave points": "points concaves", "symmetry": "symétrie", "fractal_dimension": "dimension fractale",
}
STATS_FR = {"mean": "moyenne", "se": "erreur standard", "worst": "pire valeur"}
DIAG_FR = {"B": "Bénigne", "M": "Maligne"}


# =============================================================================
# Données (fonctions pures, testables sans Streamlit)
# =============================================================================
def nom_fr(feature: str) -> str:
    measure, stat = feature.rsplit("_", 1)
    return f"{MEASURES_FR.get(measure, measure)} ({STATS_FR.get(stat, stat)})"


def load_pca(directory: Path = PROCESSED) -> dict:
    scores = pd.read_csv(directory / "pca_scores.csv", index_col=0)
    valeurs = pd.read_csv(directory / "pca_valeurs_propres.csv", index_col=0)
    corr_var = pd.read_csv(directory / "pca_correlations_variables.csv", index_col=0)
    vecteurs = pd.read_csv(directory / "pca_vecteurs_propres.csv", index_col=0)
    std = pd.read_csv(directory / "pca_parametres_standardisation.csv", index_col=0)
    clusters_path = directory / "clustering_labels.csv"
    if clusters_path.exists():
        cl = pd.read_csv(clusters_path, index_col=0)
        scores = scores.join(cl[["kmeans", "cah_ward", "desaccord_kmeans"]])
    return {"scores": scores, "valeurs": valeurs, "corr_var": corr_var, "vecteurs": vecteurs, "std": std}


def project(pca: dict, values: dict) -> pd.Series:
    """Coordonnées ACP d'un nouveau cas (mêmes moyennes / écarts-types que l'apprentissage)."""
    par, U = pca["std"], pca["vecteurs"]
    x = pd.Series(values)[par.index]
    z = (x - par["mean"]) / par["std"]
    return pd.Series(z.values @ U.values, index=U.columns)


def correlation_matrix(directory: Path = PROCESSED) -> pd.DataFrame:
    clean = pd.read_csv(directory / "clean.csv", index_col=0)
    feats = [f"{m}_{s}" for s in STATS_FR for m in MEASURES_FR]   # les 30 mesures, pas le drapeau technique
    return clean[feats].corr()


def top_pairs(R: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    iu = np.triu_indices_from(R.values, k=1)
    df = pd.DataFrame({"variable 1": R.index[iu[0]], "variable 2": R.columns[iu[1]], "r": R.values[iu]})
    return df.reindex(df["r"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def load_metrics(directory: Path = PROCESSED) -> pd.DataFrame:
    m = pd.read_csv(directory / "classification_metriques_cv.csv", index_col=0)
    keep = {
        "Centre le plus proche : euclidienne SANS standardisation": "Euclidienne, sans standardisation",
        "Centre le plus proche : euclidienne": "Euclidienne standardisée",
        "Centre le plus proche : Mahalanobis (priors égaux)": "Mahalanobis",
        "LDA (priors empiriques)": "LDA",
        "LDA régularisée (α = 0,1) + seuil ≥ 95 %  → MODÈLE DU DASHBOARD": "LDA régularisée + seuil (retenu)",
    }
    m = m.loc[[k for k in keep if k in m.index]].rename(index=keep)
    return m


def load_clustering(directory: Path = PROCESSED) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(directory / "clustering_labels.csv", index_col=0)
    accord = pd.read_csv(directory / "clustering_accord.csv", index_col=0)
    return labels, accord


# =============================================================================
# Figures plotly
# =============================================================================
def _groupes(s: pd.DataFrame, couleur: str):
    if couleur == "Diagnostic réel":
        return [("Bénigne", th.COL_B, s["diagnosis"] == "B", 7), ("Maligne", th.COL_M, s["diagnosis"] == "M", 7)]
    if couleur == "Cluster K-means":
        return [("Cluster « bénin »", th.COL_B, s["kmeans"] == "B", 7), ("Cluster « malin »", th.COL_M, s["kmeans"] == "M", 7)]
    d = s["desaccord_kmeans"].astype(bool)
    return [("Clustering = diagnostic", th.GRIS, ~d, 6),
            ("Bénigne dans le cluster « malin »", th.COL_B, d & (s["diagnosis"] == "B"), 10),
            ("Maligne dans le cluster « bénin »", th.COL_M, d & (s["diagnosis"] == "M"), 10)]


def figure_projection(pca: dict, ax_x: str, ax_y: str, couleur: str = "Diagnostic réel",
                      nouveau: pd.Series | None = None, height: int = 520):
    import plotly.graph_objects as go

    s, var = pca["scores"], pca["valeurs"]["variance expliquée (%)"]
    fig = go.Figure()
    for nom, col, mask, size in _groupes(s, couleur):
        sub = s[mask]
        km = sub["kmeans"].map({"B": "« bénin »", "M": "« malin »"}) if "kmeans" in sub else pd.Series("–", index=sub.index)
        fig.add_trace(go.Scattergl(
            x=sub[ax_x], y=sub[ax_y], mode="markers", name=f"{nom} ({len(sub)})",
            marker=dict(color=col, size=size, opacity=0.78, line=dict(width=0.6, color="#ffffff")),
            customdata=np.column_stack([sub.index.astype(str), sub["diagnosis"].map(DIAG_FR), km]),
            hovertemplate=("<b>Patiente %{customdata[0]}</b><br>Diagnostic : %{customdata[1]}"
                           "<br>Cluster K-means : %{customdata[2]}"
                           f"<br>{ax_x} = %{{x:.2f}} · {ax_y} = %{{y:.2f}}<extra></extra>")))
    if nouveau is not None:
        fig.add_trace(go.Scatter(
            x=[nouveau[ax_x]], y=[nouveau[ax_y]], mode="markers+text" if height >= 450 else "markers", name="Cas analysé",
            text=["  Cas analysé"], textposition="middle right", textfont=dict(size=12, color=th.INK),
            marker=dict(symbol="diamond", size=16, color=th.INK, line=dict(width=2, color="#ffffff")),
            hovertemplate="<b>Cas analysé</b><br>%{x:.2f} · %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title=f"{ax_x} · {th.fr(var[ax_x])} % de la variance")
    fig.update_yaxes(title=f"{ax_y} · {th.fr(var[ax_y])} % de la variance")
    return th.style(fig, height)


def figure_variance(pca: dict, k_max: int = 10, axes_actifs: tuple = ()):
    import plotly.graph_objects as go

    v = pca["valeurs"].iloc[:k_max]
    pct = v["variance expliquée (%)"]
    cum = pct.cumsum()
    cols = [th.ACCENT if a in axes_actifs else "#c9d3e3" for a in v.index]
    fig = go.Figure(go.Bar(
        x=v.index, y=pct, marker=dict(color=cols, cornerradius=4),
        customdata=cum, text=[th.fr(p) for p in pct], textposition="outside", textfont=dict(size=10, color=th.INK_2),
        hovertemplate="<b>%{x}</b><br>%{y:.1f} % de la variance<br>cumul : %{customdata:.1f} %<extra></extra>"))
    fig.update_yaxes(title="% de la variance", range=[0, pct.max() * 1.18])
    return th.style(fig, 300, legend=False)


def figure_cercle(pca: dict, ax_x: str, ax_y: str, familles: list[str], seuil_cos2: float, noms: bool = True):
    import plotly.graph_objects as go

    L, var = pca["corr_var"], pca["valeurs"]["variance expliquée (%)"]
    fig = go.Figure()
    t = np.linspace(0, 2 * np.pi, 240)
    fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="#cfd4dc", width=1.2),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=0.5 * np.cos(t), y=0.5 * np.sin(t), mode="lines",
                             line=dict(color=th.LIGNE, width=1, dash="dot"), hoverinfo="skip", showlegend=False))
    for fam in familles:
        sub = L[[f.endswith(f"_{fam}") for f in L.index]]
        cos2 = sub[ax_x] ** 2 + sub[ax_y] ** 2
        sub, cos2 = sub[cos2 >= seuil_cos2], cos2[cos2 >= seuil_cos2]
        for v in sub.index:
            fig.add_annotation(x=sub.loc[v, ax_x], y=sub.loc[v, ax_y], ax=0, ay=0, xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.6,
                               arrowcolor=th.FAMILLES[fam], opacity=0.85)
        fig.add_trace(go.Scatter(
            x=sub[ax_x], y=sub[ax_y], mode="markers+text" if noms else "markers", name=STATS_FR[fam],
            text=_etiquettes(sub, ax_x, ax_y), textposition=_positions(sub, ax_x, ax_y), cliponaxis=False,
            textfont=dict(size=11, color=th.INK_2),
            marker=dict(color=th.FAMILLES[fam], size=8, line=dict(width=1, color="#fff")),
            customdata=np.column_stack([[nom_fr(v) for v in sub.index], cos2.values]),
            hovertemplate=("<b>%{customdata[0]}</b><br>corrélation avec " + ax_x + " : %{x:.2f}"
                           "<br>corrélation avec " + ax_y + " : %{y:.2f}"
                           "<br>qualité de représentation (cos²) : %{customdata[1]:.2f}<extra></extra>")))
    fig.update_xaxes(range=[-1.45, 1.45], title=f"{ax_x} · {th.fr(var[ax_x])} %", zeroline=True,
                     constrain="domain", dtick=0.5)
    fig.update_yaxes(range=[-1.12, 1.12], title=f"{ax_y} · {th.fr(var[ax_y])} %", zeroline=True,
                     scaleanchor="x", scaleratio=1, constrain="domain", dtick=0.5)
    return th.style(fig, 620)


def _groupes_proches(sub: pd.DataFrame, ax_x: str, ax_y: str, tol: float = 0.07) -> list[list[str]]:
    """Regroupe les variables dont les extrémités de flèches se chevauchent (ex. rayon, périmètre, aire)."""
    restants, groupes = list(sub.index), []
    while restants:
        v = restants.pop(0)
        g = [v] + [w for w in restants if np.hypot(sub.loc[v, ax_x] - sub.loc[w, ax_x], sub.loc[v, ax_y] - sub.loc[w, ax_y]) < tol]
        restants = [w for w in restants if w not in g]
        groupes.append(g)
    return groupes


def _etiquettes(sub: pd.DataFrame, ax_x: str, ax_y: str) -> list[str]:
    """Une seule étiquette par groupe de flèches superposées, les autres restent vides (nom au survol)."""
    txt = {v: "" for v in sub.index}
    for g in _groupes_proches(sub, ax_x, ax_y):
        txt[g[0]] = ", ".join(MEASURES_FR[v.rsplit("_", 1)[0]] for v in g)
    return [txt[v] for v in sub.index]


def _positions(sub: pd.DataFrame, ax_x: str, ax_y: str) -> list[str]:
    """Place l'étiquette à l'extérieur du cercle, dans la direction de la flèche."""
    pos = []
    for v in sub.index:
        x, y = sub.loc[v, ax_x], sub.loc[v, ax_y]
        pos.append(("top" if y >= 0 else "bottom") + " " + ("right" if x >= 0 else "left"))
    return pos


def figure_heatmap(R: pd.DataFrame, familles: list[str]):
    import plotly.graph_objects as go

    keep = [v for v in R.index if v.rsplit("_", 1)[-1] in familles]
    sub = R.loc[keep, keep]
    labels = [nom_fr(v) for v in keep]
    fig = go.Figure(go.Heatmap(
        z=sub.values, x=labels, y=labels, zmin=-1, zmax=1, colorscale=th.DIVERGENT, xgap=1, ygap=1,
        colorbar=dict(title=dict(text="r", side="top"), thickness=12, len=0.7, outlinewidth=0,
                      tickfont=dict(size=11, color=th.INK_2)),
        hovertemplate="<b>%{y}</b><br><b>%{x}</b><br>corrélation r = %{z:.2f}<extra></extra>"))
    fig.update_xaxes(tickangle=45, tickfont=dict(size=10), showgrid=False)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10), showgrid=False)
    return th.style(fig, 680, legend=False)


def figure_modeles(m: pd.DataFrame):
    """Sensibilité et spécificité de chaque modèle : un point par mesure, relié par un segment."""
    import plotly.graph_objects as go

    m = m.iloc[::-1]
    fig = go.Figure()
    for i, (nom, row) in enumerate(m.iterrows()):
        fig.add_trace(go.Scatter(x=[row["sensibilité"], row["spécificité"]], y=[nom, nom], mode="lines",
                                 line=dict(color=th.LIGNE, width=6), hoverinfo="skip", showlegend=False))
    for col, nom, couleur, sym in [("sensibilité", "Sensibilité (malignes détectées)", th.COL_M, "circle"),
                                   ("spécificité", "Spécificité (bénignes reconnues)", th.COL_B, "circle")]:
        fig.add_trace(go.Scatter(
            x=m[col], y=m.index, mode="markers+text", name=nom,
            text=[th.fr(v, 1, pct=True) for v in m[col]], textposition="top center",
            textfont=dict(size=10, color=th.INK_2),
            marker=dict(color=couleur, size=12, symbol=sym, line=dict(width=2, color="#fff")),
            customdata=np.column_stack([m["FN"], m["FP"], m["exactitude"]]),
            hovertemplate=("<b>%{y}</b><br>" + col + " : %{x:.1%}<br>exactitude : %{customdata[2]:.1%}"
                           "<br>malignes manquées : %{customdata[0]:.1f} · fausses alertes : %{customdata[1]:.1f}"
                           "<extra></extra>")))
    fig.update_xaxes(tickformat=".0%", range=[0.68, 1.02], title="Validation croisée 10 plis × 5 répétitions")
    return th.style(fig, 360)


def figure_contingence(labels: pd.DataFrame, algo: str):
    import plotly.graph_objects as go

    t = pd.crosstab(labels["diagnosis"].map(DIAG_FR), labels[algo].map({"B": "Cluster « bénin »", "M": "Cluster « malin »"}))
    t = t.loc[["Bénigne", "Maligne"], ["Cluster « bénin »", "Cluster « malin »"]]
    pct = t.div(t.sum(axis=1), axis=0)
    texte = [[f"<b>{t.iloc[i, j]}</b><br>{th.fr(pct.iloc[i, j], 1, pct=True)}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=pct.values, x=t.columns, y=t.index, text=texte, texttemplate="%{text}", textfont=dict(size=15),
        colorscale=[[0, "#f4f6f9"], [1, "#5f86b8"]], zmin=0, zmax=1, showscale=False, xgap=3, ygap=3,
        hovertemplate="%{y} → %{x}<br>%{z:.1%} de la ligne<extra></extra>"))
    fig.update_xaxes(side="top", showgrid=False, title=None)
    fig.update_yaxes(autorange="reversed", showgrid=False, title="Diagnostic réel")
    return th.style(fig, 280, legend=False)


def figure_cote_a_cote(pca: dict):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    s = pca["scores"]
    fig = make_subplots(rows=1, cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Clusters K-means (sans le diagnostic)", "Diagnostic réel"))
    for c, col in enumerate(["kmeans", "diagnosis"], start=1):
        for lab, nom, couleur in [("B", "bénin", th.COL_B), ("M", "malin", th.COL_M)]:
            sub = s[s[col] == lab]
            fig.add_trace(go.Scattergl(
                x=sub["CP1"], y=sub["CP2"], mode="markers", name=f"{'Cluster « ' + nom + ' »' if c == 1 else nom.capitalize()}",
                legendgroup=lab, showlegend=(c == 2),
                marker=dict(color=couleur, size=6, opacity=0.75, line=dict(width=0.5, color="#fff")),
                customdata=sub.index.astype(str),
                hovertemplate="Patiente %{customdata}<extra></extra>"), row=1, col=c)
    d = s[s["desaccord_kmeans"].astype(bool)]
    fig.add_trace(go.Scattergl(x=d["CP1"], y=d["CP2"], mode="markers", name=f"Désaccord ({len(d)})",
                               marker=dict(symbol="circle-open", size=11, color=th.INK, line=dict(width=1.3)),
                               customdata=d.index.astype(str), hovertemplate="Patiente %{customdata} (désaccord)<extra></extra>"),
                  row=1, col=2)
    fig.update_xaxes(title="CP1")
    fig.update_yaxes(title="CP2", col=1)
    fig.update_annotations(font=dict(size=13, color=th.INK))
    th.style(fig, 460)
    fig.update_layout(legend=dict(y=-0.18, yanchor="top"), margin=dict(t=48, b=60))
    return fig


# =============================================================================
# Pages Streamlit
# =============================================================================
def _chart(st, fig):
    st.plotly_chart(fig, width="stretch", config=th.PLOTLY_CONFIG)


def page_overview() -> None:
    import streamlit as st

    st.markdown(th.page_header(
        "Projet M1 · Breast Cancer Wisconsin (Diagnostic)", "Aide au diagnostic des tumeurs mammaires",
        "Des mesures calculées automatiquement sur des images de biopsie peuvent-elles aider à trier les dossiers "
        "avant l'avis du médecin ? Ce tableau de bord présente les données, le modèle de classement retenu et ses limites."),
        unsafe_allow_html=True)

    c = st.columns(4)
    c[0].markdown(th.kpi("Patientes", "569", "357 bénignes · 212 malignes (37,3 %)", "n"), unsafe_allow_html=True)
    c[1].markdown(th.kpi("Information résumée", "30 → 7", "7 axes de l'ACP gardent 90 % de la variance", "n"), unsafe_allow_html=True)
    c[2].markdown(th.kpi("Sensibilité du modèle", "95,3 %", "malignes détectées, en validation croisée", "m"), unsafe_allow_html=True)
    c[3].markdown(th.kpi("Sans étiquette (K-means)", "91,0 %", "accord avec le diagnostic réel", "b"), unsafe_allow_html=True)

    st.markdown(th.section("Démarche", "Quatre étapes, chacune détaillée dans un notebook du dépôt."), unsafe_allow_html=True)
    e = st.columns(4)
    etapes = [
        ("Étape 1 · notebook 01", "Prétraitement", "Colonne parasite retirée, aucune valeur manquante réelle, valeurs extrêmes "
         "conservées (majoritairement malignes), variables centrées-réduites."),
        ("Étape 2 · notebook 02", "Analyse en composantes principales", "23 variables sur 30 sont redondantes (VIF > 10). "
         "L'axe 1 (44 %) mesure la taille et l'irrégularité des noyaux."),
        ("Étape 3 · notebook 03", "Analyse discriminante", "Distance de Mahalanobis aux centres des classes, LDA régularisée "
         "et seuil réglé pour détecter au moins 95 % des malignes."),
        ("Étape 4 · notebook 04", "Clustering", "Sans le diagnostic, K-means retrouve 9 patientes sur 10. "
         "Les désaccords sont des malignes petites et peu irrégulières."),
    ]
    for col, (a, b, txt) in zip(e, etapes):
        col.markdown(th.card(a, b, txt), unsafe_allow_html=True)

    st.markdown(th.section("Comparaison des règles de classement",
                           "Survolez un point pour voir l'exactitude, les malignes manquées et les fausses alertes. "
                           "La sensibilité est la priorité médicale : une maligne manquée coûte plus qu'un examen en trop."),
                unsafe_allow_html=True)
    _chart(st, figure_modeles(st.cache_data(load_metrics)()))
    st.markdown('<div class="note"><b>Lecture.</b> Sans standardisation, la distance euclidienne ne voit que l\'aire '
                'et manque 28 % des malignes. Mahalanobis tient compte des corrélations entre variables. Le modèle retenu '
                'déplace le seuil de décision : il détecte 95,3 % des malignes pour seulement 4 fausses alertes en moyenne.</div>',
                unsafe_allow_html=True)


def page_projection() -> None:
    import streamlit as st

    pca = st.cache_data(load_pca)()
    axes = list(pca["valeurs"].index[:7])
    st.markdown(th.page_header(
        "Analyse en composantes principales", "Les 569 patientes sur les axes principaux",
        "Chaque point est une patiente. Les axes résument les 30 mesures ; ils sont construits sans connaître "
        "le diagnostic, la couleur n'est ajoutée qu'après coup."), unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 2.2])
    ax_x = c1.selectbox("Axe horizontal", axes, index=0)
    ax_y = c2.selectbox("Axe vertical", axes, index=1)
    options = ["Diagnostic réel"] + (["Cluster K-means", "Désaccords clustering / diagnostic"] if "kmeans" in pca["scores"] else [])
    couleur = c3.segmented_control("Couleur", options, default="Diagnostic réel") or "Diagnostic réel"
    if ax_x == ax_y:
        st.warning("Choisissez deux axes différents.")
        return

    gauche, droite = st.columns([2.3, 1])
    with gauche:
        _chart(st, figure_projection(pca, ax_x, ax_y, couleur, st.session_state.get("dernier_cas_acp")))
        if st.session_state.get("dernier_cas_acp") is not None:
            st.caption("Le losange noir est le dernier cas analysé dans la page Prédiction.")
    with droite:
        var = pca["valeurs"]["variance expliquée (%)"]
        st.markdown(th.kpi("Variance sur ce plan", f"{th.fr(var[ax_x] + var[ax_y])} %",
                           f"{ax_x} : {th.fr(var[ax_x])} % · {ax_y} : {th.fr(var[ax_y])} %", "n"), unsafe_allow_html=True)
        st.markdown(th.section("Variance par axe", "Les axes affichés sont en foncé. 7 axes : 90 % · 10 axes : 95 %."),
                    unsafe_allow_html=True)
        _chart(st, figure_variance(pca, 10, (ax_x, ax_y)))

    notes = {
        "Diagnostic réel": "<b>Lecture.</b> Les bénignes sont à gauche, les malignes à droite : l'axe 1 seul sépare déjà bien "
                           "les deux groupes (AUC = 0,97). La zone centrale mélange les deux couleurs : ce sont les cas difficiles.",
        "Cluster K-means": "<b>Lecture.</b> K-means a regroupé les patientes sans connaître le diagnostic. Il coupe le nuage "
                           "presque au même endroit que la médecine : 91 % d'accord.",
        "Désaccords clustering / diagnostic": "<b>Lecture.</b> Les 51 désaccords se concentrent là où les deux nuages se touchent, au milieu de l'axe CP1. Les 37 points "
                           "orange sont des malignes petites et peu irrégulières, que le clustering range avec les bénignes.",
    }
    st.markdown(f'<div class="note">{notes[couleur]}</div>', unsafe_allow_html=True)


def page_correlations() -> None:
    import streamlit as st

    pca = st.cache_data(load_pca)()
    R = st.cache_data(correlation_matrix)()
    st.markdown(th.page_header(
        "Exploration des variables", "Corrélations entre les 30 mesures",
        "Deux variables sont corrélées quand elles varient ensemble. Une corrélation proche de 1 signifie qu'elles "
        "mesurent presque la même chose : c'est de la redondance."), unsafe_allow_html=True)

    familles = st.pills("Familles de variables", list(STATS_FR), default=["mean"], selection_mode="multi",
                        format_func=lambda f: STATS_FR[f].capitalize(),
                        help="Chaque mesure existe en trois versions : moyenne, erreur standard et pire valeur.")
    if not familles:
        st.info("Sélectionnez au moins une famille.")
        return

    t1, t2 = st.tabs(["Cercle des corrélations", "Matrice de corrélation"])
    with t1:
        axes = list(pca["valeurs"].index[:7])
        c1, c2, c3, c4 = st.columns([1, 1, 1.8, 0.9])
        ax_x = c1.selectbox("Axe horizontal", axes, index=0, key="c_x")
        ax_y = c2.selectbox("Axe vertical", axes, index=1, key="c_y")
        seuil = c3.slider("Masquer si cos² inférieur à", 0.0, 0.9, 0.0, 0.05,
                          help="Le cos² mesure la qualité de représentation d'une variable sur le plan.")
        noms = c4.toggle("Noms", value=True)
        if ax_x == ax_y:
            st.warning("Choisissez deux axes différents.")
        else:
            _chart(st, figure_cercle(pca, ax_x, ax_y, familles, seuil, noms))
            st.markdown('<div class="note"><b>Lecture.</b> Une flèche proche du cercle est bien représentée par ces deux axes. '
                        'Deux flèches dans la même direction indiquent des variables corrélées. Sur CP1, presque toutes les '
                        'flèches pointent vers la droite : l\'axe 1 est un axe général de taille et d\'irrégularité, dominé par '
                        'les points concaves, la concavité, la compacité, le périmètre et le rayon.</div>', unsafe_allow_html=True)
    with t2:
        sub = [v for v in R.index if v.rsplit("_", 1)[-1] in familles]
        gauche, droite = st.columns([1.9, 1])
        with gauche:
            _chart(st, figure_heatmap(R, familles))
        with droite:
            st.markdown(th.section("Paires les plus redondantes"), unsafe_allow_html=True)
            tp = top_pairs(R.loc[sub, sub], 10)
            tp["variable 1"], tp["variable 2"] = tp["variable 1"].map(nom_fr), tp["variable 2"].map(nom_fr)
            st.dataframe(tp[["r", "variable 1", "variable 2"]], width="stretch", hide_index=True, height=390,
                         column_config={"r": st.column_config.NumberColumn("r", format="%.3f", width="small")})
            st.markdown('<div class="note">Rayon, périmètre et aire sont corrélés à plus de 0,99 : ils mesurent tous '
                        'la taille du noyau (P ≈ 2πr, A ≈ πr²). 23 variables sur 30 ont un VIF supérieur à 10.</div>',
                        unsafe_allow_html=True)


def page_clustering() -> None:
    import streamlit as st

    pca = st.cache_data(load_pca)()
    labels, accord = st.cache_data(load_clustering)()
    st.markdown(th.page_header(
        "Regard non supervisé", "Les données forment-elles d'elles-mêmes deux groupes ?",
        "K-means et la classification hiérarchique (Ward) ne reçoivent que les 30 mesures. Le diagnostic sert "
        "uniquement, après coup, à mesurer l'accord."), unsafe_allow_html=True)

    algo = st.segmented_control("Algorithme", ["K-means", "CAH Ward"], default="K-means") or "K-means"
    a = accord.loc[algo]
    c = st.columns(4)
    c[0].markdown(th.kpi("Accord (exactitude)", th.fr(float(a["exactitude"]), 1, pct=True), "patientes rangées avec leur diagnostic", "n"), unsafe_allow_html=True)
    c[1].markdown(th.kpi("ARI", th.fr(float(a["ARI"]), 2), "0 = hasard · 1 = partitions identiques", "n"), unsafe_allow_html=True)
    c[2].markdown(th.kpi("Malignes manquées", str(int(a["M manquées"])), f"sensibilité {th.fr(float(a['sensibilité']), 1, pct=True)}", "m"), unsafe_allow_html=True)
    c[3].markdown(th.kpi("Bénignes mal placées", str(int(a["B mal placées"])), f"spécificité {th.fr(float(a['spécificité']), 1, pct=True)}", "b"), unsafe_allow_html=True)

    gauche, droite = st.columns([1, 1.9])
    with gauche:
        st.markdown(th.section("Table de contingence", "Lignes : diagnostic réel. Colonnes : groupe trouvé sans étiquette."),
                    unsafe_allow_html=True)
        _chart(st, figure_contingence(labels, "kmeans" if algo == "K-means" else "cah_ward"))
        st.markdown('<div class="note"><b>Erreurs asymétriques.</b> Le cluster « bénin » contient bien plus de malignes '
                    'que le cluster « malin » ne contient de bénignes. Utilisé seul, le clustering manquerait environ '
                    'une maligne sur six.</div>', unsafe_allow_html=True)
    with droite:
        st.markdown(th.section("Clusters et diagnostic sur le plan principal",
                               "Les cercles noirs marquent les patientes où K-means et le diagnostic diffèrent."),
                    unsafe_allow_html=True)
        _chart(st, figure_cote_a_cote(pca))

    st.markdown(th.section("Ce que révèlent les désaccords"), unsafe_allow_html=True)
    d = st.columns(3)
    d[0].markdown(th.card("Constat", "Des malignes qui ressemblent à des bénignes",
                          "Les 37 malignes du cluster « bénin » ont des noyaux plus petits (aire médiane ≈ 700 contre ≈ 1 000) "
                          "et moins concaves que les autres malignes."), unsafe_allow_html=True)
    d[1].markdown(th.card("Apport de l'étiquette", "La LDA en rattrape 29 sur 37",
                          "En utilisant le diagnostic, la LDA trouve une direction qui ne dépend pas que de la taille. "
                          "L'écart 91 % → 97,5 % mesure l'information apportée par l'étiquette médicale."), unsafe_allow_html=True)
    d[2].markdown(th.card("Cas limites", "8 des 9 malignes manquées par la LDA",
                          "font partie de ces 37 patientes. Ce sont des cas intrinsèquement difficiles avec ces 30 mesures : "
                          "l'avis du médecin y reste indispensable."), unsafe_allow_html=True)


def page_limites() -> None:
    import streamlit as st

    st.markdown(th.page_header(
        "Usage clinique", "Limites de l'outil",
        "Les mesures portent une information diagnostique forte, mais plusieurs limites interdisent "
        "d'utiliser ce modèle pour écarter un dossier."), unsafe_allow_html=True)
    items = [
        ("Erreur la plus grave", "Faux négatifs", "Environ 5 % des malignes restent classées bénignes, même avec le seuil "
         "de sécurité. Ce sont presque toujours les mêmes patientes : des tumeurs petites et peu irrégulières."),
        ("Données", "Échantillon limité", "569 patientes dont 212 malignes : la sensibilité reste incertaine d'environ "
         "± 3 points. Les écarts entre modèles proches ne sont pas significatifs."),
        ("Généralisation", "Un seul centre", "Université du Wisconsin, années 1990, un seul protocole d'imagerie. Aucune "
         "validation externe ni prospective."),
        ("Population", "Biais de sélection", "37 % de malignes, bien plus qu'en dépistage. Dans une population dépistée, "
         "la part de vraies malignes parmi les alertes serait plus faible : le seuil devrait être recalibré."),
        ("Mesures", "Dépendance à l'opérateur", "Les contours des noyaux sont tracés de façon semi-automatique. Deux "
         "dossiers présentent des valeurs incohérentes (worst = mean)."),
        ("Décision", "Un choix clinique", "Le seuil arbitre entre malignes manquées et examens inutiles. Il doit être "
         "fixé par les médecins, pas par la statistique seule."),
    ]
    for ligne in range(2):
        cols = st.columns(3)
        for col, (a, b, txt) in zip(cols, items[ligne * 3:(ligne + 1) * 3]):
            col.markdown(th.card(a, b, txt), unsafe_allow_html=True)
        st.write("")
    st.markdown('<div class="alert"><b>Conclusion.</b> Cet outil peut aider à <b>prioriser</b> les dossiers, '
                'jamais à en <b>écarter</b> un. Il s\'agit d\'un prototype pédagogique, qui ne remplace pas '
                'un diagnostic médical.</div>', unsafe_allow_html=True)
