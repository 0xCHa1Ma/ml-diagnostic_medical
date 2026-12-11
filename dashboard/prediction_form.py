"""
Formulaire de prédiction Mahalanobis / LDA pour le dashboard.

Le modèle est celui retenu au notebook 03 : LDA régularisée (shrinkage 0,1) et seuil
réglé pour une sensibilité d'au moins 95 %. Ses paramètres sont lus dans data/processed/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

LABELS_FR = {
    "radius": "Rayon", "texture": "Texture", "perimeter": "Périmètre", "area": "Aire",
    "smoothness": "Régularité", "compactness": "Compacité", "concavity": "Concavité",
    "concave points": "Points concaves", "symmetry": "Symétrie", "fractal_dimension": "Dimension fractale",
}
STATS_FR = {"mean": "Moyenne", "se": "Erreur standard", "worst": "Pire valeur"}


# ---------------------------------------------------------------------------
# Cœur scientifique (testable sans Streamlit)
# ---------------------------------------------------------------------------
def load_model(directory: Path = PROCESSED, prefix: str = "lda") -> dict:
    par = pd.read_csv(directory / f"{prefix}_parametres.csv", index_col=0)
    sigma_w = pd.read_csv(directory / f"{prefix}_covariance_poolee.csv", index_col=0)
    resume = pd.read_csv(directory / f"{prefix}_resume.csv", index_col=0).iloc[:, 0]
    return {
        "par": par,
        "sigma_w_inv": np.linalg.inv(sigma_w.values),
        "prior_ratio": float(resume["prior_M"] / resume["prior_B"]),
        "seuil": float(resume["seuil"]),
        "features": list(par.index),
    }


def predict(model: dict, values: dict) -> dict:
    """Classe UNE patiente. `values` : {nom_de_variable: valeur brute}."""
    par = model["par"]
    x = pd.Series(values)[model["features"]]
    z = ((x - par["mean"]) / par["std"]).values            # même standardisation que l'apprentissage
    dB, dM = z - par["centre_B"].values, z - par["centre_M"].values
    inv = model["sigma_w_inv"]
    d2_B, d2_M = float(dB @ inv @ dB), float(dM @ inv @ dM)            # Mahalanobis²
    e2_B, e2_M = float(dB @ dB), float(dM @ dM)                        # euclidienne² (pour comparer)
    score = 0.5 * (d2_B - d2_M) + np.log(model["prior_ratio"])         # score LDA
    marge = score - model["seuil"]                                     # « malin » si marge >= 0
    return {
        "d2_B": d2_B, "d2_M": d2_M, "euclid_B": e2_B, "euclid_M": e2_M,
        "score": float(score), "seuil": model["seuil"], "marge": float(marge),
        "malin": bool(marge >= 0),
        # Comparaison « à armes égales » (notebook 03, § 5) : centre le plus proche en Mahalanobis
        # contre centre le plus proche en euclidienne, sans prior ni seuil dans les deux cas.
        # Comparer la décision finale (avec seuil) à l'euclidienne créerait de faux désaccords.
        "mahal_malin": bool(d2_M < d2_B),
        "euclid_malin": bool(e2_M < e2_B),
        "ld1": float(z @ par["w"].values),
    }


def margins(model: dict, X: pd.DataFrame) -> pd.Series:
    """Marge (score − seuil) de toutes les patientes d'un tableau, calculée d'un coup."""
    par, inv = model["par"], model["sigma_w_inv"]
    Z = ((X[model["features"]] - par["mean"]) / par["std"]).values
    dB, dM = Z - par["centre_B"].values, Z - par["centre_M"].values
    d2_B, d2_M = np.einsum("ij,jk,ik->i", dB, inv, dB), np.einsum("ij,jk,ik->i", dM, inv, dM)
    return pd.Series(0.5 * (d2_B - d2_M) + np.log(model["prior_ratio"]) - model["seuil"], index=X.index)


def _label(feature: str) -> str:
    measure, stat = feature.rsplit("_", 1)
    return LABELS_FR.get(measure, measure)


# ---------------------------------------------------------------------------
# Interface Streamlit
# ---------------------------------------------------------------------------
def figure_marges(clean: pd.DataFrame, marges: pd.Series, marge_cas: float):
    """Distribution du score (centré sur le seuil) des 569 patientes, avec le cas analysé."""
    import plotly.graph_objects as go
    import theme as th

    lo, hi = np.percentile(marges, [1, 99])
    lo, hi = min(lo, marge_cas) - 1, max(hi, marge_cas) + 1
    fig = go.Figure()
    for lab, nom, col in [("B", "Bénignes", th.COL_B), ("M", "Malignes", th.COL_M)]:
        fig.add_trace(go.Histogram(
            x=marges[clean["diagnosis"] == lab].clip(lo, hi), name=nom, marker=dict(color=col, line=dict(width=1, color="#fff")),
            opacity=0.75, xbins=dict(start=lo, end=hi, size=(hi - lo) / 40),
            hovertemplate=nom + " : %{y} patientes<br>score − seuil ∈ %{x}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=th.INK_2, width=1.2, dash="dash"))
    fig.add_annotation(x=0, y=1, yref="paper", text="seuil", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=11, color=th.INK_2), xshift=4)
    fig.add_vline(x=marge_cas, line=dict(color=th.INK, width=2.5))
    fig.add_annotation(x=marge_cas, y=1.0, yref="paper", text="<b>cas analysé</b>", showarrow=False,
                       xanchor="right" if marge_cas > 0 else "left", yanchor="top", xshift=-5 if marge_cas > 0 else 5,
                       font=dict(size=11, color=th.INK), bgcolor="rgba(255,255,255,.85)")
    fig.update_layout(barmode="overlay", bargap=0.04)
    fig.update_xaxes(title="Score − seuil   (négatif : bénin · positif : malin)")
    fig.update_yaxes(title="Nombre de patientes")
    return th.style(fig, 340)


def figure_distances(r: dict):
    """Distances aux deux centres, Mahalanobis et euclidienne (deux panneaux : échelles différentes)."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    import theme as th

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Mahalanobis²", "Euclidienne²"), horizontal_spacing=0.18)
    for c, (kB, kM) in enumerate([("d2_B", "d2_M"), ("euclid_B", "euclid_M")], start=1):
        vals = [r[kB], r[kM]]
        fig.add_trace(go.Bar(
            y=["Centre bénin", "Centre malin"], x=vals, orientation="h", showlegend=False,
            marker=dict(color=[th.COL_B, th.COL_M], cornerradius=4), width=0.55,
            text=[th.fr(v, 1) for v in vals], textposition="outside", textfont=dict(size=11, color=th.INK_2),
            cliponaxis=False, hovertemplate="%{y} : %{x:.2f}<extra></extra>"), row=1, col=c)
        fig.update_xaxes(range=[0, max(vals) * 1.3], row=1, col=c, showticklabels=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(showticklabels=False, col=2)
    fig.update_annotations(font=dict(size=12, color=th.INK))
    th.style(fig, 210, legend=False)
    fig.update_layout(margin=dict(t=30, b=4))
    return fig


def render() -> None:
    import streamlit as st
    import theme as th
    import explore_views as ev

    @st.cache_resource
    def _model():
        return load_model()

    @st.cache_data
    def _clean():
        return pd.read_csv(PROCESSED / "clean.csv", index_col=0)

    model, clean = _model(), _clean()
    feats = model["features"]
    marges = margins(model, clean)

    st.markdown(th.page_header(
        "Analyse discriminante", "Classer une patiente",
        "Le modèle compare la patiente aux centres des deux classes en distance de Mahalanobis. Son seuil a été "
        "réglé pour détecter au moins 95 % des tumeurs malignes (LDA régularisée, notebook 03)."), unsafe_allow_html=True)

    gauche, droite = st.columns([1, 1.75], gap="large")

    with gauche:
        st.markdown(th.section("Cas à analyser"), unsafe_allow_html=True)
        choix = st.selectbox(
            "Point de départ", ["Valeurs moyennes"] + list(clean.index),
            format_func=lambda c: c if isinstance(c, str) else f"Patiente {c} · {'maligne' if clean.loc[c, 'diagnosis'] == 'M' else 'bénigne'}",
            help="Tapez un numéro de patiente pour la retrouver, ou partez des valeurs moyennes.")
        base = model["par"]["mean"] if isinstance(choix, str) else clean.loc[choix, feats]
        values = {f: float(base[f]) for f in feats}

        modifier = st.toggle("Modifier les mesures", help="Saisissez vos propres valeurs pour un nouveau cas.")
        if modifier:
            onglets = st.tabs([STATS_FR[s] for s in ["mean", "se", "worst"]])
            for onglet, stat in zip(onglets, ["mean", "se", "worst"]):
                with onglet:
                    cols = st.columns(2)
                    for k, f in enumerate([c for c in feats if c.endswith(f"_{stat}")]):
                        values[f] = cols[k % 2].number_input(_label(f), value=float(base[f]), format="%.4f",
                                                             key=f"{choix}-{f}", help=f)
        else:
            apercu = pd.DataFrame({"Mesure": [_label(f) for f in feats if f.endswith("_mean")],
                                   "Valeur moyenne": [values[f] for f in feats if f.endswith("_mean")]})
            st.dataframe(apercu, hide_index=True, width="stretch", height=390,
                         column_config={"Valeur moyenne": st.column_config.NumberColumn(format="%.4f")})

    r = predict(model, values)
    coords = ev.project(st.cache_data(ev.load_pca)(), values)
    st.session_state["dernier_cas_acp"] = coords

    with droite:
        col = th.COL_M if r["malin"] else th.COL_B
        tag = "Maligne" if r["malin"] else "Bénigne"
        phrase = ("Le cas dépasse le seuil : il est classé du côté des tumeurs malignes."
                  if r["malin"] else "Le cas reste sous le seuil : il est classé du côté des tumeurs bénignes.")
        st.markdown(
            f'<div class="verdict" style="border-left: 5px solid {col};">'
            f'<span class="tag" style="background:{col}">Classe prédite : {tag}</span>'
            f'<div class="titre">{phrase}</div>'
            f'<div class="detail">Score {th.fr(r["score"], 2)} · seuil {th.fr(r["seuil"], 2)} · '
            f'marge {"+" if r["marge"] >= 0 else ""}{th.fr(r["marge"], 2)}</div></div>', unsafe_allow_html=True)

        if not isinstance(choix, str):
            reel_malin = clean.loc[choix, "diagnosis"] == "M"
            ok = reel_malin == r["malin"]
            st.markdown(f'<div class="{"ok" if ok else "alert"}" style="margin-top:.7rem">Diagnostic réel : '
                        f'<b>{"maligne" if reel_malin else "bénigne"}</b>. '
                        f'{"La prédiction est correcte." if ok else "La prédiction est fausse pour cette patiente."}</div>',
                        unsafe_allow_html=True)

        st.markdown(th.section("Distances aux centres des classes",
                               "La classe la plus proche en Mahalanobis l'emporte, avant ajustement du seuil."),
                    unsafe_allow_html=True)
        st.plotly_chart(figure_distances(r), width="stretch", config=th.PLOTLY_CONFIG)
        proche = lambda m: "malin" if m else "bénin"
        if r["mahal_malin"] != r["euclid_malin"]:
            st.markdown(f'<div class="alert">Les deux distances se contredisent : le centre le plus proche est '
                        f'<b>{proche(r["mahal_malin"])}</b> en Mahalanobis, mais <b>{proche(r["euclid_malin"])}</b> '
                        f'en euclidienne. L\'euclidienne ignore les corrélations entre variables.</div>', unsafe_allow_html=True)
        elif r["malin"] != r["mahal_malin"]:
            st.markdown('<div class="note">Le centre le plus proche est bénin, mais le seuil de sécurité classe le cas '
                        'en malin : le modèle accepte quelques fausses alertes pour manquer moins de tumeurs.</div>',
                        unsafe_allow_html=True)

    st.markdown(th.section("Position du cas parmi les 569 patientes",
                           "À gauche : le score du modèle. À droite : le plan principal de l'ACP."), unsafe_allow_html=True)
    g, d = st.columns(2)
    with g:
        st.plotly_chart(figure_marges(clean, marges, r["marge"]), width="stretch", config=th.PLOTLY_CONFIG)
    with d:
        st.plotly_chart(ev.figure_projection(st.cache_data(ev.load_pca)(), "CP1", "CP2", "Diagnostic réel", coords, height=340),
                        width="stretch", config=th.PLOTLY_CONFIG)
    st.caption("Outil pédagogique : il ne remplace pas un diagnostic médical. Même avec ce seuil, "
               "environ 5 % des tumeurs malignes ne sont pas détectées.")
