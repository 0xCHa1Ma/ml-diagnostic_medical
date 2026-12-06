"""
Formulaire de prédiction Mahalanobis / LDA pour le dashboard.

"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

COL_B, COL_M = "#2E86AB", "#E4572E"          # mêmes couleurs que le rapport (bénin bleu, malin rouge)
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
CSS = """
<style>
.verdict {padding: 1.1rem 1.4rem; border-radius: 10px; margin: .5rem 0 1rem 0;}
.verdict .titre {font-size: 1.6rem; font-weight: 700; line-height: 1.2;}
.verdict .detail {opacity: .8; margin-top: .3rem;}
</style>
"""


def _graphique(clean: pd.DataFrame, marges: pd.Series, r: dict):
    import matplotlib.pyplot as plt

    lo, hi = np.percentile(marges, [1, 99])
    lo, hi = min(lo, r["marge"]) - 1, max(hi, r["marge"]) + 1
    bins = np.linspace(lo, hi, 40)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for lab, nom, col in [("B", "Bénignes", COL_B), ("M", "Malignes", COL_M)]:
        ax.hist(marges[clean["diagnosis"] == lab].clip(lo, hi), bins=bins, alpha=0.55, color=col, label=nom)
    ax.axvline(0, color="k", ls="--", lw=1.2)
    ax.text(0, ax.get_ylim()[1] * 0.96, " seuil de décision", fontsize=8, va="top")
    ax.axvline(r["marge"], color="#111", lw=2.6, label="Cette patiente")
    ax.set(xlabel="Score − seuil  (à droite : « malin »)", ylabel="Nombre de patientes",
           title="Où se situe la patiente par rapport aux 569 cas du jeu de données")
    ax.title.set_fontsize(10)
    ax.legend(fontsize=8, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def render() -> None:
    import streamlit as st

    @st.cache_resource
    def _model():
        return load_model()

    @st.cache_data
    def _clean():
        return pd.read_csv(PROCESSED / "clean.csv", index_col=0)

    model, clean = _model(), _clean()
    feats = model["features"]
    marges = margins(model, clean)

    @st.cache_data(show_spinner=False)
    def _png(marge: float, malin: bool) -> bytes:
        import io
        import matplotlib.pyplot as plt
        fig = _graphique(clean, marges, {"marge": marge, "malin": malin})
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)                                 # libère la mémoire à chaque figure
        return buf.getvalue()

    st.markdown(CSS, unsafe_allow_html=True)
    st.header("🔬 Prédiction pour une patiente")
    st.caption("Analyse discriminante linéaire régularisée, règle du centre le plus proche en distance de "
               "Mahalanobis, seuil réglé pour détecter au moins 95 % des tumeurs malignes (notebook 03).")

    # 1. point de départ
    choix = st.selectbox(
        "Point de départ", ["Valeurs moyennes"] + list(clean.index),
        format_func=lambda c: c if isinstance(c, str) else f"Patiente n° {c}",
        help="Choisis une patiente du jeu de données (tu peux taper son numéro) ou pars des valeurs moyennes.")
    base = model["par"]["mean"] if isinstance(choix, str) else clean.loc[choix, feats]

    # 2. saisie des 30 mesures (créées seulement si on veut les modifier : l'application reste rapide)
    values = {f: float(base[f]) for f in feats}
    if st.toggle("✏️ Modifier les 30 mesures"):
        cols = st.columns(3)
        for col, stat in zip(cols, ["mean", "se", "worst"]):
            with col:
                st.markdown(f"**{STATS_FR[stat]}**")
                for f in [c for c in feats if c.endswith(f"_{stat}")]:
                    values[f] = st.number_input(_label(f), value=float(base[f]), format="%.5f",
                                                key=f"{choix}-{f}", help=f)

    # 3. résultat
    if st.button("Lancer la prédiction", type="primary", use_container_width=True):
        r = predict(model, values)
        color, titre = (COL_M, "Tumeur classée MALIGNE") if r["malin"] else (COL_B, "Tumeur classée BÉNIGNE")
        st.markdown(
            f'<div class="verdict" style="border-left: 8px solid {color}; background: {color}1F;">'
            f'<div class="titre" style="color:{color}">{titre}</div>'
            f'<div class="detail">Score {r["score"]:.2f} · seuil {r["seuil"]:.2f} · '
            f'marge {r["marge"]:+.2f} (≥ 0 : malin)</div></div>', unsafe_allow_html=True)

        if not isinstance(choix, str):
            reel_malin = clean.loc[choix, "diagnosis"] == "M"
            ok = reel_malin == r["malin"]
            (st.success if ok else st.error)(
                f"Diagnostic réel dans le jeu de données : **{'maligne' if reel_malin else 'bénigne'}** "
                f"→ {'la prédiction est correcte.' if ok else 'la prédiction est fausse pour cette patiente.'}")

        gauche, droite = st.columns([1, 1.25])
        with gauche:
            st.markdown("**Distances aux centres des classes** (au carré)")
            m1, m2 = st.columns(2)
            m1.metric("Mahalanobis → bénin", f"{r['d2_B']:.1f}")
            m2.metric("Mahalanobis → malin", f"{r['d2_M']:.1f}")
            m3, m4 = st.columns(2)
            m3.metric("Euclidienne → bénin", f"{r['euclid_B']:.1f}")
            m4.metric("Euclidienne → malin", f"{r['euclid_M']:.1f}")
            if r["malin"] != r["euclid_malin"]:
                st.warning("**Désaccord** : la distance euclidienne donnerait le verdict inverse "
                           "(notebook 03, § 5).")
            else:
                st.info("Les deux distances donnent le même verdict.")
        with droite:
            st.image(_png(round(r["marge"], 4), r["malin"]), use_container_width=True)

        st.caption("⚠️ Outil pédagogique : il ne remplace pas un diagnostic médical. "
                   "Même avec ce seuil, environ 5 % des tumeurs malignes ne sont pas détectées.")