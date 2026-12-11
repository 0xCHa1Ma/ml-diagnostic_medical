"""Figures complémentaires du rapport (justification des décisions)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "notebooks"))
import preprocessing as pp, pca_analysis as pa
from _style import setup, COL_B, COL_M
setup()
FIG = ROOT / "reports" / "figures"
df, X, y = pp.load_clean_data(ROOT / "data" / "raw" / "data.csv")

# --- f16 : ACP non réduite vs réduite : contributions à CP1 -------------------
Xc = X - X.mean()
v, U = np.linalg.eigh(np.cov(Xc.T)); o = np.argsort(v)[::-1]; v, U = v[o], U[:, o]
ctr_raw = pd.Series(100 * U[:, 0] ** 2, index=X.columns).sort_values(ascending=False)
pca = pa.fit_pca(X)
ctr_z = pca.contributions["CP1"].sort_values(ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
fr = lambda x: f"{x:.1f}".replace(".", ",")
for ax, s, t, col, xm in [(axes[0], ctr_raw.head(8), f"Sans réduction : CP1 = {fr(100*v[0]/v.sum())} % de variance", "#9C9C9C", 85),
                      (axes[1], ctr_z.head(8), f"Avec Z-score : CP1 = {fr(100*pca.explained_ratio['CP1'])} % de variance", "#2E86AB", 8.5)]:
    s = s[::-1]
    ax.barh(s.index, s.values, color=[COL_M if "area" in i else col for i in s.index])
    for i, val in enumerate(s.values):
        ax.text(val + xm * 0.012, i, f"{fr(val)} %", va="center", fontsize=8)
    ax.set_xlim(0, xm); ax.set_xlabel("contribution à CP1 (%)"); ax.set_title(t)
axes[0].text(38, 1.5, "les 3 variables d'aire\n= 99,6 % de CP1", color=COL_M, fontsize=8.5, fontweight="bold")
axes[1].text(0.3, -0.9, "échelle 10 fois plus petite : aucune variable > 7 %", color="#2E86AB", fontsize=8.5, fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "f16_acp_sans_avec_reduction.png"); plt.close()

# --- f17 : part de malignes parmi les points signalés --------------------------
Zd = pp.zscore(X)
flags = {"IQR brut": pp.iqr_flags(X).any(axis=1), "IQR après log": pp.iqr_flags(np.log1p(X)).any(axis=1),
         "MAD (|M| > 3,5)": pp.mad_flags(X).any(axis=1),
         "Isolation Forest": pd.Series(IsolationForest(random_state=0, contamination=0.05).fit_predict(Zd) == -1, index=X.index)}
fig, ax = plt.subplots(figsize=(8.5, 3.8))
names = list(flags); xs = np.arange(len(names)); w = 0.38
a = [100 * y[f].mean() for f in flags.values()]; b = [100 * y[~f].mean() for f in flags.values()]
r1 = ax.bar(xs - w/2, a, w, color=COL_M, label="parmi les points signalés")
r2 = ax.bar(xs + w/2, b, w, color="#BBBBBB", label="parmi les autres patientes")
ax.axhline(100 * y.mean(), ls="--", color="k", lw=1); ax.text(-0.45, 100*y.mean()+1.5, "taux global 37,3 %", ha="left", fontsize=8)
for r in list(r1) + list(r2):
    ax.text(r.get_x() + r.get_width()/2, r.get_height() + 1.5, f"{r.get_height():.0f} %", ha="center", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels([f"{n}\n({int(f.sum())} patientes)" for n, f in flags.items()], fontsize=9)
ax.set_ylabel("tumeurs malignes (%)"); ax.set_ylim(0, 105); ax.legend(loc="upper left", fontsize=8)
ax.set_title("Les valeurs extrêmes sont majoritairement des tumeurs malignes")
plt.tight_layout(); plt.savefig(FIG / "f17_outliers_malignes.png"); plt.close()

# --- f18 : schéma du pipeline de prétraitement --------------------------------
steps = [("Fichier brut", "569 lignes × 33 colonnes"), ("Colonne parasite", "supprimée (100 % vide)"), ("Identifiant id", "mis en index"),
         ("Manquants et zéros", "aucune imputation"), ("Lignes worst=mean", "conservées + drapeau"),
         ("Cible diagnosis", "B → 0, M → 1"), ("Valeurs extrêmes", "toutes conservées"), ("Z-score", "dans un Pipeline"),
         ("Données prêtes", "569 × 30 variables")]
fig, ax = plt.subplots(figsize=(12, 3.6)); ax.axis("off"); ax.set_xlim(0, 5); ax.set_ylim(0, 2)
pos = [(i, 1.15) for i in range(5)] + [(4 - i, 0.15) for i in range(4)]
for k, ((t, d), (x0, y0)) in enumerate(zip(steps, pos)):
    fc = "#D9D9D9" if k in (0, len(steps) - 1) else "#E8EEF6"
    ax.add_patch(FancyBboxPatch((x0 + 0.08, y0), 0.84, 0.6, boxstyle="round,pad=0.02", fc=fc, ec="#333333", lw=0.8))
    ax.text(x0 + 0.5, y0 + 0.4, f"{k}. {t}" if 0 < k < len(steps) - 1 else t, ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(x0 + 0.5, y0 + 0.18, d, ha="center", va="center", fontsize=8.5, color="#333333")
    if k < len(steps) - 1:
        x1, y1 = pos[k + 1]
        if y1 == y0:
            sgn = 1 if x1 > x0 else -1
            ax.annotate("", xy=(x1 + 0.5 - sgn * 0.44, y0 + 0.3), xytext=(x0 + 0.5 + sgn * 0.44, y0 + 0.3),
                        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1))
        else:
            ax.annotate("", xy=(x1 + 0.5, y1 + 0.62), xytext=(x0 + 0.5, y0 - 0.02), arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1))
ax.set_title("Chaîne de prétraitement retenue (src/preprocessing.py)", fontsize=11, fontweight="bold")
plt.savefig(FIG / "f18_pipeline_pretraitement.png"); plt.close()
print("ok")
