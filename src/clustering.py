"""
Regard non supervisé (partie 4) : K-means, classification ascendante hiérarchique (CAH)
et mesure de l'accord entre clusters et diagnostic réel.

Principe : les algorithmes ne voient JAMAIS le diagnostic. Il n'intervient qu'après coup,
pour mesurer l'accord (ARI, NMI, table de contingence).

Décisions documentées dans notebooks/04_clustering.ipynb.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------------
# Algorithmes
# ---------------------------------------------------------------------------
def kmeans_labels(Z, k: int = 2, n_init: int = 50, random_state: int = 0) -> np.ndarray:
    """K-means (algorithme de Lloyd, initialisation k-means++), n_init redémarrages."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(np.asarray(Z)).labels_


def cah_labels(Z, k: int = 2, method: str = "ward") -> tuple[np.ndarray, np.ndarray]:
    """CAH en distance euclidienne. Retourne (étiquettes 0..k-1, matrice de liaison)."""
    L = linkage(np.asarray(Z), method=method, metric="euclidean")
    return fcluster(L, k, criterion="maxclust") - 1, L


# ---------------------------------------------------------------------------
# Accord avec le diagnostic
# ---------------------------------------------------------------------------
def align_to_labels(clusters, y) -> np.ndarray:
    """Nomme chaque cluster par la classe majoritaire qu'il contient (0 = B, 1 = M).

    Le numéro d'un cluster est arbitraire (le cluster « 0 » n'a aucun sens médical) :
    on ne peut parler de sensibilité qu'après cet alignement, fait APRÈS le clustering.
    """
    clusters, y = np.asarray(clusters), np.asarray(y)
    nom = {c: int(y[clusters == c].mean() >= 0.5) for c in np.unique(clusters)}
    return np.array([nom[c] for c in clusters])


def agreement(clusters, y, Z=None) -> dict:
    """Indices d'accord entre une partition et le diagnostic.

    ARI et NMI ne dépendent pas des numéros des clusters (pas besoin d'aligner) ;
    exactitude, sensibilité, spécificité sont calculées après alignement.
    """
    clusters, y = np.asarray(clusters), np.asarray(y)
    p = align_to_labels(clusters, y)
    out = {
        "ARI": adjusted_rand_score(y, clusters),
        "NMI": normalized_mutual_info_score(y, clusters),
        "exactitude": float((p == y).mean()),
        "sensibilité": float((p[y == 1] == 1).mean()),
        "spécificité": float((p[y == 0] == 0).mean()),
        "M manquées": int(((y == 1) & (p == 0)).sum()),
        "B mal placées": int(((y == 0) & (p == 1)).sum()),
        "tailles": "/".join(str(s) for s in np.bincount(clusters)),
    }
    if Z is not None and len(np.unique(clusters)) > 1:
        out["silhouette"] = silhouette_score(np.asarray(Z), clusters)
    return out


def contingency(clusters, y, names=("bénin", "malin")) -> pd.DataFrame:
    """Table de contingence diagnostic × cluster aligné, avec totaux."""
    p = align_to_labels(clusters, y)
    t = pd.crosstab(pd.Series(np.asarray(y)).map(dict(enumerate(names))).rename("Diagnostic réel"),
                    pd.Series(p).map({0: f"cluster « {names[0]} »", 1: f"cluster « {names[1]} »"})
                    .rename("Cluster"), margins=True, margins_name="Total")
    return t


# ---------------------------------------------------------------------------
# La structure en 2 groupes existe-t-elle sans l'étiquette ?
# ---------------------------------------------------------------------------
def hopkins(Z, frac: float = 0.1, n_rep: int = 20, random_state: int = 0) -> tuple[float, float]:
    """Statistique de Hopkins H (moyenne, écart-type sur n_rep tirages).

    H ≈ 0,5 : données réparties au hasard ; H → 1 : tendance à former des groupes.
    u = distance d'un point tiré uniformément dans la boîte des données à son plus proche voisin réel ;
    w = distance d'un point réel à son plus proche voisin réel.  H = Σu / (Σu + Σw).
    """
    M = np.asarray(Z, dtype=float)
    rng = np.random.default_rng(random_state)
    n, m = len(M), max(1, int(frac * len(M)))
    nn = NearestNeighbors(n_neighbors=2).fit(M)
    H = []
    for _ in range(n_rep):
        U = rng.uniform(M.min(0), M.max(0), size=(m, M.shape[1]))
        u = nn.kneighbors(U, 1)[0][:, 0]
        w = nn.kneighbors(M[rng.choice(n, m, replace=False)], 2)[0][:, 1]
        H.append(u.sum() / (u.sum() + w.sum()))
    return float(np.mean(H)), float(np.std(H))


def permutation_null(Z, k: int = 2, n_rep: int = 30, random_state: int = 0) -> np.ndarray:
    """Silhouettes de K-means sur des données « sans structure de groupes ».

    Chaque colonne est permutée indépendamment : les distributions de chaque variable
    (asymétrie, valeurs extrêmes) sont gardées, mais les liens entre variables sont détruits.
    Si la silhouette réelle dépasse nettement ces valeurs, les groupes ne viennent pas
    seulement de la forme des variables prises une à une.
    """
    M = np.asarray(Z, dtype=float)
    rng = np.random.default_rng(random_state)
    sils = []
    for _ in range(n_rep):
        P = np.column_stack([rng.permutation(col) for col in M.T])
        lab = KMeans(k, n_init=5, random_state=0).fit(P).labels_
        sils.append(silhouette_score(P, lab))
    return np.array(sils)


def kmeans_stability(Z, k: int = 2, n_boot: int = 50, random_state: int = 0) -> np.ndarray:
    """Stabilité par bootstrap : ARI entre la partition de référence et celle obtenue
    sur un rééchantillon (comparée sur les patientes tirées)."""
    M = np.asarray(Z, dtype=float)
    rng = np.random.default_rng(random_state)
    ref = kmeans_labels(M, k)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(len(M), len(M), replace=True)
        km = KMeans(k, n_init=10, random_state=b).fit(M[idx])
        aris.append(adjusted_rand_score(ref, km.predict(M)))
    return np.array(aris)
