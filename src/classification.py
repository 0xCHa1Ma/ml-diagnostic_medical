"""
Discrimination supervisée : LDA, distances de Mahalanobis aux centres de classes,
comparaison à la distance euclidienne, validation croisée et faux négatifs.

Notations (2 classes : B = 0, M = 1 ; M est la classe positive, voir preprocessing.py) :
    Z       : variables centrées-réduites (écart-type corrigé, ddof = 1)
    mu_k    : centre (moyenne) de la classe k, calculé dans l'espace Z
    Sigma_W : covariance intra-classe poolée  = Σ_k Σ_{i∈k} (z_i − mu_k)(z_i − mu_k)ᵀ / (n − K)
    Sigma_B : covariance inter-classe         = Σ_k (n_k / n) (mu_k − mu)(mu_k − mu)ᵀ   (rang K − 1 = 1)
    d²(z, mu_k) = (z − mu_k)ᵀ Sigma_W⁻¹ (z − mu_k)        (distance de Mahalanobis au carré)
    a       = Sigma_W⁻¹ (mu_M − mu_B)                      (direction de Fisher, non normalisée)
    LD1     = z · w   avec  w = a / D,  D² = (mu_M − mu_B)ᵀ a   →  Var_intra(LD1) = 1

Règle de décision (LDA = centre le plus proche en Mahalanobis, corrigé des probabilités a priori) :
    d²(z, mu_B) − d²(z, mu_M) = 2 (z − m)ᵀ a    avec  m = (mu_B + mu_M) / 2
    score(z) = ½ [d²(z, mu_B) − d²(z, mu_M)] + ln(π_M / π_B)    →   « malin » si score > 0

La standardisation est APPRISE DANS fit() : utiliser ces classes dans une validation croisée
ne provoque donc aucune fuite de données.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

CLASS_NAMES = {0: "Bénin", 1: "Malin"} 


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _as_frame(X, columns=None) -> pd.DataFrame:
    """Accepte DataFrame, Series (un seul cas) ou tableau numpy."""
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        return X.to_frame().T
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return pd.DataFrame(arr, columns=columns)


def scatter_matrices(Z: pd.DataFrame, y) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (Sigma_W, Sigma_B) : covariances intra-classe poolée et inter-classe."""
    y = np.asarray(y).astype(int)
    n, classes = len(Z), np.unique(y)
    mu = Z.mean()
    sw = pd.DataFrame(0.0, index=Z.columns, columns=Z.columns)
    sb = pd.DataFrame(0.0, index=Z.columns, columns=Z.columns)
    for k in classes:
        Zk = Z[y == k]
        mk = Zk.mean()
        sw += (Zk - mk).T @ (Zk - mk)
        d = (mk - mu).values.reshape(-1, 1)
        sb += (len(Zk) / n) * pd.DataFrame(d @ d.T, index=Z.columns, columns=Z.columns)
    return sw / (n - len(classes)), sb


def fisher_criterion(w, sigma_w: pd.DataFrame, sigma_b: pd.DataFrame) -> float:
    """J(w) = wᵀ Sigma_B w / wᵀ Sigma_W w : rapport variance inter / variance intra le long de w."""
    w = np.asarray(w, dtype=float)
    return float(w @ sigma_b.values @ w / (w @ sigma_w.values @ w))


# ---------------------------------------------------------------------------
# Classifieur « centre le plus proche » : Mahalanobis (= LDA) ou euclidienne
# ---------------------------------------------------------------------------
class DiscriminantClassifier(BaseEstimator, ClassifierMixin):
    """Classifieur à 2 classes par distance aux centres de classes.

    Paramètres
    ----------
    metric : "mahalanobis" (matrice Sigma_W poolée, équivaut à la LDA) ou "euclidienne"
             (distance euclidienne dans l'espace Z : Sigma_W est remplacée par l'identité).
    priors : "empirical" (π_k = n_k / n, comme la LDA) ou "equal" (π_B = π_M = 0,5).
             Ignorés pour la distance euclidienne (règle du centre le plus proche).
    shrinkage : α ∈ [0, 1]. Sigma_W ← (1 − α) Sigma_W + α · tr(Sigma_W)/p · I.
             Régularise la matrice quasi singulière (conditionnement ≈ 10⁵).
    standardize : centre-réduit avec les moyennes / écarts-types du jeu d'entraînement.

    Attributs appris : mean_, std_, centers_, priors_, sigma_w_, a_, w_, D_, condition_number_.
    """

    def __init__(self, metric="mahalanobis", priors="empirical", shrinkage=0.0, standardize=True):
        self.metric = metric
        self.priors = priors
        self.shrinkage = shrinkage
        self.standardize = standardize

    # ---- apprentissage ----------------------------------------------------
    def fit(self, X, y):
        if self.metric not in ("mahalanobis", "euclidienne"):
            raise ValueError("metric doit valoir 'mahalanobis' ou 'euclidienne'")
        X = _as_frame(X)
        y = np.asarray(y).astype(int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("y doit contenir exactement les classes 0 (bénin) et 1 (malin)")
        self.classes_ = np.array([0, 1])
        self.features_ = list(X.columns)
        p, n = X.shape[1], len(X)

        self.mean_ = X.mean() if self.standardize else pd.Series(0.0, index=X.columns)
        self.std_ = X.std(ddof=1) if self.standardize else pd.Series(1.0, index=X.columns)
        Z = (X - self.mean_) / self.std_

        n_k = np.bincount(y, minlength=2)
        self.priors_ = np.array([0.5, 0.5]) if self.priors == "equal" else n_k / n
        self.centers_ = pd.DataFrame([Z[y == k].mean() for k in (0, 1)], index=["B", "M"])

        sigma_w, _ = scatter_matrices(Z, y)
        if self.shrinkage:
            sigma_w = (1 - self.shrinkage) * sigma_w + self.shrinkage * np.trace(sigma_w) / p * np.eye(p)
        if self.metric == "euclidienne":
            sigma_w = pd.DataFrame(np.eye(p), index=X.columns, columns=X.columns)
        self.sigma_w_ = sigma_w
        self.sigma_w_inv_ = pd.DataFrame(np.linalg.inv(sigma_w.values), index=X.columns, columns=X.columns)
        ev = np.linalg.eigvalsh(sigma_w.values)
        self.condition_number_ = float(ev.max() / ev.min())

        delta = self.centers_.loc["M"] - self.centers_.loc["B"]
        self.a_ = self.sigma_w_inv_ @ delta                       # direction de Fisher (non normalisée)
        self.D_ = float(np.sqrt(delta @ self.a_))                 # distance entre les deux centres
        self.w_ = self.a_ / self.D_                               # axe discriminant normalisé
        self.midpoint_ = self.centers_.mean()
        return self

    # ---- projection / distances ------------------------------------------
    def _standardize(self, X) -> pd.DataFrame:
        X = _as_frame(X, columns=self.features_)
        return (X[self.features_] - self.mean_) / self.std_

    def distances(self, X) -> pd.DataFrame:
        """Distances AU CARRÉ aux deux centres (métrique choisie) : colonnes d2_B et d2_M."""
        Z = self._standardize(X)
        out = {}
        for k, name in ((0, "B"), (1, "M")):
            d = Z.values - self.centers_.loc[name].values
            out[f"d2_{name}"] = np.einsum("ij,jk,ik->i", d, self.sigma_w_inv_.values, d)
        return pd.DataFrame(out, index=Z.index)

    def project(self, X) -> pd.Series:
        """Score discriminant LD1 = z · w (variance intra-classe = 1 pour Mahalanobis)."""
        Z = self._standardize(X)
        return pd.Series(Z.values @ self.w_.values, index=Z.index, name="LD1")

    def contributions(self, X) -> pd.DataFrame:
        """Terme de chaque variable dans le score : (z_j − m_j) a_j. La somme (+ ln π_M/π_B) = score."""
        Z = self._standardize(X)
        return (Z - self.midpoint_) * self.a_

    def structure_correlations(self, X) -> pd.Series:
        """Corrélation de chaque variable avec LD1 (lecture stable de l'axe, comme le cercle de l'ACP)."""
        Z, ld1 = self._standardize(X), self.project(X)
        return Z.apply(lambda c: np.corrcoef(c, ld1)[0, 1])

    # ---- décision ---------------------------------------------------------
    def decision_function(self, X) -> np.ndarray:
        """Score > 0 → malin. Mahalanobis : log-rapport de probabilités a posteriori (modèle LDA)."""
        Z = self._standardize(X)
        s = (Z.values - self.midpoint_.values) @ self.a_.values
        if self.metric == "mahalanobis":
            s = s + np.log(self.priors_[1] / self.priors_[0])
        return s

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) > 0).astype(int)

    def predict_proba(self, X) -> np.ndarray:
        """P(malin | x) = sigmoïde(score) — valable pour la métrique de Mahalanobis (modèle LDA)."""
        if self.metric != "mahalanobis":
            raise ValueError("predict_proba n'est défini que pour la métrique de Mahalanobis")
        p1 = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p1, p1])


# ---------------------------------------------------------------------------
# Choix du seuil pour limiter les faux négatifs (sans fuite de données)
# ---------------------------------------------------------------------------
class SensitivityTarget(BaseEstimator, ClassifierMixin):
    """Déplace le seuil de décision pour atteindre une sensibilité cible.

    Le seuil est choisi sur des scores « hors pli » calculés À L'INTÉRIEUR du jeu d'entraînement
    (validation croisée interne) : le jeu de test d'une validation externe n'intervient jamais.
    """

    def __init__(self, estimator=None, target=0.98, inner_splits=5, random_state=0):
        self.estimator = estimator
        self.target = target
        self.inner_splits = inner_splits
        self.random_state = random_state

    def fit(self, X, y):
        X, y = _as_frame(X), pd.Series(np.asarray(y).astype(int), index=_as_frame(X).index)
        self.classes_ = np.array([0, 1])
        cv = StratifiedKFold(self.inner_splits, shuffle=True, random_state=self.random_state)
        scores = np.empty(len(y))
        for tr, te in cv.split(X, y):
            m = clone(self.estimator).fit(X.iloc[tr], y.iloc[tr])
            scores[te] = m.decision_function(X.iloc[te])
        # seuil t tel qu'au moins `target` des malins aient un score ≥ t
        self.threshold_ = float(np.quantile(scores[y.values == 1], 1 - self.target, method="lower"))
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def decision_function(self, X) -> np.ndarray:
        return self.estimator_.decision_function(X) - self.threshold_

    def predict(self, X) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)


# ---------------------------------------------------------------------------
# Métriques et validation croisée
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Métriques avec M (malin) comme classe positive."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    div = lambda a, b: a / b if b else np.nan
    out = {
        "exactitude": (tp + tn) / (tp + tn + fp + fn),
        "sensibilité": div(tp, tp + fn),          # rappel des malins : part des malins détectés
        "spécificité": div(tn, tn + fp),          # part des bénins correctement écartés
        "précision (VPP)": div(tp, tp + fp),      # parmi les « malin » prédits, part de vrais malins
        "VPN": div(tn, tn + fn),                  # parmi les « bénin » prédits, part de vrais bénins
        "FN": int(fn), "FP": int(fp), "VN": int(tn), "VP": int(tp),
    }
    out["exactitude équilibrée"] = np.nanmean([out["sensibilité"], out["spécificité"]])
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["AUC"] = roc_auc_score(y_true, y_score)
    return out


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    """Matrice de confusion étiquetée (lignes = réalité, colonnes = prédiction)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["Réel : bénin", "Réel : malin"], columns=["Prédit : bénin", "Prédit : malin"])


def out_of_fold(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 10, random_state: int = 42) -> pd.DataFrame:
    """Prédictions « hors pli » : chaque patiente est prédite par un modèle qui ne l'a jamais vue."""
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
    pred, score, fold = (np.empty(len(y)) for _ in range(3))
    for f, (tr, te) in enumerate(cv.split(X, y)):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred[te] = m.predict(X.iloc[te])
        try:
            score[te] = m.decision_function(X.iloc[te])
        except AttributeError:                      # ex. DummyClassifier
            score[te] = m.predict_proba(X.iloc[te])[:, 1]
        fold[te] = f
    return pd.DataFrame({"y": y.values, "y_pred": pred.astype(int), "score": score, "pli": fold.astype(int)}, index=X.index)


def evaluate_models(models: dict, X: pd.DataFrame, y: pd.Series, n_splits: int = 10,
                    n_repeats: int = 5, random_state: int = 42):
    """Validation croisée stratifiée répétée.

    Retourne (résumé, oof) : `résumé` = moyennes sur les répétitions (± écart-type de la sensibilité),
    `oof[nom]` = prédictions hors pli de la 1re répétition (pour matrices de confusion et analyse des FN).
    """
    rows, oof = {}, {}
    for name, model in models.items():
        reps = []
        for r in range(n_repeats):
            o = out_of_fold(model, X, y, n_splits, random_state + r)
            reps.append(classification_metrics(o["y"], o["y_pred"], o["score"]))
            if r == 0:
                oof[name] = o
        d = pd.DataFrame(reps)
        rows[name] = d.mean().to_dict() | {"± sensibilité": d["sensibilité"].std()}
    cols = ["exactitude", "sensibilité", "± sensibilité", "spécificité", "précision (VPP)", "AUC", "FN", "FP"]
    return pd.DataFrame(rows).T[cols], oof


def threshold_table(y_true, score, thresholds=None) -> pd.DataFrame:
    """Sensibilité / spécificité / FN / FP pour une liste de seuils sur le score (malin si score ≥ seuil)."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    if thresholds is None:
        thresholds = np.linspace(np.percentile(score, 1), np.percentile(score, 99), 60)
    rows = []
    for t in thresholds:
        m = classification_metrics(y_true, (score >= t).astype(int))
        rows.append({"seuil": t, "sensibilité": m["sensibilité"], "spécificité": m["spécificité"],
                     "FN": m["FN"], "FP": m["FP"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Mahalanobis vs euclidienne
# ---------------------------------------------------------------------------
def compare_distances(X: pd.DataFrame, y: pd.Series, shrinkage: float = 0.0):
    """Ajuste les deux règles « centre le plus proche » sur tout l'échantillon (usage descriptif).

    Retourne (tableau, modèle_mahalanobis, modèle_euclidien). Les priors sont égaux pour les deux
    règles : seule la distance change.
    """
    mm = DiscriminantClassifier("mahalanobis", priors="equal", shrinkage=shrinkage).fit(X, y)
    me = DiscriminantClassifier("euclidienne").fit(X, y)
    dm, de = mm.distances(X), me.distances(X)
    t = pd.DataFrame({
        "y": y.values,
        "d2_Mahal_B": dm["d2_B"], "d2_Mahal_M": dm["d2_M"],
        "d2_Eucl_B": de["d2_B"], "d2_Eucl_M": de["d2_M"],
        "pred_Mahal": mm.predict(X), "pred_Eucl": me.predict(X),
    }, index=X.index)
    t["désaccord"] = t["pred_Mahal"] != t["pred_Eucl"]
    t["Mahal juste"] = t["pred_Mahal"] == t["y"]
    t["Eucl juste"] = t["pred_Eucl"] == t["y"]
    return t, mm, me


def grouped_contributions(contrib: pd.Series, groups: dict) -> pd.Series:
    """Somme les contributions variable par variable au sein de familles (ex. taille, forme)."""
    return pd.Series({g: contrib[[c for c in cols if c in contrib.index]].sum() for g, cols in groups.items()})


# ---------------------------------------------------------------------------
# Export pour le dashboard (formulaire de prédiction)
# ---------------------------------------------------------------------------
def export_parameters(model, out_dir: str | Path, prefix: str = "lda") -> list[Path]:
    """Écrit les paramètres nécessaires pour prédire un nouveau cas sans refaire l'apprentissage.

    `model` est un DiscriminantClassifier, ou un SensitivityTarget qui l'enveloppe : dans ce cas le
    seuil de décision appris est exporté aussi (règle du dashboard : « malin » si score ≥ seuil).
    """
    threshold = 0.0
    if isinstance(model, SensitivityTarget):
        threshold, model = model.threshold_, model.estimator_
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    par = pd.DataFrame({
        "mean": model.mean_, "std": model.std_,
        "centre_B": model.centers_.loc["B"], "centre_M": model.centers_.loc["M"],
        "a": model.a_, "w": model.w_,
    })
    resume = pd.Series({"prior_B": model.priors_[0], "prior_M": model.priors_[1], "D": model.D_,
                        "conditionnement": model.condition_number_, "shrinkage": model.shrinkage,
                        "seuil": threshold}, name="valeur")
    files = [out / f"{prefix}_parametres.csv", out / f"{prefix}_covariance_poolee.csv", out / f"{prefix}_resume.csv"]
    par.to_csv(files[0])
    model.sigma_w_.to_csv(files[1])
    resume.to_csv(files[2])
    return files
