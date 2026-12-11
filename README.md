# Aide au diagnostic médical : caractériser et discriminer des tumeurs mammaires

Projet M1 Informatique (Université Sorbonne Paris Nord, Institut Galilée) : analyse exploratoire du jeu
**Breast Cancer Wisconsin (Diagnostic)**, avec 569 patientes et 30 mesures de noyaux cellulaires calculées sur des images
de biopsie. La cible est le diagnostic bénin ou malin.

**Problématique.** Des indicateurs mesurés automatiquement sur les images peuvent-ils aider à **trier plus vite les dossiers**
avant l'avis du médecin ? Si oui, avec quelles garanties et quelles limites ?

## Résultats principaux

| Partie | Résultat clé | Notebook |
|---|---|---|
| 1. Prétraitement | Colonne parasite `Unnamed: 32` expliquée puis retirée ; aucune valeur manquante réelle ; valeurs extrêmes **conservées** (majoritairement malignes) ; Z-score justifié par des échelles de 0,001 à 4 000 | `01` |
| 2. Exploration et ACP | 23 variables sur 30 ont un VIF > 10 (rayon, périmètre et aire corrélés à plus de 0,99) ; **7 axes gardent 90 %** de l'information, **10 axes en gardent 95 %** ; l'axe 1 (44 %) est un axe de taille et d'irrégularité | `01`, `02` |
| 3. Discrimination | **1 axe discriminant** (2 classes) ; Mahalanobis bat l'euclidienne (exactitude 96,2 % contre 93,0 %) ; modèle retenu : LDA régularisée avec un seuil réglé pour la sensibilité, qui atteint en validation croisée **95,3 % de sensibilité, 98,9 % de spécificité et 97,5 % d'exactitude** | `03` |
| 4. Non supervisé | Sans étiquette, **K-means retrouve le diagnostic à 91 %** (ARI = 0,67) et la CAH de Ward à 88 % (ARI = 0,58). Les désaccords sont des tumeurs malignes petites et peu irrégulières | `04` |

Les réponses détaillées aux quatre questions du sujet se trouvent dans [`reports/reponses_questions.md`](reports/reponses_questions.md).

## Installation

Il faut Python 3.10 ou plus récent.

```bash
git clone https://github.com/0xCHa1Ma/ml-diagnostic_medical.git
cd ml-diagnostic_medical
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Le fichier brut `data/raw/data.csv` est fourni dans le dépôt. Il est identique au fichier Kaggle :
https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data

## Exécution

### 1. Notebooks (à exécuter dans l'ordre)

Chaque notebook lit les exports du précédent dans `data/processed/`.

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_preprocessing_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_pca.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_discriminant_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_clustering.ipynb
cd ..
python reports/make_extra_figures.py      # 3 figures complémentaires du rapport
```

Vous pouvez aussi les ouvrir dans Jupyter ou VS Code et choisir **Run All**. Les notebooks fournis sont déjà exécutés, avec leurs
sorties. La première ligne de code de chaque notebook trouve la racine du projet, aussi bien depuis `notebooks/` que depuis la racine.

### 2. Dashboard

Depuis la **racine** du dépôt :

```bash
streamlit run dashboard/app.py
```

Le dashboard s'ouvre sur http://localhost:8501. Il est organisé en six pages, accessibles depuis le menu latéral :

| Page | Contenu |
|---|---|
| Vue d'ensemble | Chiffres clés, démarche en 4 étapes, comparaison interactive des règles de classement (sensibilité et spécificité) |
| Projection ACP | **Projection des patientes sur les axes principaux** (au choix parmi CP1 à CP7), colorée selon le diagnostic, le cluster K-means ou les désaccords, avec la variance par axe |
| Corrélations | **Cercle des corrélations interactif** (choix des axes, des familles de variables, filtre sur le cos²) et **matrice de corrélation** avec les paires les plus redondantes |
| Clustering | Accord K-means / CAH avec le diagnostic (ARI, contingence), comparaison côte à côte sur le plan principal, analyse des désaccords |
| Prédiction | **Sélection d'une patiente ou saisie des 30 mesures**, puis classe prédite, **distances de Mahalanobis** (et euclidiennes) aux deux centres, position du cas parmi les 569 patientes |
| Limites | Les limites pour un usage clinique réel |

Les trois fonctions exigées par le sujet sont en gras. Tous les graphiques sont interactifs : survol, zoom, export PNG.

Le dashboard ne réentraîne rien. Il lit les paramètres exportés par les notebooks : ce qu'il affiche est donc exactement ce
qui est présenté dans le rapport.

## Organisation du dépôt

```
├── data/
│   ├── raw/data.csv                        fichier Kaggle brut (non modifié)
│   └── processed/                          exports des notebooks (lus par le dashboard)
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb          audit, nettoyage, EDA, informativité, VIF, valeurs extrêmes, Z-score
│   ├── 02_pca.ipynb                        ACP normée, choix du nombre d'axes, cercle, contributions, cos², robustesse
│   ├── 03_discriminant_analysis.ipynb      LDA, Mahalanobis vs euclidienne, validation croisée, question 2, seuil
│   ├── 04_clustering.ipynb                 K-means, CAH, ARI/NMI, désaccords, séparation « naturelle »
│   └── _style.py                           couleurs communes (bénin bleu, malin rouge)
├── src/
│   ├── preprocessing.py                    source unique du prétraitement (chargement, nettoyage, Z-score, outliers)
│   ├── pca_analysis.py                     ACP normée (valeurs propres, vecteurs, corrélations, contributions, cos²)
│   ├── classification.py                   LDA / Mahalanobis maison, régularisation, seuil de sensibilité, validation
│   └── clustering.py                       K-means, CAH, indices d'accord, Hopkins, test par permutation, bootstrap
├── dashboard/
│   ├── app.py                              point d'entrée Streamlit (navigation, 6 pages)
│   ├── theme.py                            identité visuelle (couleurs, style des graphiques)
│   ├── explore_views.py                    pages vue d'ensemble, ACP, corrélations, clustering, limites
│   └── prediction_form.py                  page prédiction (modèle LDA du notebook 03)
├── .streamlit/config.toml                  thème du dashboard
├── reports/
│   ├── figures/                            toutes les figures du rapport (fNN_*.png)
│   ├── make_extra_figures.py               figures complémentaires f16 à f18
│   └── reponses_questions.md               réponses explicites aux 4 questions du sujet
└── requirements.txt
```

**Numérotation des figures :** f01 à f15 pour le prétraitement et l'ACP, f16 à f18 pour les compléments du rapport, f30 à f37 pour la
discrimination et f40 à f45 pour le clustering.

## Choix méthodologiques importants

- **Aucune fuite de données.** Pour toute évaluation, la standardisation est apprise **dans chaque pli** de validation
  croisée (dans un `Pipeline`). Les analyses purement descriptives (ACP, clustering) utilisent l'échantillon entier, ce qui est
  légitime puisqu'elles n'ont pas de jeu de test.
- **Reproductibilité.** Toutes les graines aléatoires sont fixées. Réexécuter les notebooks redonne les mêmes exports (à 10⁻¹⁴ près).
- **Seuil de décision.** Le seuil du modèle final est appris par validation **interne** dans chaque pli d'apprentissage, jamais
  sur le pli de test.
- **Clustering sans triche.** Les algorithmes ne reçoivent que les 30 mesures. Le diagnostic sert uniquement, après coup, à
  mesurer l'accord. Aucun réglage n'est choisi en fonction de cet accord.

## Avertissement

Il s'agit d'un projet pédagogique. Le modèle n'a été validé ni sur des données externes ni de façon prospective. **Il ne
remplace pas un diagnostic médical.**
