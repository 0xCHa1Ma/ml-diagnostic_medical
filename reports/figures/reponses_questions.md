# Réponses explicites aux questions du sujet

Tous les chiffres viennent des notebooks exécutés (`notebooks/01` à `04`). Les performances sont **hors échantillon** :
validation croisée stratifiée en 10 plis, répétée 5 fois, sauf mention contraire.

---

## Question 1 — Quelles variables sont réellement informatives, lesquelles sont redondantes ? Comment le montrer rigoureusement ?

### Informativité : 4 mesures complémentaires, pas un simple coup d'œil (notebook 01, § 5)

Pour chacune des 30 variables, on a calculé :

- la **corrélation point-bisériale** $r$ avec le diagnostic (0 = bénin, 1 = malin) ;
- le **d de Cohen** : l'écart entre les moyennes des deux classes, exprimé en écarts-types ;
- l'**AUC univariée** : la probabilité qu'une maligne tirée au hasard ait une valeur plus élevée qu'une bénigne tirée au hasard ;
- un **test de Mann-Whitney** (non paramétrique, parce que les distributions sont asymétriques), avec une **correction de Bonferroni** pour 30 tests ($\alpha = 0{,}05 / 30$).

**Résultats.**

- **Les plus informatives** décrivent la **taille** et la **concavité** du noyau. On trouve d'abord `concave points_worst` ($r = 0{,}79$, AUC = 0,967, $d = 2{,}7$), puis `perimeter_worst` (AUC = 0,975), `concave points_mean`, `radius_worst` et `area_worst`. Pour ces variables, les moyennes des deux classes sont séparées de plus de 2 écarts-types.
- Les versions `_worst` (les noyaux les plus anormaux de l'image) sont presque toujours plus informatives que les versions `_mean`.
- **26 variables sur 30** restent significatives après correction de Bonferroni.
- **4 variables ne sont pas informatives** : `smoothness_se`, `fractal_dimension_mean`, `texture_se` et `symmetry_se`. Leur $|r|$ est inférieur à 0,07 et leur AUC est proche de 0,5.

### Redondance : des quantités chiffrées, pas seulement la heatmap (notebook 01, § 6)

- **Corrélations.** Rayon, périmètre et aire sont corrélés à plus de 0,99 : $r(\text{radius\_mean}, \text{perimeter\_mean}) = 0{,}998$. C'est attendu géométriquement, puisque $P \approx 2\pi r$ et $A \approx \pi r^2$.
- **Facteur d'inflation de la variance**, $\text{VIF}_j = 1/(1 - R_j^2)$, où $R_j^2$ mesure à quel point la variable $j$ est prédite par les 29 autres. **23 variables sur 30 ont un VIF supérieur à 10.** `radius_mean` et `perimeter_mean` atteignent un VIF d'environ 3 800 : elles sont expliquées à 99,97 % par les autres variables.
- **Conditionnement** de la matrice de corrélation : $\lambda_{\max}/\lambda_{\min} \approx 10^5$. La matrice est presque non inversible, ce qui justifie la régularisation (shrinkage) utilisée pour Mahalanobis et la LDA.
- **ACP.** 7 axes suffisent pour garder 90 % de l'information des 30 variables : il n'y a donc qu'environ 7 dimensions réellement indépendantes.
- **Stabilité de la sélection (notebook 03, § 6.1).** Quand on choisit les 3 meilleures variables dans chaque pli de validation, la troisième alterne entre `radius_worst` et `concave points_mean`. Les deux sont interchangeables parce qu'elles portent la même information que les deux premières.

**Conclusion.** L'information discriminante tient en deux familles : **la taille** (rayon, périmètre, aire, qui sont redondants entre eux) et **l'irrégularité du contour** (concavité, points concaves, compacité). La texture apporte un complément modeste. La régularité, la symétrie, la dimension fractale et la plupart des erreurs standard (`_se`) sont peu ou pas informatives.

---

## Question 2 — L'analyse discriminante sépare-t-elle mieux que l'observation de deux ou trois variables ?

Comparaison réalisée **sans fuite de données** (notebook 03, § 6.1) : les « meilleures variables » sont choisies **dans chaque pli d'apprentissage**, jamais sur l'échantillon entier.

| Modèle (validation croisée 10 plis × 5) | Exactitude | Sensibilité | AUC | Malignes manquées (sur 212) |
|---|---|---|---|---|
| 1 variable | 91,1 % | 85,5 % | 0,965 | ≈ 31 |
| 2 variables | 93,5 % | 85,3 % | 0,981 | ≈ 31 |
| 3 variables | 94,3 % | 86,3 % | 0,984 | ≈ 29 |
| LDA, 30 variables | 95,7 % | 89,3 % | 0,992 | ≈ 23 |
| **LDA régularisée + seuil de sensibilité (modèle retenu)** | **97,5 %** | **95,3 %** | 0,992 | **≈ 10** |

**Réponse.** Oui, la LDA sur les 30 variables fait mieux sur toutes les métriques. À seuil égal, le gain reste **modeste** : +1,4 point d'exactitude et +3 points de sensibilité. Les intervalles de confiance de la sensibilité se chevauchent, si bien qu'avec seulement 212 malignes, cet écart n'est pas démontré statistiquement.

Le vrai bénéfice vient de la combinaison **LDA régularisée + seuil réglé pour la sensibilité**. On passe de ≈ 29 à ≈ 10 malignes manquées, pour seulement 4 fausses alertes en moyenne. Trois variables bien choisies (taille et concavité) captent l'essentiel de l'information. Les 27 autres servent surtout à rattraper les cas intermédiaires.

---

## Question 3 — Le clustering non supervisé retrouve-t-il spontanément les deux groupes médicaux ? Que révèle un désaccord ?

Les algorithmes ne reçoivent **que** les 30 mesures standardisées (notebook 04). Le diagnostic sert seulement, après coup, à mesurer l'accord.

| | ARI | NMI | Exactitude | Sensibilité | Spécificité |
|---|---|---|---|---|---|
| K-means (k = 2) | 0,67 | 0,55 | 91,0 % | 82,5 % | 96,1 % |
| CAH Ward (k = 2) | 0,58 | 0,46 | 88,0 % | 77,4 % | 94,4 % |
| Repère : partition au hasard de même taille | ≈ 0 (max 0,055) | | | | |

**Oui, en grande partie.**

- **Deux est bien le nombre de groupes que les données préfèrent.** La silhouette est maximale pour k = 2, avec K-means comme avec la CAH, et la dernière fusion du dendrogramme est environ deux fois plus haute que la précédente.
- **La structure n'est pas un artefact.**
  - La statistique de Hopkins vaut 0,85 (0,5 correspond à des données sans groupes).
  - La silhouette réelle (0,35) est environ 10 fois plus élevée que sur des données dont chaque colonne a été permutée (0,03).
  - Le résultat est robuste à l'espace choisi (ARI de 0,65 à 0,71) et au rééchantillonnage (ARI médian du bootstrap : 0,96).
- **Piège évité.** Les liaisons simple, complète et moyenne isolent 2 ou 3 valeurs extrêmes : on obtient des groupes de 2 contre 567 patientes. Leur silhouette est pourtant plus élevée. C'est pourquoi on a retenu Ward.

**Ce que révèle le désaccord** (37 malignes dans le cluster « bénin », 14 bénignes dans le cluster « malin ») :

1. Le clustering coupe le nuage selon sa **direction dominante**, la taille et l'irrégularité, qui correspond à l'axe 1 de l'ACP. Les **tumeurs malignes de petite taille** (aire médiane ≈ 700, contre ≈ 1 000 pour les autres malignes) tombent du côté bénin.
2. La **LDA en rattrape 29 sur 37**. Elle utilise l'étiquette pour trouver une direction qui ne dépend pas seulement de la taille. L'écart entre 91 % (non supervisé) et 97,5 % (supervisé) mesure **l'information apportée par l'étiquette médicale**.
3. **8 des 9 malignes manquées par la LDA font partie de ces 37.** Ce sont des cas **intrinsèquement difficiles** avec ces 30 mesures.
4. Les 14 bénignes du cluster « malin » ont des noyaux de taille normale mais **très concaves** : ce sont des tumeurs bénignes au contour irrégulier.

**Conclusion.** La séparation bénin/malin est « naturelle » en grande partie : elle est inscrite dans la géométrie des mesures, puisque les tumeurs malignes ont des noyaux plus gros et plus irréguliers. Mais les données forment plutôt un **gradient** que deux classes nettement séparées. L'étiquette humaine fixe la frontière dans une zone de chevauchement que les données seules ne permettent pas de trancher. Utilisé seul, le clustering manquerait environ **une tumeur maligne sur six**.

---

## Question 4 — Limites pour un usage clinique réel

1. **Les faux négatifs.** Même avec le seuil réglé pour la sécurité, environ **10 tumeurs malignes sur 212 (≈ 5 %)** sont classées bénignes en validation croisée. Ce ne sont pas des accidents du découpage : pour la LDA, 21 des 25 malignes manquées au moins une fois le sont à **chaque** répétition de la validation croisée. Ce sont des tumeurs petites et peu irrégulières, que ni la LDA ni le clustering ne distinguent. Un faux négatif retarde le traitement d'un cancer. Le coût est donc bien plus élevé qu'une fausse alerte, qui ne coûte qu'un examen supplémentaire. Pour cette raison, l'outil ne peut servir qu'à **prioriser** les dossiers, jamais à en écarter un.
2. **La taille de l'échantillon.** 569 patientes, dont seulement 212 malignes. L'incertitude sur la sensibilité reste de plusieurs points : l'intervalle de confiance est d'environ ± 3 points. Les écarts entre les modèles proches ne sont pas significatifs.
3. **Un seul centre, une seule époque.** Toutes les données viennent de l'Université du Wisconsin, au début des années 1990, avec un seul protocole d'imagerie. Rien ne garantit que les performances se maintiennent avec un autre microscope, un autre laboratoire ou une autre population (**décalage de distribution**). Il n'y a eu ni validation externe ni validation prospective.
4. **Biais de sélection.** 37 % de tumeurs malignes, c'est bien plus que dans une population de dépistage. Avec la même sensibilité et la même spécificité, la **proportion de vraies malignes parmi les cas signalés** (valeur prédictive positive) serait nettement plus faible en dépistage réel. Le seuil devrait être recalibré.
5. **Les mesures elles-mêmes.** Les contours des noyaux sont tracés de façon semi-automatique par un opérateur : il existe une variabilité entre opérateurs, qui n'est pas mesurée ici. Par ailleurs, 2 patientes présentent des valeurs incohérentes (`worst = mean`), signalées au notebook 01, ce qui montre que des erreurs de saisie sont possibles.
6. **Le modèle.** La LDA suppose des classes de même covariance et une frontière linéaire. La matrice de covariance est presque singulière (conditionnement ≈ 10⁵), ce qui impose une régularisation. Le seuil de décision est un **choix clinique**, pas un résultat statistique : il doit être fixé par les médecins selon le coût qu'ils accordent à chaque type d'erreur.
7. **Les aspects humains et réglementaires.** Un outil de diagnostic est un dispositif médical : il exige un marquage réglementaire, une traçabilité et une explication de chaque décision au médecin. Le dashboard affiche les distances et la position de la patiente parmi les autres pour cette raison, mais il reste un prototype pédagogique.

**En une phrase.** Les mesures automatiques portent une information diagnostique réelle et forte (≈ 97 % d'exactitude). Elles peuvent aider à **trier** les dossiers, mais pas à **remplacer** l'avis du médecin, surtout pour les petites tumeurs peu irrégulières, qui concentrent les erreurs.
