# Devoir 3 — GBWM par Q-learning et SARSA (MATH60609, HEC Montréal)

Réplication de Das et Varma (2020), « Dynamic Goals-Based Wealth Management using Reinforcement
Learning », puis extension à SARSA et tests hors échantillon. Équipe : William Bélisle, Régis
Couture, Maximilien Mazauric. Remise : 5 décembre 2026. Rapport et code en français.

## Structure

- `main.R` : routine principale (étapes 1 à 6 + repères), environ 45 min. Sauvegarde tout dans
  `outputs/resultats_complet.rds`, écrit les figures dans `outputs/` puis les copie dans
  `latex/figures/`.
- `functions.R` : grille, apprentissage QL/SARSA, évaluation hors échantillon, expériences, tableaux.
- `graphs.R` : figures (R base, PDF).
- `code en classe/` : code fourni en classe (la grille vient de `TEC_QL_GBWM_build_grid.R`).
- `docs/` : article (`GBWM_RL_FINAL.pdf`) et énoncé (`Devoir 3 CNIF 2026 GBWM QL.pdf`).
- `latex/` : rapport. `main.tex`, `section1_synthese.tex`, `section2.tex` (inclut `section2/*.tex`).

## Rapport LaTeX

- **Le dossier `latex/` est la version de référence.** L'utilisateur édite aussi dans Overleaf et
  remplace parfois le dossier à la main : ne pas écraser ses modifications. Quand il demande un
  paragraphe « en output », le donner dans la réponse sans toucher aux fichiers.
- Compiler sans polluer `latex/` : `latexmk -pdf -outdir=<scratchpad>/build main.tex` depuis
  `latex/`, puis copier `main.pdf` dans `latex/`. Vérifier qu'il n'y a ni erreur, ni référence
  indéfinie, ni `Overfull`.
- Style (celui de la section 1) : « nous », phrases complètes reliées par des connecteurs, pas de
  début de paragraphe en gras, pas de deux-points au milieu d'une phrase (sauf avant une équation),
  interprétations concises qui vont droit au but, peu de chiffres dans le texte (les tableaux et
  figures les portent). Écarts de taux de succès écrits en `x\,\%`. Virgule décimale, apostrophe
  typographique ’.
- Priorités de l'énoncé : réplication in-sample du tableau 1 (p. 17), tests hors échantillon
  (in-sample non fiable, faut-il explorer hors échantillon ?), SARSA, tests selon l'exploration et
  le taux d'apprentissage (QL et SARSA), itérations supplémentaires, diminution du taux
  d'apprentissage (1/k, paquets). Ne pas implanter la DP ni modifier la grille.

## Simulations

- L'utilisateur lance lui-même les calculs longs. Pour une seule étape, lui donner un bout de code
  qui recharge le `.rds`, refait l'étape avec la même graine et réécrit le `.rds`.
- Graines : `set.seed(seed_train)` au début, puis `set.seed(seed_train + k)` avant chaque étape
  k ≥ 3, donc modifier une étape ne change pas les suivantes. Évaluation hors échantillon : graine
  `seed_oos = 2026`, mêmes 5 000 trajectoires pour toutes les politiques (elle restaure la suite
  aléatoire ensuite).
- Les figures se regénèrent à partir du `.rds` sans relancer de simulation.
- Les résultats de l'entraînement long dans le `.rds` datent d'avant les graines par étape : une
  exécution complète de `main.R` changerait légèrement les chiffres de la section 2.6.

## Repères utiles

- Grille : 101 nœuds log-équidistants entre ≈ 66 et ≈ 568, décalée pour que H = 200 tombe entre
  deux nœuds (code du cours ; le texte de l'article omet la dérive dans les bornes).
- Étalon DP (article) : 0,72. Portefeuille le plus risqué détenu en permanence : 0,704 sur la
  grille. Politique aléatoire : 0,480. Nos politiques : environ 0,60 ; meilleur résultat 0,675
  (QL, 500 000 épisodes, α par paquets).
