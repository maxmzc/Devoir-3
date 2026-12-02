# Devoir 3 : GBWM par Q-learning et SARSA (Das et Varma, 2020)

# Maximimilien Mazauric 11294064
# William Belisle 11319322
# Régis Couture 

# ROUTINE PRINCIPALE : c'est ce fichier qu'il faut exécuter. Il produit les tableaux
# (console) et les graphiques du rapport (onglet Plots de RStudio et PDF dans outputs/).

# Sous-programmes appelés :
#   src/functions.R : grille de richesse, apprentissage QL/SARSA, tests hors échantillon, expériences
#   src/graphs.R    : graphiques

# Durée d'exécution : environ 26 min (réglages de l'article, résultats du rapport).


rm(list = ls())


# installation et load de la seule librairie utilisé -> 'here'
install.packages("here")
library("here")

source(file.path("functions.R"))
source(file.path("graphs.R"))

dir.create("outputs", showWarnings = FALSE)
t_start <- Sys.time()

# ---- Sauvegarde ----
save_results <- TRUE                           # TRUE : enregistre tous les résultats dans outputs/resultats_complet.rds

# ---- Graines ----
seed_train <- 1234                              # entraînements (résultats reproductibles)
seed_oos <- 2026                               # tests hors échantillon : graine DIFFÉRENTE -> nouvelles trajectoires
set.seed(seed_train)

# ---- Paramètres du problème (article, tableau 1, p. 17) ----
w0 <- 100                                      # richesse initiale
G <- 200                                       # objectif
horizon <- 10                                  # horizon en années
n_w <- 101                                     # nombre de noeuds de la grille de richesse

# 15 portefeuilles de la frontière efficiente : rendement espéré (mu) et volatilité (sigma).
# Ce sont les 15 actions possibles de l'agent à chaque date ; du plus prudent (1) au plus risqué (15).
mu_vals <- c(0.0526, 0.0552, 0.0577, 0.0603, 0.0629, 0.0655, 0.0680,
             0.0706, 0.0732, 0.0757, 0.0783, 0.0809, 0.0835, 0.0860, 0.0886)
sig_vals <- c(0.0485, 0.0486, 0.0493, 0.0508, 0.0529, 0.0556, 0.0587,
              0.0623, 0.0662, 0.0705, 0.0749, 0.0796, 0.0844, 0.0894, 0.0945)

dp_benchmark <- 0.72                           # solution DP de l'article (étalon)





# ---- Paramètres des expériences ----

n_sim <- 5000                                  # trajectoires hors échantillon (erreur type <= 0,007)
n_sim_curve <- 2000                            # trajectoires à chaque point des courbes d'apprentissage
n_seeds <- 50                                  # graines pour la variabilité des réglages de l'article
n_reps <- 3                                    # répétitions par configuration (moyennes)





# La grille est construite une seule fois et partagée par toutes les expériences :
# elle contient les niveaux de richesse possibles et les probabilités de passer de l'un à l'autre.
grid <- GBWM_grille(w0, G, horizon, mu_vals, sig_vals, n_w)





# Fonctionnement commun des expériences ci-dessous :
#   1) GBWM_configurations(...) construit un tableau : une ligne = un entraînement à faire.
#      Quand on donne plusieurs valeurs (p. ex. method = c("QL", "SARSA")), on obtient
#      toutes les combinaisons possibles.
#   2) GBWM_experiences(...) entraîne une politique par ligne, puis la teste hors échantillon.
#      GBWM_courbes_apprentissage(...) fait de même, mais mesure aussi la performance
#      à intervalles réguliers pendant l'entraînement (pour tracer des courbes).





# ---- 1. Réplication in-sample du tableau 1 (QL, alpha = 0.1 constant) + tests hors échantillon ----
# Mêmes lignes que le tableau 1 de l'article (sauf DP), avec la valeur publiée pour comparaison.
table1 <- data.frame(epsilon = c(0.10, 0.10, 0.20, 0.20, 0.25, 0.30, 0.30, 0.40, 0.40, 0.40, 0.40),
                     epochs  = c(50L, 100L, 50L, 100L, 100L, 50L, 100L, 50L, 100L, 200L, 500L) * 1000L,   # nombres d'épisodes
                     article = c(0.65, 0.65, 0.69, 0.71, 0.71, 0.72, 0.72, 0.73, 0.77, 0.75, 0.71))
debut_etape("1. Réplication")
# Ici on ne veut PAS toutes les combinaisons epsilon x épisodes, seulement les 11 paires
# de l'article. On crée donc une configuration par ligne du tableau 1 et on les empile une à une.
configs_replication <- NULL
for (i in 1:nrow(table1)) {
  config_i <- GBWM_configurations(epsilon = table1$epsilon[i], epochs = table1$epochs[i])
  configs_replication <- rbind(configs_replication, config_i)
}
res_replication <- GBWM_experiences(configs_replication, grid, G, n_sim, seed_oos)
res_replication$article <- table1$article      # valeur publiée, à côté de la nôtre




# ---- 2. Variabilité selon la graine : réglages de l'article (QL, epsilon = 0.3, alpha = 0.1 constant) ----
# Question : un seul entraînement suffit-il ? On refait le même entraînement n_seeds fois
# (rep = 1:n_seeds) ; seule la suite aléatoire change, ce qui montre la dispersion des résultats.
debut_etape("2. Graines")
res_seeds <- GBWM_experiences(GBWM_configurations(epochs = c(50000L, 100000L), rep = 1:n_seeds),
                              grid, G, n_sim, seed_oos)





# ---- 3. QL vs SARSA : niveaux d'exploration et d'apprentissage (alpha par paquets) ----
# 2 méthodes x 3 epsilon x 2 alpha x n_reps répétitions : toutes les combinaisons sont entraînées.
debut_etape("3. QL vs SARSA")
res_comparison <- GBWM_experiences(GBWM_configurations(method = c("QL", "SARSA"), epsilon = c(0.1, 0.3, 0.5),
                                                       alpha = c(0.1, 0.5), schedule = "paquets",
                                                       epochs = 50000L, rep = 1:n_reps),
                                   grid, G, n_sim, seed_oos)





# ---- 4. Schémas du taux d'apprentissage : courbes d'apprentissage ----
# 2 méthodes x 4 façons de faire baisser alpha. La performance est mesurée tous les
# 5000 épisodes, ce qui donne les courbes d'apprentissage du rapport.
debut_etape("4. Schémas alpha")
runs <- GBWM_courbes_apprentissage(GBWM_configurations(method = c("QL", "SARSA"), schedule = c("constant", "paquets", "1/k", "1/N"),
                                                       epochs = 100000L),
                                   grid, G, checkpoint_every = 5000L, n_sim = n_sim_curve, oos_seed = seed_oos)





# ---- 5. Entraînement long (convergence), QL et SARSA, alpha par paquets ----
# Même idée que l'étape 4, mais 5 fois plus d'épisodes : est-ce que les méthodes finissent
# par s'approcher de la solution DP (0.72) si on les laisse apprendre longtemps ?
debut_etape("5. Entraînement long")
run_long <- GBWM_courbes_apprentissage(GBWM_configurations(method = c("QL", "SARSA"), schedule = "paquets",
                                                           epochs = 500000L),
                                       grid, G, checkpoint_every = 25000L, n_sim = n_sim_curve,
                                       oos_seed = seed_oos)





# ---- 6. Exploration décroissante : epsilon passe de 0.3 à 0.05 (sans être éliminée) ----
# epsilon_min = NA : epsilon reste à 0.3 (référence) ; epsilon_min = 0.05 : il baisse
# progressivement de 0.3 à 0.05. On explore beaucoup au début, puis on exploite ce qu'on a appris.
debut_etape("6. Epsilon décroissant")
res_eps_decay <- GBWM_experiences(GBWM_configurations(method = c("QL", "SARSA"), epsilon_min = c(NA, 0.05),
                                                      schedule = "paquets", epochs = 50000L, rep = 1:n_reps),
                                  grid, G, n_sim, seed_oos)





# ---- 7. Initialisation optimiste (Q = 1) face à l'exploration epsilon, QL ----
# q0 = 1 : au départ, toutes les actions semblent mener au succès (valeur maximale possible).
# Chaque action essayée qui déçoit voit sa valeur baisser, ce qui pousse l'agent à essayer
# les autres : c'est une façon d'explorer sans tirer au hasard. On compare avec q0 = 0.
debut_etape("7. Init. optimiste")
res_optimistic <- GBWM_experiences(GBWM_configurations(epsilon = c(0.05, 0.3), q0 = c(0, 1), schedule = "paquets",
                                                       epochs = 50000L, rep = 1:n_reps),
                                   grid, G, n_sim, seed_oos)





# ---- Résultats ----
# Rappel des colonnes : in_sample = ce que la table Q « croit » valoir au départ (mesure de
# l'article) ; oos_greedy = taux de succès réel sur de nouvelles trajectoires ; c'est cette
# deuxième mesure qui dit si la politique apprise est vraiment bonne.
cat("\n\n================ RÉSULTATS ================\n")
cat("Étalon DP (article) :", dp_benchmark, "   Trajectoires hors échantillon :", n_sim,
    "   Graines : entraînement", seed_train, "/ hors échantillon", seed_oos, "\n")
affiche_tableau(res_replication[c("epsilon", "epochs", "article", "in_sample", "oos_greedy", "oos_se",
                                  "oos_explore", "time_s")],
                "1. Réplication du tableau 1 (QL, alpha = 0.1 constant)")
affiche_tableau(resume_graines(res_seeds),
                paste("2. Variabilité sur", n_seeds, "graines (QL, epsilon = 0.3, alpha = 0.1 constant)"))

# Corrélation in-sample / hors échantillon : entre les lignes du tableau 1 (configurations
# différentes) et entre graines à réglages identiques (une ligne par nombre d'épisodes).
correlations <- rbind(cbind(experience = "1. Réplication", correlation_in_oos(res_replication)),
                      cbind(experience = "2. Graines (épisodes)", correlation_in_oos(res_seeds, "epochs")))
affiche_tableau(correlations, "Corrélation entre in-sample et succès hors échantillon (Pearson)")
affiche_tableau(moyennes_par_groupe(res_comparison, c("method", "epsilon", "alpha", "epochs")),
                paste("3. QL vs SARSA, alpha par paquets (moyennes sur", n_reps, "répétitions)"))
affiche_tableau(valeurs_finales(runs)[c("method", "schedule", "epochs", "in_sample", "oos", "time_s")],
                "4. Schémas du taux d'apprentissage, valeurs finales (epsilon = 0.3)")
affiche_tableau(valeurs_finales(run_long)[c("method", "schedule", "epochs", "in_sample", "oos", "time_s")],
                "5. Entraînement long, valeurs finales (epsilon = 0.3)")
affiche_tableau(moyennes_par_groupe(res_eps_decay, c("method", "epsilon_min", "epochs")),
                paste("6. Exploration décroissante de 0.3 vers epsilon final (moyennes sur", n_reps, "répétitions)"))
affiche_tableau(moyennes_par_groupe(res_optimistic, c("epsilon", "q0", "epochs")),
                paste("7. Initialisation optimiste, QL (moyennes sur", n_reps, "répétitions)"))

# ---- Graphiques (affichés dans RStudio et enregistrés en PDF dans outputs/) ----
graph_courbes_apprentissage(runs, dp_benchmark, file.path("outputs", "1_courbes_apprentissage.pdf"))
graph_succes_vs_epsilon(res_comparison, dp_benchmark, file.path("outputs", "2_succes_vs_epsilon.pdf"))
# Cartes de politique : seulement pour deux schémas alpha (constant et 1/N), pour comparer.
runs_cartes <- list()
for (run in runs) {
  if (run$curve$schedule[1] %in% c("constant", "1/N")) runs_cartes[[length(runs_cartes) + 1]] <- run
}
graph_cartes_politique(runs_cartes, grid, G, file.path("outputs", "3_cartes_politique.pdf"))
graph_distribution_graines(res_seeds, dp_benchmark, file.path("outputs", "4_distribution_graines.pdf"))
graph_courbes_apprentissage(run_long, dp_benchmark, file.path("outputs", "5_entrainement_long.pdf"))

# ---- Sauvegarde des résultats (relecture : res <- readRDS("outputs/resultats_complet.rds")) ----
if (save_results) {
  fichier_rds <- file.path("outputs", "resultats_complet.rds")
  saveRDS(list(date = Sys.time(), seed_train = seed_train, seed_oos = seed_oos,
               n_sim = n_sim, n_sim_curve = n_sim_curve, n_seeds = n_seeds, n_reps = n_reps,
               dp_benchmark = dp_benchmark, grid = grid,
               replication = res_replication,      # 1. tableau 1 de l'article
               seeds = res_seeds,                  # 2. variabilité selon la graine
               correlations = correlations,        # corrélation in-sample / hors échantillon (1 et 2)
               comparison = res_comparison,        # 3. QL vs SARSA
               runs = runs,                        # 4. schémas alpha (Q et courbes)
               run_long = run_long,                # 5. entraînement long (Q et courbes)
               eps_decay = res_eps_decay,          # 6. exploration décroissante
               optimistic = res_optimistic,        # 7. initialisation optimiste
               session = sessionInfo()),
          fichier_rds)
  cat("Résultats enregistrés dans", fichier_rds, "\n")
}

cat(sprintf("\nGraphiques enregistrés dans outputs/. Durée totale : %.1f min\n",
            as.numeric(difftime(Sys.time(), t_start, units = "mins"))))
