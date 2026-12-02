# Devoir 3 : GBWM par Q-learning et SARSA (Das et Varma, 2020)

# Maximimilien Mazauric 11294064
# William Belisle 11319322
# Régis Couture 

# ROUTINE PRINCIPALE : c'est ce fichier qu'il faut exécuter. Il produit les tableaux
# (console) et les graphiques du rapport (onglet Plots de RStudio et PDF dans outputs/).

# Sous-programmes appelés :
#   src/functions.R : grille de richesse, apprentissage QL/SARSA, tests hors échantillon, expériences
#   src/graphs.R    : graphiques

# Durée d'exécution :
#   full_run <- FALSE (par défaut) : nombres d'épisodes divisés par 10, moins de répétitions,
#                                    environ 2 min. Sert à vérifier que tout fonctionne.
#   full_run <- TRUE               : réglages de l'article, résultats du rapport, environ 26 min.


rm(list = ls())

source(file.path("src", "functions.R"))
source(file.path("src", "graphs.R"))

dir.create("outputs", showWarnings = FALSE)
t_start <- Sys.time()

# ---- Mode d'exécution ----
full_run <- TRUE                              # TRUE : résultats complets du rapport (long)
save_results <- TRUE                           # TRUE : enregistre tous les résultats dans outputs/resultats_<mode>.rds
scale <- if (full_run) 1 else 0.1              # facteur appliqué à tous les nombres d'épisodes
nb_episodes <- function(n) as.integer(round(n * scale))

# ---- Graines ----
seed_train <- 1234                              # entraînements (résultats reproductibles)
seed_oos <- 2026                               # tests hors échantillon : graine DIFFÉRENTE -> nouvelles trajectoires
set.seed(seed_train)

# ---- Paramètres du problème (article, tableau 1, p. 17) ----
w0 <- 100                                      # richesse initiale
G <- 200                                       # objectif
horizon <- 10                                  # horizon en années
n_w <- 101                                     # nombre de noeuds de la grille de richesse

mu_vals <- c(0.0526, 0.0552, 0.0577, 0.0603, 0.0629, 0.0655, 0.0680,
             0.0706, 0.0732, 0.0757, 0.0783, 0.0809, 0.0835, 0.0860, 0.0886)
sig_vals <- c(0.0485, 0.0486, 0.0493, 0.0508, 0.0529, 0.0556, 0.0587,
              0.0623, 0.0662, 0.0705, 0.0749, 0.0796, 0.0844, 0.0894, 0.0945)

dp_benchmark <- 0.72                           # solution DP de l'article (étalon)

# ---- Paramètres des expériences ----

n_sim <- if (full_run) 5000 else 2000          # trajectoires hors échantillon (erreur type <= 0,007 en mode complet)
n_sim_curve <- if (full_run) 2000 else 1000    # trajectoires à chaque point des courbes d'apprentissage
n_seeds <- if (full_run) 50 else 3             # graines pour la variabilité des réglages de l'article
n_reps <- if (full_run) 3 else 2               # répétitions par configuration (moyennes)

grid <- GBWM_grille(w0, G, horizon, mu_vals, sig_vals, n_w)

# ---- 1. Réplication in-sample du tableau 1 (QL, alpha = 0.1 constant) + tests hors échantillon ----
# Mêmes lignes que le tableau 1 de l'article (sauf DP), avec la valeur publiée pour comparaison.
table1 <- data.frame(epsilon = c(0.10, 0.10, 0.20, 0.20, 0.25, 0.30, 0.30, 0.40, 0.40, 0.40, 0.40),
                     epochs  = c(50, 100, 50, 100, 100, 50, 100, 50, 100, 200, 500) * 1000,
                     article = c(0.65, 0.65, 0.69, 0.71, 0.71, 0.72, 0.72, 0.73, 0.77, 0.75, 0.71))
debut_etape("1. Réplication")
res_replication <- GBWM_experiences(do.call(rbind, Map(function(e, n) GBWM_configurations(epsilon = e, epochs = nb_episodes(n)),
                                                      table1$epsilon, table1$epochs)),
                                   grid, G, n_sim, seed_oos)
res_replication$article <- table1$article

# ---- 2. Variabilité selon la graine : réglages de l'article (QL, epsilon = 0.3, alpha = 0.1 constant) ----
debut_etape("2. Graines")
res_seeds <- GBWM_experiences(GBWM_configurations(epochs = nb_episodes(c(50000, 100000)), rep = 1:n_seeds),
                             grid, G, n_sim, seed_oos)

# ---- 3. QL vs SARSA : niveaux d'exploration et d'apprentissage (alpha par paquets) ----
debut_etape("3. QL vs SARSA")
res_comparison <- GBWM_experiences(GBWM_configurations(method = c("QL", "SARSA"), epsilon = c(0.1, 0.3, 0.5),
                                             alpha = c(0.1, 0.5), schedule = "paquets",
                                             epochs = nb_episodes(50000), rep = 1:n_reps),
                                  grid, G, n_sim, seed_oos)

# ---- 4. Schémas du taux d'apprentissage : courbes d'apprentissage ----
debut_etape("4. Schémas alpha")
runs <- GBWM_courbes_apprentissage(GBWM_configurations(method = c("QL", "SARSA"), schedule = c("constant", "paquets", "1/k", "1/N"),
                                       epochs = nb_episodes(100000)),
                            grid, G, checkpoint_every = nb_episodes(5000), n_sim = n_sim_curve, oos_seed = seed_oos)

# ---- 5. Entraînement long (convergence), QL et SARSA, alpha par paquets ----
debut_etape("5. Entraînement long")
run_long <- GBWM_courbes_apprentissage(GBWM_configurations(method = c("QL", "SARSA"), schedule = "paquets",
                                           epochs = nb_episodes(500000)),
                                grid, G, checkpoint_every = nb_episodes(25000), n_sim = n_sim_curve,
                                oos_seed = seed_oos)

# ---- 6. Exploration décroissante : epsilon passe de 0.3 à 0.05 (sans être éliminée) ----
debut_etape("6. Epsilon décroissant")
res_eps_decay <- GBWM_experiences(GBWM_configurations(method = c("QL", "SARSA"), epsilon_min = c(NA, 0.05),
                                            schedule = "paquets", epochs = nb_episodes(50000), rep = 1:n_reps),
                                 grid, G, n_sim, seed_oos)

# ---- 7. Initialisation optimiste (Q = 1) face à l'exploration epsilon, QL ----
debut_etape("7. Init. optimiste")
res_optimistic <- GBWM_experiences(GBWM_configurations(epsilon = c(0.05, 0.3), q0 = c(0, 1), schedule = "paquets",
                                             epochs = nb_episodes(50000), rep = 1:n_reps),
                                  grid, G, n_sim, seed_oos)

# ---- Résultats ----
cat("\n\n================ RÉSULTATS ================\n")
if (!full_run) cat("MODE RAPIDE : épisodes divisés par", 1 / scale, "(full_run <- TRUE pour le rapport)\n")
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

graph_courbes_apprentissage(runs, dp_benchmark, file.path("outputs", "1_courbes_apprentissage.pdf"))
graph_succes_vs_epsilon(res_comparison, dp_benchmark, file.path("outputs", "2_succes_vs_epsilon.pdf"))
graph_cartes_politique(Filter(function(run) run$curve$schedule[1] %in% c("constant", "1/N"), runs),
                 grid, G, file.path("outputs", "3_cartes_politique.pdf"))
graph_distribution_graines(res_seeds, dp_benchmark, file.path("outputs", "4_distribution_graines.pdf"))
graph_courbes_apprentissage(run_long, dp_benchmark, file.path("outputs", "5_entrainement_long.pdf"))

# ---- Sauvegarde des résultats (relecture : res <- readRDS("outputs/resultats_complet.rds")) ----
# Un fichier par mode : une exécution rapide n'écrase pas les résultats complets du rapport.
if (save_results) {
  fichier_rds <- file.path("outputs", paste0("resultats_", if (full_run) "complet" else "rapide", ".rds"))
  saveRDS(list(date = Sys.time(), full_run = full_run, seed_train = seed_train, seed_oos = seed_oos,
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
