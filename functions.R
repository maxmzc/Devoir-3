# Fonctions du Devoir 3 : GBWM par Q-learning et SARSA (Das et Varma, 2020)
# Les indices de temps en R vont de 1 à horizon + 1 (t = 1 correspond à la date 0).

# Grille de richesse et probabilités de transition (même algorithme que le code du cours,
# n_sd = 3 comme dans le cours).
# Grille équidistante en log-richesse, décalée pour que G tombe entre deux noeuds.
# Retourne :
#   W          : richesses des noeuds de la grille
#   ctpm       : ctpm[i, , k] = probabilités cumulées du noeud i vers les noeuds 1..n_w (portefeuille k)
#   start_ctpm : start_ctpm[, k] = idem, depuis la richesse initiale exacte w0 (hors grille)
#   start_idx  : noeud le plus proche de w0 (ligne de Q utilisée pour la date 0)
#   horizon    : nombre d'années



GBWM_grille <- function(w0, G, horizon, mu_vals, sig_vals, n_w, n_sd = 3) {
  # Bornes : +/- n_sd écarts-types autour des portefeuilles extrêmes
  sig <- max(sig_vals)
  w_max <- w0 * exp((max(mu_vals) - 0.5 * sig^2) * horizon + n_sd * sig * sqrt(horizon))
  w_min <- w0 * exp((min(mu_vals) - 0.5 * sig^2) * horizon - n_sd * sig * sqrt(horizon))
  lnW <- seq(log(w_min), log(w_max), length.out = n_w)
  
  # Décalage : ln(G) placé au milieu des deux noeuds qui l'entourent
  lnG <- log(G)
  iG <- which.min(abs(lnW - lnG))
  pair <- if (abs(lnW[iG + 1] - lnG) > abs(lnW[iG - 1] - lnG)) c(iG - 1, iG) else c(iG, iG + 1)
  milieu <- lnW[pair[1]] + (lnW[pair[2]] - lnW[pair[1]]) / 2
  W <- exp(lnW - (milieu - lnG))
  
  # Probabilités de transition sur un an (densité normale du log-rendement, normalisée)
  # puis cumulées ; depuis w0 (hors grille) calculées à part.
  n_pf <- length(mu_vals)
  ctpm <- array(0, dim = c(n_w, n_w, n_pf))
  start_ctpm <- matrix(0, nrow = n_w, ncol = n_pf)
  cumul <- function(w_from, mu, s) {
    p <- dnorm((log(W / w_from) - (mu - 0.5 * s^2)) / s)
    cumsum(p / sum(p))
  }
  for (k in 1:n_pf) {
    for (i in 1:n_w) ctpm[i, , k] <- cumul(W[i], mu_vals[k], sig_vals[k])
    start_ctpm[, k] <- cumul(w0, mu_vals[k], sig_vals[k])
  }
  
  list(W = W, ctpm = ctpm, start_ctpm = start_ctpm, start_idx = which.min(abs(W - w0)),
       horizon = horizon)
}




# Tire le noeud de richesse suivant (l'"environnement", inconnu de l'agent),
# par inversion de la fonction de répartition discrète, comme dans le code du cours.
GBWM_etat_suivant <- function(grid, idx, t, a) {
  # À la date 0 on part de w0 exactement (hors grille), d'où la table de départ à part.
  cum_p <- if (t == 1) grid$start_ctpm[, a] else grid$ctpm[idx, , a]
  # On tire u ~ U(0, 1) et on compte combien de probabilités cumulées sont sous u :
  # le noeud suivant est le premier dont la probabilité cumulée dépasse u.
  # Exemple : cum_p = (0.2, 0.7, 1) et u = 0.5 -> une seule valeur sous u -> noeud 2.
  sum(cum_p < runif(1)) + 1
}




# Politique epsilon-greedy : action au hasard avec probabilité epsilon, sinon
# l'action de Q maximal (égalités brisées au hasard). q = Q[idx, t, ].
action_epsilon_greedy <- function(q, epsilon) {
  if (runif(1) < epsilon) return(sample.int(length(q), 1))   # exploration
  # Exploitation. S'il y a plusieurs meilleures actions (fréquent au début, quand Q vaut
  # partout q0), on en choisit une au hasard plutôt que toujours la première.
  best <- which(q == max(q))
  best[sample.int(length(best), 1)]
}




# Taux d'apprentissage selon le schéma choisi (alpha = valeur initiale) :
#   "constant" : alpha, comme dans l'article
#   "paquets"  : épisodes divisés en 10 paquets ; alpha, alpha / 2, ..., alpha / 10
#   "1/k"      : min(alpha, 1 / k), k = numéro de l'épisode (suggestion de l'énoncé)
#   "1/N"      : min(alpha, 1 / N), N = nombre de visites de la paire (état, action)
taux_apprentissage <- function(schedule, alpha, epoch, epochs, n_visits) {
  switch(schedule,
         "constant" = alpha,
         "paquets"  = alpha / ceiling(10 * epoch / epochs),
         "1/k"      = min(alpha, 1 / epoch),
         "1/N"      = min(alpha, 1 / n_visits))
}




# Apprentissage de la table Q par épisodes simulés.
#   method      : "QL" (cible = max_a' Q(s', a'), off-policy)
#                 ou "SARSA" (cible = Q(s', a') avec a' l'action réellement jouée, on-policy)
#   schedule    : schéma du taux d'apprentissage (voir taux_apprentissage)
#   epsilon_min : epsilon décroît linéairement de epsilon à epsilon_min au fil des
#                 épisodes (epsilon_min = epsilon : exploration constante)
#   q0          : valeur initiale de Q (q0 = 1 : initialisation optimiste)
#   checkpoint_every : si fourni, la politique est évaluée tous les checkpoint_every
#                 épisodes (in-sample et hors échantillon sur n_sim trajectoires,
#                 avec la graine oos_seed : mêmes trajectoires à chaque point de contrôle).
# Retourne list(Q, curve), curve étant NULL sans points de contrôle.
GBWM_apprentissage <- function(grid, G, epochs, epsilon, alpha, method = "QL", schedule = "constant",
                               epsilon_min = epsilon, q0 = 0, checkpoint_every = NULL, n_sim = 2000,
                               oos_seed = NULL) {
  horizon <- grid$horizon
  # Q[i, t, k] = probabilité estimée d'atteindre G si l'on est au noeud de richesse i
  # à la date t, qu'on choisit le portefeuille k, puis qu'on joue au mieux ensuite.
  # Dimensions : noeuds de richesse x dates (0 à T) x portefeuilles.
  Q <- array(q0, dim = c(length(grid$W), horizon + 1, dim(grid$ctpm)[3]))
  N <- array(0, dim = dim(Q))                  # visites de chaque (état, action)
  curve <- NULL
  
  # Un épisode = une trajectoire simulée de la date 0 à T (10 ans d'investissement).
  for (epoch in 1:epochs) {
    # Exploration de l'épisode : passe linéairement de epsilon à epsilon_min
    # (identiques par défaut, donc constante).
    eps <- epsilon + (epsilon_min - epsilon) * epoch / epochs
    idx <- grid$start_idx                      # on part toujours de w0
    a <- action_epsilon_greedy(Q[idx, 1, ], eps)
    
    for (t in 1:horizon) {
      # L'agent applique le portefeuille a pendant un an ; le marché décide de la richesse obtenue.
      idx1 <- GBWM_etat_suivant(grid, idx, t, a)
      a1 <- action_epsilon_greedy(Q[idx1, t + 1, ], eps)  # action jouée en s'
      # Seule différence entre les deux méthodes : la valeur visée pour la date suivante.
      #   QL    : la meilleure action possible en s' (même si on ne la jouera pas)
      #   SARSA : l'action a1 qui sera réellement jouée (exploration comprise)
      target <- if (method == "SARSA") Q[idx1, t + 1, a1] else max(Q[idx1, t + 1, ])
      N[idx, t, a] <- N[idx, t, a] + 1
      rate <- taux_apprentissage(schedule, alpha, epoch, epochs, N[idx, t, a])
      # Mise à jour : on rapproche Q de la cible d'une fraction `rate` de l'écart.
      # Il n'y a pas de récompense avant la fin, donc la cible ne contient que Q à t + 1.
      Q[idx, t, a] <- Q[idx, t, a] + rate * (target - Q[idx, t, a])
      idx <- idx1                              # on avance d'un an
      a <- a1
    }
    
    # Date finale : récompense 1 si l'objectif est atteint, 0 sinon. Le choix du portefeuille
    # n'a plus d'effet à T, donc toutes les actions reçoivent la même mise à jour.
    # C'est d'ici que l'information « succès / échec » remonte, épisode après épisode, vers t = 0.
    reward <- grid$W[idx] >= G
    N[idx, horizon + 1, ] <- N[idx, horizon + 1, ] + 1
    rate <- taux_apprentissage(schedule, alpha, epoch, epochs, N[idx, horizon + 1, 1])
    Q[idx, horizon + 1, ] <- Q[idx, horizon + 1, ] + rate * (reward - Q[idx, horizon + 1, ])
    
    # Point de contrôle (courbes d'apprentissage) : on mesure la politique actuelle sans l'arrêter.
    if (!is.null(checkpoint_every) && epoch %% checkpoint_every == 0)
      curve <- rbind(curve, data.frame(epoch,
                                       in_sample = max(Q[grid$start_idx, 1, ]),
                                       oos = GBWM_succes_hors_echantillon(Q, grid, G, n_sim, seed = oos_seed)))
  }
  list(Q = Q, curve = curve)
}




# Taux de succès hors échantillon : Q est figée, on simule n_sim nouvelles
# trajectoires en suivant la politique (epsilon = 0 : politique gloutonne pure).
# seed : graine propre aux tests hors échantillon (différente de celle de
# l'entraînement). Avec la même graine, toutes les politiques sont évaluées sur
# les mêmes nombres aléatoires, ce qui rend leurs écarts plus faciles à comparer.
# Le générateur aléatoire est remis dans son état d'avant à la fin : le test ne change
# donc pas les nombres aléatoires que verront les entraînements suivants.
# seed = NULL : pas de graine propre, on continue la suite aléatoire courante.
GBWM_succes_hors_echantillon <- function(Q, grid, G, n_sim, epsilon = 0, seed = NULL) {
  # Mémoriser l'état du générateur (.Random.seed existe car main.R appelle set.seed au début)
  if (!is.null(seed)) {
    etat_generateur <- get(".Random.seed", envir = globalenv())
    set.seed(seed)
  }
  
  success <- logical(n_sim)
  for (s in 1:n_sim) {
    idx <- grid$start_idx
    # Chaque année : choisir le portefeuille d'après Q, puis tirer la richesse de l'année suivante.
    # Q n'est jamais modifiée ici : on teste la politique, on n'apprend plus.
    for (t in 1:grid$horizon) {
      a <- action_epsilon_greedy(Q[idx, t, ], epsilon)
      idx <- GBWM_etat_suivant(grid, idx, t, a)
    }
    success[s] <- grid$W[idx] >= G
  }
  
  # Remettre le générateur dans l'état mémorisé
  if (!is.null(seed)) assign(".Random.seed", etat_generateur, envir = globalenv())
  
  mean(success)                                  # proportion de trajectoires qui atteignent G
}




# Tableau des configurations à tester : toutes les combinaisons des valeurs données,
# les autres paramètres prenant leur valeur par défaut. rep = numéro de répétition.
GBWM_configurations <- function(method = "QL", epsilon = 0.3, alpha = 0.1, schedule = "constant",
                                epsilon_min = NA, q0 = 0, epochs = 50000L, rep = 1) {
  cases <- expand.grid(method = method, epsilon = epsilon, alpha = alpha, schedule = schedule,
                       epsilon_min = epsilon_min, q0 = q0, epochs = epochs, rep = rep,
                       stringsAsFactors = FALSE)
  no_decay <- is.na(cases$epsilon_min)
  cases$epsilon_min[no_decay] <- cases$epsilon[no_decay]  # par défaut : pas de décroissance
  cases
}




# Entraîne la politique décrite par une ligne de GBWM_configurations().
GBWM_apprentissage_config <- function(case, grid, G, checkpoint_every = NULL, n_sim = 2000, oos_seed = NULL) {
  GBWM_apprentissage(grid, G, case$epochs, case$epsilon, case$alpha, case$method, case$schedule,
                     case$epsilon_min, case$q0, checkpoint_every, n_sim, oos_seed)
}




# ---- Affichage de la progression ----

# Étape en cours (titre et heure de départ) et barres des étapes terminées, pour la progression.
progress_state <- new.env()
progress_state$done_lines <- character(0)

# Démarre une étape du programme principal ; sa barre s'affiche au premier debut_config.
debut_etape <- function(title) {
  progress_state$title <- title
  progress_state$t0 <- Sys.time()
}

# Description d'une configuration, p. ex.
# "Méthode : QL  |  epsilon : 0.30  |  alpha : 0.10 (paquets)  |  Q initial : 0  |  Épisodes : 50K  |  Répétition : 2"
description_config <- function(case) {
  eps <- if (case$epsilon_min == case$epsilon) sprintf("%.2f", case$epsilon)
  else sprintf("%.2f -> %.2f", case$epsilon, case$epsilon_min)
  sprintf("Méthode : %s  |  epsilon : %s  |  alpha : %.2f (%s)  |  Q initial : %g  |  Épisodes : %gK  |  Répétition : %d",
          case$method, eps, case$alpha, case$schedule, case$q0, case$epochs / 1000, case$rep)
}

# Efface la console et réaffiche les barres des étapes terminées, la barre de l'étape en cours
# (avancement, durée) et, en dessous, la configuration en cours.
# La console de RStudio ne sait pas remonter d'une ligne : on efface donc tout ("\014" = Ctrl+L).
affiche_progression <- function(done, n, label) {
  filled <- round(10 * done / n)
  bar <- paste0(strrep("█", filled), strrep("░", 10 - filled))
  secs <- as.numeric(difftime(Sys.time(), progress_state$t0, units = "secs"))
  line <- sprintf("%s [%s] %-5s %6.1fs", format(progress_state$title, width = 22), bar,
                  paste0(done, "/", n), secs)
  if (done == n) progress_state$done_lines <- c(progress_state$done_lines, line)
  cat(if (Sys.getenv("RSTUDIO") == "1") "\014" else "\033[2J\033[H")
  cat(progress_state$done_lines, sep = "\n")
  if (done < n) cat(line, "\n   ", label, "\n", sep = "")
  flush.console()
}

# Affiche la configuration i (sur n) en cours ; retourne l'heure de départ.
debut_config <- function(i, n, case) {
  affiche_progression(i - 1, n, description_config(case))
  Sys.time()
}

# Fin de la configuration i (sur n) : complète la barre si c'est la dernière ; retourne sa durée (secondes).
fin_config <- function(i, n, t0) {
  if (i == n) affiche_progression(n, n, "")
  invisible(as.numeric(difftime(Sys.time(), t0, units = "secs")))
}

# ---- Expériences ----

# Entraîne puis évalue une politique pour chaque ligne de `cases` (voir GBWM_configurations).
# Ajoute les colonnes :
#   in_sample   : V(W0, 0) = max_a Q(W0, 0, a), la mesure rapportée par l'article.
#                 En SARSA, Q estime la valeur de la politique epsilon-greedy (avec
#                 exploration) : l'in-sample y est donc naturellement plus bas.
#   oos_greedy  : succès hors échantillon sans exploration
#   oos_se      : erreur type de oos_greedy, sqrt(p (1 - p) / n_sim)
#   oos_explore : succès hors échantillon en gardant l'exploration de fin d'entraînement
#   time_s      : temps de calcul (entraînement + évaluations), en secondes
# Les deux évaluations hors échantillon utilisent la graine oos_seed (mêmes
# nombres aléatoires pour toutes les politiques et les deux modes).
GBWM_experiences <- function(cases, grid, G, n_sim, oos_seed = NULL) {
  n <- nrow(cases)
  results <- NULL                              # on y empile une ligne par configuration
  
  for (i in 1:n) {
    case <- cases[i, ]
    t0 <- debut_config(i, n, case)
    
    # 1) Entraîner la politique
    Q <- GBWM_apprentissage_config(case, grid, G)$Q
    
    # 2) La tester sur de nouvelles trajectoires, sans puis avec exploration
    oos <- GBWM_succes_hors_echantillon(Q, grid, G, n_sim, seed = oos_seed)
    oos_explore <- GBWM_succes_hors_echantillon(Q, grid, G, n_sim, case$epsilon_min, seed = oos_seed)
    
    # 3) Ajouter les mesures à la ligne de la configuration, puis l'empiler
    row <- case
    row$in_sample   <- max(Q[grid$start_idx, 1, ])
    row$oos_greedy  <- oos
    row$oos_se      <- sqrt(oos * (1 - oos) / n_sim)
    row$oos_explore <- oos_explore
    row$time_s      <- fin_config(i, n, t0)
    results <- rbind(results, row)
  }
  results
}

# Étiquette de groupe de chaque ligne de `results` : les valeurs des colonnes `by`
# collées avec des virgules. Exemple avec by = c("epsilon", "epochs") : "0.3, 50000".
# Deux lignes ont la même étiquette si elles ont les mêmes valeurs dans ces colonnes.
etiquette_groupe <- function(results, by) {
  label <- NULL
  for (col in by) {
    valeurs <- format(results[[col]], scientific = FALSE, trim = TRUE)
    if (is.null(label)) label <- valeurs else label <- paste(label, valeurs, sep = ", ")
  }
  label
}

# Moyennes des taux de succès par groupe de configurations (moyenne sur les répétitions).
# Exemple : by = c("method", "epsilon") -> une ligne par couple (méthode, epsilon).
moyennes_par_groupe <- function(results, by) {
  mesures <- c("in_sample", "oos_greedy", "oos_explore", "time_s")
  label <- etiquette_groupe(results, by)
  
  tableau <- NULL
  for (g in unique(label)) {
    d <- results[label == g, ]                 # toutes les répétitions de ce groupe
    ligne <- d[1, by, drop = FALSE]            # les valeurs qui définissent le groupe
    for (m in mesures) ligne[[m]] <- mean(d[[m]])
    tableau <- rbind(tableau, ligne)
  }
  
  # Tri des lignes : par la dernière colonne de `by`, puis l'avant-dernière, etc.
  # (on trie d'abord par la première colonne ; chaque tri suivant garde l'ordre
  # précédent en cas d'égalité, donc c'est le dernier tri qui compte le plus).
  for (col in by) tableau <- tableau[order(tableau[[col]]), ]
  rownames(tableau) <- NULL
  tableau
}

# Statistiques sur les graines : pour chaque ligne du tableau 1 (epsilon, épisodes), une ligne
# pour l'in-sample et une ligne pour le hors échantillon. n_article : nombre de graines dont
# la valeur atteint celle publiée par l'article (colonne `article` de `results`).
resume_graines <- function(results) {
  label <- etiquette_groupe(results, c("epsilon", "epochs"))
  tableau <- NULL
  for (g in unique(label)) {
    d <- results[label == g, ]                 # toutes les graines de cette ligne du tableau 1
    for (mesure in c("in-sample", "hors éch.")) {
      if (mesure == "in-sample") x <- d$in_sample else x <- d$oos_greedy
      tableau <- rbind(tableau, data.frame(epsilon = d$epsilon[1], epochs = d$epochs[1],
                                           measure = mesure, article = d$article[1],
                                           mean = mean(x), sd = sd(x), min = min(x), max = max(x),
                                           n_article = sum(x >= d$article[1]),
                                           time_s = mean(d$time_s)))
    }
  }
  tableau
}

# Courbes d'apprentissage : entraîne une politique par ligne de `cases` avec
# points de contrôle. Retourne une liste de runs (Q, curve) ; curve$time_s est le
# temps de calcul total du run (entraînement + évaluations aux points de contrôle).
GBWM_courbes_apprentissage <- function(cases, grid, G, checkpoint_every, n_sim, oos_seed = NULL) {
  n <- nrow(cases)
  runs <- list()
  for (i in 1:n) {
    t0 <- debut_config(i, n, cases[i, ])
    run <- GBWM_apprentissage_config(cases[i, ], grid, G, checkpoint_every, n_sim, oos_seed)
    # On recopie la configuration sur chaque point de la courbe (pour savoir de quel run il s'agit).
    run$curve <- cbind(cases[i, ], run$curve, row.names = NULL)
    run$curve$time_s <- fin_config(i, n, t0)
    runs[[i]] <- run
  }
  runs
}

# Dernier point de contrôle de chaque courbe d'apprentissage (valeurs finales).
valeurs_finales <- function(runs) {
  tableau <- NULL
  for (run in runs) {
    derniere_ligne <- run$curve[nrow(run$curve), ]
    tableau <- rbind(tableau, derniere_ligne)
  }
  tableau
}

# Repères : succès hors échantillon des 15 politiques statiques (toujours le même portefeuille)
# et de la politique aléatoire, sur les mêmes trajectoires que les politiques apprises.
# Une table Q qui vaut 1 pour le portefeuille k et 0 ailleurs fait toujours choisir k.
GBWM_reperes <- function(grid, G, n_sim, mu_vals, sig_vals, seed) {
  Q <- array(0, dim = c(length(grid$W), grid$horizon + 1, length(mu_vals)))
  succes <- numeric(length(mu_vals))
  for (k in seq_along(mu_vals)) {
    Q_k <- Q
    Q_k[, , k] <- 1
    succes[k] <- GBWM_succes_hors_echantillon(Q_k, grid, G, n_sim, seed = seed)
  }
  aleatoire <- GBWM_succes_hors_echantillon(Q, grid, G, n_sim, epsilon = 1, seed = seed)
  rbind(data.frame(portefeuille = as.character(seq_along(mu_vals)), mu = mu_vals, sigma = sig_vals,
                   croissance = mu_vals - sig_vals^2 / 2, oos_greedy = succes),
        data.frame(portefeuille = "aléatoire", mu = NA, sigma = NA, croissance = NA, oos_greedy = aleatoire))
}

# Valeurs finales moyennes et écarts-types sur les répétitions, par (méthode, schéma).
resume_valeurs_finales <- function(runs) {
  final <- valeurs_finales(runs)
  label <- etiquette_groupe(final, c("method", "schedule"))
  tableau <- NULL
  for (g in unique(label)) {
    d <- final[label == g, ]
    tableau <- rbind(tableau, data.frame(method = d$method[1], schedule = d$schedule[1], n = nrow(d),
                                         in_sample = mean(d$in_sample), in_sample_sd = sd(d$in_sample),
                                         oos = mean(d$oos), oos_sd = sd(d$oos), time_s = mean(d$time_s)))
  }
  tableau
}

# ---- Affichage des tableaux ----

# Noms de colonnes lisibles pour les tableaux de résultats.
column_labels <- c(method = "Méthode", epsilon = "epsilon", epsilon_min = "epsilon final",
                   alpha = "alpha", schedule = "Schéma alpha", article = "Article (in-sample)", q0 = "Q initial", epochs = "Épisodes",
                   measure = "Mesure", mean = "Moyenne", sd = "Écart-type", min = "Min", max = "Max",
                   n_article = ">= article",
                   in_sample = "In-sample", oos = "Hors éch.", oos_greedy = "Hors éch.",
                   portefeuille = "Portefeuille", mu = "mu", sigma = "sigma", croissance = "mu - sigma^2/2",
                   in_sample_sd = "É.-t. in-sample", oos_sd = "É.-t. hors éch.", n = "Répétitions",
                   oos_se = "Erreur type", oos_explore = "Hors éch. (exploration)",
                   time_s = "Temps (s)")

# Affiche un tableau avec titre, colonnes renommées et nombres arrondis à 3 décimales.
affiche_tableau <- function(df, title) {
  cat("\n", title, "\n", strrep("-", nchar(title)), "\n", sep = "")
  for (col in names(df)) {
    if (is.double(df[[col]])) df[[col]] <- round(df[[col]], 3)   # colonnes texte et entières : inchangées
  }
  names(df) <- column_labels[names(df)]
  print(df, row.names = FALSE)
}
