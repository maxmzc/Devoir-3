# Graphiques du rapport : affichés dans l'onglet Plots de RStudio et enregistrés
# en PDF (format vectoriel).
# Couleurs : premières teintes d'une palette catégorielle validée pour les
# daltoniens, et une rampe bleu -> gris -> rouge pour les portefeuilles (prudent -> risqué).

col_series <- c("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # bleu, orange, turquoise, jaune
col_text <- "#52514e"                          # axes et libellés
col_grid <- "#e1e0d9"                          # lignes de grille discrètes
col_dp <- "grey30"                             # ligne de l'étalon DP

# Libellés des schémas du taux d'apprentissage (voir taux_apprentissage dans functions.R)
schedule_labels <- c("constant" = "alpha constant", "paquets" = "alpha par paquets (10)",
                     "1/k" = "alpha = min(alpha, 1/k)", "1/N" = "alpha = min(alpha, 1/N(s,a))")

# Titres courts des panneaux (notation mathématique, alpha en lettre grecque)
schedule_titres <- list("constant" = quote(alpha ~ "constant"), "paquets" = quote(alpha ~ "par paquets"),
                        "1/k" = quote(alpha == "min" * (list(alpha, 1/k))), "1/N" = quote(alpha == "min" * (list(alpha, 1/N))))

# Titre d'un run de courbe d'apprentissage, p. ex. "QL, alpha constant".
titre_run <- function(run) {
  paste(run$curve$method[1], schedule_labels[run$curve$schedule[1]], sep = ", ")
}

# Ouvre un panneau vide avec grille horizontale et ligne de l'étalon DP.
panneau_vide <- function(xlim, ylim, xlab, ylab, main, dp_benchmark, x_axis = TRUE) {
  plot(NA, xlim = xlim, ylim = ylim, xlab = xlab, ylab = ylab, main = main,
       xaxt = if (x_axis) "s" else "n")          # "n" : pas d'axe x automatique
  abline(h = pretty(ylim), col = col_grid, lwd = 0.5)
  abline(h = dp_benchmark, col = col_dp, lty = 3, lwd = 1.5)
}

# Style commun : texte gris, axes en L, libellés horizontaux.
style_graphique <- function(...) {
  par(las = 1, bty = "l", fg = col_text, col.axis = col_text, col.lab = col_text,
      col.main = col_text, tcl = -0.3, mgp = c(2.6, 0.6, 0), ...)
}

# Trace `draw()` à l'écran (session interactive seulement, p. ex. RStudio), puis
# dans un fichier PDF. Les réglages par() de l'écran sont restaurés ensuite.
affiche_et_enregistre <- function(file, width, height, draw) {
  if (interactive()) {
    op <- par(no.readonly = TRUE)
    draw()
    par(op)
  }
  pdf(file, width = width, height = height)
  draw()
  invisible(dev.off())
}

# Légende horizontale commune, sous tous les panneaux (marge externe du bas).
legende_bas <- function(...) {
  par(fig = c(0, 1, 0, 1), oma = c(0, 0, 0, 0), mar = c(0, 0, 0, 0), new = TRUE)
  plot.new()
  legend("bottom", ncol = 3, bty = "n", cex = 0.85, text.col = col_text, ...)
}

# Graphique 1 : taux de succès selon le nombre d'épisodes. Un petit panneau par
# (méthode, schéma) : une ligne par méthode, une colonne par schéma d'apprentissage.
# Hors échantillon (politique gloutonne) en bleu plein, in-sample V(W0, 0) en orange tirets.
graph_courbes_apprentissage <- function(runs, dp_benchmark, file) {
  # Toutes les courbes empilées dans un seul tableau
  curves <- NULL
  for (run in runs) curves <- rbind(curves, run$curve)
  methods <- unique(curves$method)
  schemes <- unique(curves$schedule)
  ylim <- range(0, curves$in_sample, curves$oos, dp_benchmark)
  # Un seul schéma (entraînement long) : les méthodes côte à côte sur une ligne
  n_row <- if (length(schemes) > 1) length(methods) else 1
  n_col <- length(methods) * length(schemes) / n_row

  affiche_et_enregistre(file, 9, 1 + 3 * n_row, function() {
    style_graphique(mfrow = c(n_row, n_col), mar = c(3.8, 3.8, 2.2, 0.8), oma = c(2, 0, 0, 0))
    for (m in methods) {
      for (sch in schemes) {
        d <- curves[curves$method == m & curves$schedule == sch, ]
        panneau_vide(range(curves$epoch) / 1000, ylim, "Épisodes (milliers)", "Taux de succès",
                     bquote(.(m) * ",  " * .(schedule_titres[[sch]])), dp_benchmark)
        lines(d$epoch / 1000, d$oos, col = col_series[1], lwd = 2)
        lines(d$epoch / 1000, d$in_sample, col = col_series[2], lwd = 2, lty = 2)
      }
    }
    legende_bas(legend = c("hors échantillon", "in-sample", "étalon DP"),
                col = c(col_series[1:2], col_dp), lty = c(1, 2, 3), lwd = 2)
  })
}

# Graphique 2 : succès hors échantillon selon epsilon, moyenne +/- un écart-type
# sur les répétitions. Un panneau par valeur de alpha, une couleur par méthode.
graph_succes_vs_epsilon <- function(results, dp_benchmark, file) {
  # Moyenne et écart-type des répétitions, pour chaque triplet (alpha, epsilon, méthode)
  stats <- NULL
  for (a in sort(unique(results$alpha))) {
    for (e in sort(unique(results$epsilon))) {
      for (meth in sort(unique(results$method))) {
        x <- results$oos_greedy[results$alpha == a & results$epsilon == e & results$method == meth]
        if (length(x) == 0) next                 # combinaison absente des résultats
        stats <- rbind(stats, data.frame(method = meth, epsilon = e, alpha = a,
                                         mean = mean(x), sd = sd(x)))
      }
    }
  }
  m <- stats$mean
  s <- stats$sd
  methods <- unique(stats$method)
  ylim <- range(m - s, m + s, dp_benchmark, na.rm = TRUE)
  dodge <- 0.01 * c(-1, 1)                     # décalage horizontal pour ne pas superposer les méthodes
  
  affiche_et_enregistre(file, 9, 4.5, function() {
    style_graphique(mfrow = c(1, length(unique(stats$alpha))), mar = c(4.2, 4.2, 2.5, 1), oma = c(2, 0, 0, 0))
    for (a in unique(stats$alpha)) {
      panneau_vide(range(stats$epsilon) + c(-0.05, 0.05), ylim, expression("Exploration " * epsilon),
                   "Taux de succès hors échantillon", paste("alpha initial =", a), dp_benchmark)
      for (j in seq_along(methods)) {
        k <- stats$alpha == a & stats$method == methods[j]
        x <- stats$epsilon[k] + dodge[j]
        bar <- s[k] > 0                        # pas de barre si l'écart-type est nul
        arrows(x[bar], (m[k] - s[k])[bar], x[bar], (m[k] + s[k])[bar],
               angle = 90, code = 3, length = 0.03, col = col_series[j])
        lines(x, m[k], col = col_series[j], lwd = 1)
        points(x, m[k], col = col_series[j], pch = 19, cex = 1.2)
      }
    }
    legende_bas(legend = c(methods, "étalon DP"), col = c(col_series[seq_along(methods)], col_dp),
                lty = c(rep(NA, length(methods)), 3), pch = c(rep(19, length(methods)), NA), lwd = 1.5)
  })
}

# Graphique 3 : carte de la politique apprise (portefeuille choisi selon la date
# et la richesse), un panneau par run. Les cases blanches ont un Q nul : état
# jamais visité, ou objectif jamais atteint depuis cet état (aucune information).
graph_cartes_politique <- function(runs, grid, G, file) {
  horizon <- grid$horizon
  K <- dim(grid$ctpm)[3]
  cols <- colorRampPalette(c("#2a78d6", "#d9d6cf", "#e34948"))(K)
  
  # policies[[r]][i, t] = portefeuille choisi par le run r au noeud de richesse i à la date t
  # (NA si tous les Q y valent 0 : aucune information). Dates de décision 0 à horizon - 1.
  n_w <- length(grid$W)
  policies <- list()
  for (r in seq_along(runs)) {
    Q <- runs[[r]]$Q
    policy <- matrix(NA, nrow = n_w, ncol = horizon)
    for (i in 1:n_w) {
      for (t in 1:horizon) {
        q <- Q[i, t, ]
        if (max(q) != 0) policy[i, t] <- which.max(q)
      }
    }
    policies[[r]] <- policy
  }
  
  # Même plage de richesse pour tous les panneaux : les noeuds où au moins un run
  # a une politique informative (au moins une date non NA).
  informatif <- rep(FALSE, n_w)
  for (policy in policies) {
    for (i in 1:n_w) {
      if (any(!is.na(policy[i, ]))) informatif[i] <- TRUE
    }
  }
  rows <- min(which(informatif)):max(which(informatif))
  
  affiche_et_enregistre(file, 9, 8, function() {
    layout(cbind(matrix(seq_along(runs), ncol = 2, byrow = TRUE), length(runs) + 1),
           widths = c(1, 1, 0.25))
    style_graphique(mar = c(4.2, 4.5, 2.5, 1), oma = c(2, 0, 0, 0))
    for (i in seq_along(runs)) {
      image(0:(horizon - 1), grid$W[rows], t(policies[[i]][rows, ]), col = cols, zlim = c(1, K), log = "y",
            xlab = "Date (années)", ylab = "Richesse (échelle log)", main = titre_run(runs[[i]]))
      abline(h = G, lty = 2, col = col_text)
      box()
    }
    # Barre de couleurs des portefeuilles
    par(mar = c(4.2, 0.5, 2.5, 3.5))
    image(1, 1:K, t(1:K), col = cols, axes = FALSE, xlab = "", ylab = "", main = "Portef.")
    axis(4, at = c(1, K), labels = c("1\nprudent", paste0(K, "\nrisqué")), padj = 0.5)
    mtext("Blanc : Q nul (aucune information).  Tirets : objectif H = 200.", side = 1, outer = TRUE,
          line = 0.5, cex = 0.8, col = col_text)
  })
}

# Graphique 4 : distribution, sur plusieurs graines, du succès in-sample et hors
# échantillon pour les réglages de l'article. Une boîte par mesure et par nombre
# d'épisodes ; chaque point est une graine. La ligne pointillée est le 0,72
# rapporté par l'article (in-sample) et par le DP.
graph_distribution_graines <- function(results, dp_benchmark, file) {
  # Deux boîtes par nombre d'épisodes : in-sample puis hors échantillon
  groups <- list()
  for (e in sort(unique(results$epochs))) {
    d <- results[results$epochs == e, ]
    groups[[paste0("in-sample\n", e / 1000, "K")]] <- d$in_sample
    groups[[paste0("hors éch.\n", e / 1000, "K")]] <- d$oos_greedy
  }
  cols <- rep(col_series[2:1], length.out = length(groups))   # orange : in-sample, bleu : hors éch.
  ylim <- range(unlist(groups), dp_benchmark)
  at   <- seq_along(groups)
  
  affiche_et_enregistre(file, 7, 4.5, function() {
    style_graphique(mar = c(4.8, 4.2, 1, 1))                         # un peu plus de place pour 2 lignes
    panneau_vide(c(0.5, length(groups) + 0.5), ylim, "", "Taux de succès", "", dp_benchmark,
                 x_axis = FALSE)                             
    boxplot(groups, at = at, add = TRUE, col = adjustcolor(cols, 0.25), border = cols,
            outline = FALSE, axes = FALSE, boxwex = 0.5)
    stripchart(groups, at = at, add = TRUE, vertical = TRUE, method = "jitter", jitter = 0.08,
               pch = 19, cex = 0.7, col = cols)
    axis(1, at = at, labels = names(groups), tick = FALSE, lwd = 0,
         padj = 0.5, mgp = c(3, 1.3, 0))                        # étiquettes tracées une seule fois
  })
}
