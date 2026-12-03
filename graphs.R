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
# S'il y a plusieurs répétitions : ligne = moyenne, bande = min-max sur les répétitions.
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
        ep <- sort(unique(d$epoch))
        for (mesure in c("oos", "in_sample")) {
          col <- if (mesure == "oos") col_series[1] else col_series[2]
          lo <- tapply(d[[mesure]], d$epoch, min)
          hi <- tapply(d[[mesure]], d$epoch, max)
          polygon(c(ep, rev(ep)) / 1000, c(lo, rev(hi)), col = adjustcolor(col, 0.2), border = NA)
          lines(ep / 1000, tapply(d[[mesure]], d$epoch, mean), col = col, lwd = 2,
                lty = if (mesure == "oos") 1 else 2)
        }
      }
    }
    legende_bas(legend = c("hors échantillon", "in-sample", "étalon DP"),
                col = c(col_series[1:2], col_dp), lty = c(1, 2, 3), lwd = 2)
  })
}

# Graphique 2 : écart de succès hors échantillon QL - SARSA selon epsilon, une couleur par
# alpha initial. Une paire = QL et SARSA avec les mêmes (alpha, epsilon, répétition) : un point
# par paire, une ligne pour l'écart moyen. Au-dessus de 0, le Q-learning fait mieux.
graph_ecart_ql_sarsa <- function(results, file) {
  ql <- results[results$method == "QL", ]
  sarsa <- results[results$method == "SARSA", ]
  cle <- function(d) paste(d$alpha, d$epsilon, d$rep)  # identifie une paire
  ql$ecart <- ql$oos_greedy - sarsa$oos_greedy[match(cle(ql), cle(sarsa))]
  alphas <- sort(unique(ql$alpha))
  eps <- sort(unique(ql$epsilon))
  dodge <- 0.015 * (seq_along(alphas) - (length(alphas) + 1) / 2)  # décalage pour ne pas superposer les alpha
  ylim <- range(0, ql$ecart)
  
  affiche_et_enregistre(file, 7, 4.5, function() {
    style_graphique(mar = c(4.2, 4.6, 1, 1), oma = c(2, 0, 0, 0))
    plot(NA, xlim = range(eps) + c(-0.05, 0.05), ylim = ylim, xaxt = "n",
         xlab = expression("Exploration " * epsilon), ylab = "Écart de succès QL - SARSA")
    axis(1, at = eps)
    abline(h = pretty(ylim), col = col_grid, lwd = 0.5)
    abline(h = 0, col = col_dp, lwd = 1.5)            # 0 : les deux méthodes font aussi bien
    for (j in seq_along(alphas)) {
      d <- ql[ql$alpha == alphas[j], ]
      points(d$epsilon + dodge[j], d$ecart, pch = 19, cex = 0.8, col = adjustcolor(col_series[j], 0.6))
      moyenne <- tapply(d$ecart, d$epsilon, mean)
      lines(eps + dodge[j], moyenne[as.character(eps)], col = col_series[j], lwd = 2)
    }
    legende_bas(legend = as.expression(lapply(alphas, function(a) bquote(alpha ~ "initial" == .(a)))),
                col = col_series[seq_along(alphas)], pch = 19, lty = 1, lwd = 2)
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
  
  hauteur <- if (length(runs) > 2) 8 else 4.5   # une ou deux lignes de cartes
  affiche_et_enregistre(file, 9, hauteur, function() {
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

# Graphique 4 : réplication de chaque ligne du tableau 1 sur plusieurs graines. Un panneau
# par nombre d'épisodes, epsilon en abscisse ; pour chaque epsilon, une boîte in-sample (orange)
# et une boîte hors échantillon (bleu), avec un point par graine ; croix noire : valeur de l'article.
graph_distribution_graines <- function(results, dp_benchmark, file) {
  episodes <- sort(unique(results$epochs))
  ylim <- range(results$in_sample, results$oos_greedy, results$article, dp_benchmark)
  dodge <- 0.2                                 # décalage in-sample / hors échantillon
  
  affiche_et_enregistre(file, 9, 7, function() {
    style_graphique(mfrow = c(2, 2), mar = c(4.2, 4.2, 2.5, 1), oma = c(2.5, 0, 0, 0))
    for (e in episodes) {
      d <- results[results$epochs == e, ]
      eps <- sort(unique(d$epsilon))
      panneau_vide(c(0.5, length(eps) + 0.5), ylim, expression("Exploration " * epsilon),
                   "Taux de succès", paste(format(e, big.mark = " ", scientific = FALSE), "épisodes"),
                   dp_benchmark, x_axis = FALSE)
      axis(1, at = seq_along(eps), labels = format(eps, nsmall = 2))
      # Une liste de valeurs par boîte : in-sample puis hors échantillon pour chaque epsilon
      groups <- list()
      at <- NULL
      for (j in seq_along(eps)) {
        k <- d$epsilon == eps[j]
        groups <- c(groups, list(d$in_sample[k], d$oos_greedy[k]))
        at <- c(at, j - dodge, j + dodge)
      }
      cols <- rep(col_series[2:1], length(eps))  # orange : in-sample, bleu : hors éch.
      boxplot(groups, at = at, add = TRUE, col = adjustcolor(cols, 0.25), border = cols,
              outline = FALSE, axes = FALSE, boxwex = 0.3)
      stripchart(groups, at = at, add = TRUE, vertical = TRUE, method = "jitter", jitter = 0.05,
                 pch = 19, cex = 0.6, col = cols)
      article <- d[!duplicated(d$epsilon), ]   # une valeur publiée par epsilon
      points(match(article$epsilon, eps) - dodge, article$article, pch = 4, cex = 1.6, lwd = 2.5)
    }
    legende_bas(legend = c("in-sample", "hors échantillon", "article", "étalon DP"),
                col = c(col_series[2:1], "black", col_dp), pch = c(15, 15, 4, NA),
                lty = c(NA, NA, NA, 3), lwd = c(NA, NA, 2.5, 1.5))
  })
}
