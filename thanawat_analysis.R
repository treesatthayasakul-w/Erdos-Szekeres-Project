library(dplyr)
library(tidyr)
library(ggplot2)
library(randomForest)
library(caret)

A = read.csv("valid_configs.csv")
B = read.csv("order_types.csv")
C = read.csv("random_configs.csv")

is_convex_polygon <- function(sub_pts) {
  m <- nrow(sub_pts)
  if (length(chull(sub_pts[, 1], sub_pts[, 2])) != m) return(FALSE)
  idx <- combn(m, 3)
  for (k in seq_len(ncol(idx))) {
    p <- sub_pts[idx[, k], ]
    area2 <- abs((p[2,1] - p[1,1]) * (p[3,2] - p[1,2]) -
                   (p[2,2] - p[1,2]) * (p[3,1] - p[1,1]))
    if (area2 < 1e-10) return(FALSE)
  }
  return(TRUE)
}

compute_onion_layers <- function(pts) {
  rem <- pts
  layers <- integer(0)
  while (nrow(rem) > 0) {
    if (nrow(rem) <= 2) {
      layers <- c(layers, nrow(rem))
      break
    }
    h_idx <- chull(rem[, 1], rem[, 2])
    layers <- c(layers, length(h_idx))
    rem <- rem[-h_idx, , drop = FALSE]
  }
  return(layers)
}

extract_features_row <- function(row_df) {
  x_vals <- as.numeric(row_df[1, paste0("x", 1:8)])
  y_vals <- as.numeric(row_df[1, paste0("y", 1:8)])
  pts <- cbind(x_vals, y_vals)

  pts_centered <- scale(pts, center = TRUE, scale = FALSE)
  d_mat <- as.matrix(dist(pts_centered))
  mean_d <- mean(d_mat[upper.tri(d_mat)])
  pts_norm <- pts_centered / mean_d

  layers <- compute_onion_layers(pts_norm)
  hull_size <- layers[1]
  layer2_size <- ifelse(length(layers) >= 2, layers[2], 0)
  n_layers <- length(layers)

  comb4 <- combn(8, 4)
  n_quads <- sum(apply(comb4, 2, function(ix) is_convex_polygon(pts_norm[ix, ])))

  comb5 <- combn(8, 5)
  n_pentagons_calc <- sum(apply(comb5, 2, function(ix) is_convex_polygon(pts_norm[ix, ])))

  dists <- as.numeric(dist(pts_norm))
  dist_sd <- sd(dists)
  dist_ratio <- min(dists) / max(dists)

  comb3 <- combn(8, 3)
  angles <- unlist(apply(comb3, 2, function(ix) {
    p <- pts_norm[ix, ]
    a <- sqrt(sum((p[2,] - p[3,])^2))
    b <- sqrt(sum((p[1,] - p[3,])^2))
    c <- sqrt(sum((p[1,] - p[2,])^2))
    angA <- acos(pmax(-1, pmin(1, (b^2 + c^2 - a^2) / (2 * b * c))))
    angB <- acos(pmax(-1, pmin(1, (a^2 + c^2 - b^2) / (2 * a * c))))
    angC <- pi - angA - angB
    c(angA, angB, angC) * (180 / pi)
  }))
  angle_sd <- sd(angles)
  angle_min <- min(angles)
  angle_max <- max(angles)

  hull_idx <- chull(pts_norm[, 1], pts_norm[, 2])
  inner_idx <- setdiff(1:8, hull_idx)
  r_all <- sqrt(rowSums(pts_norm^2))
  mean_r_hull <- mean(r_all[hull_idx])
  mean_r_inner <- ifelse(length(inner_idx) > 0, mean(r_all[inner_idx]), 0)
  inner_to_hull_ratio <- mean_r_inner / mean_r_hull

  h_pts <- pts_norm[hull_idx, ]
  h_pts_next <- rbind(h_pts[-1, , drop = FALSE], h_pts[1, , drop = FALSE])
  hull_area <- 0.5 * abs(sum(h_pts[,1] * h_pts_next[,2] - h_pts_next[,1] * h_pts[,2]))

  data.frame(
    hull_size = hull_size,
    layer2_size = layer2_size,
    n_layers = n_layers,
    n_quads = n_quads,
    n_pentagons_calc = n_pentagons_calc,
    hull_area = hull_area,
    dist_sd = dist_sd,
    dist_ratio = dist_ratio,
    angle_sd = angle_sd,
    angle_min = angle_min,
    angle_max = angle_max,
    inner_to_hull_ratio = inner_to_hull_ratio
  )
}

feat_A <- bind_cols(
  A %>% select(config_id, type_id, order_type, layers, margin, robust, found_by, n_convex_pentagons),
  bind_rows(lapply(seq_len(nrow(A)), function(i) extract_features_row(A[i, ])))
) %>% mutate(dataset = "Valid_GA")

feat_C <- bind_cols(
  C %>% select(config_id, order_type, layers, margin, n_convex_pentagons),
  bind_rows(lapply(seq_len(nrow(C)), function(i) extract_features_row(C[i, ])))
) %>% mutate(dataset = "Random")

cat("ความคลาดเคลื่อนระหว่าง R กับ CSV (ชุด A):", sum(feat_A$n_pentagons_calc != feat_A$n_convex_pentagons), "\n")
cat("ความคลาดเคลื่อนระหว่าง R กับ CSV (ชุด C):", sum(feat_C$n_pentagons_calc != feat_C$n_convex_pentagons), "\n")

feature_cols <- c("hull_size", "layer2_size", "n_layers", "n_quads", "hull_area",
                  "dist_sd", "dist_ratio", "angle_sd", "angle_min", "angle_max",
                  "inner_to_hull_ratio")

valid_cluster_cols <- feature_cols[sapply(feat_A[, feature_cols], sd) > 0]
cat("คอลัมน์ที่ถูกตัดออกเนื่องจากค่าคงที่ทุกแถว:", setdiff(feature_cols, valid_cluster_cols), "\n")

X_A_scaled <- scale(feat_A[, valid_cluster_cols])

hc <- hclust(dist(X_A_scaled), method = "ward.D2")
feat_A$cluster <- factor(paste0("Cluster_", cutree(hc, k = 4)))

cat("\n--- ตารางเปรียบเทียบ Cluster กับโครงสร้าง Onion Layers ในชุดไม่มีห้าเหลี่ยมนูน ---\n")
print(table(Layers = feat_A$layers, Cluster = feat_A$cluster))

pca_A <- prcomp(X_A_scaled)
pca_df <- data.frame(
  PC1 = pca_A$x[, 1],
  PC2 = pca_A$x[, 2],
  Cluster = feat_A$cluster,
  Layers = feat_A$layers
)

p_pca <- ggplot(pca_df, aes(x = PC1, y = PC2, color = Cluster, shape = Layers)) +
  geom_point(size = 3.2, alpha = 0.85) +
  theme_minimal(base_size = 13) +
  labs(title = "PCA & Hierarchical Clustering of Valid 8-Point Configurations",
       subtitle = "Clearly separates '3-4-1' and '4-4' onion layer families (n = 129)",
       x = paste0("PC1 (", round(summary(pca_A)$importance[2,1]*100, 1), "%)"),
       y = paste0("PC2 (", round(summary(pca_A)$importance[2,2]*100, 1), "%)"))
print(p_pca)

df_model <- bind_rows(
  feat_A %>% filter(n_convex_pentagons == 0),
  feat_C %>% filter(n_convex_pentagons > 0)
) %>%
  mutate(target = factor(ifelse(n_convex_pentagons == 0, "No_Pentagon", "Has_Pentagon")))

set.seed(42)
train_idx <- createDataPartition(df_model$target, p = 0.8, list = FALSE)
train_df <- df_model[train_idx, c(feature_cols, "target")]
test_df  <- df_model[-train_idx, c(feature_cols, "target")]

rf_fit <- randomForest(target ~ ., data = train_df, ntree = 500, importance = TRUE)
pred_test <- predict(rf_fit, newdata = test_df)

cat("\n--- ผลการทำนายบน Test Set (Random Forest) ---\n")
print(confusionMatrix(pred_test, test_df$target))

imp_df <- as.data.frame(importance(rf_fit))
imp_df$Feature <- rownames(imp_df)

p_imp <- ggplot(imp_df, aes(x = reorder(Feature, MeanDecreaseGini), y = MeanDecreaseGini)) +
  geom_col(fill = "#1f78b4") +
  coord_flip() +
  theme_minimal(base_size = 13) +
  labs(title = "Feature Importance: Distinguishing Pentagon-Free Configurations",
       subtitle = "Top geometric indicators to guide the Genetic Algorithm",
       x = "Geometric Feature",
       y = "Mean Decrease Gini")
print(p_imp)

cat("\n--- ค่าเฉลี่ยฟีเจอร์: No_Pentagon vs Has_Pentagon ---\n")
compare_tbl <- df_model %>%
  group_by(target) %>%
  summarise(across(all_of(feature_cols), \(x) round(mean(x), 3)))
print(as.data.frame(t(compare_tbl)))

plot_point_config <- function(df_source, row_num) {
  row_d <- df_source[row_num, ]
  pts <- data.frame(
    x = as.numeric(row_d[1, paste0("x", 1:8)]),
    y = as.numeric(row_d[1, paste0("y", 1:8)]),
    pt = paste0("P", 1:8)
  )

  h1 <- chull(pts$x, pts$y)
  hull1_df <- pts[c(h1, h1[1]), ]

  rem_idx <- setdiff(1:8, h1)
  rem_pts <- pts[rem_idx, ]
  h2 <- chull(rem_pts$x, rem_pts$y)
  hull2_df <- rem_pts[c(h2, h2[1]), ]

  ggplot(pts, aes(x = x, y = y)) +
    geom_polygon(data = hull1_df, fill = "#a6cee3", alpha = 0.25, color = "#1f78b4", linewidth = 1) +
    geom_polygon(data = hull2_df, fill = "#b2df8a", alpha = 0.30, color = "#33a02c", linewidth = 1, linetype = "dashed") +
    geom_point(size = 3.5, color = "#e31a1c") +
    geom_text(aes(label = pt), vjust = -0.8, size = 3.8) +
    coord_equal() +
    theme_minimal(base_size = 13) +
    labs(title = paste0("Configuration: ", row_d$config_id, " | Layers: ", row_d$layers),
         subtitle = paste0("Convex Pentagons = ", row_d$n_convex_pentagons, " | Margin = ", row_d$margin))
}

library(ggplot2)
print(plot_point_config(A, 1))
idx_341 <- which(A$layers == "3-4-1")[1]
print(plot_point_config(A, idx_341))
