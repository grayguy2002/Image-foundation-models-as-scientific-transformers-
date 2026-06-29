library(ggplot2)
library(patchwork)
library(jsonlite)
library(ggrepel)
library(svglite)
library(ragg)

theme_nature_contract <- function(base_size = 7, base_family = "Arial") {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = "black"),
      axis.ticks = element_line(linewidth = 0.35, colour = "black"),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.2),
      axis.text.x = element_text(size = base_size - 0.4, lineheight = 0.95),
      plot.title = element_text(size = base_size + 0.4, face = "bold"),
      plot.subtitle = element_text(size = base_size - 0.1, colour = "#444444"),
      plot.caption = element_text(size = base_size - 1.2, colour = "#666666", hjust = 0),
      plot.tag = element_text(size = base_size + 0.8, face = "bold"),
      plot.margin = margin(5, 5, 10, 5),
      panel.grid = element_blank()
    )
}

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 90, dpi = 600) {
  w <- width_mm / 25.4
  h <- height_mm / 25.4
  svglite::svglite(paste0(filename, ".svg"), width = w, height = h)
  print(plot)
  dev.off()
  grDevices::cairo_pdf(paste0(filename, ".pdf"), width = w, height = h, family = "Arial")
  print(plot)
  dev.off()
  ragg::agg_tiff(paste0(filename, ".tiff"), width = w, height = h, units = "in", res = dpi)
  print(plot)
  dev.off()
  ragg::agg_png(paste0(filename, ".png"), width = w, height = h, units = "in", res = 300, background = "white")
  print(plot)
  dev.off()
}

raw_directional_alignment <- function(condition_rmse, drift_rmse, candidate_rmse, eps = 1e-8) {
  ((condition_rmse ^ 2) + (drift_rmse ^ 2) - (candidate_rmse ^ 2)) / (2 * condition_rmse * drift_rmse + eps)
}

consistency_weighted_improvement <- function(alignment, binding, eps = 1e-12) {
  q05 <- as.numeric(quantile(binding, 0.05, na.rm = TRUE, type = 7))
  q50 <- as.numeric(quantile(binding, 0.50, na.rm = TRUE, type = 7))
  weight <- pmin(pmax((binding - q05) / (q50 - q05 + eps), 0), 1)
  pmin(alignment, 0) + pmax(alignment, 0) * weight ^ 2
}

read_run_data <- function(run_root, case_name, condition_key, candidate_key) {
  metrics_text <- paste(readLines(file.path(run_root, "posthoc_metrics", "metrics.json"), warn = FALSE), collapse = "\n")
  metrics_text <- gsub("\\b-?Infinity\\b", "null", metrics_text)
  metrics_text <- gsub("\\bNaN\\b", "null", metrics_text)
  json <- fromJSON(metrics_text, simplifyDataFrame = TRUE)
  rows <- as.data.frame(json$rows, stringsAsFactors = FALSE)
  drift <- as.data.frame(json$condition_drift_rows, stringsAsFactors = FALSE)

  pick_metric <- function(df, candidate_name, rmse_name, ssim_name) {
    out <- df[df$candidate == candidate_name, c("sample_id", "rmse", "ssim")]
    names(out) <- c("sample_id", rmse_name, ssim_name)
    out
  }

  target <- pick_metric(rows, "target", "target_rmse", "target_ssim")
  condition <- pick_metric(rows, condition_key, "condition_rmse", "condition_ssim")
  candidate <- pick_metric(rows, candidate_key, "candidate_rmse", "candidate_ssim")

  drift <- drift[, c("sample_id", "condition_rmse", "condition_ssim")]
  names(drift) <- c("sample_id", "drift_rmse", "drift_ssim")

  out <- merge(target, condition, by = "sample_id")
  out <- merge(out, candidate, by = "sample_id")
  out <- merge(out, drift, by = "sample_id")

  numeric_cols <- setdiff(names(out), "sample_id")
  out[numeric_cols] <- lapply(out[numeric_cols], as.numeric)
  out$case <- case_name
  out$raw_improvement <- raw_directional_alignment(out$condition_rmse, out$drift_rmse, out$candidate_rmse)
  out$improvement <- consistency_weighted_improvement(out$raw_improvement, out$drift_ssim)
  out$consistency_weight <- ifelse(
    out$raw_improvement > 0,
    sqrt(pmax(out$improvement, 0) / out$raw_improvement),
    NA_real_
  )
  out$consistency <- out$drift_ssim
  out$target_gap <- out$candidate_ssim - out$condition_ssim

  out
}

case_specs <- list(
  list(
    case = "CT-CvG",
    run_roots = c("ct_gpt_image2_cvg_body_window_open_modeling_v1_locked50"),
    condition_key = "cvg_body_window",
    candidate_key = "gpt-image-2_cvg_body_window_ct_open_modeling_v1"
  ),
  list(
    case = "CT-FBP",
    run_roots = c("ct_gpt_image2_fbp_body_window_open_modeling_v1_locked50"),
    condition_key = "fbp_body_window",
    candidate_key = "gpt-image-2_fbp_body_window_ct_open_modeling_v1"
  ),
  list(
    case = "RD",
    run_roots = c(
      "reaction_diffusion_gpt_image2_state_open_forecast_short_locked20",
      "reaction_diffusion_gpt_image2_state_open_forecast_locked20",
      "reaction_diffusion_gpt_image2_state_open_forecast_long_locked20"
    ),
    condition_key = "state_rgb",
    candidate_key = "gpt-image-2_state_rgb_rd_open_forecast_v1"
  ),
  list(
    case = "Sleipner",
    run_roots = c("sleipner_gpt_image2_seismic_open_timelapse_locked20"),
    condition_key = "seismic_gray_1024",
    candidate_key = "gpt-image-2_seismic_gray_1024_sleipner_open_timelapse_v1"
  ),
  list(
    case = "fastMRI",
    run_roots = c("fastMRI_knee_gpt_image2_undersampled_png_open_modeling_v1_locked50"),
    condition_key = "undersampled_png",
    candidate_key = "gpt-image-2_undersampled_png_paired_reconstruction_open_modeling_v1"
  ),
  list(
    case = "DL2SR",
    run_roots = c("DL2SR_gpt_image2_sr_input_png_open_modeling_v1_locked50"),
    condition_key = "sr_input_png",
    candidate_key = "gpt-image-2_sr_input_png_paired_reconstruction_open_modeling_v1"
  ),
  list(
    case = "BioSR",
    run_roots = c("BioSR_gpt_image2_raw_maxproj_png_open_modeling_v1_locked50"),
    condition_key = "raw_maxproj_png",
    candidate_key = "gpt-image-2_raw_maxproj_png_paired_reconstruction_open_modeling_v1"
  ),
  list(
    case = "WorldStrat",
    run_roots = c("WorldStrat_gpt_image2_l2a_truecolor_png_open_modeling_v1_locked50"),
    condition_key = "l2a_truecolor_png",
    candidate_key = "gpt-image-2_l2a_truecolor_png_paired_reconstruction_open_modeling_v1"
  )
)

repo_root <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
session_root <- normalizePath(file.path(repo_root, "..", "..", "runtime_v4_sessions", "diagnostic"), winslash = "/", mustWork = TRUE)
out_dir <- file.path(repo_root, "paper_figures", "out")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

sample_frames <- lapply(case_specs, function(spec) {
  pieces <- lapply(spec$run_roots, function(run_root) {
    read_run_data(
      file.path(session_root, run_root),
      spec$case,
      spec$condition_key,
      spec$candidate_key
    )
  })
  do.call(rbind, pieces)
})

samples <- do.call(rbind, sample_frames)

case_levels <- unique(samples$case)
case_summary <- do.call(rbind, lapply(case_levels, function(case_name) {
  group <- samples[samples$case == case_name, ]
  data.frame(
    case = case_name,
    n = nrow(group),
    consistency = mean(group$consistency, na.rm = TRUE),
    target_gap = mean(group$target_gap, na.rm = TRUE),
    improvement_mean = mean(group$improvement, na.rm = TRUE),
    improvement_min = min(group$improvement, na.rm = TRUE),
    improvement_q1 = as.numeric(quantile(group$improvement, 0.25, na.rm = TRUE, type = 7)),
    improvement_median = median(group$improvement, na.rm = TRUE),
    improvement_q3 = as.numeric(quantile(group$improvement, 0.75, na.rm = TRUE, type = 7)),
    improvement_max = max(group$improvement, na.rm = TRUE),
    stringsAsFactors = FALSE
  )
}))

case_summary$consistency_label <- sprintf("%s (%d)\n%.3f", case_summary$case, case_summary$n, case_summary$consistency)
case_summary$target_gap_label <- sprintf("%s (%d)\n%.3f", case_summary$case, case_summary$n, case_summary$target_gap)

source_csv <- file.path(out_dir, "figure3_improvement_boxplots_source.csv")
write.csv(
  samples[, c("case", "sample_id", "consistency", "target_gap", "raw_improvement", "consistency_weight", "improvement", "condition_rmse", "drift_rmse", "candidate_rmse", "condition_ssim", "candidate_ssim")],
  source_csv,
  row.names = FALSE
)

message("Case summary:")
print(case_summary[, c("case", "n", "consistency", "target_gap", "improvement_min", "improvement_median", "improvement_max")])

y_range <- range(samples$improvement, na.rm = TRUE)
y_pad <- max(0.08, diff(y_range) * 0.08)
y_limits <- c(y_range[1] - y_pad, y_range[2] + y_pad)

box_color <- "#484878"
fill_color <- "#E4E4F0"
zero_color <- "#A8A8A8"
case_colors <- c(
  "CT-CvG" = "#4E79A7",
  "CT-FBP" = "#59A14F",
  "RD" = "#E15759",
  "Sleipner" = "#76B7B2",
  "fastMRI" = "#F28E2B",
  "DL2SR" = "#B07AA1",
  "BioSR" = "#9C755F",
  "WorldStrat" = "#7F7F7F"
)

make_panel <- function(data, x_label, label_col, order_col, subtitle_text, y_show = TRUE) {
  data$x_metric <- case_summary[[order_col]][match(data$case, case_summary$case)]
  label_df <- case_summary
  label_df$x_metric <- label_df[[order_col]]
  label_df$label <- label_df$case
  x_range <- range(label_df$x_metric, na.rm = TRUE)
  x_diffs <- diff(sort(unique(label_df$x_metric)))
  x_width <- if (length(x_diffs) > 0) min(x_diffs) * 0.58 else diff(x_range) * 0.02
  x_width <- max(x_width, diff(x_range) * 0.006)

  ggplot(data, aes(x = x_metric, y = improvement, group = case, colour = case, fill = case)) +
    geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.25, colour = zero_color) +
    geom_boxplot(
      width = x_width,
      linewidth = 0.35,
      outlier.shape = 16,
      outlier.size = 0.7,
      outlier.alpha = 0.35,
      alpha = 0.34
    ) +
    geom_point(
      stat = "summary",
      fun = mean,
      shape = 23,
      size = 1.3,
      stroke = 0.25,
      fill = "#FFFFFF",
      colour = "black"
    ) +
    ggrepel::geom_text_repel(
      data = label_df,
      aes(x = x_metric, y = improvement_median, label = label, colour = case),
      inherit.aes = FALSE,
      size = 2.05,
      segment.size = 0.2,
      segment.alpha = 0.45,
      box.padding = 0.12,
      point.padding = 0.05,
      min.segment.length = 0,
      max.overlaps = Inf,
      seed = 12,
      show.legend = FALSE
    ) +
    scale_y_continuous(
      limits = y_limits,
      breaks = pretty(y_limits, n = 6)
    ) +
    scale_x_continuous(
      limits = x_range + c(-1, 1) * diff(x_range) * 0.075,
      breaks = pretty(x_range, n = 5)
    ) +
    scale_fill_manual(values = case_colors, guide = "none") +
    scale_colour_manual(values = case_colors, guide = "none") +
    labs(
      x = x_label,
      y = if (y_show) "Improvement" else NULL,
      subtitle = subtitle_text
    ) +
    theme_nature_contract() +
    theme(
      axis.title.y = if (y_show) element_text() else element_blank(),
      axis.text.x = element_text(margin = margin(t = 2)),
      plot.subtitle = element_text(margin = margin(b = 4)),
      axis.title.x = element_text(margin = margin(t = 6))
    )
}

p_consistency <- make_panel(
  samples,
  x_label = "Cases ordered by case-level consistency",
  label_col = "consistency_label",
  order_col = "consistency",
  subtitle_text = "Left panel: improvement distributions sorted by consistency",
  y_show = TRUE
)

p_target_gap <- make_panel(
  samples,
  x_label = "Cases ordered by case-level target gap",
  label_col = "target_gap_label",
  order_col = "target_gap",
  subtitle_text = "Right panel: improvement distributions sorted by target gap",
  y_show = FALSE
)

fig <- (p_consistency | p_target_gap) +
  plot_annotation(
    tag_levels = "a",
    caption = "OpenFWI omitted because Improvement is undefined."
  ) &
  theme(
    plot.tag = element_text(size = 8, face = "bold"),
    plot.caption = element_text(size = 5.8, colour = "#666666", hjust = 0)
  )

output_base <- file.path(out_dir, "figure3_improvement_boxplots")
save_pub_r(fig, output_base, width_mm = 183, height_mm = 90, dpi = 600)

message("Wrote figure files:")
message(paste0(output_base, c(".svg", ".pdf", ".tiff", ".png"), collapse = "\n"))
message(paste0("Source CSV: ", source_csv))
