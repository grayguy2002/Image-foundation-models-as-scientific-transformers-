library(ggplot2)
library(patchwork)
library(ggrepel)
library(svglite)
library(ragg)

theme_nature_contract <- function(base_size = 7, base_family = 'Arial') {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      axis.line = element_line(linewidth = 0.35, colour = 'black'),
      axis.ticks = element_line(linewidth = 0.35, colour = 'black'),
      axis.title = element_text(size = base_size),
      axis.text = element_text(size = base_size - 0.2),
      plot.title = element_text(size = base_size + 0.4, face = 'bold'),
      plot.subtitle = element_text(size = base_size - 0.1, colour = '#444444'),
      plot.caption = element_text(size = base_size - 1.2, colour = '#666666', hjust = 0),
      plot.tag = element_text(size = base_size + 0.8, face = 'bold'),
      panel.grid = element_blank(),
      legend.position = 'none'
    )
}

save_pub_r <- function(plot, filename, width_mm = 183, height_mm = 125, dpi = 600) {
  w <- width_mm / 25.4
  h <- height_mm / 25.4
  svglite::svglite(paste0(filename, '.svg'), width = w, height = h)
  print(plot)
  dev.off()
  grDevices::cairo_pdf(paste0(filename, '.pdf'), width = w, height = h, family = 'Arial')
  print(plot)
  dev.off()
  ragg::agg_tiff(paste0(filename, '.tiff'), width = w, height = h, units = 'in', res = dpi)
  print(plot)
  dev.off()
  ragg::agg_png(paste0(filename, '.png'), width = w, height = h, units = 'in', res = 300, background = 'white')
  print(plot)
  dev.off()
}

source_csv <- '/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/paper_figures/out/figure3_improvement_boxplots_source.csv'
df <- read.csv(source_csv, stringsAsFactors = FALSE)

case_order <- c('CT-FBP', 'DL2SR', 'CT-CvG', 'Sleipner', 'WorldStrat', 'fastMRI', 'RD', 'BioSR')
df$case <- factor(df$case, levels = case_order)

case_summary <- do.call(rbind, lapply(case_order, function(cs) {
  x <- df[df$case == cs, ]
  imp <- x$improvement
  tg <- x$target_gap
  data.frame(
    case = cs,
    n = nrow(x),
    consistency = mean(x$consistency),
    target_gap = mean(x$target_gap),
    faithfulness = c('CT-FBP'=0.360,'DL2SR'=0.520,'CT-CvG'=0.560,'Sleipner'=0.650,'WorldStrat'=0.340,'fastMRI'=0.460,'RD'=0.517,'BioSR'=0.520)[cs],
    median_improvement = median(imp),
    q90_improvement = as.numeric(quantile(imp, 0.9, type = 7)),
    tail_rescue_margin = as.numeric(quantile(imp, 0.9, type = 7)) - median(imp),
    aligned_gain_rate = mean(imp > 0 & tg > 0),
    condition_only_gain_rate = mean(imp > 0 & tg <= 0),
    target_led_rescue_rate = mean(imp <= 0 & tg > 0),
    stable_mismatch_rate = mean(imp <= 0 & tg <= 0),
    stringsAsFactors = FALSE
  )
}))

case_summary$case <- factor(case_summary$case, levels = case_order)
case_summary$case_label <- sprintf('%s\nF=%.3f', case_summary$case, case_summary$faithfulness)

# 4 regime labels from the atlas logic.
regime_labels <- data.frame(
  target_gap = c(-0.63, 0.55, -0.63, 0.55),
  improvement = c(0.56, 0.56, -0.56, -0.56),
  label = c('Aligned gain', 'Target-led rescue', 'Condition-only gain', 'Stable mismatch')
)

palette <- c(
  'CT-FBP' = '#4E79A7',
  'DL2SR' = '#59A14F',
  'CT-CvG' = '#E15759',
  'Sleipner' = '#76B7B2',
  'WorldStrat' = '#9C755F',
  'fastMRI' = '#F28E2B',
  'RD' = '#B07AA1',
  'BioSR' = '#7F7F7F'
)

# Panel A: sample-level regime atlas.
panel_a <- ggplot(df, aes(x = target_gap, y = improvement, colour = case)) +
  geom_hline(yintercept = 0, linewidth = 0.3, colour = '#9E9E9E', linetype = 'dashed') +
  geom_vline(xintercept = 0, linewidth = 0.3, colour = '#9E9E9E', linetype = 'dashed') +
  geom_point(alpha = 0.32, size = 1.25) +
  stat_summary(fun = mean, geom = 'point', shape = 23, size = 2.1, fill = 'white', colour = 'black', stroke = 0.35) +
  ggrepel::geom_text_repel(
    data = case_summary,
    aes(x = target_gap, y = median_improvement, label = case_label, colour = case),
    inherit.aes = FALSE,
    size = 2.2,
    box.padding = 0.25,
    point.padding = 0.08,
    segment.size = 0.2,
    segment.alpha = 0.5,
    min.segment.length = 0,
    seed = 42,
    show.legend = FALSE
  ) +
  annotate('text', x = 0.37, y = 0.73, label = 'Aligned\ngain', size = 2.5, colour = '#666666') +
  annotate('text', x = -0.54, y = 0.73, label = 'Condition-only\ngain', size = 2.5, colour = '#666666') +
  annotate('text', x = 0.37, y = -0.73, label = 'Target-led\nrescue', size = 2.5, colour = '#666666') +
  annotate('text', x = -0.54, y = -0.73, label = 'Stable\nmismatch', size = 2.5, colour = '#666666') +
  scale_colour_manual(values = palette) +
  coord_cartesian(xlim = c(-0.80, 0.80), ylim = c(-0.85, 0.85), expand = FALSE) +
  labs(
    title = 'Sample-level regime atlas',
    x = 'Target Gap',
    y = 'Improvement'
  ) +
  theme_nature_contract(base_size = 7)

# Panel B: case-level regime map.
case_summary$case <- factor(case_summary$case, levels = case_order)
panel_b <- ggplot(case_summary, aes(x = faithfulness, y = median_improvement)) +
  geom_hline(yintercept = 0, linewidth = 0.3, colour = '#9E9E9E', linetype = 'dashed') +
  geom_vline(xintercept = 0.5, linewidth = 0.3, colour = '#C0C0C0', linetype = 'dashed') +
  geom_point(aes(size = tail_rescue_margin, fill = case), shape = 21, colour = 'black', stroke = 0.35, alpha = 0.92) +
  ggrepel::geom_text_repel(
    aes(label = case, colour = case),
    size = 2.3,
    box.padding = 0.22,
    point.padding = 0.08,
    segment.size = 0.2,
    segment.alpha = 0.45,
    min.segment.length = 0,
    seed = 11,
    show.legend = FALSE
  ) +
  scale_fill_manual(values = palette) +
  scale_colour_manual(values = palette) +
  scale_size_continuous(range = c(2.2, 6.2)) +
  coord_cartesian(xlim = c(0.28, 0.68), ylim = c(-0.50, 0.52), expand = FALSE) +
  labs(
    title = 'Case-level capability map',
    x = 'Faithfulness',
    y = 'Median Improvement',
    size = 'Tail Rescue\nMargin'
  ) +
  theme_nature_contract(base_size = 7) +
  theme(legend.position = 'right')

final_plot <- panel_a + panel_b + plot_layout(widths = c(1.5, 1.0)) +
  plot_annotation(
    title = 'Gain-efficiency regime atlas',
    subtitle = 'Same model, different cases: aligned gain, condition-only gain, target-led rescue, or stable mismatch.'
  )

out_base <- file.path('/Users/gary/Desktop/AGM/agm-paper/figures', 'figure3_regime_atlas')
save_pub_r(final_plot, out_base, width_mm = 183, height_mm = 126, dpi = 600)

write.csv(case_summary, file.path('/Users/gary/Desktop/AGM/agm-paper/figures', 'figure3_regime_atlas_case_summary.csv'), row.names = FALSE)
