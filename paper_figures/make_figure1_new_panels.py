"""
Generate two new Figure 1 panels:
  Panel b: Regime heatmap (5 models x 7 same-modality cases)
  Panel d: Baseline headroom + per-model Spearman consistency
Follows make_paper_figures.py visual conventions.
"""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 0.65
plt.rcParams["legend.frameon"] = False

ROOT = Path("/Users/gary/Desktop/AGM")
PAPER = ROOT / "agm-paper"
FIG_DIR = PAPER / "figures/main-figs"
SOURCE_DIR = PAPER / "source_data"

PALETTE = {
    "aligned_green": "#439D6C",
    "condition_blue": "#5B7FCA",
    "mismatch_red":   "#B64342",
    "neutral":        "#606060",
    "dark":           "#272727",
    "light_bg":       "#F7F7F7",
    "mid":            "#A8A8A8",
    "accent":         "#E28E2C",
}

CASE_ORDER = ["CT-FBP", "CT-CvG", "DL2SR", "BioSR", "fastMRI", "WorldStrat", "Sleipner"]
MODEL_ORDER = ["GPT-Image-2", "Gemini-2.5-Flash", "Qwen-2.0", "Seedream 5.0", "Grok-4.2"]
CASE_SHORT = {"CT-FBP": "CT-FBP", "CT-CvG": "CT-CvG", "DL2SR": "DL2SR",
              "BioSR": "BioSR", "fastMRI": "fastMRI", "WorldStrat": "W-Strat",
              "Sleipner": "Sleipnr"}
MODEL_SHORT = {"GPT-Image-2": "GPT-I2", "Gemini-2.5-Flash": "Gem-2.5",
               "Qwen-2.0": "Qwen-2", "Seedream 5.0": "SD-5.0",
               "Grok-4.2": "Grok-4"}

REGIME_COLORS = {"aligned": "#439D6C", "condition": "#5B7FCA", "target_led": "#FFD700",
                 "mismatch": "#B64342"}
REGIME_LABELS = {"aligned": "Aligned", "condition": "Cond-only",
                 "target_led": "Target-led", "mismatch": "Mismatch"}

# ============================================================
# Data loading
# ============================================================

def load_model_comparison():
    """Load baseline_model_comparison.csv, filter for model source."""
    df = pd.read_csv(SOURCE_DIR / "baseline_model_comparison.csv")
    return df[df["source"] == "model"].copy()

def load_baseline_data():
    """Load baseline case summary, return best-baseline per case (non-identity)."""
    df = pd.read_csv(SOURCE_DIR / "baselines_case_summary.csv")
    best_rows = []
    for case in CASE_ORDER:
        case_df = df[(df["case"] == case) & (df["model"] != "identity")]
        if case_df.empty:
            continue
        best = case_df.loc[case_df["mean_improvement"].idxmax()]
        best_rows.append(best)
    return pd.DataFrame(best_rows)

def load_stats():
    with open(SOURCE_DIR / "statistical_reinforcement_summary.json") as f:
        return json.load(f)

def save_panel(fig, name):
    for base in (FIG_DIR / name, ):
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")

def dominant_regime(row):
    """Determine dominant regime from sample-level rates."""
    rates = {
        "aligned": row.get("aligned_gain_rate", 0),
        "condition": row.get("condition_only_rate", 0),
        "target_led": row.get("target_led_rate", 0),
        "mismatch": row.get("stable_mismatch_rate", 0),
    }
    return max(rates, key=rates.get)

def round_val(x):
    """Format value for heatmap: 2 decimals, sign prefix."""
    return f"{x:+.2f}"

# ============================================================
# Panel b: Regime heatmap
# ============================================================

def plot_regime_heatmap(ax, comp_df):
    """5 models x 7 cases regime heatmap with C/TG over F/I from principal table."""
    n_models = len(MODEL_ORDER)
    n_cases = len(CASE_ORDER)

    # Build lookup from comparison data
    cell_data = {}
    for _, row in comp_df.iterrows():
        model, case = row["model"], row["case"]
        if model in MODEL_ORDER and case in CASE_ORDER:
            cell_data[(model, case)] = {
                "regime": dominant_regime(row),
                "C": row["mean_consistency"],
                "TG": row["mean_target_gap"],
                "F": "—",  # not in this file, will merge
                "I": row["mean_improvement"],
            }
    # Merge Faithfulness from five_model_principal
    principal = pd.read_csv(SOURCE_DIR / "five_model_principal_fullset_same_modality.csv")
    for _, row in principal.iterrows():
        key = (row["model"], row["case"])
        if key in cell_data:
            cell_data[key]["F"] = row["faithfulness"]

    # Draw grid
    cell_w, cell_h = 0.90, 0.88
    for i, model in enumerate(MODEL_ORDER):
        yi = n_models - 1 - i
        for j, case in enumerate(CASE_ORDER):
            key = (model, case)
            if key not in cell_data:
                continue
            d = cell_data[key]
            regime = d["regime"]
            color = REGIME_COLORS.get(regime, "#CCCCCC")
            alpha = 0.82 if regime == "mismatch" else 0.88

            rect = plt.Rectangle((j - cell_w/2, yi - cell_h/2),
                                 cell_w, cell_h, facecolor=color,
                                 edgecolor="white", linewidth=0.6, alpha=alpha)
            ax.add_patch(rect)

            # 4 numbers in 2x2 layout: C/TG over F/I
            cx, cy = j, yi
            fs = 5.6  # fontsize
            # Top-left: C, Top-right: TG
            ax.text(cx - 0.28, cy + 0.18, round_val(d["C"]), fontsize=fs,
                    ha="left", va="center", color="white", fontfamily="monospace")
            ax.text(cx + 0.28, cy + 0.18, round_val(d["TG"]), fontsize=fs,
                    ha="right", va="center", color="white", fontfamily="monospace")
            # Bottom-left: F, Bottom-right: I
            f_val = round_val(d["F"]) if isinstance(d["F"], (int, float)) else " —"
            ax.text(cx - 0.28, cy - 0.22, f_val, fontsize=fs,
                    ha="left", va="center", color="white", fontfamily="monospace",
                    alpha=0.85)
            ax.text(cx + 0.28, cy - 0.22, round_val(d["I"]), fontsize=fs,
                    ha="right", va="center", color="white", fontfamily="monospace",
                    fontweight="bold")

    # Axes
    ax.set_xlim(-0.7, n_cases - 0.3)
    ax.set_ylim(-0.55, n_models - 0.45)
    ax.set_xticks(range(n_cases))
    ax.set_xticklabels([CASE_SHORT[c] for c in CASE_ORDER], fontsize=6.2,
                       rotation=25, ha="right")
    ax.set_yticks(range(n_models))
    ax.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=6.2)
    ax.tick_params(length=0)

    # Column header: case-level I CI
    stats = load_stats()
    case_ci = stats.get("case_improvement_bootstrap", {})
    for j, case in enumerate(CASE_ORDER):
        ci = case_ci.get(case, {})
        if ci:
            ax.text(j, n_models - 0.1, f"{ci['mean']:+.2f}", fontsize=5.2,
                    ha="center", va="bottom", color=PALETTE["neutral"],
                    fontfamily="monospace")

    # Row side: model-level I CI
    model_ci = stats.get("model_improvement_bootstrap", {})
    for i, model in enumerate(MODEL_ORDER):
        ci = model_ci.get(model, {})
        if ci:
            ax.text(n_cases + 0.35, n_models - 1 - i,
                    f"{ci['mean']:+.2f}", fontsize=5.2,
                    ha="left", va="center", color=PALETTE["neutral"],
                    fontfamily="monospace")

    # Column labels
    ax.text(-0.5, n_models + 0.1, "Case I→", fontsize=5.0, ha="right", va="bottom",
            color=PALETTE["neutral"])
    ax.text(n_cases + 0.35, n_models + 0.1, "Model I→", fontsize=5.0, ha="left", va="bottom",
            color=PALETTE["neutral"])

    # Legend
    legend_x = n_cases - 3.0
    for k, (regime, color) in enumerate([
        ("aligned", REGIME_COLORS["aligned"]),
        ("condition", REGIME_COLORS["condition"]),
        ("mismatch", REGIME_COLORS["mismatch"])]):
        ax.add_patch(plt.Rectangle((legend_x + k * 1.6, -1.25), 0.10, 0.10,
                                     facecolor=color, edgecolor="none"))
        ax.text(legend_x + k * 1.6 + 0.14, -1.20, REGIME_LABELS[regime],
                fontsize=5.5, va="center", color=PALETTE["dark"])

    # Legend for cell format: C/TG \n F/I
    ax.text(legend_x - 0.5, -1.50, "C / TG", fontsize=4.8, ha="right", va="top",
            color=PALETTE["neutral"])
    ax.text(legend_x - 0.5, -1.75, "F / I", fontsize=4.8, ha="right", va="top",
            color=PALETTE["neutral"])

    ax.set_aspect("equal")

# ============================================================
# Panel d: Baseline headroom + per-model Spearman
# ============================================================

def plot_baseline_headroom(ax, comp_df, baseline_df):
    """Baseline headroom bars with model scatter overlay."""
    stats = load_stats()

    # --- Best baseline per case ---
    best_base_I = {}
    best_base_name = {}
    for case in CASE_ORDER:
        case_bases = baseline_df[baseline_df["case"] == case]
        if case_bases.empty:
            best_base_I[case] = 0.0
            best_base_name[case] = "identity"
        else:
            best = case_bases.loc[case_bases["mean_improvement"].idxmax()]
            best_base_I[case] = best["mean_improvement"]
            best_base_name[case] = best["model"]

    n_cases = len(CASE_ORDER)
    x = np.arange(n_cases)
    bar_width = 0.55

    # Baseline bars
    base_vals = [best_base_I.get(c, 0) for c in CASE_ORDER]
    ax.bar(x, base_vals, bar_width, color=PALETTE["dark"], alpha=0.22,
           edgecolor=PALETTE["dark"], linewidth=0.5, zorder=2,
           label="Best simple baseline")

    # Model scatter overlay
    model_colors = ["#E28E2C", "#5B7FCA", "#B64342", "#88B04B", "#7B5EA7"]
    for mi, model in enumerate(MODEL_ORDER):
        model_vals = []
        for case in CASE_ORDER:
            row = comp_df[(comp_df["model"] == model) & (comp_df["case"] == case)]
            model_vals.append(row["mean_improvement"].values[0] if not row.empty else np.nan)
        jitter = (mi - 2) * 0.075
        ax.scatter(x + jitter, model_vals, s=16, c=model_colors[mi],
                   edgecolors="white", linewidth=0.3, zorder=4, alpha=0.85,
                   label=MODEL_SHORT[model])

    ax.axhline(0, color=PALETTE["mid"], linewidth=0.5, linestyle="--", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([CASE_SHORT[c] for c in CASE_ORDER], fontsize=6.2,
                       rotation=25, ha="right")
    ax.set_ylabel("Improvement", fontsize=6.5, color=PALETTE["neutral"])
    ax.set_ylim(-0.90, 0.75)
    ax.tick_params(labelsize=6.2)
    ax.legend(fontsize=5.2, loc="upper right", ncol=2, columnspacing=0.3,
              handlelength=1.0, handletextpad=0.4)

    # Baseline name annotations
    for j, case in enumerate(CASE_ORDER):
        name = best_base_name.get(case, "identity")
        name_short = name.replace("gaussian_sigma", "G-").replace("_", " ")[:9]
        if base_vals[j] > 0.01:
            ax.text(j, base_vals[j] + 0.04, name_short, fontsize=4.6,
                    ha="center", va="bottom", color=PALETTE["neutral"],
                    fontfamily="monospace")

    # Per-model Spearman inset
    model_spearman = {
        "GPT-Image-2": 0.071, "Gemini-2.5-Flash": 0.714,
        "Qwen-2.0": 0.286, "Seedream 5.0": 0.643, "Grok-4.2": 0.500,
    }
    inset = ax.inset_axes([0.13, 0.48, 0.32, 0.45])
    smodels = list(model_spearman.keys())
    svals = [model_spearman[m] for m in smodels]
    scolors = [model_colors[i] for i in range(5)]
    inset.barh(range(len(smodels)), svals, color=scolors, alpha=0.8, height=0.5)
    inset.set_yticks(range(len(smodels)))
    inset.set_yticklabels([MODEL_SHORT[m] for m in smodels], fontsize=5.0)
    inset.axvline(0, color=PALETTE["mid"], linewidth=0.5, linestyle="--")
    inset.set_xlabel("Spearman ρ", fontsize=5.5, color=PALETTE["neutral"])
    inset.tick_params(labelsize=5.0)
    inset.set_title("All 5/5 positive\nsign-test p=0.031", fontsize=5.2,
                    fontweight="bold", color=PALETTE["dark"])
    inset.spines["right"].set_visible(False)
    inset.spines["top"].set_visible(False)

    ax.set_title("Baseline headroom vs. model Improvement by task", fontsize=7,
                 fontweight="bold", color=PALETTE["dark"], pad=4)

# ============================================================
# Main
# ============================================================

def main():
    comp_df = load_model_comparison()
    baseline_df = load_baseline_data()

    # --- Panel b: Regime heatmap ---
    fig_b, ax_b = plt.subplots(figsize=(6.0, 4.2))
    plot_regime_heatmap(ax_b, comp_df)
    ax_b.text(-0.10, 1.02, "b", transform=ax_b.transAxes, fontsize=9,
              fontweight="bold", va="bottom", ha="left")
    save_panel(fig_b, "fig1_panel_b_regime_heatmap")
    plt.close(fig_b)

    # --- Panel d: Baseline headroom ---
    fig_d, ax_d = plt.subplots(figsize=(5.8, 3.8))
    plot_baseline_headroom(ax_d, comp_df, baseline_df)
    ax_d.text(-0.10, 1.02, "d", transform=ax_d.transAxes, fontsize=9,
              fontweight="bold", va="bottom", ha="left")
    save_panel(fig_d, "fig1_panel_d_baseline_headroom")
    plt.close(fig_d)

    print("Saved fig1_panel_b_regime_heatmap.{pdf,png}")
    print("Saved fig1_panel_d_baseline_headroom.{pdf,png}")

if __name__ == "__main__":
    main()
