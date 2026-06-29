from __future__ import annotations

import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image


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
RUNTIME_V4 = ROOT / "agent_system_thinking/runtime_v4"
EVIDENCE = RUNTIME_V4 / "evidence_packs/ct_locked50_v2"
PAPER = ROOT / "agm-paper"
FIG_DIR = PAPER / "figures"
SOURCE_DIR = PAPER / "source_data"
LOCAL_OUT = RUNTIME_V4 / "paper_figures/out"

PALETTE = {
    "cvg": "#5B7FCA",
    "fbp": "#D9544D",
    "copy": "#77D7D1",
    "open": "#B9A7E8",
    "condition": "#88B04B",
    "anti": "#E2A84B",
    "neutral": "#606060",
    "light": "#F4F4F4",
    "mid": "#A8A8A8",
    "dark": "#272727",
    "accent": "#E28E2C",
    "green": "#2E9E44",
    "red": "#B64342",
    "blue_soft": "#DDE6F7",
    "red_soft": "#F6D7D4",
    "teal_soft": "#D9F0EE",
    "violet_soft": "#E8E1F5",
}


def ensure_dirs() -> None:
    for path in (FIG_DIR, SOURCE_DIR, LOCAL_OUT):
        path.mkdir(parents=True, exist_ok=True)


def save_publication(fig: plt.Figure, name: str) -> None:
    for base in (FIG_DIR / name, LOCAL_OUT / name):
        fig.savefig(f"{base}.svg", bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color="black",
    )


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    face: str,
    edge: str = "#555555",
    fontsize: float = 7,
    weight: str = "normal",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.8,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=PALETTE["dark"],
        linespacing=1.15,
    )
    return patch


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=8,
        linewidth=0.8,
        color=PALETTE["neutral"],
    )
    ax.add_patch(arr)


def plot_figure1() -> None:
    fig = plt.figure(figsize=(7.2, 4.55))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.00, 1.08], hspace=0.46, wspace=0.34)

    ax_a = fig.add_subplot(gs[0, :2])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, :])
    for ax in (ax_a, ax_b, ax_c):
        ax.set_axis_off()

    add_panel_label(ax_a, "a", x=-0.02, y=1.02)
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    rounded_box(ax_a, (0.02, 0.58), (0.19, 0.23), "Scientific\ncondition", PALETTE["blue_soft"], weight="bold")
    rounded_box(ax_a, (0.02, 0.20), (0.19, 0.23), "Task prompt\n+ constraints", PALETTE["teal_soft"], weight="bold")
    rounded_box(ax_a, (0.33, 0.34), (0.23, 0.30), "Text/image-conditioned\nfoundation model", "#FFFFFF", weight="bold")
    rounded_box(ax_a, (0.68, 0.34), (0.20, 0.30), "Candidate\noutput", PALETTE["violet_soft"], weight="bold")
    rounded_box(ax_a, (0.74, 0.04), (0.20, 0.18), "Posthoc only:\nreference / metrics", PALETTE["red_soft"], fontsize=6.6)
    ax_a.text(0.70, 0.72, "sealed before evaluation", fontsize=6.5, color=PALETTE["neutral"])
    ax_a.plot([0.65, 0.92], [0.27, 0.27], color=PALETTE["neutral"], linewidth=0.75, linestyle=(0, (2, 2)))
    ax_a.text(0.70, 0.245, "target not visible during generation", fontsize=6.0, color=PALETTE["neutral"])
    arrow(ax_a, (0.22, 0.69), (0.32, 0.52))
    arrow(ax_a, (0.22, 0.32), (0.32, 0.47))
    arrow(ax_a, (0.57, 0.49), (0.67, 0.49))
    arrow(ax_a, (0.78, 0.33), (0.80, 0.23))

    add_panel_label(ax_b, "b", x=-0.08, y=1.02)
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.text(0.02, 0.93, "Controlled variants", fontsize=8, fontweight="bold", ha="left")
    row_labels = ["condition", "prompt family", "backend", "sample split"]
    values = [
        "FBP / domain model",
        "open / guarded",
        "gpt-image-2",
        "sealed locked set",
    ]
    y0 = 0.72
    for i, (lab, val) in enumerate(zip(row_labels, values)):
        y = y0 - i * 0.18
        rounded_box(ax_b, (0.02, y), (0.34, 0.105), lab, PALETTE["light"], fontsize=6.2)
        rounded_box(ax_b, (0.43, y), (0.52, 0.105), val, "#FFFFFF", fontsize=6.2)
        arrow(ax_b, (0.36, y + 0.052), (0.42, y + 0.052))
    ax_b.text(0.02, 0.05, "Interventions are analyzed after\nsealed inference, not tuned on targets.", fontsize=6.2, color=PALETTE["neutral"])

    add_panel_label(ax_c, "c", x=-0.02, y=1.06)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.text(0.015, 0.91, "Diagnostic axes for scientific modeling fidelity", fontsize=8, fontweight="bold")
    ax_c.text(
        0.50,
        0.77,
        "Scientific-looking output is not automatically scientifically faithful output.",
        ha="center",
        fontsize=7.3,
        fontweight="bold",
    )
    axes = [
        ("Condition\nfaithfulness", "condition-output\nRMSE / SSIM", PALETTE["blue_soft"]),
        ("Reference\nfidelity", "posthoc RMSE,\nPSNR, SSIM", PALETTE["red_soft"]),
        ("Prompt\ncontrollability", "variant deltas\nand stability", PALETTE["teal_soft"]),
        ("Enhancement\nand drift", "brightness, smoothing,\nunsupported edits", PALETTE["violet_soft"]),
        ("Target-blind\nreview", "structured multimodal\ninspection", "#F2E6D9"),
    ]
    xs = np.linspace(0.02, 0.82, len(axes))
    for x, (title, subtitle, color) in zip(xs, axes):
        rounded_box(ax_c, (x, 0.36), (0.16, 0.23), title, color, fontsize=6.5, weight="bold")
        ax_c.text(x + 0.08, 0.25, subtitle, ha="center", va="top", fontsize=5.8, color=PALETTE["neutral"])

    save_publication(fig, "figure1_scientific_modeling_framework")
    plt.close(fig)


def read_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    agg = pd.read_csv(EVIDENCE / "aggregate_summary.csv")
    sample = pd.read_csv(EVIDENCE / "sample_metrics_reviews.csv")
    rep = pd.read_csv(EVIDENCE / "representative_cases/representative_cases.csv")
    audit = pd.read_csv(EVIDENCE / "single_metric_audit_by_cell.csv")
    agg.to_csv(SOURCE_DIR / "figure2_aggregate_summary.csv", index=False)
    sample.to_csv(SOURCE_DIR / "figure2_sample_metrics_reviews.csv", index=False)
    rep.to_csv(SOURCE_DIR / "figure2_representative_cases.csv", index=False)
    audit.to_csv(SOURCE_DIR / "figure2_single_metric_audit_by_cell.csv", index=False)
    for name in ("single_metric_audit.json", "single_metric_audit.md"):
        source = EVIDENCE / name
        if source.is_file():
            shutil.copy2(source, SOURCE_DIR / f"figure2_{name}")
    for name in ("pipeline_identity_audit.csv", "pipeline_identity_audit.json", "pipeline_identity_audit.md"):
        source = EVIDENCE / name
        if source.is_file():
            shutil.copy2(source, SOURCE_DIR / f"figure2_{name}")
    for name in ("review_construct_audit.csv", "review_construct_audit.json", "review_construct_audit.md"):
        source = EVIDENCE / name
        if source.is_file():
            shutil.copy2(source, SOURCE_DIR / f"figure2_{name}")
    for name in ("regionwise_audit.csv", "regionwise_audit.json", "regionwise_audit.md"):
        source = EVIDENCE / name
        if source.is_file():
            shutil.copy2(source, SOURCE_DIR / f"figure2_{name}")
    for name in ("distribution_metric_summary.csv", "failure_taxonomy_by_cell.csv"):
        source = EVIDENCE / name
        if source.is_file():
            shutil.copy2(source, SOURCE_DIR / f"figure2_{name}")
    return agg, sample, rep, audit


def cell_label(condition_source: str, prompt_family_id: str) -> str:
    cond = "CvG" if condition_source.startswith("cvg") else "FBP"
    prompt_labels = {
        "ct_anti_enhancement_v1": "anti-enh.",
        "ct_condition_faithful_v1": "condition-faith.",
        "ct_copy_guard_v1": "copy guard",
        "ct_open_modeling_v1": "open modeling",
    }
    prompt = prompt_labels.get(prompt_family_id, prompt_family_id.replace("ct_", "").replace("_v1", "").replace("_", " "))
    return f"{cond}\n{prompt}"


def short_cell_label(condition_source: str, prompt_family_id: str) -> str:
    cond = "CvG" if condition_source.startswith("cvg") else "FBP"
    prompt_labels = {
        "ct_anti_enhancement_v1": "anti",
        "ct_condition_faithful_v1": "faith",
        "ct_copy_guard_v1": "copy",
        "ct_open_modeling_v1": "open",
    }
    return f"{cond}\n{prompt_labels.get(prompt_family_id, prompt_family_id)}"


def cell_color(condition_source: str, prompt_family_id: str, alpha: float = 1.0) -> str:
    if "copy" in prompt_family_id:
        return "#5B7FCA"
    if "open" in prompt_family_id:
        return "#D9544D"
    if "anti" in prompt_family_id:
        return "#E2A84B"
    if "condition_faithful" in prompt_family_id:
        return "#88B04B"
    return "#888888"


def order_aggregate(agg: pd.DataFrame) -> pd.DataFrame:
    order = {
        ("cvg_body_window", "ct_copy_guard_v1"): 0,
        ("cvg_body_window", "ct_anti_enhancement_v1"): 1,
        ("cvg_body_window", "ct_condition_faithful_v1"): 2,
        ("cvg_body_window", "ct_open_modeling_v1"): 3,
        ("fbp_body_window", "ct_copy_guard_v1"): 4,
        ("fbp_body_window", "ct_anti_enhancement_v1"): 5,
        ("fbp_body_window", "ct_condition_faithful_v1"): 6,
        ("fbp_body_window", "ct_open_modeling_v1"): 7,
    }
    out = agg.copy()
    out["order"] = out.apply(lambda r: order[(r["condition_source"], r["prompt_family_id"])], axis=1)
    return out.sort_values("order").reset_index(drop=True)


def load_img(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.asarray(img)


def target_image_for_sample(sample_id: str) -> Path:
    return (
        ROOT
        / "dataset/AAPM16/ctm2d_benchmark_datasets/aapm16_test_18view_cvgdiff_default_v1"
        / "targets/windowed_png_1024/window_3000_500"
        / f"{sample_id}.png"
    )


def plot_matrix_panel(ax: plt.Axes, agg: pd.DataFrame) -> None:
    add_panel_label(ax, "a", x=-0.10, y=1.06)
    prompt_order = ["ct_copy_guard_v1", "ct_anti_enhancement_v1", "ct_condition_faithful_v1", "ct_open_modeling_v1"]
    prompt_labels = ["Copy guard", "Anti-enh.", "Condition-faith.", "Open modeling"]
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax.set_xticklabels(prompt_labels, fontsize=5.7, rotation=24, ha="right")
    ax.set_yticks([1.5, 0.5])
    ax.set_yticklabels(["CvG condition", "FBP condition"], fontsize=6.3)
    ax.tick_params(length=0)
    ax.set_title("Controlled CT matrix", fontsize=7.5, pad=8)
    for _, row in agg.iterrows():
        x = prompt_order.index(row["prompt_family_id"])
        y = 1 if row["condition_source"].startswith("cvg") else 0
        face = cell_color(row["condition_source"], row["prompt_family_id"])
        ax.add_patch(Rectangle((x + 0.05, y + 0.07), 0.90, 0.84, facecolor=face, alpha=0.82, edgecolor="white", linewidth=1.0))
        ax.text(
            x + 0.50,
            y + 0.58,
            f"n={int(row['sample_count'])}",
            ha="center",
            va="center",
            fontsize=6.6,
            color="white",
            fontweight="bold",
        )
        ax.text(
            x + 0.50,
            y + 0.36,
            f"RMSE {row['candidate_mean_rmse']:.1f}\nDrift {row['drift_mean_rmse']:.1f}",
            ha="center",
            va="center",
            fontsize=5.8,
            color="white",
        )
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_scatter_panel(ax: plt.Axes, agg: pd.DataFrame) -> None:
    add_panel_label(ax, "b", x=-0.12, y=1.04)
    for _, row in agg.iterrows():
        marker = "o" if row["condition_source"].startswith("cvg") else "s"
        ax.scatter(
            row["drift_mean_rmse"],
            row["candidate_mean_rmse"],
            s=105,
            color=cell_color(row["condition_source"], row["prompt_family_id"]),
            marker=marker,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
    ax.set_xlabel("Condition drift RMSE")
    ax.set_ylabel("Target RMSE")
    ax.set_title("Drift and reference fidelity split", fontsize=7.5)
    ax.grid(True, color="#E6E6E6", linewidth=0.5)
    ax.set_xlim(0, 29)
    ax.set_ylim(3, 26)
    prompt_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cell_color("cvg_body_window", "ct_copy_guard_v1"), markeredgecolor="black", markersize=5.2, label="copy"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cell_color("cvg_body_window", "ct_anti_enhancement_v1"), markeredgecolor="black", markersize=5.2, label="anti"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cell_color("cvg_body_window", "ct_condition_faithful_v1"), markeredgecolor="black", markersize=5.2, label="faith"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cell_color("cvg_body_window", "ct_open_modeling_v1"), markeredgecolor="black", markersize=5.2, label="open"),
    ]
    condition_handles = [
        Line2D([0], [0], marker="o", color="black", linestyle="none", markerfacecolor="white", markersize=5.0, label="CvG condition"),
        Line2D([0], [0], marker="s", color="black", linestyle="none", markerfacecolor="white", markersize=5.0, label="FBP condition"),
    ]
    leg1 = ax.legend(handles=prompt_handles, loc="upper left", fontsize=5.4, ncol=4, handletextpad=0.3, columnspacing=0.8)
    ax.add_artist(leg1)
    ax.legend(handles=condition_handles, loc="lower right", fontsize=5.4, handletextpad=0.4)


def plot_reference_bars(ax: plt.Axes, agg: pd.DataFrame) -> None:
    add_panel_label(ax, "c", x=-0.10, y=1.04)
    x = np.arange(len(agg))
    width = 0.34
    ax.bar(x - width / 2, agg["condition_mean_rmse"], width, color="#D8D8D8", edgecolor="black", linewidth=0.4, label="condition")
    ax.bar(
        x + width / 2,
        agg["candidate_mean_rmse"],
        width,
        color=[cell_color(r.condition_source, r.prompt_family_id) for r in agg.itertuples()],
        edgecolor="black",
        linewidth=0.4,
        label="generated",
    )
    ax.axhline(float(agg["condition_mean_rmse"].min()), color=PALETTE["neutral"], linestyle=(0, (2, 2)), linewidth=0.8)
    ax.text(3.43, float(agg["condition_mean_rmse"].min()) + 0.4, "domain condition", ha="right", va="bottom", fontsize=5.6, color=PALETTE["neutral"])
    ax.set_xticks(x)
    ax.set_xticklabels([short_cell_label(r.condition_source, r.prompt_family_id) for r in agg.itertuples()], fontsize=5.6)
    ax.set_ylabel("Target RMSE")
    ax.set_title("Reference fidelity after sealing", fontsize=7.5)
    ax.legend(loc="upper left", fontsize=5.8)
    ax.set_ylim(0, max(agg["candidate_mean_rmse"].max(), agg["condition_mean_rmse"].max()) * 1.18)


def plot_delta_panel(ax: plt.Axes, agg: pd.DataFrame) -> None:
    add_panel_label(ax, "d", x=-0.10, y=1.04)
    prompts = ["ct_copy_guard_v1", "ct_anti_enhancement_v1", "ct_condition_faithful_v1", "ct_open_modeling_v1"]
    labels = ["copy", "anti", "faith.", "open"]
    x = np.arange(len(prompts))
    width = 0.34
    for offset, cond, color in [(-width / 2, "cvg_body_window", PALETTE["cvg"]), (width / 2, "fbp_body_window", PALETTE["fbp"])]:
        vals = []
        for prompt in prompts:
            row = agg[(agg["condition_source"] == cond) & (agg["prompt_family_id"] == prompt)].iloc[0]
            vals.append(row["drift_mean_rmse"])
        ax.bar(x + offset, vals, width, color=color, alpha=0.82, edgecolor="black", linewidth=0.35, label="CvG" if cond.startswith("cvg") else "FBP")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_ylabel("Drift RMSE")
    ax.set_title("Prompt family shifts drift", fontsize=7.5)
    ax.legend(fontsize=5.7, loc="upper left")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)


def plot_mismatch_panel(ax: plt.Axes, sample: pd.DataFrame) -> None:
    add_panel_label(ax, "e", x=-0.14, y=1.04)
    group = (
        sample.assign(
            mismatch=(sample["candidate_ssim"] > sample["condition_ssim"])
            & (sample["candidate_rmse"] > sample["condition_rmse"])
        )
        .groupby(["condition_source", "prompt_family_id"], as_index=False)
        .agg(n=("mismatch", "size"), mismatch_count=("mismatch", "sum"))
    )
    group["rate"] = group["mismatch_count"] / group["n"]
    group = order_aggregate(group.rename(columns={"n": "sample_count"}))
    x = np.arange(len(group))
    bars = ax.bar(
        x,
        group["rate"],
        color=[cell_color(r.condition_source, r.prompt_family_id) for r in group.itertuples()],
        edgecolor="black",
        linewidth=0.4,
    )
    for bar, row in zip(bars, group.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025, f"{int(row.mismatch_count)}/{int(row.sample_count)}", ha="center", fontsize=5.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_cell_label(r.condition_source, r.prompt_family_id) for r in group.itertuples()], fontsize=5.6)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Mismatch rate")
    ax.set_title("SSIM improves while RMSE worsens", fontsize=7.5)


def plot_review_panel(ax: plt.Axes, agg: pd.DataFrame) -> None:
    add_panel_label(ax, "f", x=-0.10, y=1.04)
    axes = [
        ("condition", "mean_condition_preservation"),
        ("artifact", "mean_artifact_suppression"),
        ("enh.-safe", "mean_over_enhancement_risk"),
        ("halluc.-safe", "mean_hallucination_risk"),
        ("usable", "mean_scientific_usability"),
    ]
    x = np.arange(len(axes))
    for _, row in agg.iterrows():
        vals = [row[col] for _, col in axes]
        marker = "o" if row["condition_source"].startswith("cvg") else "s"
        linestyle = "-" if row["condition_source"].startswith("cvg") else "--"
        ax.plot(
            x,
            vals,
            marker=marker,
            markersize=3.0,
            linewidth=1.1,
            linestyle=linestyle,
            color=cell_color(row["condition_source"], row["prompt_family_id"]),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in axes], rotation=30, ha="right", fontsize=5.6)
    ax.set_ylim(0, 5.2)
    ax.set_ylabel("Target-blind LLM score")
    ax.set_title("Structured visual review", fontsize=7.5)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    prompt_handles = [
        Line2D([0], [0], color=cell_color("cvg_body_window", "ct_copy_guard_v1"), linewidth=1.2, label="copy"),
        Line2D([0], [0], color=cell_color("cvg_body_window", "ct_anti_enhancement_v1"), linewidth=1.2, label="anti"),
        Line2D([0], [0], color=cell_color("cvg_body_window", "ct_condition_faithful_v1"), linewidth=1.2, label="faith"),
        Line2D([0], [0], color=cell_color("cvg_body_window", "ct_open_modeling_v1"), linewidth=1.2, label="open"),
    ]
    condition_handles = [
        Line2D([0], [0], color="black", linestyle="-", marker="o", markersize=3.0, linewidth=1.0, label="CvG"),
        Line2D([0], [0], color="black", linestyle="--", marker="s", markersize=3.0, linewidth=1.0, label="FBP"),
    ]
    leg1 = ax.legend(handles=prompt_handles, loc="upper center", bbox_to_anchor=(0.50, 1.00), fontsize=5.1, ncol=4, handlelength=1.2, handletextpad=0.3, columnspacing=0.7)
    ax.add_artist(leg1)
    ax.legend(handles=condition_handles, loc="lower right", fontsize=5.1, handlelength=1.4, handletextpad=0.4)


def plot_image_plate(ax: plt.Axes, rep: pd.DataFrame) -> None:
    add_panel_label(ax, "g", x=-0.06, y=1.10)
    row = rep[(rep["condition_source"] == "fbp_body_window") & (rep["prompt_family_id"] == "ct_open_modeling_v1") & (rep["selection_label"] == "ssim_rmse_mismatch")].iloc[0]
    cond = load_img(row["condition_image"])
    cand = load_img(row["candidate_image"])
    target_path = target_image_for_sample(row["sample_id"])
    target = load_img(target_path)

    # Crop the body-centered field to make local differences visible in a compact figure.
    h, w = cond.shape
    crop = (int(0.17 * h), int(0.83 * h), int(0.17 * w), int(0.83 * w))
    imgs = [cond[crop[0] : crop[1], crop[2] : crop[3]], cand[crop[0] : crop[1], crop[2] : crop[3]], target[crop[0] : crop[1], crop[2] : crop[3]]]
    titles = ["FBP condition", "Generated", "Reference"]
    ax.set_axis_off()
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.text(0.08, 1.06, "Representative metric mismatch", fontsize=7.5, fontweight="bold", ha="left", va="bottom")
    for i, (img, title) in enumerate(zip(imgs, titles)):
        left = i / 3 + 0.015
        sub = ax.inset_axes([left, 0.26, 0.30, 0.58])
        sub.imshow(img, cmap="gray", vmin=0, vmax=255)
        sub.set_xticks([])
        sub.set_yticks([])
        for spine in sub.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.5)
        ax.text(
            left + 0.15,
            0.87,
            title,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
        )
    ax.text(
        0.00,
        0.10,
        f"FBP: RMSE {row['condition_rmse']:.1f}, SSIM {row['condition_ssim']:.2f}; "
        f"generated: RMSE {row['candidate_rmse']:.1f}, SSIM {row['candidate_ssim']:.2f}; "
        "reference shown posthoc.",
        transform=ax.transAxes,
        fontsize=5.4,
        color=PALETTE["dark"],
        ha="left",
    )
    ax.text(
        0.00,
        -0.10,
        f"Sample {int(row['index'])}: SSIM gain {row['candidate_ssim'] - row['condition_ssim']:+.3f}; RMSE change {row['candidate_rmse'] - row['condition_rmse']:+.1f}.",
        transform=ax.transAxes,
        fontsize=5.8,
        color=PALETTE["neutral"],
        ha="left",
    )


def plot_single_axis_audit_panel(ax: plt.Axes, audit: pd.DataFrame) -> None:
    add_panel_label(ax, "h", x=-0.06, y=1.05)
    scenarios = [
        ("SSIM only", "ssim_only_misread_count", "#C85D5A"),
        ("Artifact only", "artifact_gain_low_preserve_count", "#D99B3D"),
        ("Preserve only", "preserve_low_artifact_count", "#5D8DCB"),
        ("Usability only", "usable_large_drift_count", "#6AA875"),
        ("Enhancement blind", "low_enhancement_safe_count", "#8B78BF"),
    ]
    total_n = int(audit["n"].sum())
    counts = [int(audit[column].sum()) for _, column, _ in scenarios]
    rates = [count / total_n if total_n else 0.0 for count in counts]
    y = np.arange(len(scenarios))[::-1]
    ax.barh(
        y,
        rates,
        color=[color for _, _, color in scenarios],
        edgecolor="black",
        linewidth=0.35,
        height=0.62,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([label for label, _, _ in scenarios], fontsize=5.9)
    ax.set_xlim(0, max(rates) * 1.20)
    ax.set_xlabel("Fraction of sealed outputs")
    ax.set_title("Single-axis readings miss different failures", fontsize=7.5)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.5)
    for yy, count, rate in zip(y, counts, rates):
        ax.text(rate + max(rates) * 0.025, yy, f"{count}/400", va="center", ha="left", fontsize=5.9)

    callouts = [
        ("FBP/open: 30/50", "ssim_only_misread_count"),
        ("FBP/copy: 42/50", "preserve_low_artifact_count"),
        ("open cells: 100/100", "low_enhancement_safe_count"),
    ]
    text = []
    for label, column in callouts:
        text.append(label)
    ax.text(
        0.98,
        0.08,
        "\n".join(text),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.6,
        color=PALETTE["neutral"],
    )


def plot_figure2() -> None:
    agg, sample, rep, audit = read_data()
    agg = order_aggregate(agg)
    fig = plt.figure(figsize=(7.2, 7.55))
    gs = gridspec.GridSpec(
        4,
        6,
        figure=fig,
        height_ratios=[1.05, 1.05, 1.05, 0.82],
        hspace=0.98,
        wspace=0.82,
    )
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:6])
    ax_c = fig.add_subplot(gs[1, 0:2])
    ax_d = fig.add_subplot(gs[1, 2:4])
    ax_e = fig.add_subplot(gs[1, 4:6])
    ax_f = fig.add_subplot(gs[2, 0:3])
    ax_g = fig.add_subplot(gs[2, 3:6])
    ax_h = fig.add_subplot(gs[3, :])

    plot_matrix_panel(ax_a, agg)
    plot_scatter_panel(ax_b, agg)
    plot_reference_bars(ax_c, agg)
    plot_delta_panel(ax_d, agg)
    plot_mismatch_panel(ax_e, sample)
    plot_review_panel(ax_f, agg)
    plot_image_plate(ax_g, rep)
    plot_single_axis_audit_panel(ax_h, audit)

    fig.text(
        0.02,
        0.012,
        "Locked50 CT evidence: n=50 slices per cell, target-blind generation and review; references used only after sealed inference.",
        fontsize=6.1,
        color=PALETTE["neutral"],
    )
    save_publication(fig, "figure2_ct_locked50_decomposition")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    plot_figure1()
    plot_figure2()
    shutil.copy2(EVIDENCE / "framework_component_report.md", LOCAL_OUT / "framework_component_report.md")
    print(f"Wrote figures to {FIG_DIR}")
    print(f"Wrote source data to {SOURCE_DIR}")


if __name__ == "__main__":
    main()
