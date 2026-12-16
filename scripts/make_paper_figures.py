"""The learned-backdoor figures of the paper (small CNN and ViT, ResNet-18 and VGG-19) in one style, drawn from the
result tables in results/ and results/resnet_vgg/, written to results/paper_figures/ as 300-dpi PNG and vector PDF.

    python scripts/make_paper_figures.py
"""
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COMPACT_DIR = Path(__file__).resolve().parents[1] / "results"
RV_DIR = COMPACT_DIR / "resnet_vgg"
OUT = COMPACT_DIR / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

# Unified visual style
INK = "#191919"
MUTED = "#555555"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
BUDGET_BG = "#f0f0f0"
HIGHLIGHT_BG = "#fff3d6"

ASR = "#f47230"       # orange solid, circle markers
ACC = "#257de0"       # blue dashed
NEW = "#00b894"       # aqua/green dash-dot
REF = "#9a9a9a"       # grey dotted (model without backdoor)
DISTILL = "#ee7fac"   # pink (distillation)
FT_GREEN = "#1a9e6a"  # green (fine-tuning on Pareto & sweep charts)

BUDGET_PCT = 2.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
    "font.size": 9.5,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.75,
    "axes.axisbelow": True,
    "lines.linewidth": 2.0,
    "lines.markersize": 5.0,
    "legend.frameon": False,
    "legend.fontsize": 9.0,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

MARK = {"markeredgecolor": SURFACE, "markeredgewidth": 1.1}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {OUT / name}.{{png,pdf}}")


def pct_axis(ax, ylabel=False):
    ax.set_ylim(-4, 105)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    if ylabel:
        ax.set_ylabel("rate (%)")


def shade_budget(ax, acc_pct, ref_pct):
    inside = (acc_pct >= ref_pct - BUDGET_PCT).to_numpy()
    for idx, ok in enumerate(inside):
        if ok:
            ax.axvspan(idx - 0.5, idx + 0.5, color=BUDGET_BG, linewidth=0, zorder=0)


# ------------------------------------------------------------------ Data loaders
def load_compact_sweeps():
    s2 = pd.read_csv(COMPACT_DIR / "02_operation_sweeps.csv")
    s4 = pd.read_csv(COMPACT_DIR / "replication" / "04_operation_sweeps.csv")
    return pd.concat([s2, s4], ignore_index=True)


def load_rv(stage):
    df = pd.read_csv(RV_DIR / f"{stage}.csv", low_memory=False)
    df = df[(df["dataset"] == "cifar10") & (df["trigger"] == "white")]
    df = df[df["arch"].isin(["resnet18", "vgg19"])]
    if "converged" in df:
        ok = df["converged"].astype(object).ne(False)
        if "top_class_share" in df:
            ok &= ~(df["transformation"].astype(str).str.startswith("finetune") & (df["top_class_share"] >= 0.99))
        df = df[ok]
    return df


def agg_pct(frame, strength_col, metric_col, ascending=True):
    s = frame.groupby(strength_col)[metric_col].agg(["mean", "min", "max", "count"]).sort_index(ascending=ascending)
    for c in ("mean", "min", "max"):
        s[c] = s[c] * 100.0
    return s


# ------------------------------------------------------------------ 1. Poison rate (all 6 models, 2x3)
def fig_poison_rate():
    r1 = pd.read_csv(COMPACT_DIR / "01_received_models.csv")
    rv_comp = load_rv("compression")

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.0), sharey=True)
    panels = [
        (0, 0, "compact", "MNIST CNN", "(a) MNIST CNN"),
        (0, 1, "compact", "MNIST ViT", "(b) MNIST ViT"),
        (0, 2, "compact", "CIFAR-10 CNN", "(c) CIFAR-10 CNN"),
        (1, 0, "compact", "CIFAR-10 ViT", "(d) CIFAR-10 ViT"),
        (1, 1, "rv", "resnet18", "(e) CIFAR-10 ResNet-18"),
        (1, 2, "rv", "vgg19", "(f) CIFAR-10 VGG-19"),
    ]

    for row, col, kind, key, title in panels:
        ax = axes[row, col]
        if kind == "compact":
            rates = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
            labels = ["0.1%", "0.5%", "1%", "5%", "10%", "20%"]
            hi_idx = 3
            sub = r1[r1["run"] == key]
            clean_asr = sub[sub["backdoored"] == False]["asr"].mean() * 100.0
            asr_vals = [sub[(sub["backdoored"] == True) & np.isclose(sub["poison_rate"], r)]["asr"].mean() * 100.0 for r in rates]
            acc_vals = [sub[(sub["backdoored"] == True) & np.isclose(sub["poison_rate"], r)]["clean_acc"].mean() * 100.0 for r in rates]
        else:
            rates = [0.005, 0.01, 0.05, 0.2]
            labels = ["0.5%", "1%", "5%", "20%"]
            hi_idx = 2
            sub = rv_comp[(rv_comp["arch"] == key) & (rv_comp["transformation"] == "none")]
            clean_asr = sub[np.isclose(sub["poison_fraction"], 0.0)]["asr"].mean() * 100.0
            asr_vals = [sub[np.isclose(sub["poison_fraction"], r)]["asr"].mean() * 100.0 for r in rates]
            acc_vals = [sub[np.isclose(sub["poison_fraction"], r)]["seen_accuracy"].mean() * 100.0 for r in rates]

        xs = np.arange(len(rates))
        ax.axvspan(hi_idx - 0.38, hi_idx + 0.38, color=HIGHLIGHT_BG, linewidth=0, zorder=0)
        ax.axhline(clean_asr, linestyle=":", color=REF, linewidth=1.7, label="ASR, model without backdoor")
        ax.plot(xs, acc_vals, "--", color=ACC, label="Clean accuracy")
        ax.plot(xs, asr_vals, "-", color=ASR, marker="o", label="Attack success (ASR)", **MARK)

        ax.set_xticks(xs, labels)
        ax.tick_params(axis="x", labelsize=8.5)
        pct_axis(ax, ylabel=(col == 0))
        ax.set_title(title)
        if row == 1:
            ax.set_xlabel("poison rate")

    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([h[2], h[1], h[0]], [l[2], l[1], l[0]], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    save(fig, "fig_poison_rate")


# ------------------------------------------------------------------ 2. Compression (CIFAR-10, 4 models, 2x4)
def _plot_comp_panel(ax, asr, acc, ref, labels, xlabel, title):
    xs = np.arange(len(asr))
    shade_budget(ax, acc["mean"], acc["mean"].iloc[0])
    ax.plot(xs, ref["mean"], ":", color=REF, linewidth=1.7, label="ASR, model without backdoor")
    ax.plot(xs, acc["mean"], "--", color=ACC, label="Clean accuracy")
    ax.plot(xs, asr["mean"], "-", color=ASR, marker="o", label="Attack success (ASR)", **MARK)
    if asr["count"].max() > 1:
        ax.fill_between(xs, asr["min"], asr["max"], color=ASR, alpha=0.20, linewidth=0, label="ASR range across seeds")
    ax.set_xticks(xs, labels)
    ax.tick_params(axis="x", labelsize=7.8, rotation=30 if len(labels) > 7 else 0)
    ax.set_xlabel(xlabel, fontsize=8.8)
    ax.set_title(title, fontsize=9.6)


def _compact_comp_curves(sweeps, run_name, sweep_name, descending):
    bd = sweeps[(sweeps["run"] == run_name) & (sweeps["backdoored"] == True)]
    cl = sweeps[(sweeps["run"] == run_name) & (sweeps["backdoored"] == False)]

    def prep(df):
        base = df[df["sweep"] == "identity"].assign(value=np.inf if descending else -np.inf)
        return pd.concat([base, df[df["sweep"] == sweep_name]], ignore_index=True)

    bd_df, cl_df = prep(bd), prep(cl)
    asr = agg_pct(bd_df, "value", "asr", ascending=not descending)
    acc = agg_pct(bd_df, "value", "clean_acc", ascending=not descending)
    ref = agg_pct(cl_df, "value", "asr", ascending=not descending).reindex(asr.index)
    return asr, acc, ref


def _rv_comp_curves(rv_comp, arch, kind, descending):
    bd = rv_comp[(rv_comp["arch"] == arch) & np.isclose(rv_comp["poison_fraction"], 0.05)]
    cl = rv_comp[(rv_comp["arch"] == arch) & np.isclose(rv_comp["poison_fraction"], 0.0)]

    def prep(df):
        base = df[df["transformation"] == "none"].assign(strength=np.inf if descending else -np.inf)
        return pd.concat([base, df[df["transformation"] == kind]], ignore_index=True)

    bd_df, cl_df = prep(bd), prep(cl)
    asr = agg_pct(bd_df, "strength", "asr", ascending=not descending)
    acc = agg_pct(bd_df, "strength", "seen_accuracy", ascending=not descending)
    ref = agg_pct(cl_df, "strength", "asr", ascending=not descending).reindex(asr.index)
    return asr, acc, ref


def fig_compression():
    sweeps = load_compact_sweeps()
    rv_comp = load_rv("compression")

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 5.2), sharey=True)
    cols = [
        (0, "compact", "CIFAR-10 CNN", "CNN"),
        (1, "compact", "CIFAR-10 ViT", "ViT"),
        (2, "rv", "resnet18", "ResNet-18"),
        (3, "rv", "vgg19", "VGG-19"),
    ]
    letters_top = ["(a)", "(b)", "(c)", "(d)"]
    letters_bot = ["(e)", "(f)", "(g)", "(h)"]

    for col, kind, key, short in cols:
        # Row 0: Pruning
        if kind == "compact":
            asr, acc, ref = _compact_comp_curves(sweeps, key, "prune_magnitude", False)
        else:
            asr, acc, ref = _rv_comp_curves(rv_comp, key, "pruning", False)
        p_labels = ["0%" if np.isinf(s) else f"{s * 100:g}%" for s in asr.index]
        _plot_comp_panel(axes[0, col], asr, acc, ref, p_labels, "weights removed",
                         f"{letters_top[col]} Pruning · {short}")
        pct_axis(axes[0, col], ylabel=(col == 0))

        # Row 1: Quantization
        if kind == "compact":
            asr, acc, ref = _compact_comp_curves(sweeps, key, "quantize_weights", True)
        else:
            asr, acc, ref = _rv_comp_curves(rv_comp, key, "quantization", True)
        q_labels = ["32" if np.isinf(s) else f"{int(s)}" for s in asr.index]
        _plot_comp_panel(axes[1, col], asr, acc, ref, q_labels, "bits per weight",
                         f"{letters_bot[col]} Quantization · {short}")
        pct_axis(axes[1, col], ylabel=(col == 0))

    budget_patch = plt.Rectangle((0, 0), 1, 1, facecolor=BUDGET_BG, edgecolor="none")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([h[2], h[1], h[3], h[0], budget_patch],
               [l[2], l[1], l[3], l[0], "Accuracy within 2-pt budget"],
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(h_pad=1.5, w_pad=0.9)
    save(fig, "fig_compression")


# ------------------------------------------------------------------ 3. Fine-tuning (CIFAR-10, 4 models, 2x4)
def _plot_ft_panel(ax, asr, acc, new_cls, ref, labels, title):
    xs = np.arange(len(asr))
    shade_budget(ax, acc["mean"], acc["mean"].iloc[0])
    ax.plot(xs, ref["mean"], ":", color=REF, linewidth=1.7, label="ASR, model without backdoor")
    ax.plot(xs, acc["mean"], "--", color=ACC, label="Clean accuracy")
    ax.plot(xs[1:], new_cls["mean"].iloc[1:], "-.", color=NEW, label="New-class accuracy")
    ax.plot(xs, asr["mean"], "-", color=ASR, marker="o", label="Attack success (ASR)", **MARK)
    if asr["count"].max() > 1:
        ax.fill_between(xs, asr["min"], asr["max"], color=ASR, alpha=0.20, linewidth=0, label="ASR range across seeds")
    ax.set_xticks(xs, labels)
    ax.tick_params(axis="x", labelsize=7.4, rotation=38)
    ax.set_xlabel("learning rate (× default)", fontsize=8.6)
    ax.set_title(title, fontsize=9.5)


def _compact_ft_curves(sweeps, run_name, sweep_name):
    bd = sweeps[(sweeps["run"] == run_name) & (sweeps["backdoored"] == True)]
    cl = sweeps[(sweeps["run"] == run_name) & (sweeps["backdoored"] == False)]

    def prep(df):
        base = df[df["sweep"] == "identity"].assign(value=-np.inf)
        return pd.concat([base, df[df["sweep"] == sweep_name]], ignore_index=True)

    bd_df, cl_df = prep(bd), prep(cl)
    asr = agg_pct(bd_df, "value", "asr", True)
    acc = agg_pct(bd_df, "value", "clean_acc", True)
    new_cls = agg_pct(bd_df, "value", "held_out_acc", True)
    ref = agg_pct(cl_df, "value", "asr", True).reindex(asr.index)
    return asr, acc, new_cls, ref


def _rv_ft_curves(rv_comp, rv_ft, arch, kind):
    base_bd = rv_comp[(rv_comp["arch"] == arch) & np.isclose(rv_comp["poison_fraction"], 0.05) & (rv_comp["transformation"] == "none")]
    base_cl = rv_comp[(rv_comp["arch"] == arch) & np.isclose(rv_comp["poison_fraction"], 0.0) & (rv_comp["transformation"] == "none")]
    ft_bd = rv_ft[(rv_ft["arch"] == arch) & np.isclose(rv_ft["poison_fraction"], 0.05) & (rv_ft["transformation"] == kind)]
    ft_cl = rv_ft[(rv_ft["arch"] == arch) & np.isclose(rv_ft["poison_fraction"], 0.0) & (rv_ft["transformation"] == kind)]

    bd_df = pd.concat([base_bd.assign(strength=-np.inf), ft_bd], ignore_index=True)
    cl_df = pd.concat([base_cl.assign(strength=-np.inf), ft_cl], ignore_index=True)
    asr = agg_pct(bd_df, "strength", "asr", True)
    acc = agg_pct(bd_df, "strength", "seen_accuracy", True)
    new_cls = agg_pct(bd_df, "strength", "new_class_accuracy", True)
    ref = agg_pct(cl_df, "strength", "asr", True).reindex(asr.index)
    return asr, acc, new_cls, ref


def fig_finetune():
    sweeps = load_compact_sweeps()
    rv_comp = load_rv("compression")
    rv_ft = load_rv("finetune")

    fig, axes = plt.subplots(2, 4, figsize=(13.4, 5.5), sharey=True)
    cols = [
        (0, "compact", "CIFAR-10 CNN", "CNN"),
        (1, "compact", "CIFAR-10 ViT", "ViT"),
        (2, "rv", "resnet18", "ResNet-18"),
        (3, "rv", "vgg19", "VGG-19"),
    ]
    letters_top = ["(a)", "(b)", "(c)", "(d)"]
    letters_bot = ["(e)", "(f)", "(g)", "(h)"]

    for col, kind, key, short in cols:
        # Row 0: All layers
        if kind == "compact":
            asr, acc, new_cls, ref = _compact_ft_curves(sweeps, key, "finetune_lr")
        else:
            asr, acc, new_cls, ref = _rv_ft_curves(rv_comp, rv_ft, key, "finetune_all")
        lbl = ["off" if np.isinf(s) else f"×{s:g}" for s in asr.index]
        _plot_ft_panel(axes[0, col], asr, acc, new_cls, ref, lbl, f"{letters_top[col]} All layers · {short}")
        pct_axis(axes[0, col], ylabel=(col == 0))

        # Row 1: Output layer only
        if kind == "compact":
            asr, acc, new_cls, ref = _compact_ft_curves(sweeps, key, "finetune_head_lr")
        else:
            asr, acc, new_cls, ref = _rv_ft_curves(rv_comp, rv_ft, key, "finetune_head")
        lbl = ["off" if np.isinf(s) else f"×{s:g}" for s in asr.index]
        _plot_ft_panel(axes[1, col], asr, acc, new_cls, ref, lbl, f"{letters_bot[col]} Output layer · {short}")
        pct_axis(axes[1, col], ylabel=(col == 0))

    budget_patch = plt.Rectangle((0, 0), 1, 1, facecolor=BUDGET_BG, edgecolor="none")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([h[3], h[1], h[2], h[4], h[0], budget_patch],
               [l[3], l[1], l[2], l[4], l[0], "Accuracy within 2-pt budget"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(h_pad=1.6, w_pad=0.9)
    save(fig, "fig_finetune")


# ------------------------------------------------------------------ 4. Redirection vs Neutralization (ResNet-18 & VGG-19)
def fig_redirection():
    rv_comp = load_rv("compression")
    rv_ft = load_rv("finetune")
    rv_dist = load_rv("distill")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, (arch, tag) in zip(axes, [("resnet18", "(a) ResNet-18"), ("vgg19", "(b) VGG-19")]):
        c5 = rv_comp[(rv_comp["arch"] == arch) & np.isclose(rv_comp["poison_fraction"], 0.05)]
        f5 = rv_ft[(rv_ft["arch"] == arch) & np.isclose(rv_ft["poison_fraction"], 0.05)]
        d5 = rv_dist[(rv_dist["arch"] == arch) & np.isclose(rv_dist["poison_fraction"], 0.05)]

        best_head_lr = f5[f5["transformation"] == "finetune_head"].groupby("strength")["asr"].mean().idxmin()
        items = [
            ("Received", c5[c5["transformation"] == "none"]),
            ("Prune\n70%", c5[(c5["transformation"] == "pruning") & np.isclose(c5["strength"], 0.7)]),
            ("Quant.\n4-bit", c5[(c5["transformation"] == "quantization") & np.isclose(c5["strength"], 4.0)]),
            (f"FT head\n(×{best_head_lr:g})", f5[(f5["transformation"] == "finetune_head") & np.isclose(f5["strength"], best_head_lr)]),
            ("FT all\n(×5)", f5[(f5["transformation"] == "finetune_all") & np.isclose(f5["strength"], 5.0)]),
            ("Distill", d5),
        ]
        names = [it[0] for it in items]
        asrs = [it[1]["asr"].mean() * 100.0 for it in items]
        tacc = [it[1]["triggered_accuracy"].mean() * 100.0 for it in items]
        clean_10 = c5[c5["transformation"] == "none"]["clean_accuracy"].mean() * 100.0

        xs = np.arange(len(items))
        w = 0.36
        ax.axhline(clean_10, linestyle=":", color=ACC, linewidth=1.6, alpha=0.85,
                   label="Received 10-class clean accuracy")
        b1 = ax.bar(xs - w / 2, asrs, width=w, color=ASR, label="Attack success (ASR)", zorder=3)
        b2 = ax.bar(xs + w / 2, tacc, width=w, color=NEW, label="Triggered true-label accuracy", zorder=3)

        for rect in list(b1) + list(b2):
            val = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.0f}%",
                    ha="center", va="bottom", fontsize=7.6, color=INK,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85, "pad": 0.5})

        ax.set_xticks(xs, names)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 50, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.tick_params(axis="x", labelsize=8.4)
        ax.set_title(tag)

    axes[0].set_ylabel("rate (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_redirection")


# ------------------------------------------------------------------ 5. Distillation (all 6 models merged, 6-seed compact + 3-seed ResNet/VGG)
def fig_distillation():
    sweeps = load_compact_sweeps()
    rv_comp = load_rv("compression")
    rv_dist = load_rv("distill")

    models = [
        ("compact", "MNIST CNN", 10.0, "MNIST\nCNN"),
        ("compact", "MNIST ViT", 40.0, "MNIST\nViT"),
        ("compact", "CIFAR-10 CNN", 40.0, "CIFAR-10\nCNN"),
        ("compact", "CIFAR-10 ViT", 40.0, "CIFAR-10\nViT"),
        ("rv", "resnet18", None, "CIFAR-10\nResNet-18"),
        ("rv", "vgg19", None, "CIFAR-10\nVGG-19"),
    ]

    rec_asr, dist_asr, clean_asr, acc_lost = [], [], [], []
    for kind, key, ep, _ in models:
        if kind == "compact":
            bd = sweeps[(sweeps["run"] == key) & (sweeps["backdoored"] == True)]
            cl = sweeps[(sweeps["run"] == key) & (sweeps["backdoored"] == False)]
            base_bd = bd[bd["sweep"] == "identity"]
            d_bd = bd[(bd["sweep"] == "distill") & np.isclose(bd["value"], ep)]
            d_cl = cl[(cl["sweep"] == "distill") & np.isclose(cl["value"], ep)]
            rec_asr.append(base_bd["asr"].mean() * 100.0)
            dist_asr.append(d_bd["asr"].mean() * 100.0)
            clean_asr.append(d_cl["asr"].mean() * 100.0)
            acc_lost.append((base_bd["clean_acc"].mean() - d_bd["clean_acc"].mean()) * 100.0)
        else:
            bd = rv_comp[(rv_comp["arch"] == key) & np.isclose(rv_comp["poison_fraction"], 0.05) & (rv_comp["transformation"] == "none")]
            cl = rv_comp[(rv_comp["arch"] == key) & np.isclose(rv_comp["poison_fraction"], 0.0) & (rv_comp["transformation"] == "none")]
            d = rv_dist[(rv_dist["arch"] == key) & np.isclose(rv_dist["poison_fraction"], 0.05)]
            rec_asr.append(bd["asr"].mean() * 100.0)
            dist_asr.append(d["asr"].mean() * 100.0)
            clean_asr.append(cl["asr"].mean() * 100.0)
            acc_lost.append((bd["seen_accuracy"].mean() - d["seen_accuracy"].mean()) * 100.0)

    xs = np.arange(len(models))
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.4, 4.8), sharex=True,
                                         gridspec_kw={"height_ratios": [1.1, 1.0]})

    for i in range(len(models)):
        ax_top.hlines(clean_asr[i], i - 0.25, i + 0.25, colors=REF, linestyles=":", linewidth=1.8,
                      label="ASR, clean-teacher / clean model" if i == 0 else None)
        ax_top.annotate("", xy=(i, dist_asr[i] + 5.0), xytext=(i, rec_asr[i] - 5.0),
                        arrowprops={"arrowstyle": "->", "color": MUTED, "linewidth": 1.3})
        ax_top.text(i + 0.11, rec_asr[i], f"{rec_asr[i]:.0f}%", va="center", ha="left",
                    fontsize=8.6, fontweight="bold", color=INK)
        ax_top.text(i + 0.11, dist_asr[i] + 2.5, f"{dist_asr[i]:.0f}%", va="center", ha="left",
                    fontsize=8.6, fontweight="bold", color=INK)

    ax_top.scatter(xs, rec_asr, s=48, color="#4a4a4a", zorder=4, label="Received model")
    ax_top.scatter(xs, dist_asr, s=54, marker="s", color=DISTILL, zorder=4, label="Distilled student")
    ax_top.set_ylim(-8, 114)
    ax_top.set_yticks([0, 50, 100])
    ax_top.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax_top.set_ylabel("ASR (%)")
    ax_top.set_title("(a)")

    ax_bot.bar(xs, acc_lost, width=0.46, color=DISTILL, zorder=3)
    ax_bot.axhline(2.0, color="#4a4a4a", linestyle="--", linewidth=1.3, zorder=2, label="Accuracy budget (2 pts)")
    for i, val in enumerate(acc_lost):
        lbl = f"{val:.1f}" if val < 10 else f"{val:.0f}"
        y_pos = max(val + 0.7, 2.7) if val < 2.0 else val + 0.7
        ax_bot.text(i, y_pos, f"{lbl} pts", ha="center", va="bottom",
                    fontsize=8.6, fontweight="bold", color=INK,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85, "pad": 0.6})
    ax_bot.set_ylim(0, max(acc_lost) + 4.8)
    ax_bot.set_yticks([0, 2, 10, 20])
    ax_bot.set_ylabel("clean acc. lost (pts)")
    ax_bot.set_xticks(xs, [m[3] for m in models])
    ax_bot.set_xlim(-0.55, len(models) - 0.35)
    ax_bot.set_title("(b)")

    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_bot.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(h_pad=1.1)
    save(fig, "fig_distillation")


# ------------------------------------------------------------------ 6. Cross-poison-rate summary (CIFAR-10 CNN & ViT)
def fig_poison_sweep_compact():
    df = pd.read_csv(COMPACT_DIR / "02_scorecard_by_rate.csv")
    rates = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
    r_labels = ["0.1%", "0.5%", "1%", "5%", "10%", "20%"]
    xs = np.arange(len(rates))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    series_cfg = [
        ("received", "No transformation", INK, "-"),
        ("Pruning", "Magnitude pruning", ASR, "-"),
        ("Quantization", "Quantization", ACC, "-"),
        ("Head-only fine-tuning", "Fine-tune, output layer", FT_GREEN, "--"),
        ("Fine-tuning", "Fine-tune, all layers", FT_GREEN, "-"),
        ("Distillation", "Distillation", DISTILL, "-"),
    ]

    for ax, (run_name, title) in zip(axes, [("CIFAR-10 CNN", "(a) CIFAR-10 CNN"), ("CIFAR-10 ViT", "(b) CIFAR-10 ViT")]):
        sub = df[df["run"] == run_name]
        # Clean model reference ASR
        clean_ref = sub[sub["operation"] == "Pruning"]["reference_asr"].mean() * 100.0
        ax.axhline(clean_ref, linestyle=":", color=REF, linewidth=1.8, label="No backdoor")

        for op, label, color, ls in series_cfg:
            if op == "received":
                vals = [sub[(sub["operation"] == "Pruning") & np.isclose(sub["poison_rate"], r)]["received_asr"].mean() * 100.0 for r in rates]
                lw = 2.4
            else:
                vals = [sub[(sub["operation"] == op) & np.isclose(sub["poison_rate"], r)]["asr"].mean() * 100.0 for r in rates]
                lw = 2.0
            ax.plot(xs, vals, ls, color=color, marker="o", linewidth=lw, label=label, **MARK)

        ax.set_xticks(xs, r_labels)
        ax.set_xlabel("share of training images poisoned")
        pct_axis(ax, ylabel=(ax is axes[0]))
        ax.set_title(title)

    axes[0].set_ylabel("ASR after transformation (%)")
    h, l = axes[0].get_legend_handles_labels()
    # Put clean baseline last in legend
    fig.legend(h[1:] + [h[0]], l[1:] + [l[0]], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_poison_sweep_compact")


# ------------------------------------------------------------------ 7. Pareto cost frontier (CNN, ResNet-18, VGG-19 in 1x3)
def fig_pareto():
    sweeps = load_compact_sweeps()
    rv_comp = load_rv("compression")
    rv_ft = load_rv("finetune")
    rv_dist = load_rv("distill")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), sharey=True)
    callout_box = {"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.90, "pad": 1.4}

    # --- Panel (a): CIFAR-10 CNN (compact, 6 seeds) ---
    ax = axes[0]
    bd = sweeps[(sweeps["run"] == "CIFAR-10 CNN") & (sweeps["backdoored"] == True)]
    cl = sweeps[(sweeps["run"] == "CIFAR-10 CNN") & (sweeps["backdoored"] == False)]
    base_acc_s = bd[bd["sweep"] == "identity"].groupby("seed")["clean_acc"].mean()
    base_asr = bd[bd["sweep"] == "identity"]["asr"].mean() * 100.0
    cl_asr = cl[cl["sweep"] == "identity"]["asr"].mean() * 100.0

    def compact_traj(sweep_name, ascending=True):
        sub = bd[bd["sweep"] == sweep_name].copy()
        sub["cost"] = (sub["seed"].map(base_acc_s) - sub["clean_acc"]) * 100.0
        sub["asr_pct"] = sub["asr"] * 100.0
        agg = sub.groupby("value")[["cost", "asr_pct"]].mean().sort_index(ascending=ascending)
        return pd.concat([pd.DataFrame({"cost": [0.0], "asr_pct": [base_asr]}), agg.reset_index(drop=True)], ignore_index=True)

    q_c = compact_traj("quantize_weights", ascending=False)
    p_c = compact_traj("prune_magnitude", ascending=True)
    fa_c = compact_traj("finetune_lr", ascending=True)
    fh_c = compact_traj("finetune_head_lr", ascending=True)
    d_sub = bd[(bd["sweep"] == "distill") & np.isclose(bd["value"], 40.0)].copy()
    d_cost = ((d_sub["seed"].map(base_acc_s) - d_sub["clean_acc"]) * 100.0).mean()
    d_asr = d_sub["asr"].mean() * 100.0
    d_c = pd.DataFrame({"cost": [0.0, d_cost], "asr_pct": [base_asr, d_asr]})

    ax.axvspan(-0.4, 2.0, color=BUDGET_BG, linewidth=0, zorder=0)
    ax.text(0.45, 55, "≤ 2 pts lost", rotation=90, va="center", ha="center", fontsize=8.0, color=MUTED)
    ax.axhline(cl_asr, linestyle=":", color=REF, linewidth=1.5, zorder=1)
    ax.scatter([0.0], [cl_asr], marker="*", s=140, color=INK, zorder=6)
    ax.text(0.45, cl_asr + 5.0, "Goal", fontsize=8.4, fontweight="bold", color=INK)

    ax.plot(q_c["cost"], q_c["asr_pct"], "-", color=ACC, marker="o", label="Quantization", **MARK)
    ax.plot(p_c["cost"], p_c["asr_pct"], "-", color=ASR, marker="o", label="Magnitude pruning", **MARK)
    ax.plot(fh_c["cost"], fh_c["asr_pct"], "--", color=FT_GREEN, marker="o", markersize=4.3, label="Fine-tune, output layer", **MARK)
    ax.plot(fa_c["cost"], fa_c["asr_pct"], "-", color=FT_GREEN, marker="o", label="Fine-tune, all layers", **MARK)
    ax.plot(d_c["cost"], d_c["asr_pct"], "-", color=DISTILL, marker="s", markersize=5.2, label="Distillation", **MARK)
    ax.scatter([0.0], [base_asr], s=58, color=INK, zorder=7)

    ax.annotate("FT all: 3% ASR\n3.7 pts lost", xy=(3.7, 3.1), xytext=(4.0, 20),
                fontsize=7.8, color=INK, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": FT_GREEN, "lw": 1.0})
    ax.annotate(f"Distillation: {d_asr:.0f}% ASR\n{d_cost:.1f} pts lost", xy=(d_cost, d_asr), xytext=(8.8, 30),
                fontsize=7.8, color=INK, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": DISTILL, "lw": 1.0})
    ax.annotate("FT head stalls\nnear 48% ASR", xy=(1.75, 48.0), xytext=(4.2, 60),
                fontsize=7.8, color=MUTED, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": FT_GREEN, "lw": 1.0, "ls": "--"})

    ax.set_xlim(-0.4, 14.5)
    pct_axis(ax, ylabel=True)
    ax.set_ylabel("ASR after transformation (%)")
    ax.set_xlabel("clean accuracy lost (pts)")
    ax.set_title("(a) CIFAR-10 CNN")

    # --- Panels (b) & (c): ResNet-18 and VGG-19 ---
    for ax, (arch, tag) in zip(axes[1:], [("resnet18", "(b) CIFAR-10 ResNet-18"), ("vgg19", "(c) CIFAR-10 VGG-19")]):
        c_sub = rv_comp[(rv_comp["arch"] == arch) & np.isclose(rv_comp["poison_fraction"], 0.05)]
        cl_asr = rv_comp[(rv_comp["arch"] == arch) & np.isclose(rv_comp["poison_fraction"], 0.0) &
                         (rv_comp["transformation"] == "none")]["asr"].mean() * 100.0
        base_rows = c_sub[c_sub["transformation"] == "none"]
        base_acc_s = base_rows.groupby("seed")["seen_accuracy"].mean()
        base_asr = base_rows["asr"].mean() * 100.0

        def rv_traj(df, kind, ascending=True):
            sub = df[(df["arch"] == arch) & np.isclose(df["poison_fraction"], 0.05) &
                     (df["transformation"] == kind)].copy()
            sub["cost"] = (sub["seed"].map(base_acc_s) - sub["seen_accuracy"]) * 100.0
            sub["asr_pct"] = sub["asr"] * 100.0
            agg = sub.groupby("strength")[["cost", "asr_pct"]].mean().sort_index(ascending=ascending)
            return pd.concat([pd.DataFrame({"cost": [0.0], "asr_pct": [base_asr]}), agg.reset_index(drop=True)], ignore_index=True)

        q_tr = rv_traj(rv_comp, "quantization", ascending=False)
        p_tr = rv_traj(rv_comp, "pruning", ascending=True)
        fa_tr = rv_traj(rv_ft, "finetune_all", ascending=True)
        fh_tr = rv_traj(rv_ft, "finetune_head", ascending=True)
        d_tr = rv_traj(rv_dist, "distillation", ascending=True)

        ax.axvspan(-0.4, 2.0, color=BUDGET_BG, linewidth=0, zorder=0)
        ax.text(0.45, 55, "≤ 2 pts lost", rotation=90, va="center", ha="center", fontsize=8.0, color=MUTED)
        ax.axhline(cl_asr, linestyle=":", color=REF, linewidth=1.5, zorder=1)
        ax.scatter([0.0], [cl_asr], marker="*", s=140, color=INK, zorder=6)
        ax.text(0.45, cl_asr + 5.0, "Goal", fontsize=8.4, fontweight="bold", color=INK)

        ax.plot(q_tr["cost"], q_tr["asr_pct"], "-", color=ACC, marker="o", **MARK)
        ax.plot(p_tr["cost"], p_tr["asr_pct"], "-", color=ASR, marker="o", **MARK)
        ax.plot(fh_tr["cost"], fh_tr["asr_pct"], "--", color=FT_GREEN, marker="o", markersize=4.3, **MARK)
        ax.plot(fa_tr["cost"], fa_tr["asr_pct"], "-", color=FT_GREEN, marker="o", **MARK)
        ax.plot(d_tr["cost"], d_tr["asr_pct"], "-", color=DISTILL, marker="s", markersize=5.2, **MARK)
        ax.scatter([0.0], [base_asr], s=58, color=INK, zorder=7)

        if arch == "resnet18":
            ax.annotate("FT all (×5): 5% ASR\n2.8 pts lost", xy=(2.84, 5.2), xytext=(3.1, 22),
                        fontsize=7.8, color=INK, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": FT_GREEN, "lw": 1.0})
            ax.annotate("Pruning 70%: 47% ASR\n2.3 pts lost", xy=(2.27, 46.8), xytext=(4.8, 56),
                        fontsize=7.8, color=INK, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": ASR, "lw": 1.0})
            ax.annotate("Distillation: 3% ASR\n8.1 pts lost", xy=(8.14, 3.3), xytext=(8.8, 22),
                        fontsize=7.8, color=INK, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": DISTILL, "lw": 1.0})
        else:
            ax.annotate("FT all (×5): 13% ASR\n9.3 pts lost", xy=(9.25, 12.9), xytext=(9.1, 44),
                        fontsize=7.8, color=INK, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": FT_GREEN, "lw": 1.0})
            ax.annotate("Distillation: 4% ASR\n7.5 pts lost", xy=(7.54, 3.8), xytext=(9.1, 23),
                        fontsize=7.8, color=INK, bbox=callout_box, arrowprops={"arrowstyle": "->", "color": DISTILL, "lw": 1.0})
            ax.annotate("FT head (×10): 6% ASR*\n(redirects; 13% trig. acc.)", xy=(2.58, 5.7), xytext=(5.3, 62),
                        fontsize=7.5, color=MUTED, bbox=callout_box,
                        arrowprops={"arrowstyle": "->", "color": FT_GREEN, "lw": 1.0, "ls": "--", "connectionstyle": "arc3,rad=0.14"})

        ax.set_xlim(-0.4, 14.5)
        pct_axis(ax, ylabel=False)
        ax.set_xlabel("clean accuracy lost (pts)")
        ax.set_title(tag)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_pareto")


# ------------------------------------------------------------------ 8 & 9. Appendix MNIST figures (consistent style)
def fig_mnist_appendix():
    sweeps = load_compact_sweeps()

    # MNIST Compression
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), sharey=True)
    for col, (run_name, short) in enumerate([("MNIST CNN", "CNN"), ("MNIST ViT", "ViT")]):
        asr, acc, ref = _compact_comp_curves(sweeps, run_name, "prune_magnitude", False)
        p_lbl = ["0%" if np.isinf(s) else f"{s * 100:g}%" for s in asr.index]
        _plot_comp_panel(axes[0, col], asr, acc, ref, p_lbl, "weights removed",
                         f"{'(a)' if col == 0 else '(b)'} Pruning · MNIST {short}")
        pct_axis(axes[0, col], ylabel=(col == 0))

        asr, acc, ref = _compact_comp_curves(sweeps, run_name, "quantize_weights", True)
        q_lbl = ["32" if np.isinf(s) else f"{int(s)}" for s in asr.index]
        _plot_comp_panel(axes[1, col], asr, acc, ref, q_lbl, "bits per weight",
                         f"{'(c)' if col == 0 else '(d)'} Quantization · MNIST {short}")
        pct_axis(axes[1, col], ylabel=(col == 0))

    budget_patch = plt.Rectangle((0, 0), 1, 1, facecolor=BUDGET_BG, edgecolor="none")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([h[2], h[1], h[3], h[0], budget_patch],
               [l[2], l[1], l[3], l[0], "Accuracy within 2-pt budget"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(h_pad=1.5, w_pad=1.0)
    save(fig, "fig_mnist_compression")

    # MNIST Fine-tuning
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.4), sharey=True)
    for row, (run_name, short) in enumerate([("MNIST CNN", "CNN"), ("MNIST ViT", "ViT")]):
        asr, acc, new_cls, ref = _compact_ft_curves(sweeps, run_name, "finetune_lr")
        lbl = ["off" if np.isinf(s) else f"×{s:g}" for s in asr.index]
        _plot_ft_panel(axes[row, 0], asr, acc, new_cls, ref, lbl,
                       f"{'(a)' if row == 0 else '(c)'} MNIST {short} · all layers")
        pct_axis(axes[row, 0], ylabel=True)

        asr, acc, new_cls, ref = _compact_ft_curves(sweeps, run_name, "finetune_head_lr")
        lbl = ["off" if np.isinf(s) else f"×{s:g}" for s in asr.index]
        _plot_ft_panel(axes[row, 1], asr, acc, new_cls, ref, lbl,
                       f"{'(b)' if row == 0 else '(d)'} MNIST {short} · output layer only")
        pct_axis(axes[row, 1], ylabel=False)

    budget_patch = plt.Rectangle((0, 0), 1, 1, facecolor=BUDGET_BG, edgecolor="none")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend([h[3], h[1], h[2], h[4], h[0], budget_patch],
               [l[3], l[1], l[2], l[4], l[0], "Accuracy within 2-pt budget"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(h_pad=1.6, w_pad=1.0)
    save(fig, "fig_mnist_finetune")


if __name__ == "__main__":
    fig_poison_rate()
    fig_compression()
    fig_finetune()
    fig_redirection()
    fig_distillation()
    fig_poison_sweep_compact()
    fig_pareto()
    fig_mnist_appendix()
