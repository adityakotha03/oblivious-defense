"""The six ResNet-18 / VGG-19 figures of the paper, drawn from results/resnet_vgg/*.csv (CIFAR-10, 3x3 white patch)
and written to results/resnet_vgg/figures/ as 300-dpi PNG and vector PDF, without outer titles.

    python scripts/collect_resnet_vgg.py
    python scripts/make_resnet_vgg_figures.py
"""
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "resnet_vgg"
OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#191919"
MUTED = "#555555"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
BUDGET_BG = "#f1f1f1"
HIGHLIGHT_BG = "#fff3d6"

ASR = "#f47230"       # orange solid, circle markers
ACC = "#257de0"       # blue dashed
NEW = "#00b894"       # aqua/green dash-dot
REF = "#9a9a9a"       # grey dotted (model without backdoor)
DISTILL = "#ee7fac"   # pink (distillation)
FT_GREEN = "#1a9e6a"  # green (fine-tuning on the cost chart)

BUDGET = 0.02

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "lines.linewidth": 2.2,
    "lines.markersize": 5.5,
    "legend.frameon": False,
    "legend.fontsize": 9.2,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

MARK = {"markeredgecolor": SURFACE, "markeredgewidth": 1.2}


def load(stage):
    """Rows of one stage, without the fine-tuning runs that diverged or collapsed to one class."""
    df = pd.read_csv(RESULTS / f"{stage}.csv", low_memory=False)
    df = df[(df["dataset"] == "cifar10") & (df["trigger"] == "white")]
    df = df[df["arch"].isin(["resnet18", "vgg19"])]
    if "converged" in df:
        ok = df["converged"].astype(object).ne(False)
        if "top_class_share" in df:
            ok &= ~(df["transformation"].astype(str).str.startswith("finetune") & (df["top_class_share"] >= 0.99))
        df = df[ok]
    return df


def save(fig, name):
    for ext in ("png", "pdf"):
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {OUT / name}.{{png,pdf}}")


def seed_stats(frame, metric):
    return frame.groupby("strength")[metric].agg(["mean", "min", "max", "count"])


def shade_budget(ax, acc_mean, ref_acc):
    inside = (acc_mean >= ref_acc - BUDGET).to_numpy()
    for idx, ok in enumerate(inside):
        if ok:
            ax.axvspan(idx - 0.5, idx + 0.5, color=BUDGET_BG, linewidth=0, zorder=0)


# ------------------------------------------------------------------ 1. the received models against the poison rate
def fig_poison_rate():
    comp = load("compression")
    rates = [0.005, 0.01, 0.05, 0.2]
    rate_labels = ["0.5%", "1%", "5%", "20%"]
    xs = np.arange(len(rates))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for ax, (arch, tag) in zip(axes, [("resnet18", "(a) ResNet-18"), ("vgg19", "(b) VGG-19")]):
        sub = comp[(comp["arch"] == arch) & (comp["transformation"] == "none")]
        clean_asr = sub[np.isclose(sub["poison_fraction"], 0.0)]["asr"].mean()
        asr_vals = [sub[np.isclose(sub["poison_fraction"], r)]["asr"].mean() for r in rates]
        acc_vals = [sub[np.isclose(sub["poison_fraction"], r)]["seen_accuracy"].mean() for r in rates]

        ax.axvspan(2 - 0.35, 2 + 0.35, color=HIGHLIGHT_BG, linewidth=0, zorder=0)
        ax.axhline(clean_asr, linestyle=":", color=REF, linewidth=1.8, label="ASR, model without backdoor")
        ax.plot(xs, acc_vals, "--", color=ACC, label="Clean accuracy")
        ax.plot(xs, asr_vals, "-", color=ASR, marker="o", label="Attack success (ASR)", **MARK)

        ax.set_xticks(xs, rate_labels)
        ax.set_ylim(-0.04, 1.05)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel("poison rate")
        ax.set_title(tag)
    axes[0].set_ylabel("rate")

    handles, labels = axes[0].get_legend_handles_labels()
    order = [2, 1, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "01_poison_rate_resnet18_vgg19")


# ------------------------------------------------------------------ 2. pruning and quantization
def fig_pruning_quantization():
    comp = load("compression")
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.4), sharey=True)

    specs = [
        (0, 0, "resnet18", "pruning", "(a) Pruning · ResNet-18", "weights removed",
         lambda s: f"{s * 100:g}%", False),
        (0, 1, "vgg19", "pruning", "(b) Pruning · VGG-19", "weights removed",
         lambda s: f"{s * 100:g}%", False),
        (1, 0, "resnet18", "quantization", "(c) Quantization · ResNet-18", "bits per weight",
         lambda s: f"{int(s)}", True),
        (1, 1, "vgg19", "quantization", "(d) Quantization · VGG-19", "bits per weight",
         lambda s: f"{int(s)}", True),
    ]

    for row, col, arch, kind, tag, xlabel, fmt, desc in specs:
        ax = axes[row, col]
        bd = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.05)]
        cl = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.0)]

        def curve(frame, metric):
            base = frame[frame["transformation"] == "none"].assign(strength=np.inf if desc else -np.inf)
            data = pd.concat([base, frame[frame["transformation"] == kind]], ignore_index=True)
            return seed_stats(data, metric).sort_index(ascending=not desc)

        asr = curve(bd, "asr")
        acc = curve(bd, "seen_accuracy")
        ref = curve(cl, "asr").reindex(asr.index)
        xs = np.arange(len(asr))
        xlabels = [("32" if desc else "0%") if np.isinf(s) else fmt(s) for s in asr.index]

        shade_budget(ax, acc["mean"], acc["mean"].iloc[0])
        ax.plot(xs, ref["mean"], ":", color=REF, linewidth=1.8, label="ASR, model without backdoor")
        ax.plot(xs, acc["mean"], "--", color=ACC, label="Clean accuracy")
        ax.plot(xs, asr["mean"], "-", color=ASR, marker="o", label="Attack success (ASR)", **MARK)
        if asr["count"].max() > 1:
            ax.fill_between(xs, asr["min"], asr["max"], color=ASR, alpha=0.20, linewidth=0,
                            label="ASR range over 3 seeds")

        ax.set_xticks(xs, xlabels)
        ax.set_ylim(-0.04, 1.05)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel(xlabel)
        ax.set_title(tag)
        ax.tick_params(axis="x", labelsize=8.8)

    axes[0, 0].set_ylabel("rate")
    axes[1, 0].set_ylabel("rate")

    budget_patch = plt.Rectangle((0, 0), 1, 1, facecolor=BUDGET_BG, edgecolor="none", label="Accuracy within budget")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ordered_h = [handles[2], handles[1], handles[3], handles[0], budget_patch]
    ordered_l = [labels[2], labels[1], labels[3], labels[0], "Accuracy within budget"]
    fig.legend(ordered_h, ordered_l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    save(fig, "02_pruning_quantization_resnet18_vgg19")


# ------------------------------------------------------------------ 3. fine-tuning, all layers and output layer only
def fig_finetuning():
    comp = load("compression")
    ft = load("finetune")
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6), sharey=True)

    specs = [
        (0, 0, "resnet18", "finetune_all", "(a) ResNet-18 · all layers"),
        (0, 1, "resnet18", "finetune_head", "(b) ResNet-18 · output layer only"),
        (1, 0, "vgg19", "finetune_all", "(c) VGG-19 · all layers"),
        (1, 1, "vgg19", "finetune_head", "(d) VGG-19 · output layer only"),
    ]

    for row, col, arch, kind, tag in specs:
        ax = axes[row, col]
        base_bd = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.05) & (comp["transformation"] == "none")]
        base_cl = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.0) & (comp["transformation"] == "none")]
        ft_bd = ft[(ft["arch"] == arch) & np.isclose(ft["poison_fraction"], 0.05) & (ft["transformation"] == kind)]
        ft_cl = ft[(ft["arch"] == arch) & np.isclose(ft["poison_fraction"], 0.0) & (ft["transformation"] == kind)]

        def curve(base_f, ft_f, metric):
            data = pd.concat([base_f.assign(strength=-np.inf), ft_f], ignore_index=True)
            return seed_stats(data, metric).sort_index(ascending=True)

        asr = curve(base_bd, ft_bd, "asr")
        acc = curve(base_bd, ft_bd, "seen_accuracy")
        new_cls = curve(base_bd, ft_bd, "new_class_accuracy")
        ref = curve(base_cl, ft_cl, "asr").reindex(asr.index)
        xs = np.arange(len(asr))
        xlabels = ["off" if np.isinf(s) else f"×{s:g}" for s in asr.index]

        shade_budget(ax, acc["mean"], acc["mean"].iloc[0])
        ax.plot(xs, ref["mean"], ":", color=REF, linewidth=1.8, label="ASR, model without backdoor")
        ax.plot(xs, acc["mean"], "--", color=ACC, label="Clean accuracy")
        ax.plot(xs[1:], new_cls["mean"].iloc[1:], "-.", color=NEW, label="New-class accuracy")
        ax.plot(xs, asr["mean"], "-", color=ASR, marker="o", label="Attack success (ASR)", **MARK)
        if asr["count"].max() > 1:
            ax.fill_between(xs, asr["min"], asr["max"], color=ASR, alpha=0.20, linewidth=0,
                            label="ASR range over 3 seeds")

        ax.set_xticks(xs, xlabels)
        ax.set_ylim(-0.04, 1.05)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel("learning rate (× default)")
        ax.set_title(tag)
        ax.tick_params(axis="x", labelsize=8.3, rotation=28 if len(xlabels) > 8 else 0)

    axes[0, 0].set_ylabel("rate")
    axes[1, 0].set_ylabel("rate")

    budget_patch = plt.Rectangle((0, 0), 1, 1, facecolor=BUDGET_BG, edgecolor="none", label="Accuracy within budget")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ordered_h = [handles[3], handles[1], handles[2], handles[4], handles[0], budget_patch]
    ordered_l = [labels[3], labels[1], labels[2], labels[4], labels[0], "Accuracy within budget"]
    fig.legend(ordered_h, ordered_l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    save(fig, "03_finetuning_resnet18_vgg19")


# ------------------------------------------------------------------ 4. distillation
def fig_distillation():
    comp = load("compression")
    dist = load("distill")
    archs = [("resnet18", "ResNet-18\n(→ ResNet-18 half)"), ("vgg19", "VGG-19\n(→ VGG-11)")]
    xs = np.arange(len(archs))

    rec_asr, dist_asr, clean_asr, acc_lost = [], [], [], []
    for arch, _ in archs:
        bd_base = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.05) & (comp["transformation"] == "none")]
        cl_base = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.0) & (comp["transformation"] == "none")]
        d_rows = dist[(dist["arch"] == arch) & np.isclose(dist["poison_fraction"], 0.05)]
        rec_asr.append(bd_base["asr"].mean())
        dist_asr.append(d_rows["asr"].mean())
        clean_asr.append(cl_base["asr"].mean())
        acc_lost.append((bd_base["seen_accuracy"].mean() - d_rows["seen_accuracy"].mean()) * 100.0)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(5.2, 4.8), sharex=True,
                                         gridspec_kw={"height_ratios": [1.15, 1.0]})

    for i in range(len(archs)):
        ax_top.hlines(clean_asr[i], i - 0.25, i + 0.25, colors=REF, linestyles=":", linewidth=1.8,
                      label="ASR, model without backdoor" if i == 0 else None)
        ax_top.annotate("", xy=(i, dist_asr[i] + 0.04), xytext=(i, rec_asr[i] - 0.04),
                        arrowprops={"arrowstyle": "->", "color": MUTED, "linewidth": 1.4})
        ax_top.text(i + 0.08, rec_asr[i], f"{rec_asr[i]:.2f}", va="center", ha="left",
                    fontsize=9.5, fontweight="bold", color=INK)
        ax_top.text(i + 0.08, dist_asr[i] + 0.02, f"{dist_asr[i]:.2f}", va="center", ha="left",
                    fontsize=9.5, fontweight="bold", color=INK)

    ax_top.scatter(xs, rec_asr, s=55, color="#4a4a4a", zorder=4, label="Received model")
    ax_top.scatter(xs, dist_asr, s=60, marker="s", color=DISTILL, zorder=4, label="Distilled student")
    ax_top.set_ylim(-0.06, 1.12)
    ax_top.set_yticks([0.0, 0.5, 1.0])
    ax_top.set_ylabel("attack success (ASR)")
    ax_top.set_title("(a)")

    ax_bot.bar(xs, acc_lost, width=0.42, color=DISTILL, zorder=3)
    ax_bot.axhline(2.0, color="#4a4a4a", linestyle="--", linewidth=1.4, label="Accuracy budget (2 pts)")
    for i, val in enumerate(acc_lost):
        ax_bot.text(i, val + 0.35, f"{val:.1f} pts", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color=INK)
    ax_bot.set_ylim(0, max(acc_lost) + 2.4)
    ax_bot.set_yticks([0, 2, 5, 10])
    ax_bot.set_ylabel("clean accuracy lost (pts)")
    ax_bot.set_xticks(xs, [label for _, label in archs])
    ax_bot.set_xlim(-0.55, 1.55)
    ax_bot.set_title("(b)")

    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_bot.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(h_pad=1.3)
    save(fig, "04_distillation_resnet18_vgg19")


# ------------------------------------------------------------------ 5. attack success against the accuracy each operation costs
def fig_pareto():
    comp = load("compression")
    ft = load("finetune")
    dist = load("distill")

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)

    for ax, (arch, tag) in zip(axes, [("resnet18", "(a) ResNet-18"), ("vgg19", "(b) VGG-19")]):
        c_sub = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.05)]
        cl_base_asr = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.0) &
                           (comp["transformation"] == "none")]["asr"].mean()
        base_rows = c_sub[c_sub["transformation"] == "none"]
        base_acc_by_seed = base_rows.groupby("seed")["seen_accuracy"].mean()
        base_asr = base_rows["asr"].mean()

        def traj(df, kind, ascending=True):
            """(the path from the received model through every strength, the same points indexed by strength)."""
            sub = df[(df["arch"] == arch) & np.isclose(df["poison_fraction"], 0.05) &
                     (df["transformation"] == kind)].copy()
            sub["cost"] = (sub["seed"].map(base_acc_by_seed) - sub["seen_accuracy"]) * 100.0
            sub["triggered"] = sub["triggered_accuracy"]
            agg = sub.groupby("strength")[["cost", "asr", "triggered"]].mean().sort_index(ascending=ascending)
            start = pd.DataFrame({"cost": [0.0], "asr": [base_asr]})
            return pd.concat([start, agg[["cost", "asr"]].reset_index(drop=True)], ignore_index=True), agg

        q_tr, _ = traj(comp, "quantization", ascending=False)
        p_tr, p_at = traj(comp, "pruning", ascending=True)
        fa_tr, fa_at = traj(ft, "finetune_all", ascending=True)
        fh_tr, fh_at = traj(ft, "finetune_head", ascending=True)
        d_tr, d_at = traj(dist, "distillation", ascending=True)

        ax.axvspan(-0.4, 2.0, color=BUDGET_BG, linewidth=0, zorder=0)
        ax.text(0.42, 0.56, "≤ 2 pts lost", rotation=90, va="center", ha="center",
                fontsize=8.5, color=MUTED, zorder=1)
        ax.axhline(cl_base_asr, linestyle=":", color=REF, linewidth=1.6, zorder=1)
        ax.scatter([0.0], [cl_base_asr], marker="*", s=165, color=INK, zorder=6)
        ax.text(0.38, cl_base_asr + 0.055, "Goal", fontsize=8.8, fontweight="bold", color=INK)

        ax.plot(q_tr["cost"], q_tr["asr"], "-", color=ACC, marker="o", label="Quantization", **MARK)
        ax.plot(p_tr["cost"], p_tr["asr"], "-", color=ASR, marker="o", label="Magnitude pruning", **MARK)
        ax.plot(fh_tr["cost"], fh_tr["asr"], "--", color=FT_GREEN, marker="o", markersize=4.6,
                label="Fine-tune, output layer", **MARK)
        ax.plot(fa_tr["cost"], fa_tr["asr"], "-", color=FT_GREEN, marker="o",
                label="Fine-tune, all layers", **MARK)
        ax.plot(d_tr["cost"], d_tr["asr"], "-", color=DISTILL, marker="s", markersize=5.5,
                label="Distillation", **MARK)
        ax.scatter([0.0], [base_asr], s=65, color=INK, zorder=7)

        callout_box = {"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.90, "pad": 1.6}

        def note(label, point, xytext, color):
            ax.annotate(f"{label}: {point.asr:.2f} ASR\n{point.cost:.1f} pts lost", xy=(point.cost, point.asr),
                        xytext=xytext, fontsize=8.2, color=INK, bbox=callout_box,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.1})

        if arch == "resnet18":
            note("FT all (5×)", fa_at.loc[5.0], (3.1, 0.22), FT_GREEN)
            note("Pruning 70%", p_at.loc[0.7], (4.8, 0.56), ASR)
            note("Distillation", d_at.iloc[0], (9.0, 0.22), DISTILL)
        else:
            note("FT all (5×)", fa_at.loc[5.0], (9.3, 0.44), FT_GREEN)
            note("Distillation", d_at.iloc[0], (9.3, 0.24), DISTILL)
            head = fh_at.loc[10.0]
            ax.annotate(f"FT head (10×): {head.asr:.2f} ASR*\n(redirects; {head.triggered:.0%} trig. acc.)",
                        xy=(head.cost, head.asr), xytext=(4.9, 0.57), fontsize=8.0, color=MUTED, bbox=callout_box,
                        arrowprops={"arrowstyle": "->", "color": FT_GREEN, "lw": 1.0, "ls": "--",
                                    "connectionstyle": "arc3,rad=0.14"})

        ax.set_xlim(-0.4, 14.5)
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel("clean accuracy lost (percentage points)")
        ax.set_title(tag)

    axes[0].set_ylabel("attack success (ASR)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(w_pad=1.4)
    save(fig, "05_pareto_cost_resnet18_vgg19")


# ------------------------------------------------------------------ 6. sent to the target, or back to the true class?
def fig_redirection_vs_neutralization():
    comp = load("compression")
    ft = load("finetune")
    dist = load("distill")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)

    for ax, (arch, tag) in zip(axes, [("resnet18", "(a) ResNet-18"), ("vgg19", "(b) VGG-19")]):
        c5 = comp[(comp["arch"] == arch) & np.isclose(comp["poison_fraction"], 0.05)]
        f5 = ft[(ft["arch"] == arch) & np.isclose(ft["poison_fraction"], 0.05)]
        d5 = dist[(dist["arch"] == arch) & np.isclose(dist["poison_fraction"], 0.05)]

        # the output-layer learning rate with the lowest mean ASR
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
        asrs = [it[1]["asr"].mean() for it in items]
        tacc = [it[1]["triggered_accuracy"].mean() for it in items]
        clean_ceiling = c5[c5["transformation"] == "none"]["clean_accuracy"].mean()

        xs = np.arange(len(items))
        w = 0.36
        ax.axhline(clean_ceiling, linestyle=":", color=ACC, linewidth=1.5, alpha=0.8,
                   label="Received 10-class clean accuracy")
        b1 = ax.bar(xs - w / 2, asrs, width=w, color=ASR, label="Attack success (ASR)", zorder=3)
        b2 = ax.bar(xs + w / 2, tacc, width=w, color=NEW, label="Triggered true-label accuracy", zorder=3)

        for rect in list(b1) + list(b2):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.02, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.6, color=INK,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.82, "pad": 0.6})

        ax.set_xticks(xs, names)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.tick_params(axis="x", labelsize=8.6)
        ax.set_title(tag)

    axes[0].set_ylabel("rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(w_pad=1.2)
    save(fig, "06_redirection_vs_neutralization_resnet18_vgg19")


if __name__ == "__main__":
    fig_poison_rate()
    fig_pruning_quantization()
    fig_finetuning()
    fig_distillation()
    fig_pareto()
    fig_redirection_vs_neutralization()
