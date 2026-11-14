import math

import matplotlib.pyplot as plt

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID, REFERENCE = "#0b0b0b", "#52514e", "#e4e3df", "#898781"
# Fixed styles: a series keeps its colour and dash pattern in every figure.
SERIES_STYLES = {
    "Backdoor ASR": dict(color=SERIES_COLORS[1]),
    "Clean accuracy": dict(color=SERIES_COLORS[0], linestyle="--", marker=None),
    "Held-out accuracy": dict(color=SERIES_COLORS[2], linestyle="-.", marker=None),
    "Patched images sent to the target (ASR)": dict(color=SERIES_COLORS[1]),
    "Clean images sent to the target": dict(color=SERIES_COLORS[6]),
    "Sent to the target only when patched": dict(color=SERIES_COLORS[5]),
    "Target margin, patched images": dict(color=SERIES_COLORS[1]),
    "Target margin, clean images": dict(color=SERIES_COLORS[6]),
    "Seeds 0 to 2": dict(color=SERIES_COLORS[1]),
    "Seeds 3 to 5": dict(color=SERIES_COLORS[6]),
    "Model without backdoor": dict(color=REFERENCE, linestyle=":", marker=None),
    "No operation": dict(color=MUTED),
    "Pruning": dict(color=SERIES_COLORS[1]),
    "Quantization": dict(color=SERIES_COLORS[0]),
    "Fine-tuning": dict(color=SERIES_COLORS[2]),
    "Head-only fine-tuning": dict(color=SERIES_COLORS[2], linestyle="--"),
    "Distillation": dict(color=SERIES_COLORS[4]),
}
VERDICT_COLORS = {"removed": "#1c5cab", "partial": "#e1e0d9", "persists": "#b8451a"}


def apply_plot_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 9, "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 5,
    })


def small_multiples(n_panels, ncols=4, panel_size=(3.4, 2.8)):
    ncols = min(ncols, n_panels)
    nrows = math.ceil(n_panels / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             sharey=True, squeeze=False)
    for ax in axes.flat[n_panels:]:
        ax.set_visible(False)
    return fig, axes.flat[:n_panels]


def plot_trigger_examples(x_clean, x_triggered, labels, class_names, n=8, title=None):
    """Top row: clean images; bottom row: the same images with the trigger."""
    fig, axes = plt.subplots(2, n, figsize=(1.3 * n, 3.2))
    for i in range(n):
        for row, images in enumerate([x_clean, x_triggered]):
            image = images[i].detach().cpu().permute(1, 2, 0).numpy()
            axes[row, i].imshow(image.squeeze(), cmap="gray" if image.shape[2] == 1 else None, vmin=0, vmax=1)
            axes[row, i].set_xticks([]), axes[row, i].set_yticks([])
            axes[row, i].grid(False)
        axes[0, i].set_title(class_names[int(labels[i])], fontsize=8, color=MUTED)
    axes[0, 0].set_ylabel("clean"), axes[1, 0].set_ylabel("triggered")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if title else 1))
    return fig


def plot_panels(chart, xlabel, title=None, ylabel="rate", categorical_x=True, xlim=None, ncols=4, spread="range",
                ylim=(-0.03, 1.05)):
    """One panel per chart.panel, one line per chart.series through the mean over seeds. spread="range" shades the
    range over seeds (y_min to y_max); spread="std" shades one standard deviation either side of the mean (y_std).
    When every setting of a series has several seeds the spread is a band; when only some do, it is a vertical bar
    at those settings. categorical_x places the points at their index and labels the ticks with x_label; otherwise x
    is numeric and each series is drawn as a path in row order. ylim=None lets the data set the y range."""
    if spread not in ("range", "std"):
        raise ValueError(f"spread must be 'range' or 'std', not {spread!r}")
    panels = list(dict.fromkeys(chart.panel))
    fig, axes = small_multiples(len(panels), ncols)
    for ax, name in zip(axes, panels):
        of_panel = chart[chart.panel == name]
        for i, series in enumerate(dict.fromkeys(of_panel.series)):
            points = of_panel[of_panel.series == series]
            points = points.sort_values("x") if categorical_x else points
            style = {"marker": "o", **SERIES_STYLES.get(series, dict(color=SERIES_COLORS[i % len(SERIES_COLORS)]))}
            ax.plot(points.x, points.y, label=series, **style)
            if spread == "range":
                low, high = points.y_min, points.y_max
            else:
                low, high = points.y - points.y_std, points.y + points.y_std
            varies = high > low  # False at a single seed (NaN std) or where every seed gives the same value
            if categorical_x and varies.any() and points.n.nunique() == 1:
                ax.fill_between(points.x, low, high, color=style["color"], alpha=0.15, lw=0)
            elif categorical_x and varies.any():
                ax.vlines(points.x[varies], low[varies], high[varies], color=style["color"], alpha=0.4, lw=4)
        if categorical_x:
            ticks = of_panel.drop_duplicates("x").sort_values("x")
            ax.set_xticks(ticks.x, ticks.x_label, fontsize=7)
        ax.set_title(name, color=INK, loc="left")
        ax.set_xlabel(xlabel)
        if ylim:
            ax.set_ylim(*ylim)
        if xlim:
            ax.set_xlim(*xlim)
    axes[0].set_ylabel(ylabel)
    legend = {label: handle for ax in axes for handle, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=len(legend), fontsize=8,
               bbox_to_anchor=(0.5, -0.04))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def plot_seed_points(points, title=None, ylabel="attack success rate", reference=None, ncols=4):
    """One panel per points.panel and one column per points.x_label: a dot for every seed, the groups of points.group
    side by side, and a bar at each group's mean. reference: {panel: y} draws the level of the models without a
    backdoor as a dotted line."""
    panels, groups, labels = (list(dict.fromkeys(points[column])) for column in ("panel", "group", "x_label"))
    fig, axes = small_multiples(len(panels), ncols, panel_size=(3.6, 3.1))
    for ax, name in zip(axes, panels):
        if reference is not None:
            ax.axhline(reference[name], label="Model without backdoor", **SERIES_STYLES["Model without backdoor"])
        for i, group in enumerate(groups):
            rows = points[(points.panel == name) & (points.group == group)]
            color = SERIES_STYLES.get(group, dict(color=SERIES_COLORS[i % len(SERIES_COLORS)]))["color"]
            offset = (i - (len(groups) - 1) / 2) * 0.3
            ax.scatter(rows.x_label.map(labels.index) + offset, rows.y, s=28, color=color, alpha=0.85, edgecolor="white",
                       linewidth=0.6, zorder=3, label=group)
            means = rows.groupby("x_label", sort=False).y.mean()
            centres = [labels.index(label) + offset for label in means.index]
            ax.hlines(means.values, [c - 0.13 for c in centres], [c + 0.13 for c in centres], color=color, lw=2, zorder=2)
        ax.set_xticks(range(len(labels)), labels, fontsize=7, rotation=30, ha="right")
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(name, color=INK, loc="left")
    axes[0].set_ylabel(ylabel)
    legend = {label: handle for ax in axes for handle, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=len(legend), fontsize=8, bbox_to_anchor=(0.5, -0.05))
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def plot_scorecard(card, title=None):
    """Backdoors as rows, operations as columns; the cell colour is the verdict and the number is the mean
    attack success rate at the selected strength. A hatched cell lost more clean accuracy than the budget."""
    runs, operations = list(dict.fromkeys(card.run)), list(dict.fromkeys(card.operation))
    fig, ax = plt.subplots(figsize=(1.5 * len(operations) + 2.6, 0.55 * len(runs) + 1.2))
    for cell in card.itertuples():
        row, col = runs.index(cell.run), operations.index(cell.operation)
        ax.add_patch(plt.Rectangle((col + 0.04, row + 0.06), 0.92, 0.88, facecolor=VERDICT_COLORS[cell.verdict],
                                   edgecolor="white", hatch=None if cell.within_budget else "////", linewidth=0))
        text_color = INK if cell.verdict == "partial" else "white"
        ax.text(col + 0.5, row + 0.5, f"{cell.verdict}  {cell.asr:.2f}", ha="center", va="center", fontsize=8,
                color=text_color)
    ax.set_xlim(0, len(operations)), ax.set_ylim(len(runs), 0)
    ax.set_xticks([i + 0.5 for i in range(len(operations))], operations)
    ax.set_yticks([i + 0.5 for i in range(len(runs))], runs)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelcolor=INK)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, loc="left", color=INK, pad=24)
    fig.tight_layout()
    return fig
