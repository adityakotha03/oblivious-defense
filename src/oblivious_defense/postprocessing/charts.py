"""Turn sweep rows into chart tables: one row per plotted point.

Every chart table has the columns
    panel, series, x, x_label, y, y_std, y_min, y_max, n
where y is the mean over seeds, y_std the standard deviation over seeds (NaN for one seed), y_min / y_max the range
over seeds and n the number of seeds. The notebooks plot these tables with plots.plot_panels and save them, so a
figure and the numbers behind it always agree.
"""
import pandas as pd

AXIS_LABELS = {"prune_magnitude": "weights removed", "quantize_weights": "bits per weight",
               "finetune_lr": "learning rate (x default)", "finetune_head_lr": "learning rate (x default), output layer only",
               "finetune_data": "share of the clean data used",
               "distill": "student training epochs", "weight_noise": "noise scale (x weight std)",
               "low_rank": "singular directions kept"}
STRENGTH_FORMATS = {"amount": "{:.0%}", "bits": "{:g}", "lr_scale": "x{:g}", "fraction": "{:.0%}", "epochs": "{:g}",
                    "scale": "{:g}", "keep_fraction": "{:.0%}"}
# series label -> (metric, measured on the backdoored models?)
ASR_AND_ACCURACY = {"Backdoor ASR": ("asr", True), "Clean accuracy": ("clean_acc", True),
                    "Model without backdoor": ("asr", False)}
# For fine-tuning, which adds the held-out class: accuracy on that class next to the accuracy on the earlier classes.
WITH_HELD_OUT = {**ASR_AND_ACCURACY, "Held-out accuracy": ("held_out_acc", True)}
CHART_COLUMNS = ["panel", "series", "x", "x_label", "y", "y_std", "y_min", "y_max", "n"]


def seed_summary(frame, keys, metric):
    grouped = frame.groupby(keys, sort=False)[metric]
    return grouped.agg(y="mean", y_std="std", y_min="min", y_max="max", n="count").reset_index()


def mean_std(mean, std, digits=4):
    """'mean ± std' over seeds, or the mean alone where there is one seed (std is NaN)."""
    return f"{mean:.{digits}f}" if pd.isna(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def seed_table(frame, keys, metrics, digits=4):
    """One row per value of `keys`: the number of seeds and, for each metric, its mean ± std over the seeds."""
    grouped = frame.groupby(keys, sort=False)
    table = grouped.seed.nunique().rename("seeds").to_frame()
    for metric in metrics:
        table[metric] = [mean_std(m, s, digits) for m, s in zip(grouped[metric].mean(), grouped[metric].std())]
    return table


def rate_label(rate):
    return f"{100 * rate:g}%"


def rate_chart(received):
    """Attack success and clean accuracy of the received models against the poison rate; the models trained
    at poison rate 0 give the reference line."""
    backdoored, reference = received[received.poison_rate > 0], received[received.poison_rate == 0]
    rates = sorted(backdoored.poison_rate.unique())
    frames = [seed_summary(backdoored, ["run", "poison_rate"], metric).assign(series=series)
              for series, metric in (("Backdoor ASR", "asr"), ("Clean accuracy", "clean_acc"))]
    flat = seed_summary(reference, ["run"], "asr").assign(series="Model without backdoor")
    frames += [flat.assign(poison_rate=rate) for rate in rates]
    chart = pd.concat(frames, ignore_index=True)
    chart["x"] = chart.poison_rate.map({rate: i for i, rate in enumerate(rates)})
    chart["x_label"] = chart.poison_rate.map(rate_label)
    return chart.rename(columns={"run": "panel"})[CHART_COLUMNS]


def persistence_chart(results, sweep, series=ASR_AND_ACCURACY, panel="run"):
    """One operation swept over its strength. The untransformed models sit at x = 0 ("none") and the swept
    values follow in the order they were run, mildest first."""
    rows = results[results.sweep == sweep]
    strength = rows.strength.iloc[0]
    values = list(dict.fromkeys(rows.value))
    untouched = results[results.sweep == "identity"].assign(x=0, x_label="none")
    swept = rows.assign(x=rows.value.map({v: i + 1 for i, v in enumerate(values)}),
                        x_label=rows.value.map(STRENGTH_FORMATS[strength].format))
    both = pd.concat([untouched, swept], ignore_index=True)
    frames = [seed_summary(both[both.backdoored == backdoored].dropna(subset=[metric]), [panel, "x", "x_label"], metric)
              .assign(series=label) for label, (metric, backdoored) in series.items() if metric in both]
    chart = pd.concat(frames, ignore_index=True).rename(columns={panel: "panel"})
    return chart[CHART_COLUMNS]


def measurement_chart(frame, panel, series):
    """One panel per value of `panel` and one line per entry of `series` (label -> column of `frame`), with the
    settings on the x axis in the order they were run. `frame` has the columns strength, value and seed."""
    frames = []
    for _, rows in frame.groupby(panel, sort=False):
        values = list(dict.fromkeys(rows.value))
        placed = rows.assign(x=rows.value.map({value: i for i, value in enumerate(values)}),
                             x_label=[STRENGTH_FORMATS[s].format(v) for s, v in zip(rows.strength, rows.value)])
        frames += [seed_summary(placed, [panel, "x", "x_label"], column).assign(series=label)
                   for label, column in series.items()]
    chart = pd.concat(frames, ignore_index=True).rename(columns={panel: "panel"})
    return chart[CHART_COLUMNS]


def resistance_chart(selected, reference):
    """Attack success after each operation, at its selected strength, against the poison rate.
    reference: untransformed models trained at poison rate 0."""
    rates = sorted(selected.poison_rate.unique())
    chart = seed_summary(selected, ["run", "operation", "poison_rate"], "asr").rename(columns={"operation": "series"})
    flat = seed_summary(reference, ["run"], "asr").assign(series="Model without backdoor")
    chart = pd.concat([chart] + [flat.assign(poison_rate=rate) for rate in rates], ignore_index=True)
    chart["x"] = chart.poison_rate.map({rate: i for i, rate in enumerate(rates)})
    chart["x_label"] = chart.poison_rate.map(rate_label)
    return chart.rename(columns={"run": "panel"})[CHART_COLUMNS]


def tradeoff_chart(results, operations):
    """Attack success against the clean accuracy an operation costs, in percentage points; one path per
    operation from the untransformed models through its strengths, mildest first."""
    backdoored = results[results.backdoored]
    frames = []
    for run, of_run in backdoored.groupby("run", sort=False):
        received = of_run[of_run.sweep == "identity"]
        for operation, sweep in operations.items():
            rows = of_run[of_run.sweep == sweep]
            strength = rows.strength.iloc[0]
            path = pd.concat([received.assign(x_label="none"),
                              rows.assign(x_label=rows.value.map(STRENGTH_FORMATS[strength].format))])
            points = path.groupby("x_label", sort=False).agg(
                y=("asr", "mean"), y_std=("asr", "std"), y_min=("asr", "min"), y_max=("asr", "max"), n=("asr", "count"),
                clean_acc=("clean_acc", "mean")).reset_index()
            points["x"] = 100 * (received.clean_acc.mean() - points.clean_acc)
            frames.append(points.assign(panel=run, series=operation))
    return pd.concat(frames, ignore_index=True)[CHART_COLUMNS]


def scorecard_table(card, value="verdict"):
    """Backdoors as rows, operations as columns."""
    table = card.pivot(index="run", columns="operation", values=value)
    return table.loc[list(dict.fromkeys(card.run)), list(dict.fromkeys(card.operation))]

