"""Save figures for the MOSEv2 development threshold study."""

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

COLORS = ("#53657d", "#087f75")
METRIC_COLORS = ("#53657d", "#8356a8", "#087f75", "#c16613")
METRICS = (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))


def save_plots(output, comparison, person_rows, confidence_rows):
    original, chosen = comparison
    titles = [
        f"Baseline ({original['person_threshold']:.2f} / {original['confidence_threshold']:.2f})",
        f"Recommended ({chosen['person_threshold']:.2f} / {chosen['confidence_threshold']:.2f})",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), width_ratios=(4.6, 2.3, 3),
                             layout="constrained")
    fig.suptitle("MOSEv2 development performance", fontweight="bold")
    boxes = (
        (METRICS, "Automatic classification"),
        ((("fp", "False\npositives"), ("fn", "False\nnegatives")), "Automatic errors"),
        ((("flagged_targets", "Targets\nflagged"), ("flagged_errors", "Errors\nflagged")), "Manual review queue"),
    )
    for axis, (fields, subtitle) in zip(axes, boxes):
        for index, (row, label, color) in enumerate(zip(comparison, titles, COLORS)):
            values = [row[key] if row[key] is not None else 0 for key, _ in fields]
            positions = [pos + (index - 0.5) * 0.36 for pos in range(len(fields))]
            bars = axis.bar(positions, values, 0.36, color=color, label=label)
            value_labels = []
            for key, _ in fields:
                value = row[key]
                if fields == METRICS:
                    label = f"{value:.1%}" if value is not None else "N/A"
                elif key == "flagged_errors":
                    label = f"{value}/{row['fp'] + row['fn']}"
                else:
                    label = str(value)
                value_labels.append(label)
            axis.bar_label(bars, labels=value_labels, padding=3, fontsize=8)
        axis.set_xticks(range(len(fields)), [label for _, label in fields])
        axis.set_title(subtitle)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        if fields == METRICS:
            axis.yaxis.set_major_formatter(PercentFormatter(1.0))
            axis.set_ylim(0, 1.12)
        else:
            axis.set_ylim(0, axis.get_ylim()[1] * 1.13)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.6, -0.10), frameon=False, ncols=2,
                   fontsize=8)
    fig.savefig(output / "performance_comparison.png", dpi=170)
    plt.close(fig)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.4), layout="constrained")
    fig.suptitle("MOSEv2 development threshold trade-offs", fontweight="bold")
    person_cuts = [row["person_threshold"] for row in person_rows]
    for (key, label), color in zip(METRICS, METRIC_COLORS):
        left.plot(person_cuts, [row[key] for row in person_rows], color=color, label=label)
        left.scatter(chosen["person_threshold"], chosen[key], color=color, s=22, zorder=3)
    left.axvline(chosen["person_threshold"], linestyle="--", color="#344654", linewidth=1)
    left.set_title("Classification across person cutoffs")
    left.set_xlabel("Person score cutoff")
    left.set_xlim(0, 1)
    left.legend(loc="lower left", ncols=2, frameon=False, fontsize=8)

    review_cuts = [row["confidence_threshold"] for row in confidence_rows]
    right.plot(review_cuts, [row["flagged_fraction"] for row in confidence_rows],
               color=COLORS[0], label="Share of targets flagged")
    right.plot(review_cuts, [row["error_capture"] for row in confidence_rows],
               color=COLORS[1], label="Share of errors flagged")
    right.axvline(original["confidence_threshold"], linestyle=":", color=COLORS[0], linewidth=1)
    right.axvline(chosen["confidence_threshold"], linestyle="--", color=COLORS[1], linewidth=1)
    right.scatter([chosen["confidence_threshold"]] * 2,
                  [chosen["flagged_fraction"], chosen["error_capture"]
                   if chosen["error_capture"] is not None else float("nan")],
                  color=COLORS, s=23, zorder=3)
    right.set_title(f"Review coverage at the {chosen['person_threshold']:.2f} person cutoff")
    right.set_xlabel("Review confidence cutoff")
    right.set_xlim(0.50, 1)
    right.legend(loc="lower right", frameon=False, fontsize=8)
    for axis in (left, right):
        axis.set_ylim(0, 1.05)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "threshold_tradeoffs.png", dpi=170)
    plt.close(fig)
