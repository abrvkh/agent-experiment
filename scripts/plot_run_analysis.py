"""Simple Matplotlib figures for analyze_runs.py."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from scripts.analyze_runs import grouped

BLUE = "#3C6797"
TEAL = "#23847F"
GRAY = "#8C9BA9"


def draw_rate_bars(ax, data, modes, ceiling, metric="rate"):
    width = .24
    offsets = [(index - (len(modes) - 1) / 2) * width for index in range(len(modes))]
    labels = []
    for x, ((model,), cohort) in enumerate(grouped(data, "model").items()):
        labels.append(model.split("/")[-1])
        by_mode = {row["series"]: row for row in cohort}
        for offset, (series, color) in zip(offsets, modes):
            row = by_mode.get(series, {})
            rate = row.get(metric)
            if rate is None:
                continue
            ax.bar(x + offset, rate, width=width * .9, color=color)
            ax.annotate(row.get(f"{metric}_label", f"{rate:.1%}"), (x + offset, rate), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlim(-.55, len(labels) - .45)
    ax.set_ylim(0, ceiling * 1.07)
    ax.set_yticks([ceiling * tick / 5 for tick in range(6)])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E9ED", linewidth=.8)
    ax.spines[["top", "right"]].set_visible(False)


def add_legend(ax, modes):
    ax.legend(handles=[Patch(facecolor=color, label=label) for label, color in modes],
              loc="upper right", frameon=False)


def save(fig, destination, name):
    fig.savefig(destination / f"{name}.png", dpi=150)
    plt.close(fig)


def plot_full_credit(destination, outcomes, standalone):
    batch_modes = grouped(outcomes, "dataset", "model", "mode")
    rows = outcomes + [row for row in standalone
                       if (row["dataset"], row["model"], row["mode"]) not in batch_modes]
    names = {"single": "Single", "collab": "Collab", "collab_force": "Forced collab"}
    bars = [dict(row, series=names[row["mode"]], rate=row["accuracy"])
            for row in rows if row["mode"] in names]
    if not bars:
        return
    datasets = grouped(bars, "dataset")
    modes = (("Single", GRAY), ("Collab", BLUE), ("Forced collab", TEAL))
    fig, axes = plt.subplots(len(datasets), 2, figsize=(10, 3.3 * len(datasets) + .6),
                             sharey=True, squeeze=False, layout="constrained")
    fig.suptitle("Full-credit rate by model")
    axes[0, 0].set_title("All problems")
    axes[0, 1].set_title("Finished runs only")
    for (left, right), ((dataset,), data) in zip(axes, datasets.items()):
        draw_rate_bars(left, data, modes, 1)
        draw_rate_bars(right, data, modes, 1, metric="finished_accuracy")
        left.set_ylabel(f"{dataset}\nFull-credit rate")
    add_legend(axes[0, 0], modes)
    save(fig, destination, "full_credit_by_model")


def plot_requests(destination, requests, followups):
    bars = []
    modes = (("Optional review", BLUE), ("After forced review", TEAL))
    forced = [row for row in followups if row["mode"] == "collab_force"]
    for rows, (series, _) in zip((requests, forced), modes):
        for cohort in grouped(rows, "dataset", "model").values():
            row = min(cohort, key=lambda r: r["standalone"])
            k, n = row["asking"], row["eligible"]
            if n:
                proposal_asks, proposals = (
                    (row["all_asks"], row["all_decisions"]) if series == "Optional review"
                    else (row["asks"], row["decisions"])
                )
                bars.append(dict(row, series=series, rate=k / n, rate_label=f"{k}/{n}",
                                 proposal_rate=proposal_asks / proposals,
                                 proposal_rate_label=f"{proposal_asks}/{proposals}"))
    if not bars:
        return
    datasets = grouped(bars, "dataset")
    observed = {row["series"] for row in bars}
    modes = tuple(mode for mode in modes if mode[0] in observed)
    run_ceiling = .5 if max(row["rate"] for row in bars) <= .4 else 1
    highest_proposal_rate = max(row["proposal_rate"] for row in bars)
    proposal_ceiling = next(limit for limit in (.05, .1, .25, .5, 1) if limit >= highest_proposal_rate)
    fig, axes = plt.subplots(len(datasets), 2, figsize=(10, 3.3 * len(datasets) + .6),
                             sharey="col", squeeze=False, layout="constrained")
    fig.suptitle("Discussion requests by model")
    axes[0, 0].set_title("Per run")
    axes[0, 1].set_title("Per valid proposal")
    for (left, right), ((dataset,), data) in zip(axes, datasets.items()):
        draw_rate_bars(left, data, modes, run_ceiling)
        draw_rate_bars(right, data, modes, proposal_ceiling, metric="proposal_rate")
        left.set_ylabel(f"{dataset}\nRequest rate")
    add_legend(axes[0, 0], modes)
    save(fig, destination, "discussion_requests")


def plot_analysis(destination, outcomes, standalone, requests, followups):
    plot_full_credit(destination, outcomes, standalone)
    plot_requests(destination, requests, followups)


def plot_requested_scaling(destination, cohorts):
    if not cohorts:
        return
    fig, axes = plt.subplots(len(cohorts), 1, figsize=(8.5, 3.3 * len(cohorts) + .5),
                             squeeze=False, layout="constrained")
    fig.suptitle("Solve rate on tasks where A asked for feedback")
    colors = (GRAY, GRAY, GRAY, TEAL, BLUE)
    labels = ["Solo\nOne attempt", "Solo\nBest of two", "Solo\nBest of four",
              "Forced\ncollaboration", "Free\ncollaboration"]
    for ax, (dataset, model, tasks, rows) in zip(axes[:, 0], cohorts):
        max_rate = max(rate for _, rate in rows if rate is not None)
        ceiling = .5 if max_rate <= .4 else 1
        for x, ((_, rate), color) in enumerate(zip(rows, colors)):
            if rate is None:
                ax.annotate("Pending", (x, 0), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", color="#536473")
                continue
            ax.bar(x, rate, width=.58, color=color)
            ax.annotate(f"{rate:.1%}", (x, rate), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom")
        ax.set_title(f'{dataset} · {model.split("/")[-1]} · {tasks} matched tasks', loc="left")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, ceiling * 1.07)
        ax.set_yticks([ceiling * tick / 5 for tick in range(6)])
        ax.set_ylabel("Tasks solved")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4E9ED", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, destination, "requested_collaboration_scaling")
