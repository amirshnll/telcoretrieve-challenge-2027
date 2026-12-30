import json

from telco.plot25 import Metrics

__all__ = ["Metrics", "draw", "percent", "retrieval"]

from matplotlib import pyplot as plt

from telco.order28 import OUT
from telco.plot23 import BLUE, GREEN, INK, MUTED
from telco.plot24 import public_cost, share
from telco.run28 import NAMES


def draw() -> None:
    data = json.loads((OUT / "paired.json").read_text())
    fig, axes = plt.subplots(1, 6, figsize=(16, 7.0))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.70, bottom=0.2, wspace=0.18)
    fig.text(0.046, 0.88, "TelcoRetrieve   /   Phase 28", fontsize=21, weight="bold", color=INK)
    fig.text(
        0.046,
        0.806,
        "200 synthetic facts with two wordings   |   "
        "Question types use the original wording   |   Tokens use 100 competition questions",
        color=MUTED,
        fontsize=11,
    )
    titles = ("Original %", "Reworded %", "Both correct %", "Choice %", "True/false %", "Tokens")
    for j, title in enumerate(titles):
        ax = axes[j]
        ax.set_title(title, loc="left", color=INK, fontsize=12, pad=15)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=7)
        ax.set_yticks(range(len(NAMES)), NAMES if not j else [""] * len(NAMES))
        ax.set_xlim(0, 192 if j == 5 else 146)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color="#e2ebef")
        ax.set_axisbelow(True)
        for i, label in enumerate(NAMES):
            rec = data[label]
            mc = rec["kinds"]["mc"]
            tf = rec["kinds"]["tf"]
            if mc["n"] != 100 or tf["n"] != 100:
                raise ValueError("Bad sample split")
            row = Metrics(mc["original"], tf["original"], rec["rewrite"], rec["both"], rec["n"])
            x = public_cost(label) if j == 5 else row.values()[j]
            text = f"{x:.2f}" if j == 5 else f"{x:.1f}"
            color = GREEN if label == "28" else BLUE if label == "27" else "#93abbc"
            ax.barh(i, x, height=0.52, color=color)
            ax.text(130 if j == 5 else 104, i, text, color=INK, va="center", size=10)
        if j in (0, 1, 5):
            ax.axvline(100 if j == 5 else 92, color="#a24b14", ls=":", lw=1.5)
    fig.text(
        0.046,
        0.06,
        "Dotted lines mark internal targets of >92% accuracy and <100 tokens. "
        "Competition accuracy is unknown.",
        color=MUTED,
    )
    fig.savefig(OUT / "accuracy.png", dpi=145)
    plt.close(fig)


def percent(hits: int, n: int) -> float:
    return share(hits, n)


def retrieval() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14, 7))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.72, bottom=0.2, wspace=0.25)
    fig.text(
        0.046,
        0.89,
        "Phase 28   /   Retrieval on 200 source facts",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.046,
        0.81,
        "Blue for original, green for rewrite. MRR counts misses as zero.",
        color=MUTED,
        fontsize=11,
    )
    for j, title in enumerate(("Source at 1", "Source in top 5", "Evidence in top 5", "MRR at 5")):
        ax = axes[j]
        ax.set_title(title, loc="left", color=INK, pad=14)
        ax.set_yticks(range(len(NAMES)), NAMES if j == 0 else [""] * len(NAMES))
        ax.set_xlim(0, 132)
        ax.set_xticks([0, 50, 100])
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e2ebef")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=INK, pad=6)
        for key, delta, color in (("original", 0.18, BLUE), ("rewrite", -0.18, GREEN)):
            data = json.loads((OUT / (key + ".json")).read_text())
            for i, k in enumerate(NAMES):
                rec = data[k]
                row = rec["retrieval"]
                value = (
                    percent(rec["first"], rec["n"]),
                    percent(row["doc5"], rec["n"]),
                    percent(row["support5"], rec["n"]),
                    100 * row["mrr5"],
                )[j]
                ax.barh(i + delta, value, height=0.31, color=color)
                ax.text(103, i + delta, f"{value:.1f}", color=INK, va="center", size=8)
    fig.text(
        0.046,
        0.06,
        "Scale 0 to 100. Multiple chunks can contain the same reference text.",
        color=MUTED,
    )
    fig.savefig(OUT / "retrieval.png", dpi=145)
    plt.close(fig)


def history(counts: list[int]) -> tuple[float, ...]:
    if len(counts) != 4:
        raise ValueError("Missing validation bank")
    return tuple(percent(x, 200) for x in counts)


def trends() -> None:
    panels = [
        json.loads((OUT / (prefix + "paired.json")).read_text())
        for prefix in ("earliest_", "older_", "previous_", "")
    ]
    fig, ax = plt.subplots(figsize=(13.6, 6.0))
    fig.subplots_adjust(left=0.1, right=0.96, bottom=0.18, top=0.75)
    fig.text(0.07, 0.88, "Correct on both wordings", color=INK, fontsize=20, weight="bold")
    fig.text(0.07, 0.81, "Separate fact samples   /   200 paired facts per bank", color=MUTED)
    for i, (label, color) in enumerate(
        (("25", BLUE), ("26", "#d18442"), ("27", "#615391"), ("28", GREEN))
    ):
        values = history([p[label]["both"] for p in panels])
        positions = [x + (i - 1.5) * 0.22 for x in range(4)]
        ax.bar(positions, values, width=0.19, color=color, label="Phase " + label)
        for x, y in zip(positions, values, strict=True):
            ax.text(x, y + 1, f"{y:.1f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(4), ["Phase 25 bank", "Phase 26 bank", "Phase 27 bank", "Fresh bank"])
    ax.set_ylim(0, 104)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2ebef")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
    fig.savefig(OUT / "history.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    draw()
    retrieval()
    trends()
