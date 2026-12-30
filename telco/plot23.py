import json

from matplotlib import pyplot as plt

from telco.order23 import OUT
from telco.run23 import CONTROLS, NAMES

INK = "#14334a"
MUTED = "#506677"
GREEN = "#007969"
BLUE = "#2866a2"


def percent(count: int, n: int) -> float:
    if not 0 <= count <= n or n <= 0:
        raise ValueError("Invalid count")
    return 100 * count / n


def delta(point: float, left: float, right: float) -> tuple[float, float]:
    if not left <= point <= right:
        raise ValueError("Invalid interval")
    return point - left, right - point


def draw() -> None:
    paired = json.loads((OUT / "paired.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.075, right=0.96, top=0.72, bottom=0.23, wspace=0.3)
    fig.text(0.055, 0.9, "TelcoRetrieve   /   Phase 23", fontsize=20, weight="bold", color=INK)
    fig.text(
        0.055, 0.83, "200 synthetic Rel-19 facts   |   Independent retrieval for each wording",
        color=MUTED, fontsize=11,
    )
    for axis in (a, b):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=INK, pad=8)
        axis.grid(axis="x", color="#e2ebef", linewidth=1)
        axis.set_axisbelow(True)
    a.set_title("Correct in both wordings", loc="left", color=INK, fontsize=13, pad=13)
    for i, label in enumerate(NAMES):
        r = paired[label]
        value = percent(r["both"], r["n"])
        color = GREEN if label == "23" else "#93abbc"
        a.barh(i, value, height=0.51, color=color)
        a.text(value - 2, i, str(r["both"]), color="white", ha="right", va="center", weight="bold")
        a.text(value + 1.3, i, f"{value:.1f}%", color=INK, va="center", size=10)
    a.set_yticks(range(5), NAMES)
    a.set_xlim(0, 105)
    a.set_xlabel("Share of the 200 pairs (%)", color=MUTED, labelpad=10)
    b.set_title("Accuracy gain over each control", loc="left", color=INK, fontsize=13, pad=13)
    b.axvline(0, color=MUTED, linewidth=1)
    for key, offset, title, color in (
        ("fresh", 0.14, "Original", BLUE),
        ("alternate", -0.14, "Reworded", GREEN),
    ):
        panel = json.loads((OUT / (key + ".json")).read_text())
        for i, label in enumerate(CONTROLS):
            r = panel[label]
            point = panel["23"]["accuracy"] - r["accuracy"]
            lo, hi = delta(point, *r["to23"]["ci95"]["accuracy_pp"])
            b.errorbar(
                point, i + offset, xerr=[[lo], [hi]], color=color, fmt="o", capsize=4,
                linewidth=2, label=title if not i else None,
            )
    b.set_yticks(range(4), CONTROLS)
    b.set_ylim(-0.55, 3.65)
    b.set_xlabel("Percentage points (95% family bootstrap CI)", color=MUTED, labelpad=10)
    b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.45), ncol=2, frameon=False)
    fig.text(0.055, 0.055, "Synthetic evaluation. Official labels unavailable.", color=MUTED)
    fig.savefig(OUT / "accuracy.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
