import json

from matplotlib import pyplot as plt

from telco.order24 import OUT
from telco.plot23 import BLUE, GREEN, INK, MUTED
from telco.run24 import NAMES


def mean_cost(tokens: int, n: int) -> float:
    if n != 100 or tokens <= 0:
        raise ValueError("Invalid public run")
    return tokens / n


def share(correct: int, n: int) -> float:
    if n != 200 or not 0 <= correct <= n:
        raise ValueError("Invalid paired sample")
    return 100 * correct / n


def public_cost(label: str) -> float:
    if label in ("18a", "20c", "21"):
        data = json.loads((OUT.parent / "phase21/public.json").read_text())[label]["audit"]
        return mean_cost(data["tokens"], data["rows"])
    data = json.loads((OUT.parent / f"phase{label}/official-metrics.json").read_text())
    return mean_cost(data["tokens"], data["count"])


def annotation(value: float, target: int) -> float:
    return max(value + 2.7, 129.0 if target == 95 else 102.0)


def draw() -> None:
    data = json.loads((OUT / "paired.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 5.7))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.73, bottom=0.2, wspace=0.18)
    fig.text(0.048, 0.9, "TelcoRetrieve   /   Phase 24", fontsize=20, weight="bold", color=INK)
    fig.text(
        0.048, 0.83, "200 synthetic Rel-19 facts, two wordings per fact   |   "
        "Token counts from 100 unlabelled competition questions", color=MUTED, fontsize=11,
    )
    for j, (field, title) in enumerate((
        ("original", "Original (%)"), ("rewrite", "Reworded (%)"),
        ("both", "Both correct (%)"), ("tokens", "Mean input tokens"),
    )):
        axis = axes[j]
        axis.set_title(title, loc="left", color=INK, fontsize=13, pad=14)
        axis.set_xlim(0, 162 if j == 3 else 125)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=INK, pad=9)
        axis.set_yticks(range(len(NAMES)), NAMES if not j else [""] * len(NAMES))
        axis.set_xticks([0, 25, 50, 75, 100, 125] if j == 3 else [0, 25, 50, 75, 100])
        axis.grid(axis="x", color="#e2ebef")
        axis.set_axisbelow(True)
        for i, label in enumerate(NAMES):
            rec = data[label]
            x = public_cost(label) if j == 3 else share(rec[field], rec["n"])
            s = f"{x:.2f}" if j == 3 else f"{x:.1f}"
            color = GREEN if label == "24" else BLUE if label == "23" else "#93abbc"
            axis.barh(i, x, height=0.53, color=color)
            offset = annotation(x, 95 if j == 3 else 92)
            axis.text(offset, i, s, color=INK, va="center", size=10)
        if j != 2:
            axis.axvline(95 if j == 3 else 92, color="#a24b14", ls=":", lw=1.5, zorder=1)
    fig.text(
        0.048, 0.06, "Dotted lines mark internal targets of >92% per wording and <95 tokens. "
        "Competition accuracy is unknown.", color=MUTED,
    )
    fig.savefig(OUT / "accuracy.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
