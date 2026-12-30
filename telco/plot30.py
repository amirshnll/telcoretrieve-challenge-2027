import json

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from telco.order30 import OUT
from telco.plot23 import GREEN, INK, MUTED, percent
from telco.plot24 import mean_cost, public_cost, share
from telco.run30 import NAMES, PREFIXES


def scale(x: float, values: list[float], reverse: bool) -> float:
    if x not in values:
        raise ValueError("Invalid scale")
    low, high = min(values), max(values)
    rank = (x - low) / (high - low) if high > low else 0.5
    return 1 - rank if reverse else rank


def rates(counts: dict[str, int]) -> tuple[float, float]:
    if sum(counts.values()) != 100 or min(counts.values()) < 0:
        raise ValueError("Invalid TF panel")
    return (
        percent(counts["tp"], counts["tp"] + counts["fn"]),
        percent(counts["tn"], counts["tn"] + counts["fp"]),
    )


def history(values: list[int]) -> list[float]:
    if len(values) != 6:
        raise ValueError("Incomplete history")
    return [*[share(x, 200) for x in values], percent(sum(values), 1200)]


def matrix(name: str, title: str, note: str, columns: list[str], rows: list[list[float]]) -> None:
    width = len(columns)
    height = len(NAMES)
    fig, ax = plt.subplots(figsize=(13, 8.35))
    fig.subplots_adjust(left=0.052, right=0.967, bottom=0.115, top=0.81)
    ax.set_xlim(-0.9, width)
    ax.set_ylim(height, -1)
    ax.axis("off")
    fig.text(0.055, 0.91, title, color=INK, size=21, weight="bold")
    fig.text(0.055, 0.855, note, color=MUTED, size=11)
    for i, k in enumerate(reversed(NAMES)):
        ax.text(
            -0.8,
            i + 0.48,
            k,
            ha="left",
            va="center",
            size=13,
            color=GREEN if i < 2 else INK,
            weight="bold" if i < 2 else "normal",
        )
    for j, c in enumerate(columns):
        values = [r[j] for r in reversed(rows)]
        ax.text(j + 0.5, -0.5, c, color=INK, ha="center", va="center", size=11, weight="bold")
        for i, v in enumerate(values):
            rank = scale(v, values, c == "Tokens")
            face = plt.get_cmap("BuGn")(0.055 + rank * 0.73)
            ax.add_patch(Rectangle((j + 0.01, i + 0.03), 0.98, 0.93, facecolor=face, linewidth=0))
            label = f"{v:.2f}" if c in ("Tokens", "Score") else f"{v:.1f}"
            ax.text(
                j + 0.5,
                i + 0.5,
                label,
                ha="center",
                va="center",
                size=11,
                color="white" if rank > 0.78 else INK,
                weight="bold" if i < 2 else "normal",
            )
    fig.text(
        0.055,
        0.048,
        "Darker cells mark stronger results within each column. "
        "All accuracy figures use synthetic questions.",
        color=MUTED,
        size=10,
    )
    fig.savefig(OUT / (name + ".png"), dpi=155)
    plt.close(fig)


def draw() -> None:
    fresh = json.loads((OUT / "original.json").read_text())
    banks = [json.loads((OUT / (prefix + "paired.json")).read_text()) for prefix in (*PREFIXES, "")]
    parent = json.loads((OUT.parent / "phase28/secondary_live.json").read_text())
    accuracy = []
    trends = []
    for k in NAMES:
        pair = banks[-1][k]
        info = fresh[k]
        yes, no = rates(info["confusion"])
        cost = mean_cost(parent["tokens"], parent["count"]) if k == "28s" else public_cost(k)
        accuracy.append(
            [
                share(pair["original"], 200),
                share(pair["rewrite"], 200),
                share(pair["both"], 200),
                info["kinds"]["mc"]["accuracy"],
                info["kinds"]["tf"]["accuracy"],
                yes,
                no,
                info["score"],
                cost,
            ]
        )
        trends.append(history([bank[k]["both"] for bank in banks]))
    matrix(
        "accuracy",
        "Phase 30    /    Fresh evaluation",
        "200 paired facts. MC, TF, true and false recall and score use original wording. "
        "Tokens use 100 competition inputs.",
        ["Original", "Rewrite", "Both", "MC", "TF", "True", "False", "Score", "Tokens"],
        accuracy,
    )
    matrix(
        "history",
        "Phase 30    /    Correct on both wordings",
        "Each column uses 200 distinct facts from the indicated bank. "
        "The final column combines all 1200 facts.",
        ["Bank 25", "Bank 26", "Bank 27", "Bank 28", "Bank 29", "Bank 30", "All banks"],
        trends,
    )


if __name__ == "__main__":
    draw()
