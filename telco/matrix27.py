import json

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from telco.order27 import OUT
from telco.plot23 import INK, MUTED
from telco.run27 import NAMES


def metrics(a: int, b: int, both: int, n: int) -> tuple[float, float, float]:
    if n != 200 or not max(0, a + b - n) <= both <= min(a, b) <= max(a, b) <= n:
        raise ValueError("Invalid pair counts")
    return 100 * a / n, 100 * b / n, 100 * both / n


def draw() -> None:
    data = json.loads((OUT / "specialist_results.json").read_text())
    labels = (*NAMES, "27s")
    colors = LinearSegmentedColormap.from_list("rank", ["#f2f6f7", "#c7e6e2", "#63c5b7", "#005c60"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 7.3))
    fig.subplots_adjust(left=0.085, right=0.96, top=0.72, bottom=0.18, wspace=0.10)
    fig.text(
        0.05,
        0.91,
        "TelcoRetrieve   /   Accuracy across three question banks",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.05,
        0.85,
        "200 facts per bank. Both requires two correct answers per fact.",
        color=MUTED,
        fontsize=11,
    )
    for i, (name, title) in enumerate(
        (
            ("older_paired", "Phase 25 bank"),
            ("previous_paired", "Phase 26 bank"),
            ("paired", "Fresh phase 27 bank"),
        )
    ):
        rows = data[name]
        ax = axes[i]
        matrix = [
            metrics(rows[v]["original"], rows[v]["rewrite"], rows[v]["both"], rows[v]["n"])
            for v in labels
        ]
        ax.imshow(matrix, cmap=colors, vmin=70, vmax=97, aspect="auto")
        ax.set_yticks(range(len(labels)), labels if not i else [""] * len(labels))
        ax.set_xticks(range(3), ["Original", "Rewrite", "Both"])
        ax.tick_params(length=0, pad=8, colors=INK, labelsize=11)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
        ax.set_title(title, pad=38, fontsize=13, weight="bold", color=INK)
        for j, row in enumerate(matrix):
            for k, value in enumerate(row):
                ax.text(
                    k,
                    j,
                    f"{value:.1f}%",
                    color="white" if value >= 92 else INK,
                    va="center",
                    ha="center",
                    weight="bold" if j >= 8 else "normal",
                )
        ax.axhline(7.5, color="white", lw=3)
    fig.text(
        0.05,
        0.10,
        "27s changes how 27 prompts the model for supported true or false claims.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.05,
        0.052,
        "Darker cells indicate higher accuracy. Competition accuracy is unknown.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(OUT / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    draw()
