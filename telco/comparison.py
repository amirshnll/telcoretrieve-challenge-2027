import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from matplotlib import pyplot as plt


@dataclass(frozen=True)
class Comparison:
    directory: Path
    variants: ClassVar[dict[str, str]] = {
        "base01": "Reference",
        "labels02": "First token",
        "compact01": "Sentences",
        "scoped01": "Cited standard",
        "packed01": "Two passages",
    }

    def draw(self, destination: Path) -> None:
        rows = [
            json.loads((self.directory / name / "metrics.json").read_text())
            for name in self.variants
        ]
        if len({r["questions_sha256"] for r in rows}) != 1 or any(
            r["dataset"] != "validation" for r in rows
        ):
            raise ValueError("Compare only runs with the same labelled questions")
        navy = "#142E49"
        green = "#007B77"
        grey = "#88A2BA"
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
        fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.75, wspace=0.25)
        fig.text(
            0.025,
            0.89,
            "TelcoRetrieve   /   Release 19 validation",
            color=navy,
            fontsize=18,
            weight="bold",
        )
        fig.text(
            0.025,
            0.82,
            f"{rows[0]['count']} development questions     •     Same model weights across all"
            " runs",
            fontsize=11,
            color=navy,
        )
        for col, (key, title) in enumerate(
            [
                ("accuracy", "Accuracy (%)"),
                ("mean_tokens", "Mean prompt tokens"),
                ("overall", "Local score / 100"),
            ]
        ):
            axis = axes[col]
            values = [r[key] for r in rows]
            bars = axis.barh(
                list(self.variants.values()),
                values,
                color=[navy, grey, grey, grey, green],
                height=0.58,
            )
            axis.invert_yaxis()
            axis.bar_label(bars, fmt="%.1f", padding=5, color=navy, fontsize=11)
            axis.set_xlim(0, max(values) * 1.28)
            axis.set_title(title, loc="left", color=navy, fontsize=12, weight="bold")
            axis.tick_params(
                axis="both",
                length=0,
                labelbottom=False,
                labelleft=col == 0,
                colors=navy,
                labelsize=11,
            )
            axis.spines[:].set_visible(False)
        fig.text(
            0.025,
            0.065,
            "Two passages combines first-token selection, search within the cited standard and two"
            " complete excerpts.",
            fontsize=10,
            color=green,
        )
        fig.savefig(destination, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    Comparison(Path("benchmarks")).draw(Path("benchmarks/comparison.png"))
