import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

from matplotlib import pyplot as plt


@dataclass(frozen=True)
class Evaluation:
    name: str
    digest: str
    count: int
    correct: int
    tokens: int
    overall: float

    @classmethod
    def read(cls, folder: Path) -> Self:
        row = json.loads((folder / "score.json").read_text())
        if row["calls"] != row["count"] or row["rows"] != row["count"]:
            raise ValueError("Incomplete audit")
        return cls(
            folder.name,
            row["questions_sha256"],
            row["count"],
            row["mc_correct"] + row["tf_correct"],
            row["tokens"],
            row["overall"],
        )


@dataclass(frozen=True)
class Tradeoff:
    base: Evaluation
    candidate: Evaluation

    def __post_init__(self) -> None:
        if self.base.count != self.candidate.count or self.base.digest != self.candidate.digest:
            raise ValueError("Incompatible question sets")

    @property
    def choice(self) -> Evaluation:
        if (
            self.candidate.correct >= self.base.correct
            and self.candidate.tokens < self.base.tokens
            and self.candidate.overall > self.base.overall
        ):
            return self.candidate
        return self.base

    def draw(self, path: Path) -> None:
        navy, green = "#173651", "#00786D"
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
        fig.subplots_adjust(left=0.085, right=0.97, top=0.68, bottom=0.18, wspace=0.31)
        fig.text(
            0.035,
            0.87,
            "TelcoRetrieve   /   Compression on Release 19",
            weight="bold",
            fontsize=18,
            color=navy,
        )
        fig.text(
            0.035,
            0.78,
            f"{self.base.count} synthetic development questions     •     Same five retrieved"
            " passages per question",
            color=navy,
        )
        for ax, metric, values in zip(
            axes,
            ["Accuracy (%)", "Mean prompt tokens", "Local score / 100"],
            [
                [r.correct * 100 / r.count for r in (self.base, self.candidate)],
                [r.tokens / r.count for r in (self.base, self.candidate)],
                [r.overall for r in (self.base, self.candidate)],
            ],
            strict=True,
        ):
            bars = ax.bar(
                [
                    self.base.name.rstrip("0123456789").title(),
                    self.candidate.name.rstrip("0123456789").title(),
                ],
                values,
                width=0.6,
                color=[navy, green],
            )
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=11, color=navy)
            ax.set_title(metric, fontsize=12, color=navy)
            ax.set_ylim(0, 1.3 * max(values))
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelleft=False)
        fig.text(
            0.035,
            0.045,
            "Scores use the competition formula. These questions are synthetic and share the same"
            " construction rules.",
            color=navy,
            fontsize=9,
        )
        fig.savefig(path, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = Tradeoff(Evaluation.read(args.baseline), Evaluation.read(args.candidate))
    args.output.mkdir()
    report.draw(args.output / "development.png")
    (args.output / "choice.json").write_text(
        json.dumps({**asdict(report), "selected": report.choice.name}, indent=2) + "\n"
    )
    print(report.choice)
