import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from matplotlib import pyplot as plt

from telco.ranking import Profile
from telco.sweep import Result

AXES = {"dense": "Dense weight", "limit": "Reranker limit", "boost": "Structural weight"}
Groups = dict[str, list[Result]]


def isolate(rows: list[Result], selected: Profile) -> Groups:
    profiles = {r.profile for r in rows}
    if selected not in profiles or len(profiles) != len(rows) or len({r.n for r in rows}) != 1:
        raise ValueError("Invalid calibration grid")
    groups: Groups = {}
    for name in AXES:
        paired = [
            r for r in rows if replace(r.profile, **{name: getattr(selected, name)}) == selected
        ]
        groups[name] = sorted(paired, key=lambda r: float(getattr(r.profile, name)))
    return groups


def plot(groups: Groups, selected: Profile, target: Path) -> None:
    navy = "#172F48"
    teal = "#007B74"
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), gridspec_kw={"width_ratios": [7, 6, 4]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.22, wspace=0.27)
    n = groups["dense"][0].n
    fig.text(0.055, 0.885, "Retrieval calibration", fontsize=21, weight="bold", color=navy)
    fig.text(
        0.055,
        0.806,
        f"Exact evidence in the first five passages   /   {n} synthetic tuning questions   /   One"
        " setting varies per panel",
        color=navy,
        fontsize=11,
    )
    worst = max(r.n - r.five for rows in groups.values() for r in rows)
    for ax, (key, title) in zip(axes, AXES.items(), strict=True):
        rows = groups[key]
        x = list(range(len(rows)))
        y = [r.n - r.five for r in rows]
        bars = ax.bar(
            x, y, color=[teal if r.profile == selected else "#B3C9D9" for r in rows], width=0.66
        )
        ax.bar_label(bars, padding=4, color=navy)
        ax.set_ylim(0, max(1, worst) * 1.25)
        ax.set_xticks(x, [f"{getattr(r.profile, key):g}" for r in rows])
        ax.set_xlabel(title, color=navy, weight="bold", labelpad=9)
        ax.tick_params(length=0, colors=navy)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.axhline(0, color=navy, linewidth=1)
    fig.text(
        0.055,
        0.05,
        "Bars show missed questions. Lower is better. Teal marks the selected configuration. Ties"
        " use reciprocal rank, then cost.",
        color=navy,
        fontsize=10,
    )
    fig.savefig(target, dpi=150)
    plt.close(fig)


def compare(folder: Path) -> None:
    selected = Profile.load(folder / "profile.json")
    rows = []
    for row in json.loads((folder / "grid.json").read_text()):
        profile = Profile(**row.pop("profile"))
        rows.append(Result(profile, **row))
    groups = isolate(rows, selected)
    (folder / "ablation.json").write_text(json.dumps(groups, default=asdict, indent=2) + "\n")
    plot(groups, selected, folder / "ablation.png")
    for key, results in groups.items():
        for r in results:
            print(key, getattr(r.profile, key), r.top, r.five, round(r.mrr, 6), r.candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
