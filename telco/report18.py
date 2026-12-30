import base64
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median

from matplotlib import pyplot as plt

from telco.phase18 import Archive
from telco.reliability import Record, records
from telco.review14 import page, table
from telco.review18 import accuracy
from telco.verify18 import PHASES


@dataclass(frozen=True)
class Sample:
    name: str
    main: int
    rewrite: int
    both: int
    score: float
    tokens: float

    def __post_init__(self) -> None:
        if not (
            0 <= self.main <= 200
            and 0 <= self.rewrite <= 200
            and 0 <= self.score <= 100
            and isfinite(self.tokens)
            and self.tokens > 0
            and max(self.main + self.rewrite - 200, 0) <= self.both <= min(self.main, self.rewrite)
        ):
            raise ValueError("Invalid sample")


def confidence(values: list[Record], correct: list[bool] | None) -> dict[str, float | int]:
    if not values or not all(0 <= v.margin <= v.probability <= 1 for v in values):
        raise ValueError("Invalid probability")
    close = [v.margin < 0.15 for v in values]
    result: dict[str, float | int] = {
        "n": len(values),
        "narrow": sum(close),
        "median_margin": median(v.margin for v in values),
    }
    if correct is not None:
        result.update(
            wrong=sum(not v for v in correct),
            narrow_wrong=sum(x and not y for x, y in zip(close, correct, strict=True)),
        )
    return result


def table_rows(samples: list[Sample]) -> str:
    return table(
        ["نسخه", "اصلی", "بازنویسی", "هر دو درست", "توکن اصلی", "امتیاز اصلی"],
        [
            [
                s.name,
                accuracy(s.main, 200),
                accuracy(s.rewrite, 200),
                accuracy(s.both, 200),
                f"{s.tokens:.2f}",
                f"{s.score:.3f}",
            ]
            for s in samples
        ],
    )


def draw(first: list[Sample], second: list[Sample], out: Path) -> None:
    if len(first) != 3 or len(second) != 3:
        raise ValueError("Missing version")
    navy, grey = "#122f49", "#496579"
    palette = ["#5b7189", "#01756c", "#ba4926"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    fig.subplots_adjust(left=0.073, right=0.965, top=0.695, bottom=0.228, wspace=0.25)
    fig.text(
        0.055,
        0.898,
        "TelcoRetrieve   /   Accuracy on unseen evidence",
        weight="bold",
        size=20,
        color=navy,
    )
    fig.text(
        0.055,
        0.824,
        "Two separate samples of 200 tasks   •   Two wordings per task   •   No official labels",
        color=grey,
        size=12,
    )
    for ax, rows, title in zip(
        axes,
        (first, second),
        ("A   /   Phase 18 with unit conversion", "B   /   Phase 18 with prior numeric handling"),
        strict=True,
    ):
        ax.set_title(title, loc="left", color=navy, pad=16, size=12, weight="bold")
        vals = [[s.main / 2, s.rewrite / 2, s.both / 2] for s in rows]
        low = min(78, int(min(min(v) for v in vals)) - 3)
        ax.axhline(90, color="#8d9fa7", lw=1, ls="--")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ed")
        for i, s in enumerate(rows):
            pos = [k + (i - 1) * 0.225 for k in range(3)]
            bars = ax.bar(pos, vals[i], width=0.2, color=palette[i], label=s.name)
            ax.bar_label(bars, fmt="%.1f", padding=3, size=9, color=palette[i])
        ax.set_ylim(low, max(100, max(max(v) for v in vals) + 4))
        ax.set_yticks(range(80, 101, 5), [str(n) + "%" for n in range(80, 101, 5)])
        ax.set_xticks(range(3), ["Primary", "Rewrite", "Both right"])
        ax.tick_params(length=0, pad=6, colors=grey)
        ax.spines[:].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.135), ncol=3, frameon=False)
    fig.text(
        0.055,
        0.045,
        "Dashed line = 90% target. Compare versions within each panel. "
        "The evidence and candidate differ between panels.",
        color=grey,
        size=10,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def history_table(values: dict[str, dict[str, int]]) -> str:
    if set(values) != {str(i) for i in range(9, 17)} or any(
        set(row) != set(PHASES) for row in values.values()
    ):
        raise ValueError("Incomplete history")
    rows = [[label, *[str(values[label][p]) for p in PHASES]] for label in sorted(values, key=int)]
    rows.append(["مجموع", *[str(sum(row[p] for row in values.values())) for p in PHASES]])
    return table(["مجموعهٔ فاز", "16", "17s", "18a"], rows)


def publish(root: Path) -> None:
    candidate = json.loads((root / "p18candidate.json").read_text())
    drift = candidate["official"]["drift"]["p18public17s"]
    if (
        drift["prompts"] != candidate["official"]["drift"]["p18public"]["prompts"]
        or not candidate["live"]["equal"]
    ):
        raise ValueError("Failed reproducibility")
    totals = {
        k: {p: group["summary"][p]["correct"] for p in PHASES}
        for k, group in candidate["history"].items()
        if k != "all"
    }
    out = root / "p18results"
    a = json.loads((out / "evaluation.json").read_text())
    b = json.loads((root / "p18proof.json").read_text())
    ctrl = json.loads((root / "p18ablation.json").read_text())
    stats = {"official": confidence(records(root / "p18public"), None)}
    groups = []
    for j, (folder, record, labels) in enumerate(
        ((root, a, "robustness"), (root / "p18confirm", b, "robust"))
    ):
        rows = []
        for p in PHASES:
            x, y = (record[k]["summary"][p] for k in ("main", "alt"))
            name = "18a" if j and p == "18" else p
            rows.append(
                Sample(
                    name,
                    x["correct"],
                    y["correct"],
                    record[labels][p]["both_correct"],
                    x["score"],
                    x["mean_tokens"],
                )
            )
        groups.append(rows)
        for t, k in (("main", "ref"), ("alt", "alt")):
            group = Archive(folder).panel(t)["18"]
            stats[str(j + 1) + t] = confidence(
                records(folder / ("p18" + k + "18")), [x.correct for x in group]
            )
    (out / "confidence.json").write_text(json.dumps(stats, indent=2) + "\n")
    chart = out / "validation.png"
    draw(groups[0], groups[1], chart)
    body = [
        (
            "<p>هر مجموعه ۲۰۰ مسئله دارد. بازنویسی هر مسئله، آزمون پایداری است. "
            "نتیجهٔ رسمی مسابقه در دسترس نیست.</p>"
        ),
        "<h2>مجموعهٔ اول با مقایسهٔ عددی جدید</h2>",
        table_rows(groups[0]),
        (
            "<p>در بررسی تکمیلی، با حفظ روش عددی 17s در نسخهٔ 18a، تعداد پاسخ‌های درست "
            f"در این مجموعه به {ctrl['main']['summary']['18']['correct']} مورد و در بازنویسی به "
            f"{ctrl['alt']['summary']['18']['correct']} مورد رسید. "
            "این بررسی پس از مشاهدهٔ نتایج انجام شد.</p>"
        ),
        "<h2>مجموعهٔ دوم با روش عددی 17s</h2>",
        table_rows(groups[1]),
        (
            "<p>تنظیم نسخهٔ 18a پیش از ساخت مجموعهٔ دوم قفل شد. "
            "هر دو مجموعه با الگوهای یکسان و شواهد متفاوت ساخته شدند. "
            "مقایسهٔ مستقیم نسخه‌ها فقط درون هر جدول معتبر است.</p>"
        ),
    ]
    rows2 = []
    for name, obj in (("18", a), ("18a", b)):
        for p in ("16", "17s"):
            test = obj["main"]["tests"][p]
            lo, hi = test["ci95"]["score"]
            rows2.append(
                [
                    name,
                    p,
                    str(test["fixed"]),
                    str(test["introduced"]),
                    f"{test['score_delta']:+.3f}",
                    f"[{lo:+.3f}, {hi:+.3f}]",
                ]
            )
    body += [
        "<h2>تغییر امتیاز در نگارش اصلی</h2>",
        table(["نسخه", "مرجع", "اصلاح", "خطای تازه", "تغییر امتیاز", "بازهٔ ۹۵٪"], rows2),
        (
            "<p>بازه‌های اطمینان از ۲۰ هزار بازنمونه‌گیری جفتی بر اساس خانوادهٔ استاندارد "
            "به دست آمده‌اند. عبور بازه از صفر به معنای نامشخص بودن برتری است.</p>"
        ),
        "<h2>بررسی ۱۰۰ سؤال رسمی</h2>",
        table(
            ["نسخه", "پرامپت متفاوت با 17s", "پاسخ متفاوت با 17s"],
            [
                [
                    "18",
                    str(b["official"]["vs17s"]["prompts"]),
                    str(b["official"]["vs17s"]["answers"]),
                ],
                ["18a", str(drift["prompts"]), str(drift["answers"])],
            ],
        ),
        (
            "<p>نسخهٔ 18a با بازیابی کامل اجرا شد. کلید پاسخ رسمی موجود نیست. "
            "در این مرحله هیچ فایلی به مسابقه ارسال نشد.</p>"
        ),
        "<h2>تعداد پاسخ‌های درست در ۱٬۸۲۰ سؤال قبلی</h2>",
        history_table(totals),
        (
            "<p>در این بررسی از نتایج بازیابی ذخیره‌شده برای هر سؤال استفاده شد. "
            "مجموعه‌های قبلی در توسعه استفاده شده‌اند. آزمون تأییدی 18a مجموعهٔ دوم است. "
            "خروجی اجرای مجدد آن با بازیابی از ابتدا با خروجی اولیه یکسان بود.</p>"
        ),
    ]
    image = base64.b64encode(chart.read_bytes()).decode()
    (out / "overview.html").write_text(page("گزارش دو آزمون مستقل فاز ۱۸", "".join(body), image))


if __name__ == "__main__":
    publish(Path("../runs"))
