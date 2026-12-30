import base64
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from matplotlib import pyplot as plt

from telco.review14 import page, table
from telco.review17 import NAMES, TYPES
from telco.verify18 import BASE, PHASES


@dataclass(frozen=True)
class Row:
    phase: str
    correct: int
    rewrite: int
    both: int
    tokens: float
    lo: float
    hi: float
    rotated: int

    def __post_init__(self) -> None:
        if not (
            0 <= self.lo <= self.correct / 2 <= self.hi <= 100
            and 0 <= self.rewrite <= 200
            and max(0, self.correct + self.rewrite - 200)
            <= self.both
            <= min(self.correct, self.rewrite)
            and 0 <= self.rotated <= 100
            and self.tokens > 0
            and isfinite(self.tokens)
        ):
            raise ValueError("Invalid metric")

    @property
    def score(self) -> float:
        return 0.35 * self.correct + 30 * 850 / (850 + self.tokens)


def accuracy(n: int, total: int) -> str:
    if total <= 0 or not 0 <= n <= total:
        raise ValueError("Invalid count")
    return f"{100 * n / total:.1f}%"


def grid(items: list[Row]) -> str:
    return table(
        ["نسخه", "دقت اصلی", "بازهٔ ۹۵٪", "بازنویسی", "هر دو درست", "توکن", "امتیاز اصلی"],
        [
            [
                x.phase,
                accuracy(x.correct, 200),
                f"{x.lo:.1f} to {x.hi:.1f}",
                accuracy(x.rewrite, 200),
                accuracy(x.both, 200),
                f"{x.tokens:.2f}",
                f"{x.score:.3f}",
            ]
            for x in items
        ],
    )


def draw(items: list[Row], data: list[list[int]], out: Path) -> None:
    if len(items) != 3 or len(data) != 5 or any(len(x) != 3 for x in data):
        raise ValueError("Missing groups")
    colors = ["#657e9a", "#00766d", "#bd5026"]
    navy = "#102f4b"
    fig = plt.figure(figsize=(13.5, 7.3), facecolor="white")
    fig.text(0.055, 0.91, "TelcoRetrieve   /   Phase 18", size=21, weight="bold", color=navy)
    fig.text(
        0.055,
        0.845,
        "200 held-out tasks   •   Two wordings per task   •   Local scores only",
        size=12,
        color="#456077",
    )
    left = fig.add_axes((0.11, 0.26, 0.34, 0.45))
    left.set_title("Accuracy and 95% interval", loc="left", pad=18, color=navy, weight="bold")
    left.axvline(90, color="#8d9fa7", ls="--", lw=1.5)
    for i, x in enumerate(items):
        mid = x.correct / 2
        y = 2 - i
        left.errorbar(
            mid,
            y,
            xerr=[[mid - x.lo], [x.hi - mid]],
            fmt="o",
            color=colors[i],
            capsize=6,
            lw=3,
            markersize=9,
        )
        left.text(
            mid, y + 0.22, f"{mid:.1f}%", color=colors[i], weight="bold", ha="center", size=12
        )
    left.set(xlim=(min(80, min(x.lo for x in items) - 1), 100), ylim=(-0.45, 2.52))
    left.set_yticks([2, 1, 0], ["Phase " + x.phase for x in items])
    left.set_xticks([80, 85, 90, 95, 100], ["80%", "85%", "90%", "95%", "100%"])
    right = fig.add_axes((0.555, 0.26, 0.401, 0.45))
    right.set_title("Correct by task  /  Primary", loc="left", pad=18, color=navy, weight="bold")
    for i, row in enumerate(items):
        right.bar(
            [k + (i - 1) * 0.25 for k in range(5)],
            [100 * v[i] / 40 for v in data],
            width=0.218,
            color=colors[i],
            label=row.phase,
        )
    right.set_xticks(range(5), ["Actor", "Two facts", "Table", "Units", "Citation"])
    right.set(ylim=(0, 103))
    right.set_yticks(range(0, 101, 20), [str(y) + "%" for y in range(0, 101, 20)])
    for ax, side in ((left, "x"), (right, "y")):
        ax.tick_params(length=0, pad=8, colors=navy)
        ax.set_axisbelow(True)
        ax.grid(axis=side, color="#dfe7ed")
        ax.spines[:].set_visible(False)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, ncol=3)
    fig.text(0.11, 0.155, "Dashed line = 90% accuracy target", size=10, color="#456077")
    fig.text(
        0.055,
        0.072,
        "Intervals use 20,000 bootstrap samples clustered by standard family."
        "     /     40 tasks per category.",
        color=navy,
        size=11,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def dashboard(root: Path) -> None:
    out = root / "p18results"
    obj = json.loads((out / "evaluation.json").read_text())
    transfer = json.loads((root / "p18transfer.json").read_text())
    control = json.loads((root / "p18ablation.json").read_text())
    main, other = obj["main"], obj["alt"]
    rot = obj["rotation"]
    items = []
    for p in PHASES:
        s = main["summary"][p]
        row = Row(
            p,
            s["correct"],
            other["summary"][p]["correct"],
            obj["robustness"][p]["both_correct"],
            s["mean_tokens"],
            obj["accuracy_ci95"][p][0],
            obj["accuracy_ci95"][p][1],
            rot["summary"][p]["correct"],
        )
        if abs(row.score - s["score"]) > 1e-8:
            raise ValueError("Score mismatch")
        items.append(row)
    data = [[main["strata"][k][p]["correct"] for p in PHASES] for k in TYPES]
    chart = out / "comparison.png"
    draw(items, data, chart)
    status = "حفظ نسخهٔ قبلی" if obj["gate"]["decision"] == "retain" else "عبور از معیار انتشار"
    body = [
        f"<p><b>تصمیم ارزیابی</b> | {status}</p>",
        (
            "<p>در این ارزیابی ۲۰۰ مسئلهٔ تازه با ۲۴۰ شاهد از اسناد مجاز بررسی شد. "
            "بازنویسی هر مسئله برای سنجش پایداری استفاده شد. "
            "امتیازها محلی هستند و در لیدربورد ثبت نشده‌اند.</p>"
        ),
        grid(items),
        "<h2>پاسخ‌های درست در مجموعهٔ اصلی</h2>",
    ]
    counts = [
        ["گزینه‌ای", "100", *[str(main["formats"]["mc"][p]["correct"]) for p in PHASES]],
        ["درست و غلط", "100", *[str(main["formats"]["tf"][p]["correct"]) for p in PHASES]],
    ]
    counts.extend([[label, "40", *map(str, row)] for label, row in zip(NAMES, data, strict=True)])
    body.append(table(["موضوع", "تعداد", *PHASES], counts))
    stats = []
    for k in BASE:
        comp = main["tests"][k]
        lo, hi = comp["ci95"]["score"]
        stats.append(
            [
                k,
                str(comp["fixed"]),
                str(comp["introduced"]),
                f"{comp['score_delta']:+.3f}",
                f"[{lo:+.3f}, {hi:+.3f}]",
                f"{comp['holm']:.3f}",
            ]
        )
    body += [
        "<h2>تغییر فاز ۱۸ نسبت به هر مرجع</h2>",
        table(["نسخه", "اصلاح", "خطای تازه", "امتیاز", "بازهٔ تغییر", "p اصلاح‌شده"], stats),
        (
            "<p>بازه‌ها از ۲۰ هزار بازنمونه‌گیری بر اساس خانوادهٔ استاندارد به دست آمده‌اند. "
            "آزمون مک‌نمار برای تغییر درستی پاسخ‌ها با روش هولم اصلاح شده است.</p>"
        ),
        "<h2>تغییر ترتیب گزینه‌ها در ۱۰۰ سؤال</h2>",
        table(
            ["نسخه", "درست پیش از تغییر", "درست بعد از تغییر", "انتخاب یکسان", "هر دو درست"],
            [
                [
                    x.phase,
                    str(main["formats"]["mc"][x.phase]["correct"]),
                    str(x.rotated),
                    str(rot["runs"][x.phase]["consistent_choice"]),
                    str(rot["runs"][x.phase]["both_correct"]),
                ]
                for x in items
            ],
        ),
        "<h2>آزمایش تکمیلی مقایسهٔ عددی</h2>",
        (
            "<p>در این آزمایش پس از مشاهدهٔ نتیجه، بخش مقایسهٔ عددی غیرفعال شد. "
            "نسخهٔ منتخب همچنان همان نسخهٔ قفل‌شده پیش از آزمون است.</p>"
        ),
        table(
            ["نگارش", "با مقایسه", "بدون مقایسه", "امتیاز بدون مقایسه"],
            [
                [
                    title,
                    accuracy(obj[k]["summary"]["18"]["correct"], 200),
                    accuracy(control[k]["summary"]["18"]["correct"], 200),
                    f"{control[k]['summary']['18']['score']:.3f}",
                ]
                for k, title in (("main", "اصلی"), ("alt", "بازنویسی"))
            ],
        ),
    ]
    history = []
    for k, values in obj["history"].items():
        group = values["summary"]
        history.append(
            [
                "مجموع" if k == "all" else k,
                str(group["18"]["n"]),
                *[str(group[p]["correct"]) for p in PHASES],
            ]
        )
    body += [
        "<h2>بازپخش شواهد تاریخی</h2>",
        table(["مجموعه", "تعداد", *PHASES], history),
        "<h2>کاربرد تغییرات روی دادهٔ رسمی</h2>",
        table(
            ["داده", "تعداد", "پرامپت متفاوت از 17s", "پاسخ متفاوت از 17s"],
            [
                [
                    title,
                    str(transfer[k]["n"]),
                    str(transfer[k]["prompts_changed"]),
                    str(transfer[k]["changes"].get("answer", 0)),
                ]
                for k, title in (("main", "اصلی"), ("alt", "بازنویسی"), ("official", "رسمی"))
            ],
        ),
        "<p>کلید پاسخ رسمی در دسترس نیست. از تغییر پاسخ نمی‌توان درستی آن را نتیجه گرفت.</p>",
    ]
    image = base64.b64encode(chart.read_bytes()).decode()
    (out / "dashboard.html").write_text(
        page("گزارش فاز ۱۸ و مقایسه با ۱۶ و 17s", "".join(body), image)
    )


if __name__ == "__main__":
    dashboard(Path("../runs"))
