import base64
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from matplotlib import pyplot as plt

from telco.phase17 import CONTROL, HISTORY
from telco.review14 import page, table
from telco.verify17 import PHASES

LABELS = (*PHASES, CONTROL)
TYPES = ("actor", "dual", "field", "quantity", "reference")
NAMES = ("مسئول اقدام", "دو شاهد", "جدول", "تبدیل واحد", "سند ارجاعی")


@dataclass(frozen=True)
class Entry:
    label: str
    main: int
    rewrite: int
    mc: int
    binary: int
    both: int
    tokens: float

    def __post_init__(self) -> None:
        if not (
            0 <= self.mc <= 100
            and 0 <= self.binary <= 100
            and self.mc + self.binary == self.main
            and 0 <= self.rewrite <= 200
            and max(0, self.main + self.rewrite - 200) <= self.both <= min(self.main, self.rewrite)
            and isfinite(self.tokens)
            and self.tokens > 0
        ):
            raise ValueError("Invalid sample")

    @property
    def score(self) -> float:
        return 0.35 * self.main + 30 * 850 / (850 + self.tokens)


def results(entries: list[Entry]) -> str:
    return table(
        ["نسخه", "اصلی", "بازنویسی", "هر دو درست", "گزینه‌ای", "درست و غلط", "توکن", "امتیاز اصلی"],
        [
            [
                x.label,
                f"{x.main / 2:.1f}%",
                f"{x.rewrite / 2:.1f}%",
                f"{x.both}/200",
                f"{x.mc}%",
                f"{x.binary}%",
                f"{x.tokens:.3f}",
                f"{x.score:.3f}",
            ]
            for x in entries
        ],
    )


def comparisons(labels: list[str], rows: list[tuple[str, int, list[int]]]) -> str:
    body = []
    for k, n, counts in rows:
        if n <= 0 or len(labels) != len(counts) or not all(0 <= c <= n for c in counts):
            raise ValueError("Invalid counts")
        body.append([k, str(n), *(f"{c} ({100 * c / n:.3g}%)" for c in counts)])
    return table(["گروه", "تعداد", *labels], body)


def draw(entries: list[Entry], values: list[list[float]], out: Path) -> None:
    if len(entries) != 4 or len(values) != 5 or any(len(row) != 4 for row in values):
        raise ValueError("Expected five groups and four variants")
    navy, grey = "#153451", "#4e6579"
    colors = ["#597394", "#27705e", "#b64a27", "#006ca8"]
    fig = plt.figure(figsize=(13, 7.1))
    fig.text(0.055, 0.91, "TelcoRetrieve   /   Phase 17", size=21, weight="bold", color=navy)
    fig.text(
        0.055,
        0.846,
        "200 synthetic tasks   •   173 standard families   •   "
        "Two wordings per task   •   Local evaluation",
        size=12,
        color=grey,
    )
    left = fig.add_axes((0.043, 0.245, 0.435, 0.46))
    left.axis("off")
    for x, label in zip(
        (0.025, 0.4, 0.69, 0.97), ("Phase", "Primary", "Rewrite", "Both right"), strict=True
    ):
        left.text(
            x,
            1.055,
            label,
            ha="left" if x == 0.025 else "right",
            color=grey,
            size=11,
            weight="bold",
            transform=left.transAxes,
        )
    for i, r in enumerate(entries):
        y = 0.87 - i * 0.23
        left.axhspan(y - 0.1, y + 0.1, color="#f2f6f9")
        for x, t in zip(
            (0.025, 0.4, 0.69, 0.97),
            (r.label, f"{r.main / 2:.1f}%", f"{r.rewrite / 2:.1f}%", f"{r.both / 2:.1f}%"),
            strict=True,
        ):
            left.text(
                x,
                y,
                t,
                color=colors[i],
                weight="bold" if x == 0.025 else "normal",
                ha="left" if x == 0.025 else "right",
                va="center",
                size=14,
            )
    left.set(xlim=(0, 1), ylim=(0, 1))
    axis = fig.add_axes((0.55, 0.238, 0.405, 0.48))
    axis.set_title("Correct by task  /  Primary", loc="left", pad=16, color=navy, weight="bold")
    for i, r in enumerate(entries):
        axis.bar(
            [k + (i - 1.5) * 0.198 for k in range(5)],
            [100 * v[i] for v in values],
            width=0.17,
            color=colors[i],
            label=r.label,
        )
    axis.set_xticks(range(5), ["Actor", "Two facts", "Table", "Units", "Citation"])
    axis.set(ylim=(0, 100), yticks=range(0, 101, 20))
    axis.set_yticklabels([str(y) + "%" for y in range(0, 101, 20)])
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e2ebef")
    axis.tick_params(length=0, colors=grey, pad=6)
    axis.spines[:].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.116), ncol=4, frameon=False)
    fig.text(
        0.055,
        0.073,
        "17 = frozen semantic candidate     /     17s = diagnostic control "
        "without semantic compression     /     40 tasks per category",
        color=grey,
        size=11,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def dashboard(root: Path) -> None:
    out = root / "p17results"
    obj = json.loads((out / "evaluation.json").read_text())
    factors = json.loads((root / "p17factor.json").read_text())
    primary = obj["primary"]
    stable = obj["controlled"]["without_semantic"]
    entries = []
    for p in LABELS:
        main = stable["primary"] if p == CONTROL else primary
        group = main["summary"] if p == CONTROL else main["summary"][p]
        alt = stable["paired"]["summary"] if p == CONTROL else obj["paired"]["summary"][p]
        k = "17" if p == CONTROL else p
        r = Entry(
            p,
            group["correct"],
            alt["correct"],
            main["formats"]["mc"][k]["correct"],
            main["formats"]["tf"][k]["correct"],
            obj["robustness"][p]["both_correct"],
            group["mean_tokens"],
        )
        if abs(r.score - group["score"]) > 1e-8:
            raise ValueError("Inconsistent scoring")
        entries.append(r)
    counts = [
        [primary["strata"][k][p]["correct"] for p in PHASES]
        + [stable["primary"]["strata"][k]["17"]["correct"]]
        for k in TYPES
    ]
    chart = out / "comparison.png"
    draw(entries, [[v / 40 for v in group] for group in counts], chart)
    status = "حفظ نسخهٔ قبلی" if obj["gate"]["decision"] == "retain" else "عبور از معیارها"
    parts = [
        f"<p><b>تصمیم آزمایش برای نسخهٔ ۱۷</b> | {status}</p>",
        (
            "<p>نسخهٔ 17s کنترل آزمایش است. انتخاب متن با امتیاز معنایی در آن خاموش است. "
            "بازنویسی‌ها همان ۲۰۰ مسئله‌اند و حجم نمونه را دو برابر نمی‌کنند. "
            "هیچ امتیازی از لیدربورد دریافت نشده است.</p>"
        ),
        results(entries),
        "<h2>تفکیک ۲۰۰ سؤال اصلی</h2>",
        comparisons(list(LABELS), [(name, 40, g) for name, g in zip(NAMES, counts, strict=True)]),
        (
            "<p>هر ۴۰ خانوادهٔ دیده‌نشده در بخش ارجاع سند قرار دارند. "
            "نتیجهٔ این ردیف را نمی‌توان به همهٔ مباحث استانداردهای جدید تعمیم داد.</p>"
        ),
    ]
    intervals = []
    for p in PHASES[:2]:
        stats = primary["tests"][p]
        lo, hi = stats["ci95"]["score"]
        intervals.append(
            [
                p,
                str(stats["gained"]),
                str(stats["lost"]),
                f"{stats['score_delta']:+.3f}",
                f"[{lo:+.3f}, {hi:+.3f}]",
                f"{stats['holm']:.3f}",
            ]
        )
    parts += [
        "<h2>تغییر فاز ۱۷ در برابر هر مرجع</h2>",
        table(["مرجع", "اصلاح", "خطای تازه", "اختلاف", "بازهٔ ۹۵٪", "p اصلاح‌شده"], intervals),
        (
            "<p>بازهٔ امتیاز از ۲۰ هزار بازنمونه‌گیری جفتی بر اساس خانوادهٔ استاندارد به دست آمد. "
            "آزمون مک‌نمار برای درستی پاسخ‌ها با روش هولم اصلاح شده است.</p>"
        ),
    ]
    parts += [
        "<h2>آزمایش تبدیل واحد</h2>",
        (
            "<p>در هر ردیف ۴۰ سؤال عددی یکسان با چهار ترکیب متن سند و دستور پاسخ بررسی شده‌اند. "
            "این تحلیل پس از مشاهدهٔ نتیجه انجام شد.</p>"
        ),
        comparisons(
            ["کنترل", "فقط متن جدید", "فقط دستور جدید", "هر دو تغییر"],
            [
                (name, 40, [v["correct"] for v in factors[k]["quantity"]["cells"].values()])
                for name, k in (("اصلی", "primary"), ("بازنویسی", "paired"))
            ],
        ),
    ]
    history = []
    for k in (*HISTORY, "all"):
        g = obj["history"][k]["summary"]
        ctrl = obj["controlled"]["history"][k]["summary"]["17"]
        history.append(
            (
                k if k != "all" else "مجموع",
                g["17"]["n"],
                [g[p]["correct"] for p in PHASES] + [ctrl["correct"]],
            )
        )
    parts += [
        "<h2>بازپخش شواهد مجموعه‌های تاریخی</h2>",
        comparisons(list(LABELS), history),
        "<p>این مجموعه‌ها برای بررسی افت عملکرد هستند. قبلاً دیده شده‌اند.</p>",
        "<h2>صد سؤال رسمی بدون برچسب</h2>",
        table(
            ["فاز", "فراخوانی", "توکن", "تغییر پاسخ فاز ۱۷"],
            [
                [
                    p,
                    str(obj["official"]["runs"][p]["audit"]["calls"]),
                    str(obj["official"]["runs"][p]["audit"]["tokens"]),
                    str(obj["official"]["drift"][p]["answers"]) if p != "17" else "0",
                ]
                for p in PHASES
            ],
        ),
        "<p>فایل رسمی برای بررسی قالب و هزینه اجرا شده است. تغییر پاسخ نشانهٔ درستی آن نیست.</p>",
    ]
    image = base64.b64encode(chart.read_bytes()).decode()
    (out / "dashboard.html").write_text(page("مقایسهٔ فازهای ۱۳، ۱۶ و ۱۷", "".join(parts), image))


if __name__ == "__main__":
    dashboard(Path("../runs"))
