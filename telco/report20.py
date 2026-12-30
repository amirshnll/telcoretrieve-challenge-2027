import base64
import json
from dataclasses import dataclass
from pathlib import Path

from matplotlib import pyplot as plt

from telco.audit20 import LABELS
from telco.phase20 import NEW
from telco.review14 import page, table


@dataclass(frozen=True)
class Row:
    name: str
    mean: float
    tf: int
    neg: int
    confirm: int
    primary: int
    stress: int
    history: int
    first: int
    same: int
    invariant: int
    score: float

    def __post_init__(self) -> None:
        if not (
            self.name in LABELS
            and 0 < self.mean <= 4096
            and 0 <= self.score <= 100
            and all(0 <= n <= 100 for n in (self.tf, self.neg, self.confirm))
            and all(0 <= n <= 200 for n in (self.primary, self.stress))
            and 0 <= self.history <= 1820
            and 0 <= self.invariant <= self.first <= 50
            and 0 <= self.same <= 155
        ):
            raise ValueError("Invalid benchmark")


def review(rows: list[Row]) -> str:
    return table(
        ["نسخه", "میانگین توکن", "آزمون قبلی", "همهٔ چرخش‌ها", "بدون تغییر در هیچ چرخشی"],
        [
            [x.name, f"{x.mean:.2f}", f"{x.first}/50", f"{x.same}/155", f"{x.invariant}/50"]
            for x in rows
        ],
    )


def draw(rows: list[Row], path: Path) -> None:
    if tuple(x.name for x in rows) != LABELS:
        raise ValueError("Missing version")
    navy = "#152f47"
    muted = "#52677a"
    colors = ["#174b75", "#6386a1", "#6386a1", "#bf661f", "#007974", "#007974"]
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 5.5), facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.97, top=0.69, bottom=0.18, wspace=0.31)
    fig.text(0.05, 0.88, "TelcoRetrieve   /   Phase 20", size=21, weight="bold", color=navy)
    fig.text(
        0.05,
        0.80,
        "Official cost and option stability              Synthetic accuracy on paired statements",
        size=12,
        color=muted,
    )
    labels = ["Mean tokens", "Same choice / 155", "Original TF / 100", "Negated TF / 100"]
    limits = [(90, 135), (80, 121), (65, 105), (30, 99)]
    for j, ax in enumerate(axes):
        vals = [(x.mean, x.same, x.tf, x.neg)[j] for x in rows]
        ax.set_xlim(*limits[j])
        ax.set_ylim(5.6, -0.6)
        ax.set_yticks(range(6), [x.name if not j else "" for x in rows])
        ax.grid(axis="x", color="#dce4ec")
        ax.axhline(2.5, color="#cbd6db")
        if not j:
            ax.axvline(100, color="#9b432e", ls="--", lw=1.3)
        ax.tick_params(length=0, pad=8, colors=muted)
        ax.spines[:].set_visible(False)
        ax.set_title(labels[j], loc="left", pad=15, color=navy, weight="bold")
        for i, v in enumerate(vals):
            ax.scatter(v, i, s=68, color=colors[i], zorder=4)
            ax.annotate(
                f"{v:.2f}" if not j else str(int(v)),
                (v, i),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=navy,
                fontsize=11,
            )
    fig.text(
        0.05,
        0.035,
        "Dashed line = 100 tokens. All cyclic shifts of 50 items. Official accuracy is unknown.",
        color=muted,
        size=11,
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def placements(data: dict[str, dict[str, int]]) -> str:
    if set(data) != set(LABELS) or any(
        row["attempts"] != 410 or row["pairs"] != 310 for row in data.values()
    ):
        raise ValueError("Invalid coverage")
    return table(
        ["نسخه", "درست در همهٔ جایگاه‌ها", "کل پاسخ صحیح", "پاسخ یکسان"],
        [
            [
                k,
                str(data[k]["always"]) + "/100",
                str(data[k]["correct"]) + "/410",
                str(data[k]["same"]) + "/310",
            ]
            for k in LABELS
        ],
    )


def publish(out: Path) -> None:
    obj = json.loads((out / "study.json").read_text())
    v = obj["validation"]
    order = obj["rotation"]
    market = obj["official"]
    rows = []
    for k in LABELS:
        t = order[k]
        totals = [v[s]["summary"][k]["correct"] for s in ("primary", "stress", "history")]
        forms = [v[s]["formats"]["tf"][k]["correct"] for s in ("primary", "stress", "confirmation")]
        row = Row(
            k,
            market[k]["costs"]["mean"],
            forms[0],
            forms[1],
            forms[2],
            totals[0],
            totals[1],
            totals[2],
            t["first"],
            t["same"],
            t["all"],
            v["confirmation"]["summary"][k]["score"],
        )
        print(row)
        rows.append(row)
    placed = {
        k: json.loads((out.parent / ("p20cycle" + k) / "report.json").read_text()) for k in LABELS
    }
    (out / "placements.json").write_text(json.dumps(placed, indent=2) + "\n")
    chart = out / "comparison.png"
    draw(rows, chart)
    body = [
        "<h2>۱۰۰ سؤال رسمی بدون کلید پاسخ</h2>",
        review(rows),
        (
            "<p>میانگین با شمارش کل پرامپت واقعی محاسبه شد. برای هر سؤال چندگزینه‌ای "
            "همهٔ چرخش‌های غیرصفر را با شواهد یکسان بررسی کردیم. هر بار گزینهٔ انتخابی "
            "را بر اساس متن آن با پاسخ اولیه مقایسه کردیم. این ۱۵۵ مقایسه از ۵۰ سؤال "
            "به دست آمده‌اند. هر اجرا مستقل بود و پاسخ‌ها با هم ترکیب نشدند.</p>"
        ),
        "<h2>دقت داخلی روی شواهد جدید</h2>",
        table(
            ["نسخه", "درست و غلط", "گزارهٔ منفی", "هر دو درست", "اصلی", "تغییریافته", "تاریخی"],
            [
                [
                    x.name,
                    f"{x.tf}%",
                    f"{x.neg}%",
                    str(obj["pair"][x.name]["tf_both"]) + "/100",
                    f"{x.primary}/200",
                    f"{x.stress}/200",
                    f"{x.history}/1820",
                ]
                for x in rows
            ],
        ),
        (
            "<p>مجموعهٔ اصلی شامل ۲۰۰ سؤال مصنوعی است. در نسخهٔ تغییریافته، برای همان "
            "شواهد، ۱۰۰ گزاره را منفی و گزینه‌های ۱۰۰ سؤال دیگر را جابه‌جا کردیم. "
            "در آمار تاریخی، داده‌های قدیمی صرفاً برای کشف افت استفاده شدند.</p>"
        ),
        "<h2>آزمون تأییدی با ۲۰۰ شاهد جداگانه</h2>",
    ]
    details = []
    for x in rows:
        k = x.name
        g = obj["confirmation_groups"]
        details.append(
            [
                k,
                str(g["mc"][k]["correct"]) + "/100",
                str(g["positive_form"][k]["correct"]) + "/50",
                str(g["negated"][k]["correct"]) + "/50",
                f"{x.confirm}%",
                f"{v['confirmation']['summary'][k]['accuracy']:.1f}%",
                f"{v['confirmation']['summary'][k]['mean_tokens']:.2f}",
                f"{x.score:.3f}",
            ]
        )
    body += [
        table(
            [
                "نسخه",
                "چندگزینه‌ای",
                "بدون نفی افزوده",
                "با نفی افزوده",
                "کل درست و غلط",
                "کل دقت",
                "توکن",
                "امتیاز داخلی",
            ],
            details,
        ),
        (
            "<p>برای حفظ جدایی منابع از ۲۰ سؤال عددی، ۶۰ ارجاع به سند و ۴۰ سؤال از هر "
            "یک از سه گروه جدول، تعریف و وظایف استفاده شد. این امتیازها از کلیدهای "
            "مصنوعی به دست آمده‌اند. هیچ پاسخی در مسابقه ثبت نشده است.</p>"
        ),
        "<h2>تغییر دقت درست و غلط نسبت به 18a</h2>",
    ]
    effects = []
    for k in NEW:
        for name, title in (("primary", "اصلی"), ("stress", "منفی"), ("confirmation", "تأییدی")):
            diff = v[name]["tf_changes"][k]["18a"]
            lo, hi = diff["ci95"]["accuracy_pp"]
            effects.append(
                [
                    k,
                    title,
                    str(diff["gained"]),
                    str(diff["lost"]),
                    f"{diff['accuracy_pp']:+.1f}",
                    f"[{lo:+.1f}, {hi:+.1f}]",
                    f"{diff['p_exact']:.4f}",
                ]
            )
    body += [
        table(
            ["نسخه", "مجموعه", "اصلاح", "خطای تازه", "واحد درصد", "بازهٔ ۹۵٪", "مقدار p"], effects
        ),
        (
            "<p>بازه‌ها از ۲۰٬۰۰۰ بازنمونه‌گیری در سطح خانوادهٔ استاندارد حاصل شدند. "
            "مقدار p مربوط به آزمون دقیق مک‌نمار است و برای تعدد مقایسه‌ها اصلاح نشده است. "
            "درصدها را به توزیع واقعی مسابقه تعمیم ندهید.</p>"
        ),
        "<h2>تصمیم برای جایگزینی نسخهٔ مرجع</h2>",
        table(
            ["نسخه", "بهبود درست و غلط", "تغییر پایداری اولیه", "تغییر پایداری کل", "تأیید نهایی"],
            [
                [
                    k,
                    str(obj["release"][k]["tf_delta"]),
                    str(obj["release"][k]["first_delta"]),
                    str(obj["release"][k]["cyclic_delta"]),
                    "بله" if obj["release"][k]["confirmed"] else "خیر",
                ]
                for k in NEW
            ],
        ),
        (
            "<p>اختلاف‌ها برحسب تعداد و در مقایسه با بهترین مرجع هر ستون هستند. "
            "معیار داخلی شامل کاهش هزینه به زیر ۱۰۰ توکن، بهبود درست و غلط و پایداری، "
            "حفظ دقت هر دو نگارش، تکرارپذیری و تأیید روی مجموعهٔ مستقل است.</p>"
        ),
    ]
    section = [
        "<h2>پایداری در ۱۰۰ سؤال چندگزینه‌ای دارای کلید</h2>",
        placements(placed),
        (
            "<p>با احتساب ترتیب اولیه، ۴۱۰ اجرا روی ۱۰۰ سؤال انجام شد. "
            "همهٔ جایگاه‌های هر گزینه پوشش داده شدند. ۳۱۰ مقایسه، چرخش‌های "
            "هر سؤال را با ترتیب اولیهٔ همان سؤال می‌سنجند.</p>"
        ),
    ]
    body.extend(section)
    image = base64.b64encode(chart.read_bytes()).decode()
    (out / "overview.html").write_text(page("گزارش فاز ۲۰", "".join(body), image))


if __name__ == "__main__":
    publish(Path("../runs/p20results"))
