import base64
import json
from dataclasses import dataclass
from pathlib import Path

from matplotlib import pyplot as plt

from telco.phase19 import KEYS, NAMES
from telco.review14 import page, table


@dataclass(frozen=True)
class Row:
    name: str
    main: int
    rewrite: int
    transfer: int
    history: int
    transfer_cost: float
    public_cost: float
    score: float
    changes: int
    stable: int

    def __post_init__(self) -> None:
        if not (
            all(0 <= n <= 200 for n in (self.main, self.rewrite, self.transfer))
            and 0 <= self.history <= 1820
            and 0 < self.transfer_cost <= 4096
            and 0 < self.public_cost <= 4096
            and 0 <= self.score <= 100
            and 0 <= self.changes <= 100
            and 0 <= self.stable <= 50
        ):
            raise ValueError("Invalid performance data")


def accuracy_table(rows: list[Row]) -> str:
    return table(
        ["نسخه", "اصلی", "بازنویسی", "تأییدی", "توکن تأییدی", "امتیاز تأییدی", "تاریخی"],
        [
            [
                r.name,
                f"{r.main / 2:.1f}%",
                f"{r.rewrite / 2:.1f}%",
                f"{r.transfer / 2:.1f}%",
                f"{r.transfer_cost:.2f}",
                f"{r.score:.3f}",
                f"{r.history}/1820",
            ]
            for r in rows
        ],
    )


def official_table(rows: list[Row]) -> str:
    return table(
        [
            "نسخه",
            "میانگین توکن",
            "بهره‌وری",
            "تغییر پاسخ نسبت به 18a",
            "پاسخ یکسان پس از جابه‌جایی گزینه‌ها",
        ],
        [
            [
                r.name,
                f"{r.public_cost:.2f}",
                f"{85000 / (850 + r.public_cost):.2f}%",
                f"{r.changes}/100",
                f"{r.stable}/50",
            ]
            for r in rows
        ],
    )


def draw(rows: list[Row], out: Path) -> None:
    if len(rows) != 5:
        raise ValueError("Missing version")
    navy = "#152f47"
    muted = "#476477"
    colors = ["#7794ac", "#355978", "#bd7532", "#816ba5", "#007e72"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.69, bottom=0.22, wspace=0.31)
    fig.text(0.05, 0.89, "TelcoRetrieve   /   Phase 19", weight="bold", size=19, color=navy)
    fig.text(
        0.05,
        0.806,
        "Public inputs have no answer key. Accuracy uses a synthetic test.",
        size=11,
        color=muted,
    )
    for i, ax in enumerate(axes):
        vals = [x.public_cost if not i else x.transfer / 2 for x in rows]
        low = min(vals) - 5
        high = max(vals) + 6
        if not i:
            ax.axvline(100, color="#9b432e", ls="--", lw=1.4)
            low = min(90, low)
        ax.set_xlim(low, high)
        bars = ax.barh([x.name for x in rows], vals, color=colors, height=0.58)
        ax.bar_label(bars, fmt="%.1f%%" if i else "%.2f", padding=5, color=navy, size=11)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4ec")
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.spines[:].set_visible(False)
        ax.set_title(
            ("Mean tokens   /   100 official" if not i else "Accuracy   /   200 confirmation"),
            loc="left",
            pad=16,
            color=navy,
            weight="bold",
        )
    fig.text(
        0.05,
        0.059,
        "Dashed line = 100 tokens. Zoomed axes. Official accuracy is unknown.",
        size=10,
        color=muted,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def publish(root: Path) -> None:
    out = root / "p19results"
    obj = json.loads((out / "study.json").read_text())
    rows = []
    data = obj["candidates"]
    for name, key in zip(("17s", "18a", *NAMES), ("17s", "18a", *KEYS), strict=True):
        base = name in ("17s", "18a")
        g = data["19c" if base else name]
        tag = name if base else "19"
        main, alt, extra, history = [
            g[x]["summary"][tag] for x in ("main", "alt", "transfer", "history")
        ]
        cost = (
            obj["controls"][name]["tokens"] / 100
            if base
            else g["official"]["run"]["metrics"]["mean_tokens"]
        )
        changes = 0 if base else g["official"]["drift"]["18a"]["answers"]
        rows.append(
            Row(
                name,
                main["correct"],
                alt["correct"],
                extra["correct"],
                history["correct"],
                extra["mean_tokens"],
                cost,
                extra["score"],
                changes,
                obj["rotation"][key]["same_choice"],
            )
        )
    chart = out / "comparison.png"
    draw(rows, chart)
    body = [
        "<h2>۱۰۰ سؤال رسمی بدون کلید پاسخ</h2>",
        official_table(rows),
        (
            "<p>در هر اجرا به ازای هر سؤال یک فراخوانی انجام شد. تغییر "
            "پاسخ به معنی بهبود دقت نیست. آزمون ترتیب گزینه‌ها در اجرای "
            "جداگانه روی ۵۰ سؤال چندگزینه‌ای انجام شد. هیچ فایلی در "
            "مسابقه ثبت نشد.</p>"
        ),
        "<h2>اعتبارسنجی داخلی</h2>",
        accuracy_table(rows),
        (
            "<p>مجموعهٔ اصلی ۲۰۰ سؤال دارد. در بازنویسی، متن سؤال و جای "
            "گزینه‌ها عوض شد. نسخهٔ 19c پس از بررسی آزمون اصلی طراحی شد. "
            "آزمون تأییدی آن ۲۰۰ سؤال دیگر با قطعه‌ها و شواهد جداگانه "
            "است. خانواده‌های استاندارد در این آزمون قبلاً دیده شده‌اند. "
            "امتیازها با فرمول مسابقه و کلید مصنوعی محاسبه شده‌اند.</p>"
        ),
    ]
    checks = []
    for name in NAMES:
        g = data[name]
        diff = g["transfer"]["changes"]["18a"]
        lo, hi = diff["ci95"]["accuracy_pp"]
        checks.append(
            [
                name,
                str(g["transfer"]["reduced"]),
                str(diff["gained"]),
                str(diff["lost"]),
                f"{diff['accuracy_pp']:+.1f}",
                f"[{lo:+.2f}, {hi:+.2f}]",
                "قبول" if g["gate"]["confirmed"] else "رد",
            ]
        )
    body += [
        "<h2>مقایسهٔ تأییدی با 18a</h2>",
        table(
            ["نسخه", "پرامپت متفاوت", "اصلاح", "خطای تازه", "تغییر دقت", "بازهٔ ۹۵٪", "شرط انتشار"],
            checks,
        ),
        (
            "<p>تغییر دقت بر حسب واحد درصد است. شرط انتشار شامل میانگین "
            "زیر ۱۰۰ توکن روی فایل رسمی، حفظ دقت در هر دو نگارش و آزمون "
            "تأییدی نسبت به هر دو مرجع، حفظ پاسخ صحیح مشترک و عملکرد "
            "تاریخی نسبت به 18a و تکرارپذیری است. این شرط داخلی است.</p>"
        ),
        "<h2>پاسخ‌های درست در مجموعه‌های قبلی</h2>",
    ]
    hist = []
    for i in range(9, 17):
        key = "prev" + str(i)
        old = data["19c"]["older"][key]
        hist.append(
            [
                str(i),
                str(old["18a"]["n"]),
                *[str(old[p]["correct"]) for p in ("17s", "18a")],
                *[str(data[n]["older"][key]["19"]["correct"]) for n in NAMES],
            ]
        )
    body += [
        table(["فاز", "تعداد", "17s", "18a", *NAMES], hist),
        (
            "<p>مجموعهٔ فاز ۱۶ در انتخاب تنظیمات استفاده شد. داده‌های "
            "تاریخی برای تشخیص افت هستند. برای نتایج تفکیکی و تحلیل "
            "تغییرات به فایل‌های همراه مراجعه کنید.</p>"
        ),
    ]
    image = base64.b64encode(chart.read_bytes()).decode()
    (out / "overview.html").write_text(page("گزارش فاز ۱۹", "".join(body), image))


if __name__ == "__main__":
    publish(Path("../runs"))
