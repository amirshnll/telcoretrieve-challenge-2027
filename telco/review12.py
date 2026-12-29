import argparse
import json
from html import escape
from pathlib import Path

from matplotlib import pyplot as plt

from telco.contrast12 import PHASES
from telco.dashboard import STYLE, metric, number, table

Names = dict[str, dict[str, float]]
LABELS = {
    "actor": "عامل انجام کار",
    "quantity": "مقدار عددی",
    "definition": "تعریف",
    "field": "مقدار جدول",
    "single": "نفی ساده",
    "double": "نفی مضاعف",
    "choice": "انتخاب فعل",
    "force": "الزام یا اجازه یا توصیه",
    "mc": "چهارگزینه‌ای",
    "tf": "درست‌وغلط",
    "modal": "افعال وجهی",
    "general": "عمومی",
    "prev9": "فاز ۹",
    "prev10": "فاز ۱۰",
    "prev11": "فاز ۱۱",
    "multi": "دو شاهد",
    "probes": "آزمون تکمیلی",
    "rewrite": "بازنویسی",
}
HISTORY = ("prev9", "prev10", "prev11", "multi", "probes", "rewrite")


def line(values: list[str]) -> str:
    return "<tr>" + "".join("<td>" + escape(s) + "</td>" for s in values) + "</tr>"


def title(passed: bool) -> str:
    return "فاز ۱۲ از معیارهای داخلی عبور کرد" if passed else "فاز ۹ همچنان نسخهٔ پیشنهادی است"


def summary(rows: Names) -> str:
    text = ""
    for p in PHASES:
        s = rows[p]
        text += line(
            [
                number(int(p)),
                number(int(s["correct"])),
                metric(s["accuracy"]),
                metric(s["mean_tokens"]),
                metric(s["score"]),
            ]
        )
    return table(["فاز", "پاسخ درست", "دقت ٪", "میانگین توکن", "امتیاز محلی"], text)


def compact(label: str, rows: Names) -> str:
    return line(
        [
            LABELS.get(label, label),
            number(int(rows["9"]["n"])),
            *[number(int(rows[p]["correct"])) for p in PHASES],
        ]
    )


def chart(folder: Path) -> None:
    doc = json.loads((folder / "evaluation.json").read_text())
    main = doc["panels"]["primary"]
    rows = main["summary"]
    colors = ["#576e86", "#ba6413", "#7053a5", "#00816c"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle(
        "TelcoRetrieve   /   Release 19     •     300 held-out questions",
        fontsize=17,
        fontweight="bold",
    )
    a, b, c, d = axes.flat
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    for p, color in zip(PHASES, colors, strict=True):
        x, y = rows[p]["mean_tokens"], rows[p]["accuracy"]
        a.scatter(x, y, color=color, s=110)
        a.annotate(
            "P" + p,
            (x, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=color,
            fontweight="bold",
        )
    a.margins(0.21)
    a.set(xlabel="Mean prompt tokens", ylabel="Accuracy (%)", title="Accuracy and prompt cost")
    rects = b.bar(PHASES, [rows[p]["score"] for p in PHASES], color=colors, width=0.64)
    b.set(ylim=(0, 100), xlabel="Phase", title="Local score")
    b.bar_label(rects, fmt="%.2f", padding=3)
    for i, (p, color) in enumerate(zip(PHASES, colors, strict=True)):
        c.bar(
            [j + 0.2 * (i - 1.5) for j in range(3)],
            [
                main[t][k][p]["accuracy"]
                for t, k in (("domains", "general"), ("domains", "modal"), ("strata", "double"))
            ],
            width=0.19,
            label="P" + p,
            color=color,
        )
    c.set_xticks(range(3), ["General", "Modal", "Double negation"])
    c.set(ylim=(0, 116), ylabel="Accuracy (%)", title="Performance by task")
    c.legend(ncol=4, loc="upper center", frameon=False)
    bins = main["confidence"]["bins"].values()
    d.plot([0.2, 1], [0.2, 1], color="#93a2af", ls="--")
    d.scatter(
        [v["probability"] for v in bins],
        [v["accuracy"] for v in bins],
        s=[15 + v["count"] * 1.6 for v in bins],
        alpha=0.85,
        color=colors[-1],
    )
    d.set(
        xlim=(0.18, 1.04),
        ylim=(-0.02, 1.04),
        xlabel="Mean predicted probability",
        ylabel="Observed accuracy",
        title="P12 label confidence by bin (size = count)",
    )
    fig.savefig(folder / "comparison.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def dashboard(folder: Path) -> str:
    doc = json.loads((folder / "evaluation.json").read_text())
    panels = doc["panels"]
    main = panels["primary"]
    rows = main["summary"]
    confidence = main["confidence"]
    head = ["گروه", "تعداد", *[f"فاز {number(int(p))}" for p in PHASES]]
    body = "".join(
        compact(k, v) for t in ("formats", "domains", "strata") for k, v in main[t].items()
    )
    history = "".join(compact(k, panels[k]["summary"]) for k in HISTORY)
    changes = official = mistakes = routes = hardware = ""
    for k, item in doc["primary_tests"].items():
        low, high = item["ci95"]["accuracy_pp"]
        changes += line(
            [
                number(int(k)),
                number(item["gained"]),
                number(item["lost"]),
                metric(item["pp"]),
                metric(low) + " تا " + metric(high),
                f"{item['holm']:.5g}",
            ]
        )
    counts = panels["official"]
    for p in PHASES:
        run = counts["runs"][p]
        official += line(
            [
                number(int(p)),
                number(run["audit"]["calls"]),
                number(run["audit"]["tokens"]),
                number(run["answer_changes_vs9"]),
                metric(run["metrics"]["seconds"]),
            ]
        )
        rec = rows[p]
        mistakes += line(
            [
                number(int(p)),
                number(rec["fp"]),
                number(rec["fn"]),
                *[
                    number(rec["errors"].get(s, 0))
                    for s in ("retrieval", "compression", "generator", "unknown")
                ],
            ]
        )
        run = main["runs"][p]
        hardware += line(
            [
                number(int(p)),
                number(run["peak_context"]),
                metric(run["metrics"]["retrieval_s"]),
                metric(run["metrics"]["generation_s"]),
                metric(run["metrics"]["seconds"]),
            ]
        )
    for key, value in main["by_route"].items():
        routes += compact(key, value)
    gap = main["domains"]["general"]
    dual = panels["multi"]
    old = dual["runs"]["11"]["both_retained"]
    new = dual["runs"]["12"]["both_retained"]
    return (
        '<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width, initial-scale=1"><title>نتایج فاز '
        f"دوازدهم</title><style>{STYLE}td{{unicode-bidi:isolate}} tr:last-child td"
        f"{{font-weight:bold}}@media print{{section{{break-inside:avoid}}}}</style><main>\n"
        f'<header><bdi>TelcoRetrieve / Release 19</bdi><h1>{title(doc["gate"]["passed"])}'
        "</h1>\n"
        "<p>مقایسهٔ چهار اجرای زنده روی ۳۰۰ سؤال مصنوعی. در هر آزمایش برای هر سؤال فقط یک "
        "بار از مدل پاسخ گرفته شد. امتیازها محلی‌اند. هیچ پاسخی به مسابقه ارسال نشد.</p>"
        "</header>\n"
        f"<section><h2>آزمون جدید</h2>{summary(rows)}\n"
        "<p>۲۹۳ خانوادهٔ استاندارد و ۳۰۰ شاهد یکتا. خانواده‌های توسعه کنار گذاشته شدند. "
        "خانواده‌های استاندارد در ارزیابی‌های قبلی سابقه دارند. این مجموعه توزیع سؤالات "
        "رسمی را تضمین نمی‌کند.</p>\n"
        "<p>امتیاز ترکیبی از ۷۰ درصد دقت و ۳۰ درصد کارایی توکن است. فازهای روی مرز پارتو با "
        "معیار دقت بالاتر، توکن کمتر و امتیاز بالاتر شامل "
        f'{" و ".join(number(int(k)) for k in doc["pareto"])} هستند.</p></section>\n'
        "<section><h2>تغییر فاز ۱۲ در مقایسه با هر نسخه</h2>"
        f"""{table(
            [
                "مرجع",
                "اصلاح",
                "خطای تازه",
                "تغییر واحد درصد",
                "بازهٔ ۹۵٪",
                "p اصلاح‌شده",
            ],
            changes,
        )}\n"""
        "<p>مک‌نمار دقیق و اصلاح هولم برای سه مقایسهٔ اصلی. بازه‌های جداگانه با ۲۰ هزار "
        "بازنمونه‌گیری زوجی بر اساس خانوادهٔ استاندارد محاسبه شده‌اند. تفکیک زیرگروه‌ها "
        "توصیفی است.</p></section>\n"
        f"<section><h2>تعداد پاسخ درست در هر گروه</h2>{table(head, body)}\n"
        "<p>گروه‌ها هم‌پوشانی دارند. نفی مضاعف بخشی از سؤالات افعال وجهی است.</p></section>\n"
        "<section><h2>تحلیل خطا</h2>"
        f"""{table(
            [
                "فاز",
                "مثبت کاذب",
                "منفی کاذب",
                "بازیابی",
                "فشرده‌سازی",
                "مدل پاسخ‌گو",
                "نامعلوم",
            ],
            mistakes,
        )}\n"""
        "<p>در بخش عمومی، تعداد مثبت کاذب از فاز ۹ تا ۱۲ به ترتیب "
        f'{"، ".join(number(gap[p]["fp"]) for p in PHASES)} بود. تشخیص منشأ خطا بر اساس حضور '
        "شاهد مرجع در بازیابی و پرامپت انجام شده و رابطهٔ علّی را اثبات نمی‌کند.</p>"
        "</section>\n"
        "<section><h2>اعتماد به پاسخ</h2><p>از احتمال نسبی همان یک خروجی میان گزینه‌های "
        f'مجاز استفاده شد. در {number(confidence["high_confidence"])} پاسخ با احتمال حداقل '
        f'۹۰ درصد، {number(confidence["high_confidence_errors"])} پاسخ اشتباه بود. خطای '
        f'کالیبراسیون در ده بازه برابر {metric(100 * confidence["ece"])} واحد درصد و امتیاز '
        f'بریر برای درستی پاسخ {confidence["brier"]:.4f} است.</p>\n'
        f"{table(head, routes)}<p>ردیف تعارض نشانهٔ اختلاف احتمالی میان شواهد است. این هشدار "
        "به‌تنهایی تناقض واقعی را اثبات نمی‌کند. در آزمون کنترل‌شدهٔ جداگانه برای افعال "
        "وجهی، همهٔ تغییرهای عمدی تشخیص داده شدند و تکرار متن هشدار نداد.</p></section>\n"
        f"<section><h2>کنترل نسخه‌های قبلی</h2>{table(head, history)}\n"
        "<p>در فاز ۱۲، رتبه‌بندی ذخیره‌شدهٔ فاز ۹ با جست‌وجوی تکمیلی در صورت نیاز بازپخش "
        "شد. مجموعهٔ دوشاهدی در توسعه استفاده شد. تعداد پرامپت‌هایی که هر دو شاهد را نگه "
        f"داشتند از {number(old)} در فاز ۱۱ به {number(new)} رسید.</p>\n"
        f"""{table(
            head,
            compact('دوبندی', dual['strata']['actor'])
            + compact('دوجدولی', dual['strata']['field']),
        )}\n"""
        "<p>پذیرش داخلی مستلزم حفظ دقت و امتیاز در برابر هر سه نسخه، حفظ دقت و تعداد مثبت "
        "کاذب عمومی نسبت به فاز ۹ و حفظ دقت فاز ۹ در چهار کنترلِ مجموعه‌های قبلی و بازنویسی "
        "است.</p></section>\n"
        "<section><h2>زمان اجرای آزمون جدید، ثانیه</h2>"
        f'{table(["فاز", "بیشینه توکن شاهد", "بازیابی", "تولید", "زمان سپری‌شده"], hardware)}\n'
        "<p>بازیابی و تولید هم‌پوشانی زمانی دارند. اجرای فاز ۱۲ زمان بارگذاری اولیهٔ مدل "
        "پاسخ‌گو را حساب نمی‌کند. بار هم‌زمان سرور متفاوت بوده است. این زمان‌ها معیار قطعی "
        "مقایسهٔ سرعت نیستند.</p></section>\n"
        "<section><h2>۱۰۰ سؤال رسمی بدون کلید پاسخ</h2>"
        f"""{table(
            [
                "فاز",
                "فراخوانی",
                "توکن کل",
                "پاسخ متفاوت با ۹",
                "زمان، ثانیه",
            ],
            official,
        )}\n"""
        "<p>تغییر پاسخ با افزایش دقت یکسان نیست. دقت و امتیاز رسمی مشخص نیست.</p></section>"
        "</main></html>"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    chart(folder)
    (folder / "dashboard.html").write_text(dashboard(folder))
