import argparse
import json
from html import escape
from pathlib import Path

from matplotlib import pyplot as plt

from telco.contrast13 import PHASES
from telco.dashboard import STYLE, metric, number, table
from telco.review12 import LABELS

Names = dict[str, dict[str, float]]
NAMES = {
    **LABELS,
    "conversion": "تبدیل واحد",
    "tables": "دوجدولی",
    "clauses": "دوبندی",
    "paired": "دو شاهد",
    "prev12": "فاز ۱۲",
    "old120": "فاز ۱۰ بخش اول",
    "old80": "فاز ۱۰ بخش دوم",
    "eleven": "مسیر عمومی فاز ۱۱",
    "column": "ستون مشخص",
    "dual": "تطبیق دو شاهد",
    "number": "مقدار عددی",
    "conflict": "اختلاف مقدار",
    "binary": "درست‌وغلط",
}
HISTORICAL = ("prev9", "prev10", "prev11", "prev12", "probes", "rewrite")


def line(values: list[str]) -> str:
    return "<tr>" + "".join("<td>" + escape(s) + "</td>" for s in values) + "</tr>"


def percent(value: float) -> str:
    return metric(100 * value) + "٪"


def headline(passed: bool) -> str:
    return "فاز ۱۳ از معیارهای داخلی عبور کرد" if passed else "فاز ۹ همچنان نسخهٔ اصلی است"


def scoreboard(rows: Names) -> str:
    text = ""
    for p in PHASES:
        s = rows[p]
        text += line(
            [
                number(int(p)),
                number(int(s["correct"])),
                metric(s["accuracy"]),
                number(int(s["tokens"])),
                metric(s["mean_tokens"]),
                metric(s["score"]),
            ]
        )
    return table(["فاز", "پاسخ درست", "دقت ٪", "کل توکن", "میانگین توکن", "امتیاز محلی"], text)


def compact(label: str, rows: Names) -> str:
    return line(
        [
            NAMES.get(label, label),
            number(int(rows["9"]["n"])),
            *[number(int(rows[p]["correct"])) for p in PHASES],
        ]
    )


def chart(folder: Path) -> None:
    doc = json.loads((folder / "evaluation.json").read_text())
    main = doc["panels"]["primary"]
    rows = main["summary"]
    colors = ["#59728b", "#b96213", "#7956ac", "#168477", "#154368"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    fig.suptitle(
        "TelcoRetrieve   /   Release 19     •     320 held-out questions",
        fontsize=17,
        fontweight="bold",
    )
    a, b, c, d = axes.flat
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    for ax, key, title in (
        (a, "accuracy", "Accuracy (%)"),
        (b, "mean_tokens", "Mean prompt tokens"),
    ):
        values = [rows[p][key] for p in PHASES]
        rects = ax.bar(PHASES, values, color=colors, width=0.65)
        ax.set(ylim=(0, max(values) * 1.18), xlabel="Phase", title=title)
        ax.bar_label(rects, fmt="%.2f", padding=3)
    for i, (p, color) in enumerate(zip(PHASES, colors, strict=True)):
        c.bar(
            [j + 0.18 * (i - 2) for j in range(3)],
            [main["domains"][k][p]["accuracy"] for k in ("general", "modal", "paired")],
            width=0.17,
            label="P" + p,
            color=color,
        )
    c.set_xticks(range(3), ["General", "Modal", "Two sources"])
    c.set(ylim=(0, 120), ylabel="Accuracy (%)", title="Performance by task")
    c.legend(ncol=5, loc="upper center", frameon=False)
    d.plot([0.2, 1], [0.2, 1], color="#93a2af", ls="--")
    for mode, color, marker in (("raw", colors[1], "o"), ("scaled", colors[-1], "s")):
        stats = main["confidence"][mode]
        bins = stats["bins"].values()
        d.scatter(
            [v["probability"] for v in bins],
            [v["accuracy"] for v in bins],
            s=[15 + v["count"] * 0.85 for v in bins],
            alpha=0.85,
            color=color,
            marker=marker,
            label=f"{mode.title()}   ECE {100 * stats['ece']:.1f}%",
        )
    d.legend(loc="upper left", frameon=False)
    d.set(
        xlim=(0.17, 1.05),
        ylim=(-0.02, 1.06),
        xlabel="Mean predicted probability",
        ylabel="Observed accuracy",
        title="P13 label confidence by bin (size = count)",
    )
    fig.savefig(folder / "comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def dashboard(folder: Path) -> str:
    doc = json.loads((folder / "evaluation.json").read_text())
    panels = doc["panels"]
    main = panels["primary"]
    rows = main["summary"]
    head = ["گروه", "تعداد", *[f"فاز {number(int(p))}" for p in PHASES]]
    body = "".join(
        compact(k, v) for t in ("formats", "domains", "strata") for k, v in main[t].items()
    )
    history = "".join(compact(k, panels[k]["summary"]) for k in HISTORICAL)
    changes = official = mistakes = routes = hardware = dual = calibration = development = ""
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
                number(run["changed_answers_vs9"]),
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
        pair = doc["dual"][p]
        dual += line(
            [
                number(int(p)),
                number(pair["retrieved"]),
                number(pair["retained"]),
                number(pair["correct"]),
            ]
        )
    for key, value in main["route_scores"].items():
        routes += compact(key, value)
    for k, v in doc["decision"]["candidates"].items():
        development += line(
            [
                k,
                number(v["correct"]),
                number(v["fp"]),
                number(v["fn"]),
                number(v["tokens"]),
                metric(v["score"]),
            ]
        )
    for group, values in (
        ("همه", main["confidence"]),
        ("چهارگزینه‌ای", main["confidence_by_type"]["mc"]),
        ("درست‌وغلط", main["confidence_by_type"]["tf"]),
    ):
        for mode, label in (("raw", "خام"), ("scaled", "اصلاح‌شده")):
            item = values[mode]
            calibration += line(
                [
                    group,
                    label,
                    percent(item["ece"]),
                    f"{item['brier']:.4f}",
                    number(item["high_confidence"]),
                    number(item["high_confidence_errors"]),
                ]
            )
    control = doc["attribution"]
    outcomes = control["counts"]
    header = doc["headers"]
    return (
        '<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width, initial-scale=1"><title>نتایج فاز '
        f"سیزدهم</title><style>{STYLE}td{{unicode-bidi:isolate}} tr:last-child td"
        f"{{font-weight:bold}}@media print{{section{{break-inside:avoid}}}}</style><main>\n"
        f'<header><bdi>TelcoRetrieve / Release 19</bdi><h1>{headline(doc["gate"]["pass"])}'
        "</h1>\n"
        "<p>مقایسهٔ پنج اجرای زنده روی ۳۲۰ سؤال مصنوعی. برای هر سؤال در هر آزمایش یک "
        "فراخوانی ثبت شد. امتیازها محلی‌اند. هیچ پاسخی به مسابقه ارسال نشد.</p></header>\n"
        f"<section><h2>آزمون جدید</h2>{scoreboard(rows)}\n"
        "<p>۳۶۰ شاهد یکتا از ۳۱۳ خانوادهٔ استاندارد. خانواده‌های توسعه کنار گذاشته شدند. "
        "فقط یک خانواده در مجموعه‌های قبلی سابقه نداشت. این آزمون، تعمیم به خانواده‌های "
        "کاملاً جدید یا توزیع رسمی را تضمین نمی‌کند.</p>\n"
        "<p>امتیاز ترکیبی از ۷۰ درصد دقت و ۳۰ درصد کارایی توکن است. فازهای روی مرز پارتو با "
        "معیار دقت بالاتر، توکن کمتر و امتیاز بالاتر شامل "
        f'{" و ".join(number(int(k)) for k in doc["pareto"])} هستند.</p></section>\n'
        "<section><h2>تغییر فاز ۱۳ در مقایسه با هر نسخه</h2>"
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
        "<p>آزمون مک‌نمار دقیق و اصلاح هولم برای چهار مقایسهٔ اصلی. بازه‌های جداگانه با ۲۰ "
        "هزار بازنمونه‌گیری زوجی بر اساس خانوادهٔ استاندارد محاسبه شده‌اند. تفکیک "
        "زیرگروه‌ها توصیفی است.</p></section>\n"
        f"<section><h2>تعداد پاسخ درست در هر گروه</h2>{table(head, body)}\n"
        "<p>گروه‌های قالب سؤال، حوزه و موضوع هم‌پوشانی دارند. سؤالات تبدیل واحد با محاسبهٔ "
        "دقیق اعشاری کنترل شدند.</p></section>\n"
        "<section><h2>حفظ هم‌زمان دو شاهد در ۴۰ سؤال</h2>"
        f'{table(["فاز", "بازیابی هر دو", "حفظ هر دو در پرامپت", "پاسخ درست"], dual)}'
        "</section>\n"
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
        "<p>تشخیص منشأ خطا بر اساس حضور شاهد مرجع در بازیابی و پرامپت انجام شده است. این "
        "روش علت قطعی را اثبات نمی‌کند.</p></section>\n"
        "<section><h2>کنترل ۴۸ خطای پیشین مدل پاسخ‌گو</h2>\n"
        "<p>در مجموعهٔ فاز ۱۲، با همان اسناد و سیاست جدید "
        f'{number(outcomes["fixed_p13matched"])} خطا اصلاح شد. با متن قبلی و دستور ساده '
        f'{number(outcomes["fixed_p13plain"])} مورد و با متن مرجع و دستور ساده '
        f'{number(outcomes["fixed_p13oracle"])} مورد اصلاح شد. '
        f'{number(control["all_arms_wrong"])} مورد در همهٔ این آزمایش‌ها اشتباه ماند. نتایج '
        "این سه مقایسه هم‌پوشانی دارند.</p>\n"
        "<p>در آزمایش تکمیلی ۵۰ جدول، قرار دادن عنوان و سرستون کنار ردیف صحیح تعداد پاسخ "
        f'درست را از {number(header["row_correct"])} به '
        f'{number(header["with_header_correct"])} رساند. این آزمایش‌ها فقط برای تشخیص خطا از '
        "شاهد مرجع استفاده کرده‌اند. وزن هیچ مدلی تغییر نکرد.</p></section>\n"
        "<section><h2>کالیبراسیون اطمینان</h2>"
        f"""{table(
            [
                "گروه",
                "روش",
                "خطای کالیبراسیون",
                "بریر",
                "اطمینان ≥ ۹۰٪",
                "خطا در این گروه",
            ],
            calibration,
        )}\n"""
        "<p>احتمال نسبی میان برچسب‌های مجاز از همان فراخوانی استخراج شد. فاصله از احتمال "
        f'تصادفی با ضریب ثابت {doc["decision"]["alpha"]:.4f} محاسبه‌شده روی دادهٔ توسعه '
        "تنظیم شد. انتخاب برچسب و پرامپت تغییری نکرد.</p></section>\n"
        f"<section><h2>مقایسه روی مجموعه‌های پیشین</h2>{table(head, history)}\n"
        "<p>برای فاز ۱۳ از بازپخش اسناد ذخیره‌شدهٔ نسخه‌های پیشین استفاده شد. پذیرش نسخه "
        "مستلزم حفظ دقت و امتیاز آزمون اصلی نسبت به هر چهار نسخه، افزایش نیافتن منفی کاذب "
        "نسبت به فاز ۱۱ و حفظ دقت فاز ۹ در چهار کنترل تاریخی بود.</p></section>\n"
        "<section><h2>انتخاب پرامپت روی ۸۰ سؤال عمومیِ توسعه</h2>"
        f'{table(["روش", "درست", "مثبت کاذب", "منفی کاذب", "توکن", "امتیاز"], development)}\n'
        f'<p>مسیر {escape(doc["decision"]["choice"])} پیش از امتیازدهی آزمون جدید انتخاب شد. '
        "جدول زیر تعداد پاسخ درست نسخه‌ها را برای سؤال‌هایی نشان می‌دهد که فاز ۱۳ از هر "
        f"مسیر عبور داده است.</p>{table(head, routes)}</section>\n"
        "<section><h2>زمان اجرای آزمون جدید، ثانیه</h2>"
        f'{table(["فاز", "بیشینه توکن شاهد", "بازیابی", "تولید", "زمان سپری‌شده"], hardware)}\n'
        "<p>بازیابی و تولید هم‌پوشانی دارند. در فازهای ۱۲ و ۱۳ بارگذاری اولیهٔ مدل پاسخ‌گو "
        "از زمان‌سنجی خارج است. بار هم‌زمان سرور متفاوت بوده و مقایسهٔ سرعت تقریبی است.</p>"
        "</section>\n"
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
