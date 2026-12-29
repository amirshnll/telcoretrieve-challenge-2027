import argparse
import csv
import json
from html import escape
from pathlib import Path

from telco.assessment import group
from telco.dashboard import NAMES, STYLE, comparison, entry, metric, number, table
from telco.diagnose import Dataset
from telco.phase9 import slices
from telco.phase10 import PAIRS, REPLAY, actual, pooled
from telco.validation import Paired, Result, compare

LABELS = {
    "blind": "خانواده‌های کاملاً جدید",
    "reserve": "سؤال‌های تازه با موضوع‌های متنوع",
    "prev9": "آزمون فاز نهم",
    "prev8": "آزمون فاز هشتم",
    "holdout": "اعتبارسنجی اولیه",
    "close": "نزدیک به متن",
    "rewrite": "بازنویسی‌شده",
    "limits": "مرزهای عددی",
}


def decision(promote: bool) -> str:
    return (
        "نسخهٔ پیشنهادی برای ادامهٔ کار، فاز دهم است."
        if promote
        else "نسخهٔ پیشنهادی برای ادامهٔ کار، فاز نهم است."
    )


def benefit(old: float, new: float) -> float:
    return (30 * 850 / (850 + new) - 30 * 850 / (850 + old)) / 0.7


def headers(a: int, b: int) -> list[str]:
    return [
        "گروه",
        "تعداد",
        *(f"{label} {number(i)}" for label in ("دقت", "توکن", "امتیاز") for i in (a, b)),
    ]


def detail(
    title: str, left: list[Result], right: list[Result], pair: Paired, extra: dict[str, Paired]
) -> str:
    if compare(left, right) != pair:
        raise ValueError("Score mismatch")
    values = {**group(left, right), **extra}
    rows = "".join(comparison(NAMES[k], v) for k, v in values.items())
    items = "".join(
        entry(x, y) for x, y in zip(left, right, strict=True) if not x.correct or not y.correct
    )
    changes = (
        table(
            [
                "شناسه",
                "استاندارد",
                "فرمت",
                "موضوع",
                "تغییر",
                "وضعیت ۹",
                "وضعیت ۱۰",
                "توکن ۹",
                "توکن ۱۰",
            ],
            items,
        )
        if items
        else "خطایی ثبت نشد."
    )
    return (
        f"<details><summary>{escape(title)} <small>{number(pair.gained)} اصلاح و"
        f" {number(pair.lost)} افت</small></summary>{table(headers(9, 10), rows)}<h3>موارد خطا در"
        f" یک یا هر دو نسخه</h3>{changes}</details>"
    )


def development(r: Path, out: Path) -> str:
    panels = (
        ("تازه", "p10dev9", "p10checknew"),
        ("فاز نهم", "p9fix", "p10checkprior"),
        ("واحدها", "p8cprac", "p10checkunits"),
        ("توسعهٔ اولیه", "p8cdev", "p10checkdev"),
    )
    trials = [
        "p10dev9",
        "p10trim",
        "p10scope",
        "p10plain",
        "p10front",
        "p10cmp0",
        "p10lite0",
        "p10pre0",
        "p10dev24",
        "p10dev30",
        "p10checknew",
        "p9fix",
        "p10cmp1",
        "p10lite1",
        "p10pre1",
        "p10units24",
        "p10units30",
        "p10checkprior",
        "p8cprac",
        "p10units42",
        "p10checkunits",
        "p8cdev",
        "p10dev42",
        "p10checkdev",
    ]
    cols = [
        "count",
        "accuracy",
        "overall",
        "tokens",
        "mean_tokens",
        "mc_count",
        "mc_correct",
        "tf_count",
        "tf_correct",
        "calls",
    ]
    with (out / "development.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", *cols])
        for name in trials:
            record = json.loads((r / name / "score.json").read_text())
            writer.writerow([name, *(record[k] for k in cols)])
    rows = ""
    for title, old, new in panels:
        x, y = [json.loads((r / name / "score.json").read_text()) for name in (old, new)]
        if x["questions_sha256"] != y["questions_sha256"]:
            raise ValueError("Different tasks")
        nums = [metric(item[k]) for k in ("accuracy", "mean_tokens", "overall") for item in (x, y)]
        rows += (
            "<tr><td>"
            + title
            + "</td><td>"
            + number(x["count"])
            + "</td>"
            + "".join("<td>" + n + "</td>" for n in nums)
            + "</tr>"
        )
    return table(headers(9, 10), rows)


def diagnostic(n: int, a: int, b: int, old: int, new: int, m: int, x: int, y: int) -> str:
    if (
        n <= 0
        or m <= 0
        or any(not 0 <= z <= n for z in (a, b, old, new))
        or any(not 0 <= z <= m for z in (x, y))
    ):
        raise ValueError("Invalid probe count")
    rows = ""
    for title, v, w, total in (
        ("پاسخ درست در ارجاع بین جدول‌ها", a, b, n),
        ("حضور هر دو ردیف در پرامپت", old, new, n),
        ("پاسخ درست دربارهٔ استثنا", x, y, m),
    ):
        rows += (
            f"<tr><td>{title}</td><td>{number(total)}</td><td>{number(v)}</td><td>{number(w)}"
            "</td></tr>"
        )
    return (
        "<section><h2>آزمایش تکمیلی پس از ارزیابی اصلی</h2>"
        f'{table(["معیار", "تعداد", "فاز ۹", "فاز ۱۰"], rows)}\n'
        "<p>پرسش‌های جدول به چهار ردیف از یک جفت جدول و سؤال‌های استثنا به شش حکم "
        "مربوط‌اند. این موارد برای تشخیص رفتار مدل هستند و در تصمیم انتخاب نسخه دخالت "
        "ندارند.</p></section>"
    )


def supplemental(root: Path) -> str:
    d = json.loads((root / "p10probes.json").read_text())
    t, e = d["linked"], d["exceptions"]
    if t["old"]["n"] != t["new"]["n"] or e["old"]["n"] != e["new"]["n"]:
        raise ValueError("Unpaired probes")
    return diagnostic(
        t["old"]["n"],
        t["old"]["correct"],
        t["new"]["correct"],
        d["p10challenge9"]["prompt_both"],
        d["p10challenge10"]["prompt_both"],
        e["old"]["n"],
        e["old"]["correct"],
        e["new"]["correct"],
    )


def build(root: Path, out: Path) -> str:
    data = json.loads((out / "evaluation.json").read_text())
    stability = json.loads((root / "p10stability.json").read_text())
    cost = [x["mean_tokens"] for x in data["official"]["metrics"]]
    changed = data["official"]["audit"]["answer_changes"]
    before: dict[str, list[Result]] = {}
    after: dict[str, list[Result]] = {}
    rows = []
    blocks = []
    for name, (bank, a, b) in PAIRS.items():
        sample = Dataset.load(root / bank)
        left = actual(sample, root / a, False)
        right = actual(sample, root / b, name in REPLAY)
        pair = compare(left, right)
        if name in {"blind", "reserve"}:
            before[name] = left
            after[name] = right
        rows.append(comparison(LABELS[name], pair))
        blocks.append(detail(LABELS[name], left, right, pair, slices(sample, left, right)))
    x, y = pooled(before), pooled(after)
    combined = compare(x, y)
    ci = data["combined"]["bootstrap95"]["accuracy_pp"]
    combined_rows = "".join(comparison(NAMES[k], v) for k, v in group(x, y).items())
    robustness = ""
    for phase in ("9", "10"):
        s = stability[phase]
        values = [
            int(phase),
            s["order_unstable"],
            s["layout_changes"],
            s["layout_gain"],
            s["layout_loss"],
            s["stable_generator_errors"],
        ]
        robustness += "<tr>" + "".join("<td>" + number(v) + "</td>" for v in values) + "</tr>"
    return (
        '<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width, initial-scale=1"><title>مقایسهٔ فاز '
        f"نهم و دهم</title><style>{STYLE}</style><main>\n"
        f'<header><bdi>TelcoRetrieve / Release 19</bdi><h1>{decision(data["promote"])}</h1>\n'
        f"<p>روی ۲۰۰ سؤال تازه، فاز دهم {number(combined.gained)} خطا را اصلاح کرد و "
        f"{number(combined.lost)} پاسخ درست را از دست داد. بازهٔ اطمینان ۹۵٪ تغییر دقت از "
        f"<bdi>{metric(ci[0])}</bdi> تا <bdi>{metric(ci[1])}</bdi> واحد درصد است. نمونه‌گیری "
        "مجدد ۲۰ هزار بار در سطح خانوادهٔ استاندارد انجام شد.</p></header>\n"
        f"<section><h2>۲۰۰ سؤال مصنوعی تازه</h2>{table(headers(9, 10), combined_rows)}\n"
        "<p>۱۲۰ سؤال از خانواده‌های جدید و ۸۰ سؤال از خانواده‌های قبلی با شواهد تازه‌اند. "
        "در هر دو گروه بازیابی از ابتدا انجام شد. امتیازها محلی‌اند. ستون‌های توکن میانگین "
        "کل پرامپت را نشان می‌دهند.</p></section>\n"
        f"<section><h2>۱۰۰ سؤال رسمی بدون کلید پاسخ</h2><p>میانگین توکن از {metric(cost[0])} "
        f"به {metric(cost[1])} رسید و {number(changed)} پاسخ تغییر کرد. این کاهش هزینه "
        f"حداکثر {metric(benefit(*cost))} واحد درصد افت دقت را در فرمول محلی جبران می‌کند. "
        "دقت واقعی نامعلوم است. هیچ فایلی در Zindi ثبت نشد.</p></section>\n"
        f'<section><h2>نتایج هر مجموعه</h2>{table(headers(9, 10), "".join(rows))}\n'
        "<p>سه مجموعهٔ قبلی با بازپخش شواهد رتبه‌بندی‌شده و اجرای مجدد مولد مقایسه شدند. دو "
        "مجموعهٔ ۳۲ سؤالی شواهد یکسان دارند. ۲۴ سؤال مرزی از چهار شاهد همین گروه‌ها ساخته "
        "شده‌اند.</p></section>\n"
        f"<section><h2>توسعه پیش از ارزیابی</h2>{development(root, out)}</section>\n"
        "<section><h2>آزمایش‌های حساسیت</h2>"
        f"""{table(
            [
                "فاز",
                "تغییر با چرخش گزینه‌ها",
                "تغییر با جابه‌جایی دستور",
                "اصلاح",
                "افت",
                "خطای پایدار مولد",
            ],
            robustness,
        )}\n"""
        "<p>ترتیب گزینه‌ها روی ۴۰ سؤال و جای دستور روی ۸۰ سؤال توسعه با شواهد ثابت بررسی "
        "شد. دو ستون اصلاح و افت مربوط به جابه‌جایی دستورند. پایداری خطا به‌تنهایی اثر "
        "آموزش تکمیلی را نشان نمی‌دهد.</p></section>\n"
        f"{supplemental(root)}<h2>بررسی جفتی خطاها</h2><p>برای مشاهدهٔ جزئیات، هر گروه را "
        f'باز کنید. زیرگروه‌های موضوعی هم‌پوشانی دارند.</p>{"".join(blocks)}\n'
        "<footer>تشخیص مرحلهٔ خطا بر اساس حضور شاهد شناخته‌شده در بازیابی و پرامپت است. "
        "ممکن است شاهد معادل با عبارت متفاوت وجود داشته باشد.</footer></main></html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    html = build(args.root, args.out)
    with (args.out / "dashboard.html").open("x") as stream:
        print(html, file=stream)
