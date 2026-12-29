import argparse
import csv
import json
from html import escape
from pathlib import Path
from typing import TypeAlias

from matplotlib import pyplot as plt

from telco.contrast11 import PHASES
from telco.dashboard import STAGES, STYLE, metric, number, table
from telco.validation import Paired, Summary

Pairs: TypeAlias = dict[str, Paired]
LABELS = {
    "primary": "آزمون جدید افعال وجهی",
    "prev10": "آزمون فاز دهم",
    "prev9": "آزمون فاز نهم",
    "rewrite": "بازنویسی‌ها",
    "multi": "دو منبع",
    "probes": "آزمون تکمیلی قبلی",
    "table": "جدول",
    "clause": "بند",
    "exceptions": "استثنا",
    "old120": "خانواده‌های فاز دهم",
    "old80": "متنوع فاز دهم",
    "single": "نفی ساده",
    "direct": "ادعای مستقیم",
    "double": "نفی مضاعف",
    "force": "الزام، اجازه و توصیه",
    "choice": "چهارگزینه‌ای",
    "mc": "چهارگزینه‌ای",
    "tf": "درست‌وغلط",
}
ENGLISH = [
    "New modal tasks",
    "Previous phase 10",
    "Previous phase 9",
    "Reworded",
    "Two references",
    "Earlier probes",
]
MAIN = ("primary", "prev10", "prev9", "rewrite", "multi", "probes")
HEAD = [
    "گروه",
    "تعداد",
    *[f"{title} {number(int(p))}" for title in ("دقت", "توکن", "امتیاز") for p in PHASES],
]


def decode(raw: str) -> Pairs:
    values = json.loads(raw)
    result = {}
    for p, item in values.items():
        lhs = Summary(**item.pop("old"))
        rhs = Summary(**item.pop("new"))
        result[p] = Paired(lhs, rhs, **item)
    return result


def stats(group: Pairs) -> list[Summary]:
    a, b = group["9"], group["10"]
    if a.new != b.new or not a.old.n == b.old.n == a.new.n:
        raise ValueError("Mismatched panels")
    return [a.old, b.old, a.new]


def headline(promote: bool) -> str:
    return "فاز یازدهم معیارهای پذیرش را گذراند" if promote else "فاز نهم همچنان نسخهٔ پیشنهادی است"


def cells(title: str, group: Pairs) -> str:
    series = stats(group)
    row = f"<td>{escape(title)}</td><td>{number(series[0].n)}</td>"
    for values in (
        [s.accuracy for s in series],
        [s.tokens / s.n for s in series],
        [s.score for s in series],
    ):
        for i, v in enumerate(values):
            css = "latest" if i == 2 else ""
            row += f'<td class="{css}">{metric(v)}</td>'
    return "<tr>" + row + "</tr>"


def diagnostic_row(phase: str, counts: dict[str, int]) -> str:
    tp, tn, fp, fn = [counts[k] for k in ("tp", "tn", "fp", "fn")]
    if min(tp + fn, tn + fp) <= 0:
        raise ValueError("Undefined rate")
    return (
        f"<tr><td>{phase}</td><td>{number(fp)}</td><td>{metric(100 * fp / (fp + tn))}٪</td><td>"
        f"{number(fn)}</td><td>{metric(100 * fn / (fn + tp))}٪</td><td>{number(tp)}</td><td>"
        f"{number(tn)}</td></tr>"
    )


def chart(series: list[list[Summary]], out: Path) -> None:
    colors = ["#7794ad", "#c27b3a", "#007666"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 8))
    fig.subplots_adjust(left=0.16, right=0.99, top=0.83, bottom=0.12, wspace=0.12)
    fig.text(
        0.044,
        0.923,
        "TelcoRetrieve   /   Three-phase comparison",
        fontsize=19,
        weight="bold",
        color="#143450",
    )
    for j, color in enumerate(colors):
        fig.text(
            0.045 + 0.10 * j, 0.87, "Phase " + PHASES[j], color=color, fontsize=12, weight="bold"
        )
    for i, axis in enumerate(axes):
        for j, color in enumerate(colors):
            values = [(s[j].accuracy, s[j].tokens / s[j].n, s[j].score)[i] for s in series]
            bars = axis.barh(
                [k + (j - 1) * 0.25 for k in range(len(values))], values, height=0.22, color=color
            )
            axis.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        axis.set_yticks(range(len(series)), ENGLISH if i == 0 else [""] * len(series))
        axis.invert_yaxis()
        axis.set_xlim(0, axis.get_xlim()[1] * 1.24)
        axis.set_xticks([])
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title(
            ["Accuracy (%)", "Mean prompt tokens", "Local score"][i],
            loc="left",
            weight="bold",
            color="#143450",
            fontsize=11,
        )
    fig.text(
        0.045,
        0.047,
        "Synthetic Release 19 examples. Historical controls reuse ranked passages. Official"
        " questions have no labels and are excluded.",
        color="#143450",
        fontsize=10,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def misses(path: Path) -> str:
    rows = []
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["panel"] != "primary" or all(
                record["stage_" + p] == "correct" for p in PHASES
            ):
                continue
            columns = [
                record["key"],
                record["family"],
                record["truth"],
                *(STAGES[record["stage_" + p]] for p in PHASES),
            ]
            rows.append(
                "<tr>" + "".join("<td><bdi>" + escape(c) + "</bdi></td>" for c in columns) + "</tr>"
            )
    return table(["شناسه", "خانواده", "کلید", "فاز ۹", "فاز ۱۰", "فاز ۱۱"], "".join(rows))


def extra(counts: list[int], n: int, gained: int, lost: int) -> str:
    if (
        n <= 0
        or len(counts) != 4
        or min(counts) < 0
        or max(counts) > n
        or counts[3] - counts[2] != gained - lost
    ):
        raise ValueError("Inconsistent supplementary results")
    row = "<tr>" + "".join("<td>" + number(c) + "</td>" for c in counts) + "</tr>"
    return (
        "<section><h2>آزمایش تکمیلی نفی مضاعف</h2>\n"
        f"<p>در {number(n)} سؤال تازه از خانواده‌های توسعه، شواهد پنج‌گانهٔ بازیابی‌شده با "
        "BM25 برای هر چهار پرامپت یکسان بود. اعداد جدول تعداد پاسخ‌های درست هستند.</p>\n"
        f'{table(["پرامپت ۹", "پرامپت ۱۰", "پرامپت ۱۱", "اصلاح آزمایشی"], row)}\n'
        f"<p>اصلاح آزمایشی نسبت به پرامپت فاز یازدهم {number(gained)} خطا را اصلاح کرد و "
        f"{number(lost)} پاسخ درست را از دست داد. این آزمایش پس از مشاهدهٔ افت اولیه طراحی "
        "شد و در انتخاب نسخه یا امتیاز ۲۰۰ سؤال اصلی دخالت ندارد.</p></section>"
    )


def addition(root: Path) -> str:
    path = root / "p11supplement.json"
    if not path.exists():
        return ""
    d = json.loads(path.read_text())
    rows = [d[p]["summary"] for p in (*PHASES, "supplement")]
    if len({s["n"] for s in rows}) != 1:
        raise ValueError("Different tasks")
    return extra(
        [s["correct"] for s in rows], rows[0]["n"], d["paired"]["gained"], d["paired"]["lost"]
    )


def report(out: Path) -> None:
    data = json.loads((out / "evaluation.json").read_text())
    core = data["primary"]
    groups = [decode(json.dumps(data[k]["paired"])) for k in MAIN]
    chart([stats(x) for x in groups], out / "comparison.png")
    main = "".join(cells(LABELS[k], g) for k, g in zip(MAIN, groups, strict=True))
    style = "".join(
        cells(LABELS[k], decode(json.dumps(core["strata"][k])))
        for k in ("direct", "single", "double", "force", "choice")
    )
    style += cells(LABELS["tf"], decode(json.dumps(core["tf"])))
    words = "".join(
        cells(k, decode(json.dumps(core["operators"][k])))
        for k in ("shall", "must", "may", "should")
    )
    multi = ""
    for group in ("multi", "probes"):
        for key, v in data[group]["topics"].items():
            multi += cells(LABELS[group] + " / " + LABELS[key], decode(json.dumps(v)))
    binary = "".join(diagnostic_row(number(int(p)), core["binary"][p]) for p in PHASES)
    official = ""
    hits = ""
    diag = ""
    for p, s in zip(PHASES, stats(groups[0]), strict=True):
        record = data["official"]["runs"][p]
        m = record["metrics"]
        values = [
            number(int(p)),
            number(m["tokens"]),
            metric(m["mean_tokens"]),
            metric(m["retrieval_s"]),
            metric(m["seconds"]),
            number(record["audit"]["calls"]),
            number(record["answer_changes_vs9"]),
        ]
        official += "<tr>" + "".join("<td>" + v + "</td>" for v in values) + "</tr>"
        wire = data["multi"]["runs"][p]
        counts = [int(p), wire["both_retrieved"], wire["both_retained"]]
        hits += "<tr>" + "".join("<td>" + number(vv) + "</td>" for vv in counts) + "</tr>"
        values2 = [
            int(p),
            s.supported,
            s.retained,
            *[s.errors.get(k, 0) for k in ("retrieval", "compression", "generator")],
        ]
        diag += "<tr>" + "".join("<td>" + number(vv) + "</td>" for vv in values2) + "</tr>"
    intervals = ""
    for i, p in enumerate(("9", "10")):
        a, b = core["bootstrap95"][p]["accuracy_pp"]
        pair = groups[0][p]
        intervals += (
            f"<p>در مقایسه با فاز {number(int(p))}، {number(pair.gained)} پاسخ اصلاح و"
            f" {number(pair.lost)} پاسخ درست از دست رفت. بازهٔ اطمینان ۹۵٪ تغییر دقت از"
            f" <bdi>{metric(a)}</bdi> تا <bdi>{metric(b)}</bdi> واحد درصد بود.</p>"
        )
    dev = data["development"]
    names = {
        "dev9": "فاز نهم",
        "dev10": "فاز دهم",
        "short": "دستور کوتاه",
        "scope": "توضیح نفی",
        "focus": "مقایسهٔ مستقیم",
        "matrix": "مقایسهٔ واژه‌ها",
        "long": "شاهد اضافه در پایان",
        "reverse": "شاهد اضافه در ابتدا",
    }
    practice = ""
    for key, label in names.items():
        s = Summary(**dev["trials"][key]["summary"])
        practice += (
            f"<tr><td>{label}</td><td>{number(s.correct)}</td><td>{metric(s.accuracy)}</td><td>"
            f"{metric(s.tokens / s.n)}</td><td>{metric(s.score)}</td></tr>"
        )
    html = (
        '<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width, initial-scale=1"><title>گزارش فاز '
        "یازدهم</title>\n"
        f"<style>{STYLE}.latest{{background:#e8f7f1;font-weight:bold;color:#075b50}}header "
        f"bdi{{font-size:15px}}summary{{font-size:17px}}</style>\n"
        f'<main><header><bdi>TelcoRetrieve / Release 19</bdi><h1>{headline(data["promote"])}'
        "</h1>\n"
        "<p>آزمون جدید شامل ۲۰۰ سؤال از ۱۴۷ خانوادهٔ جدید است. ۱۶۰ سؤال درست‌وغلط و ۴۰ سؤال "
        "چهارگزینه‌ای برای ارزیابی نفی و معنای افعال وجهی طراحی شدند.</p>\n"
        f"{intervals}</header>\n"
        f"<section><h2>مقایسهٔ سه نسخه</h2>{table(HEAD, main)}\n"
        "<p>دقت به درصد، توکن به میانگین کل پرامپت و امتیاز طبق فرمول مسابقه روی داده‌های "
        "مصنوعی محاسبه شده است. در آزمون‌های قبلی، فاز یازدهم با بازپخش شواهد "
        "رتبه‌بندی‌شدهٔ فاز نهم آزمایش شد. برای آزمون جدید هر سه نسخه بازیابی کامل داشتند."
        "</p></section>\n"
        f"<section><h2>آزمون تخصصی جدید</h2>{table(HEAD, style)}\n"
        "<p>چهار ردیف اول، بخش درست‌وغلط را تشکیل می‌دهند. هر گروه ۲۰ گزارهٔ درست و ۲۰ "
        "گزارهٔ نادرست دارد.</p>\n"
        f"{table(HEAD, words)}<p>فراوانی واژه‌ها متفاوت است. برای سنجش معنای وجهی، shall و "
        "must الزام، may اجازه و should توصیه در نظر گرفته شدند. سؤال‌های نقل‌قول به خود "
        "واژه حساس‌اند.</p></section>\n"
        "<section><h2>الگوی خطا در ۱۶۰ گزاره</h2>"
        f"""{table(
            [
                "فاز",
                "مثبت کاذب",
                "نرخ مثبت کاذب",
                "منفی کاذب",
                "نرخ منفی کاذب",
                "مثبت صحیح",
                "منفی صحیح",
            ],
            binary,
        )}\n"""
        "<p>مثبت کاذب یعنی گزارهٔ نادرست پذیرفته شده و منفی کاذب یعنی گزارهٔ درست رد شده "
        "است.</p>\n"
        "<h3>منشأ احتمالی خطا در کل آزمون</h3>"
        f"""{table(
            [
                "فاز",
                "شاهد در بازیابی",
                "شاهد در پرامپت",
                "خطای بازیابی",
                "خطای فشرده‌سازی",
                "خطای مولد",
            ],
            diag,
        )}\n"""
        "<p>تشخیص منشأ خطا بر پایهٔ تطبیق متن شاهد است. عبارت‌های معادل می‌توانند نتیجه را "
        "تغییر دهند.</p></section>\n"
        "<section><h2>۱۰۰ سؤال رسمی</h2>"
        f"""{table(
            [
                "فاز",
                "کل توکن",
                "میانگین",
                "بازیابی (ثانیه)",
                "کل اجرا (ثانیه)",
                "فراخوانی",
                "تغییر پاسخ نسبت به ۹",
            ],
            official,
        )}\n"""
        "<p>کلید پاسخ رسمی در دسترس نیست. بار هم‌زمان سرور بین اجراها متفاوت بود. هیچ "
        "نتیجه‌ای به Zindi ارسال نشد.</p></section>\n"
        f"<details open><summary>دو جدول و دو بند</summary>{table(HEAD, multi)}"
        f'{table(["فاز", "بازیابی هر دو شاهد از ۳۲", "حفظ هر دو در پرامپت"], hits)}\n'
        "<p>در این ۳۲ مورد فاز دهم از شواهد فاز نهم استفاده کرد. آزمون تکمیلی قبلی شامل "
        "چهار ردیف از یک جفت جدول و شش حکم است که هرکدام دو بار پرسیده شدند.</p></details>\n"
        "<details><summary>توسعه و بررسی ضرورت آموزش تکمیلی</summary>"
        f'{table(["روش", "درست از ۸۰", "دقت", "توکن", "امتیاز"], practice)}\n'
        f'<p>در {number(dev["flipped"])} مورد، ترتیب دو شاهد جابه‌جا شد و پاسخ '
        f'{number(dev["order"]["changed"])} سؤال تغییر کرد. خطای مولد در '
        f'{number(dev["persistent"]["persistent_generator"])} سؤال در تمام هشت اجرا پایدار '
        "بود. آموزش تکمیلی انجام نشد.</p></details>\n"
        "<details><summary>خطاهای سؤال‌به‌سؤال در آزمون جدید</summary>"
        f'{misses(out / "changes.csv")}</details>\n'
        f"{addition(out.parent)}<footer>بازه‌ها از ۲۰ هزار بار نمونه‌گیری مجدد از "
        "خانواده‌های استاندارد به دست آمده‌اند. معیار پذیرش شامل حفظ دقت و امتیاز آزمون "
        "اصلی در برابر هر دو مرجع، حداقل دقت ۸۰٪ و حفظ دقت فاز نهم روی دو مجموعهٔ قبلی و "
        "بازنویسی‌هاست.</footer></main></html>"
    )
    with (out / "dashboard.html").open("x") as stream:
        print(html, file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
