import argparse
import json
from html import escape
from pathlib import Path

from telco.assessment import group
from telco.diagnose import Dataset
from telco.phase9 import PAIRS, slices
from telco.validation import Paired, Result, compare, read

NAMES = {
    "all": "کل مجموعه",
    "mc": "چهارگزینه‌ای",
    "tf": "درست و غلط",
    "quantity": "مقدار عددی",
    "field": "فیلد",
    "definition": "تعریف",
    "actor": "مسئول اقدام",
    "frames": "قاب و زیرقاب",
    "multiple_quantities": "چند مقدار در شاهد",
    "negation": "نفی",
    "comparison": "مقایسه",
    "tables": "ارجاع به جدول",
}
STAGES = {
    "correct": "درست",
    "retrieval": "بازیابی",
    "compression": "فشرده‌سازی",
    "generator": "مولد",
    "unknown": "نامشخص",
}
TITLES = {
    "natural": "آزمون مستقل تازه",
    "blind8": "آزمون قبلی فاز هشتم",
    "holdout": "مجموعهٔ قدیمی",
    "close": "نزدیک به متن",
    "rewrite": "بازنویسی‌شده",
    "limits": "مرزهای عددی",
}
DIGITS = str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫")


def metric(x: float) -> str:
    return f"{x:.2f}".translate(DIGITS)


def number(n: int) -> str:
    return str(n).translate(DIGITS)


def entry(a: Result, b: Result) -> str:
    compare([a], [b])
    status, kind = (
        ("هر دو درست", "")
        if a.correct and b.correct
        else ("اصلاح", "good")
        if b.correct
        else ("افت", "bad")
        if a.correct
        else ("خطای مشترک", "")
    )
    return (
        f"<tr><td><bdi>{escape(a.key)}</bdi></td><td><bdi>{escape(a.family)}</bdi></td><td>"
        f"{NAMES[a.kind]}</td><td>{NAMES[a.topic]}</td><td"
        f' class="{kind}">{status}</td><td>{STAGES[a.outcome]}</td><td>{STAGES[b.outcome]}</td>'
        f"<td>{number(a.tokens)}</td><td>{number(b.tokens)}</td></tr>"
    )


def comparison(title: str, p: Paired) -> str:
    a, b = p.old, p.new
    sign = "good" if p.gained > p.lost else "bad" if p.gained < p.lost else ""
    return (
        f"<tr><td>{escape(title)}</td><td>{number(a.n)}</td><td>{metric(a.accuracy)}٪</td><td"
        f' class="{sign}">{metric(b.accuracy)}٪</td><td>{metric(a.tokens / a.n)}</td><td>'
        f"{metric(b.tokens / b.n)}</td><td>{metric(a.score)}</td><td>{metric(b.score)}</td></tr>"
    )


def table(head: list[str], rows: str) -> str:
    titles = "".join(f"<th>{h}</th>" for h in head)
    return (
        "<div"
        f' class="scroll"><table><thead><tr>{titles}</tr></thead><tbody>{rows}</tbody></table>'
        "</div>"
    )


HEAD = ["گروه", "تعداد", "دقت ۸", "دقت ۹", "توکن ۸", "توکن ۹", "امتیاز ۸", "امتیاز ۹"]


def block(
    title: str,
    old: list[Result],
    new: list[Result],
    pair: Paired,
    extra: dict[str, Paired] | None = None,
) -> str:
    if compare(old, new) != pair:
        raise ValueError("Different score")
    sections = {**group(old, new), **(extra or {})}
    rows = "".join(comparison(NAMES[k], v) for k, v in sections.items())
    details = "".join(
        entry(a, b) for a, b in zip(old, new, strict=True) if not a.correct or not b.correct
    )
    header = [
        "شناسه",
        "استاندارد",
        "فرمت",
        "موضوع",
        "تغییر",
        "وضعیت ۸",
        "وضعیت ۹",
        "توکن ۸",
        "توکن ۹",
    ]
    changes = table(header, details) if details else "در هیچ‌یک از دو نسخه خطایی ثبت نشد."
    return (
        f"<details><summary>{escape(title)} <small>{number(pair.gained)} اصلاح و"
        f" {number(pair.lost)} افت</small></summary>{table(HEAD, rows)}<h3>سؤال‌هایی که دست‌کم یک"
        f" نسخه اشتباه پاسخ داد</h3>{changes}</details>"
    )


STYLE = (
    "\n"
    "body{font:15px/1.95 Tahoma,Arial,sans-serif;background:#f4f7f9;color:#16344b;margin:0}\n"
    "main{max-width:1080px;margin:36px auto;padding:0 16px}\n"
    "header,details,section{background:white;border:1px solid #dfe8ee;border-radius:16px;"
    "margin:14px 0;padding:16px 22px}\n"
    "header{background:#12344b;color:#f9ffff;padding:24px 28px}\n"
    "h1,h2,h3,p{margin:8px 0}h1{font-size:26px}h2{font-size:19px}h3{font-size:16px}\n"
    "small{font-size:13px;font-weight:400;margin-right:12px;color:#516c7a}\n"
    "header bdi{color:#7fe4cf;font-weight:700;letter-spacing:1px;font-size:13px}\n"
    "table{width:100%;border-collapse:collapse;white-space:nowrap;"
    "font-variant-numeric:tabular-nums}\n"
    "td,th{text-align:right;border-bottom:1px solid #e6ecf1;padding:8px 11px;"
    "font-size:14px}\n"
    "th{background:#ecf4f7;color:#33586e}tbody tr:hover{background:#f6fafb}\n"
    "summary{font-weight:bold;cursor:pointer}details[open] summary{margin-bottom:13px}\n"
    ".good{color:#007361;font-weight:bold}.bad{color:#ad3829;font-weight:bold}\n"
    ".scroll{overflow-x:auto}footer{font-size:13px;color:#425f71;padding:12px}\n"
    "@media(max-width:640px){header,details,section{padding:10px}h1{font-size:21px}main"
    "{margin:10px auto}}\n"
)


def build(root: Path) -> str:
    data = json.loads((root / "p9assessment/evaluation.json").read_text())
    metrics = data["official"]["metrics"]
    first, last = [metric(x["mean_tokens"]) for x in metrics]
    count = number(data["official"]["audit"]["answer_changes"])
    title = "مقایسهٔ فاز هشتم و نهم"
    rows = []
    blocks = []
    for name, (bank, left, right) in {
        **PAIRS,
        "limits": ("p9limits", "p9limits8", "p9limits9"),
    }.items():
        sample = Dataset.load(root / bank)
        old, new = read(sample, root / left), read(sample, root / right)
        pair = compare(old, new)
        rows.append(comparison(TITLES[name], pair))
        blocks.append(block(TITLES[name], old, new, pair, slices(sample, old, new)))
    ci = data["natural"]["bootstrap_95"]["accuracy_pp"]
    return (
        '<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta '
        f'name="viewport" content="width=device-width, initial-scale=1"><title>{title}'
        f"</title><style>{STYLE}</style><main>\n"
        f"<header><bdi>TelcoRetrieve / Release 19</bdi><h1>{title}</h1>\n"
        f"<p>روی ۲۰۰ سؤال تازه، بازهٔ اطمینان ۹۵٪ تغییر دقت از <bdi>{metric(ci[0])}</bdi> تا "
        f"<bdi>{metric(ci[1])}</bdi> واحد درصد است. این بازه با ۲۰ هزار بار نمونه‌گیری مجدد "
        "از خانواده‌های استاندارد به دست آمده است.</p></header>\n"
        f'<section><h2>مقایسهٔ محلی روی سؤال‌های مصنوعی</h2>{table(HEAD, "".join(rows))}\n'
        "<p>ستون‌های توکن، میانگین توکن پرامپت را نشان می‌دهند. دو مجموعهٔ ۳۲ سؤالی از "
        "شواهد یکسان استفاده می‌کنند. ۲۴ سؤال مرزی از چهار شاهد همین مجموعه‌ها ساخته "
        "شده‌اند. نتایج این ردیف‌ها را با هم جمع نکنید.</p></section>\n"
        f"<section><h2>۱۰۰ سؤال رسمی بدون کلید پاسخ</h2><p>میانگین توکن از {first} به {last} "
        f"رسید و {count} پاسخ تغییر کرد. دقت این پاسخ‌ها مشخص نیست. هیچ فایلی در Zindi ثبت "
        "نشد.</p></section>\n"
        "<h2>بررسی جفتی خطاها</h2><p>برای مشاهدهٔ جزئیات، هر مجموعه را باز کنید. "
        f'زیرگروه‌های موضوعی می‌توانند هم‌پوشانی داشته باشند.</p>{"".join(blocks)}\n'
        "<footer>در تشخیص مرحلهٔ خطا، حضور متن شاهد در اسناد بازیابی‌شده و در پرامپت ملاک "
        "است. ممکن است شاهد معادل با واژه‌هایی متفاوت وجود داشته باشد. شناسه‌ها به فایل "
        "خروجی همان مجموعه اشاره می‌کنند.</footer></main></html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    html = build(args.root)
    with args.output.open("x") as stream:
        print(html, file=stream)
