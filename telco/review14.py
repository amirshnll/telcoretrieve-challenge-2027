import base64
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

from matplotlib import pyplot as plt

from telco.verify14 import PHASES


@dataclass(frozen=True)
class Row:
    phase: str
    n: int
    correct: int
    tokens: int
    score: float

    @property
    def accuracy(self) -> float:
        return 100 * self.correct / self.n

    @property
    def cost(self) -> float:
        return self.tokens / self.n


def table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{escape(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def page(title: str, body: str, image: str) -> str:
    style = (
        "body{font:16px/1.95 Tahoma,sans-serif;background:#f2f6f7;color:#122d44;margin:0}main"
        "{max-width:1020px;margin:auto;padding:3vw}h1{font-size:1.75rem}h2{font-size:1.2rem;"
        "margin-top:2rem;color:#006d68}p{max-width:90ch}img{width:100%;margin-top:1.6rem;"
        "border-radius:12px}div{overflow:auto;background:white;border-radius:12px}table"
        "{width:100%;white-space:nowrap;border-collapse:collapse;"
        "font-variant-numeric:tabular-nums}th{background:#173652;color:white}td,th"
        "{padding:.52rem .9rem;text-align:center;border-bottom:1px solid #e6edef}td"
        "{direction:ltr}tr:last-child{background:#dcf4ed}b{color:#006d68}@media print{body"
        "{background:white}div,img{break-inside:avoid}h2{break-after:avoid}}"
    )
    return (
        '<!doctype html><html dir="rtl" lang="fa"><meta charset="utf-8"><meta name="viewport"'
        ' content="width=device-width,'
        f' initial-scale=1"><title>{escape(title)}</title><style>{style}</style><main><h1>'
        f"{escape(title)}</h1>{body}<img"
        f' alt="مقایسه دقت و مصرف" src="data:image/png;base64,{image}"></main></html>'
    )


def draw(rows: list[Row], history: list[tuple[str, float, float]], out: Path) -> None:
    navy, teal, muted = "#15344f", "#00766c", "#526678"
    fig = plt.figure(figsize=(13, 7), facecolor="white")
    fig.text(0.055, 0.91, "TelcoRetrieve   /   Phase 14", color=navy, fontsize=21, weight="bold")
    fig.text(
        0.055,
        0.85,
        "Synthetic evaluation   •   200 new questions   •   200 standard families   •   Local"
        " scores only",
        color=muted,
        fontsize=12,
    )
    left = fig.add_axes((0.055, 0.16, 0.45, 0.56))
    left.axis("off")
    for x, label in zip(
        (0.02, 0.35, 0.64, 0.96), ("Phase", "Accuracy", "Tokens / Q", "Score"), strict=True
    ):
        left.text(
            x,
            1.04,
            label,
            ha="left" if x == 0.02 else "right",
            weight="bold",
            color=muted,
            fontsize=11,
        )
    for i, r in enumerate(rows):
        y = 0.9 - i * 0.153
        selected = i == len(rows) - 1
        left.axhspan(y - 0.06, y + 0.075, facecolor="#def5ef" if selected else "#f2f6f9")
        for x, t in zip(
            (0.02, 0.35, 0.64, 0.96),
            (r.phase, f"{r.accuracy:.1f}%", f"{r.cost:.2f}", f"{r.score:.3f}"),
            strict=True,
        ):
            left.text(
                x,
                y,
                t,
                ha="left" if x == 0.02 else "right",
                va="center",
                fontsize=13,
                color=teal if selected else navy,
                weight="bold" if selected else "normal",
            )
    left.set_ylim(0, 1)
    right = fig.add_axes((0.605, 0.20, 0.34, 0.49))
    right.set_title(
        "Accuracy by question set", loc="left", pad=32, color=navy, fontsize=14, weight="bold"
    )
    for i, (name, a, b) in enumerate(history):
        right.plot([a, b], [i, i], color="#acc0c6", linewidth=3, zorder=1)
        right.scatter(
            a,
            i,
            s=95,
            color="white",
            edgecolor=navy,
            linewidth=2,
            zorder=2,
            label="Phase 13" if not i else None,
        )
        right.scatter(b, i, s=35, color=teal, zorder=3, label="Phase 14" if not i else None)
        right.text(96, i, f"{b - a:+.1f} pp", va="center", color=muted, fontsize=10)
    right.set_yticks(range(len(history)), [x[0] for x in history])
    right.set_xlim(80, 100)
    right.set_ylim(len(history) - 0.4, -0.6)
    right.set_xticks([80, 85, 90, 95], ["80%", "85%", "90%", "95%"])
    right.grid(axis="x", color="#e8eef2")
    right.set_axisbelow(True)
    right.spines[:].set_visible(False)
    right.tick_params(length=0, pad=8, colors=navy)
    right.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.04, 1.0), ncol=2)
    fig.text(
        0.055,
        0.075,
        "P09 to P13 are historical checks. P14 is the new evaluation. Each point compares the same"
        " questions.",
        color=muted,
        fontsize=11,
    )
    fig.savefig(out, dpi=155)
    plt.close(fig)


def report(out: Path) -> None:
    d = json.loads((out / "evaluation.json").read_text())
    main = d["primary"]
    rows = [
        Row(k, **{j: main["summary"][k][j] for j in ("n", "correct", "tokens", "score")})
        for k in PHASES
    ]
    panels = d["history"]["panels"]
    hist = [
        (
            "P" + k.zfill(2),
            panels[k]["summary"]["13"]["accuracy"],
            panels[k]["summary"]["14"]["accuracy"],
        )
        for k in PHASES[:-1]
    ] + [("P14", rows[-2].accuracy, rows[-1].accuracy)]
    image = out / "comparison.png"
    draw(rows, hist, image)
    x = d["effect"]
    s = d["tests"]["13"]
    low, high = s["ci95"]["score"]
    mc, tf = main["formats"]["mc"], main["formats"]["tf"]
    status = "حفظ فاز ۱۳" if d["recommendation"] == "retain" else "بررسی فاز ۱۴"
    content = (
        f'<p><b>پیشنهاد فعلی، {status}</b>. در ۲۰۰ سؤال تازه، فاز ۱۴ توانست {x["fixed"]} '
        f'خطای فاز ۱۳ را اصلاح کند و {x["introduced"]} پاسخ درست را از دست داد. صرفه‌جویی '
        f'میانگین توکن {x["token_savings_pct"]:.2f}٪ بود.</p>\n'
        f'    <p>اختلاف امتیاز محلی <bdi>{x["score_delta"]:+.3f}</bdi> با بازهٔ ۹۵ درصدی '
        f"<bdi>[{low:.3f}, {high:.3f}]</bdi> است. آزمون مک‌نمار با اصلاح هولم برای دقت <bdi>"
        f'p = {s["holm"]:.3f}</bdi> داد. بازه‌ها از ۲۰ هزار بازنمونه‌گیری بر حسب خانوادهٔ '
        "استاندارد به دست آمده‌اند.</p>\n"
        "    <h2>شش نسخه روی یک مجموعهٔ ثابت</h2>"
    )
    content += table(
        ["فاز", "درست از ۲۰۰", "چندگزینه‌ای از ۱۰۰", "درست/غلط از ۱۰۰", "توکن کل", "امتیاز محلی"],
        [
            [
                r.phase,
                str(r.correct),
                str(mc[r.phase]["correct"]),
                str(tf[r.phase]["correct"]),
                f"{r.tokens:,}",
                f"{r.score:.3f}",
            ]
            for r in rows
        ],
    )
    content += "<h2>مقایسه بر اساس موضوع</h2>"
    topics = {
        "definition": "تعریف",
        "field": "جدول",
        "actor": "نهاد مسئول",
        "conversion": "تبدیل واحد",
        "quantity": "مقدار عددی",
    }
    content += table(
        ["موضوع", "تعداد", "درست فاز ۱۳", "درست فاز ۱۴"],
        [
            [topics[k], str(v["14"]["n"]), str(v["13"]["correct"]), str(v["14"]["correct"])]
            for k, v in main["strata"].items()
        ],
    )
    content += "<h2>بازآزمایی روی مجموعه‌های قدیمی</h2>"
    content += table(
        ["مجموعه", "تعداد", *["فاز " + k for k in PHASES]],
        [
            [
                name,
                str(panels[name]["summary"]["14"]["n"]),
                *[f"{panels[name]['summary'][k]['accuracy']:.2f}%" for k in PHASES],
            ]
            for name in PHASES[:-1]
        ],
    )
    e = d["history"]["original_errors"]
    content += (
        f'<p>از ۲۶ خطای تولید فاز ۱۳، تعداد {e["fixed"]} مورد رفع شد. تعداد '
        f'{e["persistent"]} خطا در هر سه اجرا، شامل پرامپت خنثی با همان متن مرجع، باقی ماند. '
        "آزمایش محافظ نقل‌قول پس از مشاهدهٔ افت، جدا از نسخهٔ ثابت انجام شد و در جدول بالا "
        "وارد نشده است.</p><h2>پایداری در برابر بازنویسی</h2>"
    )
    content += table(
        ["فاز", "پاسخ تغییرکرده", "هر دو درست", "دقت بازنویسی", "توافق"],
        [
            [
                k,
                str(t["changed"]),
                str(t["both_correct"]),
                f"{t['rewritten']['accuracy']:.1f}%",
                f"{t['agreement']:.1f}%",
            ]
            for k, t in d["stability"].items()
        ],
    )
    a = main["summary"]["14"]["errors"]
    content += (
        f'<h2>منشأ خطا و تصمیم آموزش</h2><p>از خطاهای فاز ۱۴، تعداد {a.get("generator", 0)} '
        f'مورد با وجود شاهد در پرامپت، {a.get("compression", 0)} مورد با حذف شاهد و '
        f'{a.get("retrieval", 0)} مورد با نبود شاهد در نتایج بازیابی ثبت شد. این دسته‌بندی '
        f'بر حضور لفظی شاهد تکیه دارد. در {d["tuning"]["wrong_all_controls_and_rewrites"]} '
        "مورد، پاسخ با وجود شاهد در پرامپت اصلی و در تمام کنترل‌ها و بازنویسی‌ها اشتباه "
        "بود. این نمونه‌ها برای اثبات سود آموزش کافی نیستند. وزن‌ها ثابت ماندند.</p><h2>۱۰۰ "
        "سؤال رسمی بدون برچسب</h2>"
    )
    content += table(
        ["فاز", "تعداد فراخوانی", "توکن کل", "بیشترین توکن متن شاهد"],
        [
            [k, str(v["audit"]["calls"]), str(v["audit"]["tokens"]), str(v["peak_context"])]
            for k, v in d["official"]["runs"].items()
        ],
    )
    content += (
        "<p>این گزارش هیچ امتیاز رسمی یا رتبه‌ای را پیش‌بینی نمی‌کند. توزیع تعداد گزینه‌ها با"
        " مسابقه یکسان است. سؤال‌های تولیدی از متن اسناد گرفته شده‌اند و تنوع زبانی و موضوعی"
        " محدودتری دارند. بازنویسی‌ها واقعیت‌های تکراری‌اند. زمان بازپخش شواهد با اجرای کامل قابل"
        " مقایسه نیست. هیچ فایلی در زین‌دی ثبت نشد.</p>"
    )
    (out / "dashboard.html").write_text(
        page("گزارش فاز ۱۴ | TelcoRetrieve", content, base64.b64encode(image.read_bytes()).decode())
    )


if __name__ == "__main__":
    report(Path("../runs/p14results"))
