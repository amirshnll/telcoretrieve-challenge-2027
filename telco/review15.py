import base64
import json
from pathlib import Path

from matplotlib import pyplot as plt

from telco.review14 import Row, page, table
from telco.verify15 import PHASES


def delta(value: float) -> str:
    return f"{value:+.2f}"


def chart(rows: list[Row], effects: list[tuple[float, float, float]], out: Path) -> None:
    if tuple(x.phase for x in rows) != PHASES or len(effects) != 6:
        raise ValueError("Missing comparisons")
    navy, teal, muted = "#15344f", "#00766c", "#526678"
    fig = plt.figure(figsize=(13, 7), facecolor="white")
    fig.text(0.055, 0.91, "TelcoRetrieve   /   Phase 15", color=navy, fontsize=21, weight="bold")
    fig.text(
        0.055,
        0.85,
        "Synthetic evaluation   •   200 new questions   •   172 standard families   •   Local"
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
        y = 0.92 - i * 0.137
        selected = i == len(rows) - 1
        left.axhspan(y - 0.055, y + 0.065, facecolor="#def5ef" if selected else "#f2f6f9")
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
        "Phase 15 score difference", loc="left", pad=32, color=navy, fontsize=14, weight="bold"
    )
    right.text(
        0, 1.04, "Paired 95% intervals by standard family", transform=right.transAxes, color=muted
    )
    right.axvline(0, color=muted, lw=1, ls="--")
    for i, (point, lo, hi) in enumerate(effects):
        right.plot([lo, hi], [i, i], color=teal, linewidth=2, zorder=1)
        right.scatter(point, i, s=63, color=navy, zorder=2)
        right.text(point, i - 0.22, delta(point), ha="center", color=navy, fontsize=10)
    right.set_yticks(range(6), ["vs P" + x.zfill(2) for x in PHASES[:-1]])
    right.set_ylim(5.5, -0.65)
    right.grid(axis="x", color="#e8eef2")
    right.set_axisbelow(True)
    right.spines[:].set_visible(False)
    right.tick_params(length=0, pad=8, colors=navy)
    fig.text(
        0.055,
        0.075,
        "The paired variants test sensitivity to changed claims and option order. They are excluded"
        " from the primary score.",
        color=muted,
        fontsize=11,
    )
    fig.savefig(out, dpi=145)
    plt.close(fig)


def render(root: Path) -> None:
    d = json.loads((root / "evaluation.json").read_text())
    main = d["primary"]
    rows = [
        Row(k, **{j: main["summary"][k][j] for j in ("n", "correct", "tokens", "score")})
        for k in PHASES
    ]
    tests = main["tests"]
    effects = [(tests[k]["score_delta"], *tests[k]["ci95"]["score"]) for k in PHASES[:-1]]
    image = root / "comparison.png"
    chart(rows, effects, image)
    x = main["summary"]["15"]
    status = "حفظ فاز ۱۳" if d["decision"] == "retain" else "بررسی فاز ۱۵ برای جایگزینی"
    content = (
        f'<p><b>تصمیم فعلی، {status}</b>. از ۲۰۰ سؤال تازه، {x["correct"]} پاسخ درست ثبت شد. '
        f'اختلاف امتیاز محلی در مقایسه با فاز ۱۳ برابر <bdi>{tests["13"]["score_delta"]:+.3f}'
        "</bdi> بود. برای‌ انتخاب نسخه، علاوه بر امتیاز، افت دقت در بازآزمایی‌ها و پایداری "
        "پاسخ‌ها را بررسی کردیم.</p>\n"
        "    <p>اسناد مرجع هر سؤال از مجموعهٔ Rel-19 انتخاب شده‌اند. ۱۷۲ خانوادهٔ استاندارد "
        "در ارزیابی حضور دارند و هیچ‌یک در مجموعهٔ توسعه استفاده نشده‌اند. سؤال‌ها "
        "مصنوعی‌اند و پاسخ‌ها بازبینی انسانی نشده‌اند. این اعداد امتیاز رسمی مسابقه نیستند."
        "</p>\n"
        "    <h2>آزمایش اصلی</h2>"
    )
    content += table(
        ["فاز", "درست از ۲۰۰", "چندگزینه‌ای از ۱۰۰", "درست/غلط از ۱۰۰", "توکن کل", "امتیاز"],
        [
            [
                r.phase,
                str(r.correct),
                str(main["formats"]["mc"][r.phase]["correct"]),
                str(main["formats"]["tf"][r.phase]["correct"]),
                f"{r.tokens:,}",
                f"{r.score:.3f}",
            ]
            for r in rows
        ],
    )
    content += (
        "<h2>مقایسهٔ جفت‌شده با فاز ۱۵</h2><p>بازه‌ها از ۲۰ هزار بازنمونه‌گیری بر حسب خانوادهٔ"
        " استاندارد محاسبه شده‌اند. آزمون مک‌نمار برای اختلاف دقت با اصلاح هولم محاسبه شده است.</p>"
    )
    content += table(
        ["مرجع", "اصلاح", "خطای تازه", "تغییر امتیاز", "بازه ۹۵٪ امتیاز", "p اصلاح‌شده"],
        [
            [
                k,
                str(t["gained"]),
                str(t["lost"]),
                delta(t["score_delta"]),
                " تا ".join(delta(v) for v in t["ci95"]["score"]),
                f"{t['holm']:.3f}",
            ]
            for k, t in tests.items()
        ],
    )
    content += (
        "<h2>پایداری در برابر تغییر ادعا یا گزینه</h2><p>برای هر ادعای درست/غلط، تنها مقدار مورد"
        " ادعا را عوض کردیم تا پاسخ صحیح معکوس شود. در سؤال‌های چندگزینه‌ای جای همهٔ گزینه‌ها عوض"
        " شد. این ۲۰۰ نمونهٔ جفت‌شده جداگانه اندازه‌گیری شدند.</p>"
    )
    content += table(
        [
            "فاز",
            "هر دو درست",
            "هر دو ادعا درست پاسخ داده شد",
            "انتخاب معنایی ثابت",
            "دو انتخاب درست",
        ],
        [
            [
                k,
                *[
                    str(d["pairs"][k][field])
                    for field in ("both_correct", "tf_both", "consistent_choice", "mc_both")
                ],
            ]
            for k in ("13", "14", "15")
        ],
    )
    labels = {
        "definition": "تعریف",
        "field": "جدول",
        "actor": "نهاد مسئول",
        "conversion": "تبدیل واحد",
        "quantity": "مقدار عددی",
    }
    content += "<h2>بررسی موضوعی</h2>"
    content += table(
        ["موضوع", "تعداد", "فاز ۱۳", "فاز ۱۴", "فاز ۱۵"],
        [
            [labels[k], str(v["15"]["n"]), *[str(v[p]["correct"]) for p in ("13", "14", "15")]]
            for k, v in main["strata"].items()
        ],
    )
    content += "<h2>بازآزمایی تاریخی</h2>"
    panels = d["history"]["panels"]
    content += table(
        ["مجموعه", "تعداد", *["فاز " + k for k in PHASES]],
        [
            [
                k,
                str(t["summary"]["15"]["n"]),
                *[f"{t['summary'][p]['accuracy']:.2f}%" for p in PHASES],
            ]
            for k, t in panels.items()
        ],
    )
    content += (
        "<h2>آزمایش تکمیلی محافظ</h2><p>پس از مشاهدهٔ افت، برای سؤال‌های دارای شرط، نقل‌قول، نفی و"
        " ساختار خاص از فاز ۱۳ استفاده کردیم. این آزمایش در نتیجهٔ اصلی یا انتخاب نسخه وارد نشده"
        " است.</p>"
    )
    content += table(
        ["مجموعه", "درست نسخه ثابت", "درست با محافظ", "تعداد"],
        [
            [
                k,
                str(v["vs_frozen"]["old"]["correct"]),
                str(v["vs_frozen"]["new"]["correct"]),
                str(v["vs_frozen"]["new"]["n"]),
            ]
            for k, v in d["transfer"].items()
        ],
    )
    e = x["errors"]
    c = d["controls"]["effects"]
    a = d["calibration"]
    content += (
        f'<h2>تشخیص منشأ خطا</h2><p>از خطاهای فاز ۱۵، {e.get("generator", 0)} مورد با وجود '
        f'شاهد در پرامپت، {e.get("compression", 0)} مورد با حذف شاهد و '
        f'{e.get("retrieval", 0)} مورد با نبود شاهد در نتایج ثبت شد. معیار، حضور لفظی متن '
        f'مرجع است. با دستور خنثی روی همان متن، {c["rescued_by_instruction"]} مورد رفع شد. '
        f'در آزمایش مجزای استفاده از شاهد مرجع، {c["rescued_by_source"]} مورد دیگر درست شد. '
        f'{c["persistent"]} خطا در هر سه اجرا باقی ماند.</p>\n'
        f'    <p>در {a["high_confidence_errors"]} پاسخ غلط، احتمال گزینهٔ برگزیده حداقل ۹۰٪ '
        f'بود. ضریب تصحیح اطمینان را روی {a["development_n"]} سؤال توسعه تخمین زدیم. خطای '
        f'کالیبراسیون از {a["original"]["ece"]:.3f} به {a["scaled"]["ece"]:.3f} رسید. این '
        "محاسبه فقط برای تحلیل است و پاسخ مدل را تغییر نمی‌دهد. وزن‌ها ثابت ماندند.</p>\n"
        "    <h2>اجرای ۱۰۰ سؤال رسمی</h2>"
    )
    content += table(
        ["فاز", "فراخوانی", "توکن کل", "حداکثر توکن شاهد"],
        [
            [k, str(v["audit"]["calls"]), str(v["audit"]["tokens"]), str(v["peak_context"])]
            for k in PHASES
            for v in [d["official"]["runs"][k]]
        ],
    )
    content += (
        "<p>تمام پرامپت‌ها و پاسخ‌های آزمایش اصلی را با بازپخش اسناد روی GPU دوم بازتولید کردیم."
        " زمان بازپخش با اجرای زنده قابل مقایسه نیست. پاسخ‌نامهٔ رسمی در دسترس نبود. هیچ فایلی به"
        " زین‌دی ارسال نشد.</p>"
    )
    (root / "dashboard.html").write_text(
        page("گزارش فاز ۱۵ | TelcoRetrieve", content, base64.b64encode(image.read_bytes()).decode())
    )


if __name__ == "__main__":
    render(Path("../runs/p15results"))
