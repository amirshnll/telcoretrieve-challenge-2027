
from telco.review14 import Row, page, table


def test_html_safety_and_offline() -> None:
    text = table(["نسخه", "تست"], [["A", "<script>"]])
    assert "&lt;script&gt;" in text and "<script>" not in text
    content = page("گزارش", text, "YWJj")
    assert 'dir="rtl"' in content and "data:image/png;base64,YWJj" in content
    assert "https://" not in content


def test_reporting_units() -> None:
    row = Row("14", 100, 80, 9000, 84.5)
    assert row.accuracy == 80 and row.cost == 90
