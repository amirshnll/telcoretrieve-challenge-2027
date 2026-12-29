import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def lint(source: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "flake8", "--stdin-display-name=telco/sample.py", "-"],
        input=source,
        text=True,
        capture_output=True,
        check=False,
    )


def test_linter_is_pinned_and_runs_before_inference() -> None:
    pins = Path("requirements.txt").read_text().splitlines()
    for package in ("flake8", "mccabe", "pycodestyle", "pyflakes"):
        assert f"{package}=={version(package)}" in pins
    script = Path("run.sh").read_text().splitlines()
    assert script.index("python -m flake8 tests telco") < script.index("python -m pytest -q")


def test_lint_preserves_line_limit_and_reports_errors() -> None:
    line = "x = " + "1" * 96
    assert lint(line + "\n").returncode == 0
    invalid = lint(line + "1\nimport os\nprint(missing)\n")
    assert invalid.returncode == 1
    for code in ("E501", "F401", "F821"):
        assert code in invalid.stdout
