from pathlib import Path
from subprocess import run


def test_launcher() -> None:
    script = Path("run.sh")
    assert script.exists()
    run(["bash", "-n", str(script)], check=True)
    source = script.read_text()
    assert "HF_HUB_OFFLINE=1" in source
    assert "set -euo pipefail" in source
    assert source.index("python -m pytest") < source.index("python -u -m telco.runner")
    assert "ANONYMIZED_TELEMETRY=False" in source
    assert "PYTHONHASHSEED=1234" in source
    assert "umask 077" in source
