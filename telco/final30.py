import argparse
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

from open_telco_rag.challenge.seed import set_all_seeds

from telco.audit import audit
from telco.reliability import Meter
from telco.run30 import execute
from telco.runner import DATA
from telco.search26 import Engine
from telco.trial30 import locked

CHOICES = {
    "p25choice.json": "benchmarks/phase25/p25choice.json",
    **{f"p{i}choice.json": f"benchmarks/phase{i}/development.json" for i in range(26, 31)},
    "p28schoice.json": "benchmarks/phase28/selective.json",
}
ASSETS = ("Test.csv", "rank", "embed", "gemma", "db")
PROFILE = "benchmarks/tuning/profile.json"


def hashes(root: Path) -> dict[str, str]:
    paths = [root / "runs" / name for name in CHOICES]
    paths.extend(sorted((root / "app/telco").glob("*.py")))
    paths.extend([root / "app" / PROFILE, root / "data/Test.csv"])
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in paths}


def verify(root: Path) -> None:
    if hashes(root) != json.loads((root / "inputs.json").read_text()):
        raise ValueError("Frozen inputs changed")


def stage(base: Path, dest: Path) -> None:
    source = base.resolve()
    data = source.parent / "data"
    inputs = {source / path: dest / "runs" / name for name, path in CHOICES.items()}
    for path in [source / PROFILE, *sorted((source / "telco").glob("*.py"))]:
        inputs[path] = dest / "app" / path.relative_to(source)
    for path in [*inputs, source / "telco/final30.py", *(data / name for name in ASSETS)]:
        if not path.exists():
            raise FileNotFoundError(path)
    dest.mkdir(mode=0o700)
    for src, target in inputs.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, target)
    (dest / "data").mkdir()
    for name in ASSETS:
        (dest / "data" / name).symlink_to(data / name)
    (dest / "inputs.json").write_text(json.dumps(hashes(dest), indent=2) + "\n")
    verify(dest)


def receipt(info: dict[str, int | str], expected: int) -> dict[str, int | str]:
    if (
        info["calls"] != 100
        or info["rows"] != 100
        or info["tokens"] != expected
        or not 0 < expected < 10000
    ):
        raise ValueError("Incomplete run or invalid budget")
    return info


def run() -> None:
    root = Path.cwd().parent
    verify(root)
    if DATA != root / "data" or {p.name for p in (root / "runs").iterdir()} != set(CHOICES):
        raise ValueError("Expected a clean isolated directory")
    policy = locked()
    set_all_seeds(1234)
    model = Meter.load(DATA / "gemma", "cuda:0")
    execute("official", model, Engine())
    path = root / "runs/p30official"
    info = audit(DATA / "Test.csv", path)
    cost = json.loads((root / "runs/p30choice.json").read_text())["cost"][policy.mode]
    verify(root)
    (root / "receipt.json").write_text(json.dumps(receipt(info, cost), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["stage", "run"])
    parser.add_argument("dest", type=Path, nargs="?")
    args = parser.parse_args()
    if args.task == "stage":
        if args.dest is None:
            parser.error("Provide a new destination")
        stage(Path.cwd(), args.dest)
    else:
        run()
