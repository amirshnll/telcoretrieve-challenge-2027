import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path


def changes(a: Path, b: Path) -> dict[str, int | str]:
    hashes = (sha256(), sha256())
    diff = 0
    first = -1
    total = 0
    with a.open("rb") as x, b.open("rb") as y:
        while True:
            left, right = x.read(4096), y.read(4096)
            if not (left or right):
                break
            hashes[0].update(left)
            hashes[1].update(right)
            if left != right:
                if not diff:
                    first = total
                diff += 1
            total += 1
    return {
        "different_pages": diff,
        "first_block": first,
        "blocks": total,
        "block_bytes": 4096,
        "original": hashes[0].hexdigest(),
        "active": hashes[1].hexdigest(),
    }


def connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def audit(a: Path, b: Path) -> dict[str, object]:
    counts = {}
    with closing(connect(a)) as x, closing(connect(b)) as y:
        for table in ("embeddings", "embedding_metadata"):
            query = f"SELECT * FROM {table} ORDER BY rowid"
            try:
                left, right = x.execute(query), y.execute(query)
            except sqlite3.Error as exc:
                raise ValueError("Unreadable collection") from exc
            if left.description != right.description:
                raise ValueError("Different metadata schema")
            count = 0
            for old, new in zip(left, right, strict=True):
                if old != new:
                    raise ValueError(f"Different content at {table} row {count}")
                count += 1
            if not count:
                raise ValueError("Empty collection")
            counts[table] = count
    return {"equal": True, "rows": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("active", type=Path)
    args = parser.parse_args()
    pages = changes(args.original, args.active)
    print(pages, flush=True)
    result = {**pages, **audit(args.original, args.active)}
    print(result)
    Path("benchmarks/phase30/index.json").write_text(json.dumps(result, indent=2) + "\n")
