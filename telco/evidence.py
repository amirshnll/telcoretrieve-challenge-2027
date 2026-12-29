import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class EvidenceAudit:
    database: Path

    def measure(self, trace: Path) -> dict[str, float]:
        ranks: list[int] = []
        with closing(
            sqlite3.connect(self.database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as conn:
            for line in trace.read_text().splitlines():
                row = json.loads(line)
                result = conn.execute(
                    "SELECT doc_id FROM bm25_index WHERE rowid=?", (int(row["id"]),)
                ).fetchone()
                if not result:
                    raise ValueError(f"No source chunk for {row['id']}")
                hits: list[str] = row["evidence"][:5]
                ranks.append(hits.index(result[0]) + 1 if result[0] in hits else 0)
        if not ranks:
            raise ValueError("No validation rows")
        return {
            "count": len(ranks),
            "hit_at_1": mean(float(r == 1) for r in ranks),
            "hit_at_5": mean(float(r > 0) for r in ranks),
            "mrr_at_5": mean(1 / r if r else 0.0 for r in ranks),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if json.loads((folder / "metrics.json").read_text())["dataset"] != "validation":
        raise ValueError("Only validation IDs denote source rowids")
    database = (
        Path(__file__).resolve().parents[2]
        / "data/db/otel-0.6b_text_baseline_b512_v256_full_fts.db"
    )
    report = EvidenceAudit(database).measure(folder / "trace.jsonl")
    (folder / "evidence.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
