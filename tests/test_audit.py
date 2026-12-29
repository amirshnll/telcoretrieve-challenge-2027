import csv
import json
from hashlib import sha256
from pathlib import Path

import pytest
from open_telco_rag.challenge.tokens import count_tokens

from telco.audit import audit


def test_audit_prompt_consistency(tmp_path: Path) -> None:
    source = tmp_path / "test.csv"
    source.write_text("ID,question,options\n01,True?,{}\n")
    folder = tmp_path / "calls"
    folder.mkdir()
    text = "Evidence\nTrue?"
    sent = {"ID": "01", "input_prompt": text, "rendered": "<bos>" + text}
    log = folder / (sha256(b"01").hexdigest() + ".json")
    log.write_text(json.dumps(sent))
    record = {
        "id": "01",
        "input_prompt": text,
        "rendered": sent["rendered"],
        "answer": "TRUE",
        "tokens": count_tokens(text),
        "passages": 1,
        "evidence": ["Rel-19/file"],
    }
    (tmp_path / "trace.jsonl").write_text(json.dumps(record))
    with (tmp_path / "submission.csv").open("w") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerows([["ID", "input_prompt", "answer"], ["01", text, "TRUE"]])
    assert audit(source, tmp_path)["calls"] == 1
    log.write_text(json.dumps({**sent, "rendered": "different"}))
    with pytest.raises(ValueError):
        audit(source, tmp_path)
    log.unlink()
    with pytest.raises(ValueError):
        audit(source, tmp_path)
