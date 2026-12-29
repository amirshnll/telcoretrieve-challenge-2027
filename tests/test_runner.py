import csv
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from open_telco_rag.challenge.prompt import build_prompt
from open_telco_rag.types import SearchResult

from telco.runner import Experiment, metrics, run, validation


def test_local_validation(tmp_path: Path) -> None:
    questions, answers = validation(tmp_path)
    assert len(questions.read_text().splitlines()) == 11
    assert len(answers.read_text().splitlines()) == 11
    assert "answer" not in questions.read_text().splitlines()[0]


def test_experiment(tmp_path: Path) -> None:
    source = tmp_path / "questions.csv"
    source.write_text("ID,question,options\n01,Is it true?,{}\n02,Is it false?,{}\n")
    generator = Mock()
    generator.render.side_effect = lambda text: text
    generator.generate.side_effect = ["TRUE", "FALSE"]
    search = Mock(return_value=[SearchResult("A passage", 0, {}, "Rel-19/document")])
    folder = tmp_path / "run"
    folder.mkdir()
    report = Experiment(search, generator, build_prompt).evaluate(source, folder, None)
    assert report["accuracy"] is None and report["overall"] is None
    assert report["count"] == 2 and generator.generate.call_count == 2
    assert search.call_count == 2
    with (folder / "submission.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["ID"] == "01" and rows[1]["answer"] == "FALSE"
    assert generator.generate.call_args_list[0].args[0] == rows[0]["input_prompt"]
    answers = tmp_path / "labels.csv"
    answers.write_text("ID,answer\n01,TRUE\n02,TRUE\n")
    scores = metrics(source, folder / "submission.csv", answers)
    assert scores["accuracy"] == 50
    assert scores["overall"] == pytest.approx(35 + 0.3 * float(str(scores["token_efficiency"])))
    source.write_text("ID,question,options\n02,Other?,{}\n")
    with pytest.raises(ValueError):
        metrics(source, folder / "submission.csv", None)


def test_entry(tmp_path: Path) -> None:
    output = tmp_path / "run"
    with patch("telco.runner.build_search") as search, patch("telco.runner.Gemma.load") as load:
        search.return_value.return_value = [SearchResult("fact", 0, {}, "Rel-19/x")]
        load.return_value.render.side_effect = lambda text: text
        load.return_value.generate.return_value = "TRUE"
        run(None, output)
        assert json.loads((output / "metrics.json").read_text())["count"] == 10
        with pytest.raises(FileExistsError):
            run(None, output)


def test_focus_flag() -> None:
    from telco.focus import focused_prompt
    from telco.runner import arguments

    assert arguments(["--output", "run", "--focused"]).builder is focused_prompt
    assert arguments(["--output", "run"]).builder is build_prompt
    with pytest.raises(SystemExit):
        arguments(["--output", "run", "--packed", "--focused"])


def test_grounded_flag() -> None:
    from telco.focus import grounded_prompt
    from telco.runner import arguments

    assert arguments(["--output", "run", "--grounded"]).builder is grounded_prompt
