"""Standalone commands fail with one clear line, before loading any model."""

import json

import pytest
from patchwork import cli
from typer.testing import CliRunner


@pytest.fixture
def lookup_eval(ws, monkeypatch):
    """Run `patchwork lookup-eval -q <file>` in the workspace; loading the index must not be reached."""

    def no_model(ws):
        raise AssertionError("the embedding model was loaded for a bad questions file")

    monkeypatch.setattr(cli, "_load_index", no_model)

    def run(questions_path) -> tuple[int, str]:
        result = CliRunner().invoke(cli.app, ["lookup-eval", "-q", str(questions_path), "-w", str(ws)])
        return result.exit_code, " ".join(result.output.split())

    return run


@pytest.mark.parametrize("content,message", [
    (None, "Cannot read"),
    (b"{not json", "Cannot read"),
    (b"\xff\xfe", "Cannot read"),
    (json.dumps({"id": 1}).encode(), "is not a list of questions"),
    (json.dumps([]).encode(), "is not a list of questions"),
    (json.dumps([{"id": 1, "kind": "x", "question": "q"}]).encode(), "is not a list of questions"),
    (json.dumps([{"id": 1, "kind": "x", "question": "q", "answers": "calc.py"}]).encode(), "is not a list of questions"),
])
def test_lookup_eval_rejects_a_missing_or_malformed_questions_file(lookup_eval, tmp_path, content, message):
    path = tmp_path / "questions.json"
    if content is not None:
        path.write_bytes(content)

    code, output = lookup_eval(path)

    assert code == 1 and message in output
    assert "Traceback" not in output


def test_lookup_eval_rejects_a_folder_given_as_the_questions_file(lookup_eval, tmp_path):
    code, output = lookup_eval(tmp_path)
    assert code == 1 and "Cannot read" in output
