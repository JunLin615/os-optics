"""JSON files written by Windows PowerShell 5.1 work like plain UTF-8."""

import json
from pathlib import Path

import pytest

from os_optics.cli import main
from os_optics.prescription import read_prescription_project


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-16-be"])
def test_validate_reads_bom_marked_requests(tmp_path, capsys, encoding):
    path = tmp_path / "request.json"
    text = (Path(__file__).parent / "fixtures" / "requests" / "keplerian_expander.json").read_text(encoding="utf-8")
    if encoding == "utf-16-be":
        text = "\ufeff" + text
    path.write_bytes(text.encode(encoding))
    assert main(["validate", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_compare_reads_bom_marked_results(tmp_path, capsys, encoding):
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    text = '{"label": "렌즈"}'
    left.write_bytes(text.encode("utf-8"))
    right.write_bytes(text.encode(encoding))
    assert main(["compare", str(left), str(right)]) == 0
    assert capsys.readouterr().out.strip() == "equivalent"


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_export_reads_bom_marked_project(tmp_path, capsys, encoding):
    project = tmp_path / "project.json"
    lens = Path(__file__).parent / "fixtures" / "seq" / "asphere.seq"
    document = read_prescription_project(lens, catalog=None).payload()
    project.write_bytes(json.dumps(document).encode(encoding))
    out = tmp_path / "lens.seq"
    assert main(["project", "export-prescription", str(project), "--format", "seq", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert out.stat().st_size > 0


def test_validate_reports_truncated_utf16_as_invalid_input(tmp_path, capsys):
    path = tmp_path / "request.json"
    path.write_bytes(b"\xff\xfe{")
    assert main(["validate", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["issues"][0]["code"] == "INVALID_INPUT"
