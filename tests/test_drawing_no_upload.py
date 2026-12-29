"""Local drawing makes no upload. The retired route makes no request, even with --no-upload."""

from __future__ import annotations

import json

import pytest

from derive_helpers import OPTICAL_FIXTURE
from plan_helpers import MECHANICAL, derive
from commerce_stub import StubServer
from delivery_helpers import sealed_reference_deliveries
from os_optics.cli import main
from test_commerce_cli import token_file
from test_commerce_client import AGENT, DRAWING_FILES, RESOLUTION_ID, new_state


@pytest.fixture()
def stub():
    with StubServer(new_state(deliveries=sealed_reference_deliveries())) as server:
        yield server


@pytest.fixture()
def env(stub, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.delenv("OPENSCI_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("OPENSCI_API_URL", stub.url)
    monkeypatch.setenv("OPENSCI_TOKEN_FILE", str(token_file(tmp_path / "agent-token", AGENT)))
    return home


def test_the_drawing_is_written_and_nothing_is_uploaded(env, stub, capsys, tmp_path):
    derive(tmp_path)
    out = tmp_path / "drawing"
    code = main(["assembly", "plan", "draw", str(tmp_path / "plan"), "--out", str(out),
                 "--mechanical", *MECHANICAL, "--catalog", str(OPTICAL_FIXTURE)])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0 and doc["delivery_ready"] is True and "upload" not in doc, doc
    assert {p.name for p in out.iterdir()} == DRAWING_FILES | {"preview.zip", "assembly-detail.json"}
    assert not stub.state.requests and not stub.state.artifact_sets


def test_retired_drawing_makes_no_request(env, stub, capsys, tmp_path):
    for extra in ([], ["--no-upload"]):
        out = tmp_path / ("drawing" + "".join(extra))
        code = main(["assembly", "drawing", RESOLUTION_ID, "--out", str(out), *extra])
        doc = json.loads(capsys.readouterr().out)
        assert code == 67 and doc["error"]["code"] == "ROUTE_RETIRED"
        assert not out.exists()
    assert not stub.state.requests and not stub.state.artifact_sets


def test_no_upload_is_hidden_and_upload_does_not_exist(capsys):
    with pytest.raises(SystemExit):
        main(["assembly", "drawing", "--help"])
    usage = capsys.readouterr().out.split("\n\n", 1)[0]  # (the description says it is accepted; the usage does not list it)
    assert "--no-upload" not in usage and "--upload" not in usage
    with pytest.raises(SystemExit) as refused:
        main(["assembly", "drawing", RESOLUTION_ID, "--out", "x", "--upload"])
    assert refused.value.code == 64
