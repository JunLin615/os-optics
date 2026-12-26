"""The headless JSON API method registry, capabilities, binary transport and dispatch."""

from __future__ import annotations

import dataclasses
import inspect
import json

import pytest

from os_optics.local import json_api
from os_optics.local.api_registry import CATEGORIES, INPUT_INVALID, INTERNAL_ERROR, METHOD_NOT_IN_RUNTIME

#: Module-level functions of json_api that are not methods of the API (helpers, the dispatch itself).
NOT_METHODS = {"call_method", "catalog_summary", "composition_capability", "product_summary", "run_summary", "stopped_reply"}


def test_every_public_json_api_function_is_a_registered_method_or_a_named_helper():
    public = {name for name, value in vars(json_api).items()
              if inspect.isfunction(value) and not name.startswith("_") and value.__module__ in {json_api.__name__, "os_optics.composition.json_wrappers"}}
    assert public - NOT_METHODS == set(json_api.API_METHODS)
    assert not NOT_METHODS & set(json_api.API_METHODS)
    assert {m.category for m in json_api.API_METHODS.values()} <= set(CATEGORIES)
    assert json_api.API_METHODS.of_category("workspace") == sorted(json_api.WORKSPACE_FUNCTIONS)


def test_capabilities_list_the_registered_methods():
    caps = json_api.capabilities()
    methods = caps["json_api_methods"]
    assert list(methods) == sorted(json_api.API_METHODS)
    assert methods["install_catalog"] == {"category": "runtime", "parameters": ["data", "expected_sha256"], "required": ["data"],
                                          "data": "data", "runtime_state": True}
    assert methods["generate_assembly_drawing"] == {"category": "assembly", "parameters": ["package", "detail", "options"],
                                                    "required": ["package", "detail"], "file_map": "package", "data": "detail"}
    assert methods["run_results"]["file_map"] == "files" and methods["commercial_submission"]["file_map"] == "run_files"
    # Python-host keyword-only parameters (a catalog object) are not part of the JSON surface
    assert methods["check_project"]["parameters"] == ["document", "pattern_files"] and methods["check_project"]["file_map"] == "pattern_files"
    assert methods["paraxial_analysis"]["parameters"] == ["document", "request"]
    assert caps["composition"]["functions"] == json_api.API_METHODS.of_category("workspace")
    assert caps["project_ops"]["call"] == "update_project(document, ops, options=None, pattern_files=None)"
    assert methods["update_project"]["file_map"] == "pattern_files"
    assert caps["run_freshness"]["call"] == "run_freshness(document, run, verify=False)"


def test_call_method_dispatches_registered_methods_only():
    reply, files = json_api.call_method("example_project_document", {"kind": "focus"})
    assert reply["ok"] is True and reply["kind"] == "focus" and files is None
    json.dumps(reply, allow_nan=False)
    for name in ("catalog_summary", "run_summary", "load_project", "call_method", "__doc__", 3):
        reply, files = json_api.call_method(name, {})
        assert reply["error"]["code"] == METHOD_NOT_IN_RUNTIME and files is None
    for params, message in (({"kind": "project", "catalog": {}}, "not ['catalog']"), ([], "a JSON object"), ({}, "needs ['kind']")):
        reply, _ = json_api.call_method("json_schema", params)
        assert reply["error"]["code"] == INPUT_INVALID and message in reply["error"]["problems"][0]["message"]
    reply, _ = json_api.call_method("json_schema", {"kind": "project"}, file_map={"a": b""})
    assert reply["error"]["code"] == INPUT_INVALID and "takes no files" in reply["error"]["problems"][0]["message"]
    reply, _ = json_api.call_method("run_results", {"files": {}}, file_map={"a": b""})
    assert reply["error"]["code"] == INPUT_INVALID and "given twice" in reply["error"]["problems"][0]["message"]


def test_call_method_binds_bytes_and_returns_the_reply_bytes_apart():
    # run_project's run directory comes back as bytes beside a JSON-safe reply; run_results binds those bytes
    example = json_api.example_project_document()["project"]
    reply, files = json_api.call_method("run_project", {"document": example})
    assert reply["ok"] is True and "files" not in reply and set(files) >= {"manifest.json", "project.json", "local_validation.json"}
    json.dumps(reply, allow_nan=False)
    reply, exported = json_api.call_method("run_results", {"query": {"kind": "export", "export_kind": "monitors", "format": "csv"}}, file_map=files)
    assert reply["ok"] is True, reply
    assert "data" not in reply["result"] and set(exported) == {reply["result"]["file_name"]}
    json.dumps(reply, allow_nan=False)
    reply, submission = json_api.call_method("commercial_submission", {}, file_map=files)
    assert reply["ok"] is True and set(submission) == {"submission.json"}
    reply, none = json_api.call_method("run_freshness", {"document": example}, file_map=files)
    assert reply["ok"] is True and reply["freshness"] == "CURRENT" and none is None


def test_capability_methods_are_json_safe_and_match_the_runtime_registry():
    methods = json_api.capabilities()["json_api_methods"]
    assert list(methods) == sorted(json_api.API_METHODS)
    for name, method in json_api.API_METHODS.items():
        advertised = methods[name]
        assert advertised["category"] == method.category
        assert advertised["parameters"] == [parameter.name for parameter in method.parameters]
        assert advertised["required"] == [parameter.name for parameter in method.parameters if parameter.required]
    json.dumps(methods, allow_nan=False)


class InjectedFault(Exception):
    """An exception no JSON API method documents."""


def _assert_internal_error(reply: dict, method: str, type_name: str = "InjectedFault") -> None:
    error = reply["error"]
    assert reply["ok"] is False and error["code"] == INTERNAL_ERROR and error["type"] == type_name, reply
    assert [p["code"] for p in error["problems"]] == [INTERNAL_ERROR]
    message = error["problems"][0]["message"]
    assert message.startswith(f"{method}: os-optics failed with an internal error ({type_name}") and "feedback submit" in message
    json.dumps(reply, allow_nan=False)


def test_every_registered_method_answers_an_unexpected_exception_with_internal_error(monkeypatch):
    """#45: whatever a method raises that it does not document reaches a host as INTERNAL_ERROR with the exception's class,
    never as a Python exception -- for every method the registry holds, files and bytes bound as the method declares."""

    def raises(**_arguments):
        raise InjectedFault("injected")

    names = list(json_api.API_METHODS)
    assert len(names) > 50  # (the walk covers the whole registry, not a sample)
    for name in names:
        method = json_api.API_METHODS[name]
        monkeypatch.setitem(json_api.API_METHODS._methods, name, dataclasses.replace(method, function=raises))
        params = {p: None for p in method.required if p not in (method.file_map, method.data)}
        file_map = {"a.json": b"{}"} if method.file_map is not None else None
        data = b"bytes" if method.data is not None else None
        reply, files = json_api.call_method(name, params, file_map=file_map, data=data)
        assert files is None
        _assert_internal_error(reply, name)


def test_an_interrupt_is_not_answered_as_internal_error(monkeypatch):
    def interrupted(**_arguments):
        raise KeyboardInterrupt

    method = json_api.API_METHODS["capabilities"]
    monkeypatch.setitem(json_api.API_METHODS._methods, "capabilities", dataclasses.replace(method, function=interrupted))
    with pytest.raises(KeyboardInterrupt):
        json_api.call_method("capabilities")


def test_a_real_method_failing_inside_answers_internal_error(monkeypatch):
    """The real ``check_project`` with an exception injected where it reads the Project: INTERNAL_ERROR with its type."""

    def broken(*_args, **_kwargs):
        raise ZeroDivisionError("division by zero")

    example = json_api.example_project_document()["project"]
    monkeypatch.setattr(json_api, "load_project", broken)
    reply, files = json_api.call_method("check_project", {"document": example})
    assert files is None
    _assert_internal_error(reply, "check_project", "ZeroDivisionError")


def test_run_results_answers_internal_error_for_an_undocumented_exception_on_files_verified_or_not(monkeypatch):
    """#45: the unverified-files path of run_results (verify false) and a verified one answer an exception no query
    documents as INTERNAL_ERROR with its type, called directly or through call_method."""

    example = json_api.example_project_document()["project"]
    _, files = json_api.call_method("run_project", {"document": example})

    def broken(*_args, **_kwargs):
        raise IndexError("list index out of range")

    monkeypatch.setattr(json_api, "_run_query", broken)
    for verify in (False, True):
        _assert_internal_error(json_api.run_results(files, {"kind": "describe", "verify": verify}), "run_results", "IndexError")
        reply, _ = json_api.call_method("run_results", {"query": {"kind": "describe", "verify": verify}}, file_map=files)
        _assert_internal_error(reply, "run_results", "IndexError")


def test_configurations_comparison_answers_internal_error_for_an_undocumented_exception(monkeypatch):
    def broken(*_args, **_kwargs):
        raise LookupError("injected")

    monkeypatch.setattr(json_api, "run_reader", lambda files: object())
    monkeypatch.setattr(json_api, "comparison_from_files", broken)
    _assert_internal_error(json_api.configurations_comparison({"manifest.json": b"{}"}), "configurations_comparison", "LookupError")
