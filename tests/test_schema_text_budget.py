"""Record descriptions in the result schema.

A ``schema_description`` replaces the description of a record's JSON schema only: the schema still lists the record's
fields, and the record keeps the configuration every result record has.
"""

from __future__ import annotations

from os_optics.contracts import ValidationResult
from os_optics.contracts import results
from os_optics.contracts.outcome import ReturnAnalysisRecord

SUMMARIZED_RECORDS = (
    results.ExposureReport, results.ElementExposure, results.SurfaceExposure, results.ExposureHit,
    results.RatingComparison, results.RatingCondition, results.NonlinearConversionResult,
    results.FirstOrderTransfer, results.PolarizationMixture, results.CoherentExposureGroup,
    results.CoherentSuperposition, ReturnAnalysisRecord,
)


def test_summarized_records_keep_their_fields_and_detailed_python_help():
    definitions = ValidationResult.model_json_schema()["$defs"]
    for model in SUMMARIZED_RECORDS:
        name = model.__name__
        assert len(definitions[name]["description"]) < len(model.__doc__), name
        assert set(definitions[name]["properties"]) == set(model.model_fields), name


def test_a_schema_description_does_not_change_the_record():
    """``schema_description`` replaces the description of the JSON schema only: the record still refuses unknown fields and
    non-finite numbers and is immutable, as every result record is."""

    for model in SUMMARIZED_RECORDS:
        name = model.__name__
        config = model.model_config
        assert (config["frozen"], config["extra"], config["allow_inf_nan"]) == (True, "forbid", False), name


def _description_words(node) -> int:
    if isinstance(node, list):
        return sum(_description_words(item) for item in node)
    if isinstance(node, dict):
        return sum(len(value.split()) if key == "description" and isinstance(value, str) else _description_words(value)
                   for key, value in node.items())
    return 0


def test_generated_result_schema_description_budget():
    words = _description_words(ValidationResult.model_json_schema())
    assert 0 < words <= 13_800
