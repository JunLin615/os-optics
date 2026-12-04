"""The exposure records of the result schema.

A ``schema_description`` replaces the description of a record's JSON schema only: the schema still lists the record's
fields, and the record keeps the configuration every result record has.
"""

from __future__ import annotations

from os_optics.contracts import ValidationResult
from os_optics.contracts import results

EXPOSURE_RECORDS = ("ExposureReport", "ElementExposure", "SurfaceExposure", "ExposureHit", "RatingComparison", "RatingCondition")


def test_an_exposure_record_s_schema_lists_the_record_s_fields():
    definitions = ValidationResult.model_json_schema()["$defs"]
    for name in EXPOSURE_RECORDS:
        # (the description only: no field of the record changed)
        assert set(definitions[name]["properties"]) == set(getattr(results, name).model_fields), name


def test_a_schema_description_does_not_change_the_record():
    """``schema_description`` replaces the description of the JSON schema only: the record still refuses unknown fields and
    non-finite numbers and is immutable, as every result record is."""

    for name in EXPOSURE_RECORDS:
        config = getattr(results, name).model_config
        assert (config["frozen"], config["extra"], config["allow_inf_nan"]) == (True, "forbid", False), name
