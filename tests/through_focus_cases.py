"""Lenses for the through-focus tests, and planes moved by hand so that a comparison never uses the calculation under test."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from os_optics.local import evaluate_project

from local_helpers import catalog_document

LENS = Path(__file__).resolve().parents[1] / "examples" / "sensor_imaging" / "project.json"
LINES = (486.13, 587.56, 656.27)
FACING = {"along": (1.0, 0.0, 0.0, 0.0), "against": (0.0, 1.0, 0.0, 0.0)}
#: A coarse sampling that still resolves the diffraction quantities of the lens on most planes.
COARSE = {"launch_grid": 24, "psf_samples": 32, "psf_half_width_um": 25.0, "frequencies_cyc_per_mm": [0.0, 20.0, 50.0, 100.0]}


def turned(axis: int, degrees: float) -> tuple[float, float, float, float]:
    half = math.radians(degrees) / 2.0
    out = [math.cos(half), 0.0, 0.0, 0.0]
    out[1 + axis] = math.sin(half)
    return tuple(out)


def tilted_lens(fields=(0.0, 5.0), lines=LINES[:2], sensor=FACING["along"], **plane) -> dict:
    """The example lens (a cemented doublet and a tilted, decentred aspheric element behind a stop) lit from infinity at ``fields``
    degrees. ``sensor``: the image plane's orientation. ``plane``: other fields of that plane."""

    document = json.loads(LENS.read_text(encoding="utf-8"))
    lamp = document["components"].pop(0)
    model = lamp["source_model"]
    model["wavelength_nm"] = lines[0]
    if len(lines) > 1:
        del model["wavelength_nm"], model["power_w"]
        model["spectral_lines"] = [{"wavelength_nm": nm, "power_w": 0.001 * (k + 1)} for k, nm in enumerate(lines)]
    for k, angle in enumerate(fields):
        source = copy.deepcopy(lamp)
        source["instance_id"] = f"F{k}"
        source["nominal_pose"] = {"position_mm": [-20.0 * math.tan(math.radians(angle)), 0.0, -20.0], "quaternion_wxyz": list(turned(1, angle))}
        document["components"].append(source)
    # The example is symmetric about y = 0, where a point spread function can have two equal peaks and rounding picks one.
    document["components"][1]["nominal_pose"]["position_mm"][1] = 0.02
    document["observations"][0]["pose"]["quaternion_wxyz"] = list(sensor)
    document["observations"][0].update(plane)
    return document


def normal_of(quaternion) -> np.ndarray:
    """The z axis of a frame turned by a unit quaternion, written out."""

    w, x, y, z = quaternion
    return np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)])


def moved(document: dict, monitor: str, offset: float) -> dict:
    out = copy.deepcopy(document)
    pose = next(o for o in out["observations"] if o["observation_id"] == monitor)["pose"]
    pose["position_mm"] = (np.array(pose["position_mm"], dtype=float) + offset * normal_of(pose["quaternion_wxyz"])).tolist()
    return out


def evaluated(document: dict):
    return evaluate_project(document, catalog=catalog_document()).results()


def fresh(document: dict, monitor: str, offset: float, imaging: dict) -> dict:
    """The ordinary analysis of a Project whose plane was moved by hand: its own run, its own traces."""

    return evaluated(moved(document, monitor, offset)).imaging(monitor, imaging).model_dump(mode="json", by_alias=True)


def assert_same_analysis(actual, expected, tolerance: float = 1e-6, at: str = "") -> None:
    """Every state, reason, message and number of two analysis documents agrees: within ``tolerance``, relative above 1 (so absolute for
    a transfer value or a Strehl ratio). Identity and settings name the run and the offset."""

    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), at
        for key in expected:
            if at or key not in ("identity", "settings"):
                assert_same_analysis(actual[key], expected[key], tolerance, f"{at}/{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), at
        for k, pair in enumerate(zip(actual, expected)):
            assert_same_analysis(*pair, tolerance, f"{at}[{k}]")
    elif isinstance(expected, float) and isinstance(actual, (int, float)):
        assert abs(actual - expected) <= tolerance * max(1.0, abs(expected)), (at, actual, expected)
    else:
        assert actual == expected or (isinstance(actual, float) and abs(actual - expected) <= tolerance), (at, actual, expected)
