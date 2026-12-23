"""Evaluate a slightly tilted and decentred lens at four fields and two sensor positions.

Run ``python examples/sensor_imaging/evaluate.py`` from a checkout. The lens, the request and the report are plain JSON, so another
program can send and read the same documents. ``--write`` replaces ``report.json``.
"""

import json
import sys
from pathlib import Path

from os_optics.local import json_api

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def shown(quantity):
    """A number only where the Engine states one. Otherwise its cause and reason."""

    if quantity["status"] == "MODELED":
        return f"{quantity['value']:.4f}"
    return f"{quantity['cause']}:{quantity['reason']}"


def main():
    reply = json_api.sensor_imaging(read("project.json"), read("request.json"))
    if not reply.pop("ok"):
        sys.exit(json.dumps(reply["error"], indent=2))
    for position in reply["positions"]:
        print(f"sensor shift {position['sensor_shift_mm']} mm")
        for row in position["fields"]:
            mtf = row["mtf"][0]
            print(f"  {row['field_id']:>4}  MTF {shown(mtf['meridional'])} {shown(mtf['sagittal'])}"
                  f"  relative illumination {shown(row['relative_illumination'])}"
                  f"  distortion {shown(row['distortion']['measured_focal_length'])}")
    if "--write" in sys.argv:
        (HERE / "report.json").write_text(json.dumps(reply, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
