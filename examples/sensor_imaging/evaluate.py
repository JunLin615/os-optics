"""Evaluate a slightly tilted and decentred lens at four fields and two sensor positions, and rebuild the MTF from its colours.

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


def combined(colours, axis):
    """``|sum(w D H) / sum(w D)|`` at the first frequency. A dark colour adds nothing. An unknown one leaves the sum unknown."""

    if any(c["transmitted_dc"] is None or (c["transmitted_dc"] and c["transfer"][0][axis] is None) for c in colours):
        return None
    lit = [c for c in colours if c["transmitted_dc"]]
    light = sum(c["weight"] * c["transmitted_dc"] for c in lit)
    return abs(sum(c["weight"] * c["transmitted_dc"] * complex(*c["transfer"][0][axis]) for c in lit)) / light if light else None


def main():
    reply = json_api.sensor_imaging(read("project.json"), read("request.json"))
    if not reply.pop("ok"):
        sys.exit(json.dumps(reply["error"], indent=2))
    print(f"focal length {shown(reply['focal_length'])} mm  F-number {shown(reply['f_number'])}")
    for position in reply["positions"]:
        print(f"sensor shift {position['sensor_shift_mm']} mm")
        for row in position["fields"]:
            mtf = row["mtf"][0]
            print(f"  {row['field_id']:>4}  MTF {shown(mtf['meridional'])} {shown(mtf['sagittal'])}"
                  f"  relative illumination {shown(row['relative_illumination'])}"
                  f"  distortion {shown(row['distortion']['measured_focal_length'])}")
            for k, level in enumerate(row["levels"]):  # each density's terms give the number the report compares
                for axis in ("meridional", "sagittal"):
                    rebuilt, stated = combined(level["colours"], axis), mtf[axis]["numerical"]["values"][k]
                    if (rebuilt is None) != (stated is None) or (stated is not None and abs(rebuilt - stated) > 1e-12):
                        sys.exit(f"{row['field_id']}: the colours give {rebuilt}, the report {stated}")
    if "--write" in sys.argv:
        (HERE / "report.json").write_text(json.dumps(reply, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
