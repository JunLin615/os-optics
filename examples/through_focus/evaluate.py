"""Compare three focus positions of a slightly tilted and decentred lens over its field, from one trace of the lens.

Run ``python examples/through_focus/evaluate.py`` from a checkout. ``--full FILE`` also writes the whole report, with every quantity,
curve and wavefront of each position. ``--write`` replaces ``summary.json``.
"""

import json
import sys
from pathlib import Path

from os_optics.local import EvaluationSession

HERE = Path(__file__).parent
CURVES = ("mtf_tangential", "mtf_sagittal")


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def write(path, document):
    path.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def curves(analysis):
    """The polychromatic MTF of every field: numbers only where the analysis states them, otherwise the state and its reason."""

    fields = {}
    for quantity in analysis["quantities"]:
        field, _, curve = quantity["quantity_id"].partition("#poly.")
        if curve in CURVES:
            known = quantity["state"] == "KNOWN"
            fields.setdefault(field, {})[curve] = {"state": quantity["state"], "reason": quantity["reason"], "converged": (quantity["convergence"] or {}).get("converged"),
                                                   "values": analysis["arrays"][quantity["quantity_id"]] if known else None}
    return fields


def summary(report):
    positions = [{**{key: position[key] for key in ("focus_offset_mm", "plane_origin_mm", "status", "execution", "problem")},
                  "fields": curves(position["analysis"]) if position["analysis"] else {}} for position in report["positions"]]
    return {**{key: report[key] for key in ("schema", "schema_version", "request", "plane", "convention", "traces")}, "positions": positions}


def main():
    run = EvaluationSession().evaluate(read("project.json"), outputs=("readings",)).results()
    report = run.through_focus_imaging("sensor", read("request.json"))
    short = summary(report)
    for position in short["positions"]:
        print(f"offset {position['focus_offset_mm']:+.3f} mm  {position['status']}  rays: {position['execution']['path']}")
        for field, row in position["fields"].items():
            print(f"  {field:>5}  " + "  ".join(f"{curve} {[round(v, 4) for v in item['values']] if item['values'] else item['reason']}{'' if item['converged'] else ' (not converged)'}" for curve, item in row.items()))
    print("traces", json.dumps(short["traces"]["nominal"]))
    if "--full" in sys.argv:
        write(Path(sys.argv[sys.argv.index("--full") + 1]), report)
    if "--write" in sys.argv:
        write(HERE / "summary.json", short)


if __name__ == "__main__":
    main()
