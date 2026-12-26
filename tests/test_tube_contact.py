import pytest

from os_optics.assembly_plan.kernel.catalog import KernelCatalog
from os_optics.assembly_plan.kernel.tube_contact import fork_contact
from os_optics.assembly_plan.mechanical import (
    MechanicalCatalogError,
    canonical_mechanical_bytes,
    load_mechanical_catalog,
    seal_mechanical_document,
)
from test_plan_fork_clamp import catalog


REGION = dict(min_mm=[18, 7, 6], max_mm=[23, 11, 8])
AXIS = (100., 112.5)
HOLE = (137.5, 112.5)


def _document():
    doc = catalog()
    doc["schema_version"] = "1.2"
    holder = next(i for i in doc["identities"] if i["kind"] == "POST_HOLDER")
    fork = next(i for i in doc["identities"] if i["kind"] == "FORK_CLAMP")
    fork["slot_end_mm"] = 38
    return doc, holder, fork


def _load(doc):
    data = canonical_mechanical_bytes(seal_mechanical_document(doc))
    result = load_mechanical_catalog(data)
    assert canonical_mechanical_bytes(result) == data
    return result


def _pair(doc):
    parsed = _load(doc)
    kernel = KernelCatalog.from_identities(((i, parsed.publisher) for i in parsed.identities), parsed.policy)
    fork, = kernel.clamps
    holder = kernel.holders[0].paired(kernel.posts[0], fork)
    assert holder is not None
    return holder, fork


@pytest.mark.parametrize(("field", "reason"), [("knob_solid_mm", "KNOB"), ("tool_space_mm", "LOCK_TOOL")])
def test_contact_distinguishes_solids_outline_and_alternate_yaw(field, reason):
    doc, holder, fork = _document()
    assert fork_contact(*_pair(doc), AXIS, HOLE) == ()
    holder[field] = REGION
    fork["contact_thickness_mm"] = 8
    assert fork_contact(*_pair(doc), AXIS, HOLE) == (reason + "_OUTLINE_OVERLAP",)

    fork["arm_solid_mm"] = REGION
    with pytest.raises(ValueError, match=f"^{reason}_INTERFERENCE$"):
        fork_contact(*_pair(doc), AXIS, HOLE)
    assert fork_contact(*_pair(doc), AXIS, (62.5, 112.5)) == ()

    fork["arm_solid_mm"] = dict(min_mm=[18, 7, 5], max_mm=[23, 11, 6])
    assert fork_contact(*_pair(doc), AXIS, HOLE) == (reason + "_OUTLINE_OVERLAP",)


def test_contact_volume_requires_schema_12():
    doc, holder, _ = _document()
    holder["knob_solid_mm"] = REGION
    doc["schema_version"] = "1.1"
    with pytest.raises(MechanicalCatalogError) as exc:
        _load(doc)
    assert "fork contact geometry requires mechanical schema 1.2" in str(exc.value.problems)


def test_screw_head_can_interfere_beyond_the_outline():
    doc, holder, fork = _document()
    holder["knob_solid_mm"] = dict(min_mm=[36, -1, 8], max_mm=[39, 1, 10])
    fork.update(contact_thickness_mm=8, screw_seat_height_mm=5, screw_head_diameter_mm=9,
                screw_head_height_mm=4)
    with pytest.raises(ValueError, match="^KNOB_INTERFERENCE$"):
        fork_contact(*_pair(doc), AXIS, HOLE)
