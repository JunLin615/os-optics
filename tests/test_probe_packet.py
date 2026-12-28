"""An untraced branch starts with the same optical history as a traced fork."""

from dataclasses import fields

import numpy as np

from os_optics import NumericalConfig, builders as B
from os_optics.contracts import ProjectSnapshot
from os_optics.optics.materials.library import MaterialLibrary
from os_optics.optics.rays.tracer import SINK_APERTURE_TRUNCATION, Tracer
from os_optics.scene.lower import lower_scene


def test_probe_inherits_fork_state_on_retained_rows():
    source = B.laser("L", wavelength_nm=780.0, waist_radius_mm=0.5, position=(0, 0, 0), direction=(1, 0, 0))
    mirror = B.mirror_for_reflection("M", position=(20, 0, 0), d_in=(1, 0, 0), d_out=(0, 1, 0), clear_radius_mm=1.2)
    project = ProjectSnapshot(components=(source, mirror))
    cfg = NumericalConfig()
    library = MaterialLibrary(project.materials, cfg)
    scene, _ = lower_scene(project, cfg, library)
    tracer = Tracer(scene, library, cfg)
    parent = tracer._root_packet(scene.sources[0], 0, 780.0, 1.0)
    parent.polarization_open = True
    parent.grating_steps = (("G", 1),)
    parent.groove_path = (0.01,)
    parent.power_scope = ("ND",)
    parent.coherent_twin = True
    parent.sampling = 0.02
    parent.harmonic_at = ("C",)
    parent.take("edge", 1e-7)
    parent.crossings["plane"] = 1
    parent.opl[:] = np.arange(len(parent.o))
    surface = scene.surfaces[0]
    kind = SINK_APERTURE_TRUNCATION
    fork = parent.fork(parent.path_id, surface.surface_id, kind)
    tracer._branch(parent, kind, surface, parent.d[0], parent.gstate, parent.chief_power())
    seed = tracer.out.untraced_branches[0].seed

    # A probe continues the same path, with a new interaction and no differential rays.
    rows = tracer._probe_rows(parent)
    kept = np.r_[0, rows]
    fork.crossings = parent.crossings
    fork.passes_owner = surface.owner_id
    fork.interactions += 1
    fork.lineage.append(f"{surface.surface_id}:{kind.lower()}")
    fork.differential = 0
    fork.launch_rows = rows - 1
    fork.pupil_total = len(rows)
    for field in fields(seed):
        expected = getattr(fork, field.name)
        if field.name in {"o", "d", "e1", "e2", "jones", "alive", "opl", "length"}:
            expected = expected[kept]
        actual = getattr(seed, field.name)
        if isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(actual, expected, err_msg=field.name)
        else:
            assert actual == expected, field.name
    assert seed.crossings is not parent.crossings
