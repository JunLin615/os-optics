"""Trace observations, power-flow records, termination reasons and observer contract."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ...contracts.optics import OpticalPath
from ...contracts.results import GratingOrderResult, NonlinearConversionResult
from ...errors import ValidationIssue
from ...math.exact_linalg import Array, CArray
from ..gaussian import GState
from .decisions import PartialCrossing, SurfaceCoincidenceRecord
from .hits import HeldData, SurfaceHit
from .packet import _Packet
from .scatter import SINK_BULK_SCATTER, SINK_SURFACE_SCATTER, ScatterOrigin

ESCAPED = "ESCAPED"
CLIPPED = "CLIPPED"
ABSORBED = "ABSORBED"
DETECTED = "DETECTED"
BLOCKED_BACK = "BLOCKED_BY_BACK_SIDE"

#: The cause (``numerical_context["cause"]``) of the OUT_OF_MODEL_SCOPE issue of a beam meeting the back of a mirror whose coating
#: transmits: the trace does not follow light through a mirror (``os_optics.local.cavity`` evaluates a cavity fed that way).
MIRROR_TRANSMISSION_NOT_TRACED = "MIRROR_TRANSMISSION_NOT_TRACED"
MAX_INTERACTIONS = "MAX_INTERACTIONS"
ZERO_POWER = "ZERO_POWER"
GRAZING = "GRAZING_INCIDENCE"
MEDIUM_MISMATCH = "MEDIUM_MISMATCH"
MATERIAL_RANGE = "MATERIAL_OUT_OF_RANGE"
COATING_RANGE = "COATING_OUT_OF_RANGE"
DEGENERATE = "DEGENERATE_SURFACE"
TRACE_BUDGET = "TRACE_BUDGET"  # the run's trace budget (max_trace_steps) was spent while this path was traced
NOT_ACCEPTED = "OUTSIDE_ACCEPTANCE"  # an absorbing plane stopped the beam outside its detector's acceptance cone (not detected)
ANNULUS_NOT_FOLLOWED = "ANNULAR_BEAM_NOT_FOLLOWED"  # the annulus behind a central obstruction is cut further on: not followed

# a beam without a valid Gaussian state (e.g. severely truncated) meets an aperture that cuts its rays: the power that
# passes is not computed, so the path is not followed further
TRUNCATED_NOT_FOLLOWED = "TRUNCATED_BEAM_NOT_FOLLOWED"

# the surface id prefix of an observation plane (``scene/lower.py``)
OBSERVATION_PREFIX = "observation/"

# the chief ray crosses an attenuator where its density law leaves the plane uncoated and no uncoated transmittance is stated
# (these three end a probe; a traced beam goes on there with a power that is not computed)
ND_UNCOATED = "ND_UNCOATED_REGION"

# light of a wavelength a Faraday rotator states no response for
FARADAY_UNAVAILABLE = "FARADAY_RESPONSE_UNAVAILABLE"

# a retarder whose retardance is stated per wavelength met by light of another wavelength (out of model scope)
RETARDANCE_UNAVAILABLE = "RETARDANCE_UNAVAILABLE"

# the chief ray's followed order at a diffractive face does not propagate
DIFFRACTIVE_ORDER_NOT_FOLLOWED = "DIFFRACTIVE_ORDER_NONPROPAGATING"

# light of a source inside an element that meets none of the element's faces: it leaves the element through its side, which the scene
# does not describe (ground, painted, polished or in its mount), so where it goes is not known
LEFT_THROUGH_SIDE = "LEFT_THROUGH_SIDE"

# the beam met a diffraction grating: its light goes on in the orders' branches
GRATING_ORDERS = "GRATING_ORDERS"

#: The cause (``numerical_context["cause"]``) of the OUT_OF_MODEL_SCOPE issue of a beam a modulator sends on with a power
#: that is only bounded (``Tracer._do_modulator``): the device states no reflectance, a pattern diffracts the modulated light,
#: a drive level has no phase at the light's wavelength, or the beam's polarization is not known where it decides the power.
MODULATOR_POWER_BOUNDED = "MODULATOR_POWER_BOUNDED"
#: The cause of the OUT_OF_MODEL_SCOPE issue of a modulator beam the trace does not follow (``numerical_context["reason"]``:
#: ``NO_PHASE`` a pattern of drive levels without a response at the light's wavelength, ``EVANESCENT`` a phase ramp turning the
#: light beyond grazing, ``INTO_DEVICE`` a mirror state turning it back into the device): its light goes to an unknown fate.
MODULATOR_BEAM_NOT_FOLLOWED = "MODULATOR_BEAM_NOT_FOLLOWED"
# the beam met a modulator: its light goes on in the beams it sent (none followed: the handler booked all of it)
MODULATOR_BEAMS = "MODULATOR_BEAMS"
#: The reason (``numerical_context["reason"]`` of a ``MODULATOR_POWER_BOUNDED`` issue) a modulator's beam carries its power as
#: an upper bound only: the pixel lattice (every micromirror array: a blazed grating; an LCOS whose fill factor is below 1)
#: or the pattern spreads that light into diffraction orders, so the geometric beam carries at most its state's share x
#: ``fill_factor`` x reflectance; ``MODULATOR_FIELD`` (``results modulator``) computes the orders.
MODULATOR_DIFFRACTION_IN_ANALYSIS = "MODULATOR_DIFFRACTION_IN_ANALYSIS"
#: The value of ``numerical_context["polarization_coupling"]`` of a ``MODULATOR_POWER_BOUNDED`` issue whose bound holds light
#: the device's stated reflection matrix moves between the two polarizations: under a pattern (a coupling element, or an
#: orthogonal element that differs between the levels shown) the bound takes the most either output can carry over the
#: levels shown, and ``MODULATOR_FIELD`` computes how it divides among the orders; on a uniform level, for a beam whose
#: polarization is open, the most the matrix reflects of any polarization.
MODULATOR_POLARIZATION_COUPLED = "MODULATOR_POLARIZATION_COUPLED"
#: The value of ``numerical_context["subpixel_field"]`` of a ``MODULATOR_POWER_BOUNDED`` issue of a beam leaving a device whose
#: pattern states its field finer than one pixel at the light's wavelength: the trace takes the device as patterned (the
#: structure inside each pixel diffracts too), steers the modulated beam by the ramp of each pixel's mean field and bounds
#: it by the most any sample reflects; ``MODULATOR_FIELD`` computes the orders from the samples.
MODULATOR_SUBPIXEL_FIELD = "MODULATOR_SUBPIXEL_FIELD"
#: The reason (``EngineInputError.context["reason"]``, code ``INVALID_INPUT``) a trace refuses a modulator showing a pattern
#: file whose array the scene was lowered without (``lower_scene(patterns=None)``): the trace never takes the pixels of a
#: pattern it was not given for an unknown pattern; every caller that traces passes the pattern store.
MODULATOR_PATTERN_NOT_SUPPLIED = "MODULATOR_PATTERN_NOT_SUPPLIED"

# Power ledger sink kinds (where traced power leaves the modelled beams).
SINK_DETECTED = "DETECTED"  # absorbed by an absorbing observation plane (a detector / dump face) on its active area
SINK_OUTSIDE_ACTIVE_AREA = "OUTSIDE_ACTIVE_AREA"  # the part of a beam stopped at an absorbing plane that falls beside its active area
SINK_OUTSIDE_ACCEPTANCE = "OUTSIDE_ACCEPTANCE"  # a beam an absorbing plane stops on its active area outside the acceptance cone
SINK_ABSORBED = "ABSORBED"  # an absorber surface
SINK_ESCAPED = "ESCAPED"  # left the scene without meeting another surface
SINK_CLIPPED = "CLIPPED"  # chief ray on an opaque mount rim (the whole beam), or the part a central obstruction blocks
SINK_APERTURE_TRUNCATION = "APERTURE_TRUNCATION"  # Gaussian power outside a clear aperture the chief ray passes
SINK_UNTRACED_REFLECTION = "UNTRACED_REFLECTION"  # reflection at a transmitting interface that is not followed
SINK_UNTRACED_TRANSMISSION = "UNTRACED_TRANSMISSION"  # power a reflector's coating transmits (not followed)
SINK_COATING_ABSORPTION = "COATING_ABSORPTION"  # 1 - R - T of a coated surface (absorption / scatter in the coating)
SINK_BULK_ABSORPTION = "BULK_ABSORPTION"  # exp(-alpha L) in an absorbing medium
SINK_POLARIZER_REJECTION = "POLARIZER_REJECTION"
SINK_ELEMENT_TRANSMISSION_LOSS = "ELEMENT_TRANSMISSION_LOSS"  # retarder / ideal lens / aperture stop / Faraday rotator transmittance < 1, a grating's stated absorption
SINK_ATTENUATOR_ABSORPTION = "ATTENUATOR_ABSORPTION"  # 1 - R - 10^-OD of a neutral-density attenuator
SINK_BLOCKED_BACK_SIDE = "BLOCKED_BACK_SIDE"
SINK_TERMINATED_OUT_OF_MODEL = "TERMINATED_OUT_OF_MODEL"  # grazing, medium mismatch, data out of range, degenerate axis
SINK_PATH_LIMIT = "PATH_LIMIT"  # power the trace budget left untraced: a source line or branch not traced, a path cut short
SINK_INTERACTION_LIMIT = "INTERACTION_LIMIT"
SINK_BELOW_POWER_FLOOR = "BELOW_POWER_FLOOR"  # a path ended because its power fell to power_epsilon_W
SINK_SOURCE_NOT_TRACED = "SOURCE_NOT_TRACED"  # a line with unavailable medium data or failed arithmetic

# 1 - T(lambda) of a tabulated thin lens: light its response model does not deliver into the focused beam (other orders,
# reflection, scatter, absorption); the power of a grating's orders its response does not give, and of the orders it does not
# follow; not followed as a power, so it may still reach any plane
SINK_UNMODELLED_RESPONSE = "UNMODELLED_RESPONSE"

# At a diffractive face: the light it transmits outside the order the trace follows and the light it reflects. It may still
# reach any plane. A face that states no relief books all of it here once: the followed order then carries an upper bound.
SINK_UNTRACED_DIFFRACTION_ORDERS = "UNTRACED_DIFFRACTION_ORDERS"

# Emission of a sample that light which may reach it, and is not traced, may excite (``SampleEmission.excitation_power_max_W``):
# booked on the emission lines beside what their rays carry. It may reach any plane the sample may light.
SINK_SOURCE_NOT_DERIVED = "SOURCE_NOT_DERIVED"

# Power entering a material whose absorption is not stated at this wavelength: the
# ray continues geometrically with zero *assumed* attenuation, but carries only an
# upper bound on power. Book it once, before the bound is attached to the packet.
SINK_BULK_LOSS_UNKNOWN = "BULK_LOSS_UNKNOWN"

# power a crystal converts into a generated second harmonic (booked on the fundamental's line; the harmonic's own line
# starts with it, ``SourceInput.generated_from``)
SINK_NONLINEAR_CONVERSION = "NONLINEAR_CONVERSION"

#: Every sink kind, in reporting order.
SINK_KINDS = (
    SINK_DETECTED, SINK_OUTSIDE_ACTIVE_AREA, SINK_OUTSIDE_ACCEPTANCE, SINK_ABSORBED, SINK_ESCAPED, SINK_CLIPPED, SINK_APERTURE_TRUNCATION, SINK_UNTRACED_REFLECTION,
    SINK_UNTRACED_TRANSMISSION, SINK_COATING_ABSORPTION, SINK_BULK_ABSORPTION, SINK_POLARIZER_REJECTION,
    SINK_ELEMENT_TRANSMISSION_LOSS, SINK_ATTENUATOR_ABSORPTION, SINK_BLOCKED_BACK_SIDE, SINK_TERMINATED_OUT_OF_MODEL, SINK_PATH_LIMIT,
    SINK_INTERACTION_LIMIT, SINK_BELOW_POWER_FLOOR, SINK_SOURCE_NOT_TRACED, SINK_UNMODELLED_RESPONSE, SINK_SURFACE_SCATTER,
    SINK_BULK_SCATTER, SINK_NONLINEAR_CONVERSION, SINK_BULK_LOSS_UNKNOWN, SINK_UNTRACED_DIFFRACTION_ORDERS,
    SINK_SOURCE_NOT_DERIVED,
)

# Path termination -> the sink its remaining power goes to.
TERMINATION_SINKS = {
    ESCAPED: SINK_ESCAPED, CLIPPED: SINK_CLIPPED, ABSORBED: SINK_ABSORBED, DETECTED: SINK_DETECTED,
    BLOCKED_BACK: SINK_BLOCKED_BACK_SIDE, MAX_INTERACTIONS: SINK_INTERACTION_LIMIT, ZERO_POWER: SINK_BELOW_POWER_FLOOR,
    GRAZING: SINK_TERMINATED_OUT_OF_MODEL, MEDIUM_MISMATCH: SINK_TERMINATED_OUT_OF_MODEL, MATERIAL_RANGE: SINK_TERMINATED_OUT_OF_MODEL,
    COATING_RANGE: SINK_TERMINATED_OUT_OF_MODEL, DEGENERATE: SINK_TERMINATED_OUT_OF_MODEL, TRACE_BUDGET: SINK_PATH_LIMIT,
    NOT_ACCEPTED: SINK_OUTSIDE_ACCEPTANCE, ANNULUS_NOT_FOLLOWED: SINK_TERMINATED_OUT_OF_MODEL,
    TRUNCATED_NOT_FOLLOWED: SINK_TERMINATED_OUT_OF_MODEL, ND_UNCOATED: SINK_TERMINATED_OUT_OF_MODEL,
    FARADAY_UNAVAILABLE: SINK_TERMINATED_OUT_OF_MODEL, RETARDANCE_UNAVAILABLE: SINK_TERMINATED_OUT_OF_MODEL,
    DIFFRACTIVE_ORDER_NOT_FOLLOWED: SINK_UNTRACED_DIFFRACTION_ORDERS, LEFT_THROUGH_SIDE: SINK_TERMINATED_OUT_OF_MODEL,
}

#: Sinks of power whose further fate the trace does not know: it may still reach any observation plane (the trace budget,
#: the per-path interaction limit, a source line not launched, a path ended out of model scope, a sample's emission not derived). A plane no traced beam
#: reaches is dark only when no launched line has power here (``validation/power.py``: ``line_fate``).
UNKNOWN_FATE_SINKS = (SINK_PATH_LIMIT, SINK_INTERACTION_LIMIT, SINK_SOURCE_NOT_TRACED, SINK_TERMINATED_OUT_OF_MODEL,
                      SINK_UNMODELLED_RESPONSE, SINK_SURFACE_SCATTER, SINK_BULK_SCATTER, SINK_BULK_LOSS_UNKNOWN,
                      SINK_UNTRACED_DIFFRACTION_ORDERS, SINK_SOURCE_NOT_DERIVED)

#: Light that leaves the traced beams by a model approximation but goes on physically (``UntracedBranch``): an interface
#: reflection or a coating transmission the trace does not follow, the part of a beam that passes a clear aperture its
#: chief ray misses (the whole beam is booked ``CLIPPED``), the part of a beam that passes beside an element's support
#: (inside ``APERTURE_TRUNCATION``). On a plane a traced beam reaches, the power counts the traced beams (the declared
#: approximation); a plane no traced beam reaches is dark only where none of it can arrive (``validation/untraced.py``).
UNTRACED_BRANCH_KINDS = (SINK_UNTRACED_REFLECTION, SINK_UNTRACED_TRANSMISSION, SINK_CLIPPED, SINK_APERTURE_TRUNCATION)

# Interaction kind -> the sink of whatever power its interaction loses beyond the explicitly split parts.
INTERACTION_LOSS_SINKS = {
    "refract": SINK_COATING_ABSORPTION, "mirror": SINK_COATING_ABSORPTION, "beam_splitter": SINK_COATING_ABSORPTION,
    "polarizer": SINK_POLARIZER_REJECTION, "retarder": SINK_ELEMENT_TRANSMISSION_LOSS, "thin_lens": SINK_ELEMENT_TRANSMISSION_LOSS,
    "aperture_stop": SINK_ELEMENT_TRANSMISSION_LOSS, "neutral_density": SINK_ATTENUATOR_ABSORPTION,
    "faraday_rotator": SINK_ELEMENT_TRANSMISSION_LOSS, "diffraction_grating": SINK_UNMODELLED_RESPONSE,
    "complex_transmission": SINK_ELEMENT_TRANSMISSION_LOSS, "modulator": SINK_UNMODELLED_RESPONSE,
}

#: Interaction kinds that send the beam they receive back on the side it came from, as a whole or in part.
REFLECTIVE_KINDS = frozenset({"mirror", "beam_splitter", "modulator"})

# Lineage events that reverse the handedness of the transverse frame (a reflection).
#: Lineage events of total internal reflection: at an isotropic face, and into either wave of a crystal (``crystal.crystal_event``).
TIR_EVENTS = frozenset({"tir", "tir_o", "tir_e"})
REFLECTION_EVENTS = frozenset({"reflect", "split_reflect", "fresnel_reflection", "coating_reflection", "grating_reflect", "modulator",
                               "fresnel_reflection_o", "fresnel_reflection_e", "coating_reflection_o", "coating_reflection_e"}) | TIR_EVENTS

#: sqrt(2): a Gaussian's 1/e^2 radius over the rms radius of its power about its centre.
SQRT_TWO = math.sqrt(2.0)

# First-order transfer is unavailable when a differential ray was retired before the plane.
TRANSFER_LOST = "a differential ray of the first-order transfer did not follow the chief ray to this plane"
TRANSFER_NOT_SAMPLED = "the trace ran without pupil / differential rays"
TRANSFER_AXICON = "the beam crossed an axicon (cone) surface, whose map of rays is not linear about the chief ray"
TRANSFER_FACETS = ("the beam crossed flat facets approximating a curved surface (TESSELLATED_FROM_CAD), whose map of rays is not "
                   "linear about the chief ray")
TRANSFER_PROMOTED = ("the chief ray fell outside a clear aperture upstream and a passing pupil ray carries the beam's reference from "
                     "there (reference_ray_promoted_at): no first-order transfer about the chief ray reaches this plane")


@dataclass(frozen=True)
class PowerFlow:
    """Power leaving the traced beams at one place (``kind``: a ``SINK_*`` value). ``surface_id``: the scene surface
    (``None``: free space or the source); ``owner_id``: the component owning it; ``detail``: the termination, event or
    medium that caused it."""

    kind: str
    power_W: float
    source_id: str
    spectral_index: int
    wavelength_nm: float
    path_id: str | None
    surface_id: str | None
    owner_id: str | None
    detail: str


@dataclass(frozen=True)
class SourceInput:
    """Power launched by one source at one spectral line."""

    source_id: str
    owner_id: str
    spectral_index: int
    wavelength_nm: float
    power_W: float
    # a line a crystal generates (a second harmonic): the line it is generated from (``<source>#<index>``); its power is
    # the harmonic power generated, booked on that line as ``NONLINEAR_CONVERSION``
    generated_from: str | None = None
    emission_unbounded_reason: str | None = None


@dataclass
class ArrivalRecord:
    observation_id: str
    surface_id: str
    path_id: str
    source_id: str
    spectral_index: int
    wavelength_nm: float
    medium: str
    n: float
    position: Array
    direction: Array
    power_W: float
    opl_mm: float
    length_mm: float
    jones: CArray
    e1: Array
    e2: Array
    gstate: GState
    uv: tuple[float, float]
    aoi_deg: float
    pupil_uv: Array  # (M_alive, 2)
    pupil_total: int
    coherence_group: str
    coherence_length_mm: float | None
    lineage: tuple[str, ...]
    plane_normal: Array = field(default_factory=lambda: np.zeros(3))
    plane_u: Array = field(default_factory=lambda: np.zeros(3))
    plane_v: Array = field(default_factory=lambda: np.zeros(3))
    plane_origin: Array = field(default_factory=lambda: np.zeros(3))
    # The live pupil rays at the plane, in the order of ``pupil_uv``: hit points and directions (design frame) and launch
    # offsets in units of the source beam radii (``pupil_offsets(1, 1, ...)``: x along the source's e1, y along e2). The
    # Gaussian aberration check (``validation/observations.py``) compares their spread with the Gaussian beam.
    pupil_points: Array = field(default_factory=lambda: np.zeros((0, 3)))
    pupil_directions: Array = field(default_factory=lambda: np.zeros((0, 3)))
    pupil_launch: Array = field(default_factory=lambda: np.zeros((0, 2)))
    # Which crossing of this plane by this path it is (0 = first): a folded or double-pass path can cross a plane twice.
    crossing_index: int = 0
    # The chief ray's AOI is within the plane's acceptance cone (None: the plane declares none). A beam outside it is not
    # detected: on an absorbing plane it is stopped without being detected (``detected_power_W`` 0), and a transparent
    # plane receives no power from it.
    within_acceptance: bool | None = None
    # A crossing that does not count (``counted`` False) on a plane with an acceptance cone: does the beam's Gaussian tail on
    # the active area arrive inside the cone? The tail is off the chief ray, so it travels along the local wavefront normal
    # there, tilted from the chief by up to rho_max / |R| (rho_max: the farthest point of the area from the chief hit point,
    # R: the wavefront's radius of curvature), with a local angular spread whose 1/e^2 half-width is at most the far-field
    # half angle theta_0 (Gaussian; beyond aperture_quad_extent_sigmas of it the power is negligible, as for the beam's
    # spatial tails). ``False``: every direction within that bound of the chief is outside the cone (the tail is not
    # detected); ``True``: every one is inside; ``None``: not decided (no cone, no valid Gaussian state, or the bound
    # straddles the cone's edge) -- then the tail is taken as possibly arriving.
    tail_within_acceptance: bool | None = None
    # The chief ray fell on a central obstruction upstream: it is an unpowered reference axis of the annulus that continues
    # (the packet power is the annulus's; the Gaussian state is invalid; phase at the chief point is not defined).
    chief_obstructed: bool = False
    # Surfaces behind which the beam's power is out of model scope (``_Packet.power_scope``).
    power_scope: tuple[str, ...] = ()
    # Of those, the surfaces whose data the beam met outside its stated range, held at the nearest stated point (``_Packet.held``).
    held: tuple[HeldData, ...] = ()
    # Which polarization component of a partially polarized source's line the beam is (``SourceG.polarization_component``;
    # None: fully polarized light).
    polarization_component: int | None = None
    # Of those, the physical surfaces that part of the beam met before this plane on the chief ray's leg, and the one whose
    # reflection sent part of it beyond the plane at the leg's start (``_Packet.met_first`` / ``left_beyond``)
    met_first: tuple[str, ...] = ()
    left_beyond: tuple[str, ...] = ()
    # Whether the beam counts as reaching the plane's active area (always True without an active area): the chief ray is
    # inside it, or at least capture_min_power_fraction of the Gaussian power falls inside it. Only counted arrivals are
    # results; an absorbing plane absorbs only counted beams, the others pass it unchanged.
    counted: bool = True
    # A crossing that does not count: the fraction of the beam's power on the active area (its Gaussian tail; behind a
    # central obstruction that of the unobstructed envelope; 0.0 beyond aperture_quad_extent_sigmas beam radii), None when
    # it is not computed (no valid Gaussian state). A plane no traced beam reaches is dark only where this is negligible.
    area_fraction: float | None = None
    # Power an absorbing plane detects from this beam (the ledger's DETECTED): its power on the plane's active area, or the
    # whole beam without one; None on a transparent plane and for a beam an absorbing plane does not count.
    detected_power_W: float | None = None
    # A lower bound of ``detected_power_W`` when it is not exact (an annulus counted on an active area that may miss up to
    # ``capture_min_power_fraction`` of it); None when it is exact.
    detected_power_min_W: float | None = None
    parent_path_id: str | None = None
    # First-order ray-transfer matrix d(u, v, l_u, l_v)/d(x0, y0, a0, b0) from the source plane (None: ``transfer_issue``).
    transfer: Array | None = None
    transfer_issue: str | None = None
    # The per-ray optical path lengths are defined (False after an ideal thin lens, a Faraday rotator or a grating, whose
    # per-ray OPL is not modelled).
    ray_opl_defined: bool = True
    # The chief ray's thin-element optical path (mm, ``_Packet.thin_path``): with ``opl_mm`` an estimate of its optical path
    # where ``ray_opl_defined`` is false.
    thin_path_mm: float = 0.0
    source_e1: Array = field(default_factory=lambda: np.zeros(3))
    source_e2: Array = field(default_factory=lambda: np.zeros(3))
    # The chief ray's group optical path (sum of n_g x length, mm; None: a medium's group index is not available), its group-
    # delay dispersion (sum of k2 x length, mm^2) and whether it crossed a dispersive medium (``_Packet.gpl``)
    group_opl_mm: float | None = None
    gdd_mm2: float = 0.0
    dispersive: bool = False
    # the passes on its way whose group delay the model does not state (``_Packet.delays``)
    delays: tuple[str, ...] = ()
    # Its power is not known: at most this (``_Packet.power_bound_W``; ``None``: ``power_W`` is the model's value), its
    # polarization is not known (``_Packet.polarization_open``), and the grating orders on its way: (surface id, order).
    power_bound_W: float | None = None
    polarization_open: bool = False
    grating_steps: tuple[tuple[str, int], ...] = ()
    # Per grating order of ``grating_steps``, the groove phase the order added at the chief ray's hit point as a path (mm,
    # ``_Packet.groove_path``).
    groove_path_mm: tuple[float, ...] = ()
    # The plane passes through a physical surface's chief-ray hit point (``_Packet.coincidence``)
    coincidence: SurfaceCoincidenceRecord | None = None
    # The power is on the geometric pupil-sample basis (``_Packet.sampling``): its sampling resolution as a fraction of
    # ``power_W`` (``None``: the Gaussian model's power).
    sampling: float | None = None
    # The physical surfaces and absorbing planes that take a bounded share of the beam before this plane on the chief
    # ray's leg (``Tracer._taken_before``), and the most power they take together: the beam's crossing power lies in
    # ``[power_W - taken_upper_W, power_W]``; where a stopping surface certainly takes part of it, the least power they take
    # together (``taken_lower_W``): it lies in ``[power_W - taken_upper_W, power_W - taken_lower_W]``.
    taken_at: tuple[str, ...] = ()
    taken_upper_W: float | None = None
    taken_lower_W: float | None = None
    # The surfaces where the chief ray fell outside a clear aperture and a passing pupil sample became the reference ray
    # (``_Packet.reference_promoted``): position, direction, AOI and optical path are that ray's.
    reference_promoted: tuple[str, ...] = ()
    # The pupil samples do not follow the beam's diffraction from that surface on (``_Packet.samples_unresolved``)
    samples_unresolved: tuple[str, float, float, str] | None = None


@dataclass(frozen=True)
class UntracedBranch:
    """Light that leaves the traced beams by a model approximation but goes on physically (``UNTRACED_BRANCH_KINDS``).

    It starts at ``origin`` (the chief-ray hit on ``surface_id``) along ``direction`` with ``power_W``; ``gstate`` is its
    Gaussian beam there (the reflected beam of an untraced reflection, the incident beam otherwise), ``None`` when it is
    not known. ``seed`` is that light as a one-ray packet (chief ray, Jones vector, basis, Gaussian state, medium) ready
    to be followed by a probe trace (``Tracer.trace_probes``). It only decides whether a plane no traced beam reaches is
    dark (``validation/untraced.py``); it is never added to a result."""

    kind: str
    source_id: str
    spectral_index: int
    path_id: str
    surface_id: str
    origin: Array
    direction: Array
    gstate: GState | None
    power_W: float
    seed: Any = None  # _Packet


@dataclass(frozen=True)
class TurnedShare:
    """The part of a beam (traced, or a probe's) that a surface beside its chief ray meets and turns (``FootprintBounds.turn_aside``): a mirror, a
    lens or plate face, a splitter, any physical surface but one that stops all light. At most ``power_W`` of the beam's
    ``beam_power_W`` meets ``surface_id``. It arrives there in ``medium`` from within ``radius_mm`` (``inf``: not bounded) of the line from ``start``
    along ``direction`` (unit), in directions within ``reach_rad`` of it. ``validation/turned_light.py`` follows it to the
    observation planes and the power-rated surfaces it may reach.

    Where ``surface_id`` is an absorbing observation plane, the light is what that plane does not stop: it passes beside the
    active area and goes straight on (``FootprintBounds.passed_beside``), and ``start`` is the chief ray's point on the plane."""

    source_id: str
    spectral_index: int
    wavelength_nm: float
    path_id: str
    surface_id: str
    power_W: float
    beam_power_W: float
    medium: str
    start: Array
    direction: Array
    radius_mm: float
    reach_rad: float
    # the beam's coherence group and coherence length, its interactions so far and the surfaces that put its power out of model
    # scope (``SurfaceHit``'s names: a rated surface this light reaches reads them alike)
    coherence_group: str = ""
    coherence_length_mm: float | None = None
    lineage: tuple[str, ...] = ()
    power_scope: tuple[str, ...] = ()
    # The share passes outside a finite support. There is no interaction at this surface.
    bypass: bool = False


@dataclass(frozen=True)
class StoppedLight:
    """A traced beam whose path a budget stopped (``PATH_LIMIT`` / ``INTERACTION_LIMIT``), with what ``validation/stopped_light.py``
    needs to follow it to the observation planes it may reach: its ledger entry (``flow``: its index in ``TraceOutput.power_flows``,
    of ``kind`` and ``power_W``), the chief ray's point ``start`` and direction there, the beam's largest 1/e^2 radius at that point
    (``radius_mm``) and its larger far-field half angle (``far_field_rad``), in ``medium``. ``leaves``: the physical surface the
    light is leaving (the chief ray's point is on it: the beam's light leaves it over the beam's footprint there); ``None``
    where it is arriving at the next surface (the interaction limit stops it there before it interacts), further on its way
    or at the source. Recorded only for a beam with
    a valid Gaussian state, no central obstruction and a known power, outside crystals and gradient-index media."""

    flow: int
    kind: str
    source_id: str
    spectral_index: int
    wavelength_nm: float
    path_id: str
    power_W: float
    medium: str
    start: tuple[float, float, float]
    direction: tuple[float, float, float]
    radius_mm: float
    far_field_rad: float
    leaves: str | None


@dataclass(frozen=True)
class ProbeOutcome:
    """What a probe trace of one ``UntracedBranch`` did: its crossings of observation planes (counted or not) and where its
    power left the probe's beams (``traced`` False: the probe budget was spent before it, nothing is known)."""

    traced: bool
    arrivals: tuple[ArrivalRecord, ...] = ()
    flows: tuple[PowerFlow, ...] = ()
    not_followed_W: float = 0.0  # its descendants' untraced branches the budget did not reach (their power at their origin)
    not_followed: int = 0
    # its (and its descendants') arrivals at physical surfaces (the exposure of the surfaces by untraced light)
    surface_hits: tuple[SurfaceHit, ...] = ()
    # planes part of its beams crosses where their chief rays do not (``PartialCrossing``)
    partial_crossings: tuple[PartialCrossing, ...] = ()
    # what surfaces beside its chief rays turn out of its beams, or passes beside a detector's active area (``TurnedShare``)
    turned_shares: tuple[TurnedShare, ...] = ()
    # A held value in this probe tree leaves the root's full power available as a bound.
    held: tuple[HeldData, ...] = ()


@dataclass
class TraceOutput:
    paths: list[OpticalPath] = field(default_factory=list)
    arrivals: list[ArrivalRecord] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    trace_events: list[dict[str, Any]] = field(default_factory=list)  # canonical event list for trace_hash
    power_flows: list[PowerFlow] = field(default_factory=list)
    inputs: list[SourceInput] = field(default_factory=list)
    untraced_branches: list[UntracedBranch] = field(default_factory=list)
    # every beam's meeting with a scattering surface, in trace order (``optics/rays/scatter.py``)
    scatter_origins: list[ScatterOrigin] = field(default_factory=list)
    # every traced packet's arrival at a physical surface (``optics/rays/hits.py``; a probe trace's in ``ProbeOutcome``)
    surface_hits: list[SurfaceHit] = field(default_factory=list)
    # transparent planes part of a traced beam crosses on a leg its chief ray does not cross them on (``PartialCrossing``)
    partial_crossings: list[PartialCrossing] = field(default_factory=list)
    # the parts of the traced beams that surfaces beside their chief rays turn out of them (``TurnedShare``)
    turned_shares: list[TurnedShare] = field(default_factory=list)
    # A later aperture defeated the field bound. Check whether geometry still bounds crossing power.
    unresolved_repeated_cut: bool = False
    # the traced beams a budget stopped, for the planes their light may reach (``StoppedLight``)
    stopped_light: list[StoppedLight] = field(default_factory=list)
    # per source line (source_id, spectral_index): the total power of the branches of light the trace left out as negligible
    # for its line (each at most ``negligible_power_fraction`` x the line input, or the line's ``follow_W`` level; not
    # followed): wherever it goes, its field may still add to the light of its line (the exposures bound it by its
    # diffraction limit, ``validation/exposures.py``)
    left_out_W: dict[tuple[str, int], float] = field(default_factory=dict)
    # per source line: the sum of the square roots of those branches' powers (sqrt(W)) -- the branches of a line are
    # mutually coherent, so where they meet their fields add in amplitude: the bounds use this sum, not the total power
    left_out_root: dict[tuple[str, int], float] = field(default_factory=dict)
    # with ``Tracer(keep_faint=True)``: those left-out branches themselves, with their seeds (a deeper probe pass can follow
    # them; ``validation/untraced.py``: ``follow_untraced(levels=...)``)
    faint_branches: list[UntracedBranch] = field(default_factory=list)
    # every order of every traced beam's pass through a diffraction grating
    grating_orders: list[GratingOrderResult] = field(default_factory=list)
    # every traced beam's pass into a crystal that generates its second harmonic
    nonlinear_conversions: list[NonlinearConversionResult] = field(default_factory=list)


@dataclass(frozen=True)
class TakenShares:
    """What ``Tracer._taken_before`` found for one plane: the surfaces behind which the plane's power is out of model scope
    (``scope``; of them the reflecting start surface, ``beyond``), or the surfaces that take a bounded share of the beam
    before it (``bounded``) and the most power they take together (``upper_W``), and the least (``lower_W``: ``None`` where
    none is certain)."""

    scope: tuple[str, ...]
    beyond: tuple[str, ...]
    bounded: tuple[str, ...] = ()
    upper_W: float | None = None
    lower_W: float | None = None


class TraceObserver(Protocol):
    """Read-only observer of a trace, called at fixed points of each packet's life.

    A packet's *steps* are its start (source or branch point) and every surface its chief ray is advanced to. The
    observer may read ``pk.path_id``, ``pk.src``, ``pk.o`` (per-ray positions), ``pk.d`` (per-ray directions) and
    ``pk.alive`` (per-ray mask); it must copy what it keeps and must never write to the packet or the tracer.
    """

    def sampled_finished(self, sampled: Any) -> None:
        """The rays of the extended emitters are traced (``sampled.SampledTrace``). Read only."""

    def packet_started(self, pk: _Packet, surface_id: str | None) -> None:
        """A root packet was created at its source (``surface_id`` None) or a branch was spawned at ``surface_id``."""

    def pupil_rays_diverged(self, pk: _Packet, rays: NDArray[np.intp], next_surface_ids: tuple[str | None, ...],
                            delivered: NDArray[np.bool_]) -> None:
        """Live pupil rays ``rays`` (indices into the packet) are about to be retired because the surface that would stop or
        turn each first, ``next_surface_ids`` (``None``: none), is not the physical surface the chief ray reaches next (called
        just before ``packet_advanced``; observation planes never retire a ray). ``delivered[k]``: ray ``rays[k]`` would otherwise reach the chief's surface
        inside its clear aperture, i.e. the packet's power and Gaussian beam still count it as travelling with the chief."""

    def packet_advanced(self, pk: _Packet, surface_id: str | None) -> None:
        """Every ray in ``pk.alive`` is at ``surface_id`` (rays that would hit another surface already removed from it; at an
        observation plane ``pk.alive`` holds the live rays the plane samples, each where it crosses the plane, for this call
        only: a live ray the plane does not sample goes on and is in ``pk.alive`` again at ``packet_interacted``);
        ``None``: the chief hits nothing and the packet is about to leave the scene."""

    def packet_interacted(self, pk: _Packet) -> None:
        """The interaction with the surface just reached was applied (the path may still end there)."""

    def branch_spawned(self, parent: _Packet, child: _Packet) -> None:
        """A splitting interaction set the state of the branch ``child`` it split from ``parent`` (its direction, Jones vector,
        basis and lineage), before ``parent`` itself is changed by that interaction and before the branch is queued."""

    def path_finished(self, pk: _Packet, path: OpticalPath) -> None:
        """The packet ended and the tracer kept it as ``path``."""

    def path_dropped(self, pk: _Packet) -> None:
        """The packet ended but the path limit discarded it."""
