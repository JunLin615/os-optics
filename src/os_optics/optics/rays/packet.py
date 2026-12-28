"""Mutable ray bundles, their fork semantics and the geometry carried along a path."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ...contracts.optics import RaySegment
from ...math.exact_linalg import Array, CArray, power2
from ...scene.model import SourceG
from ..gaussian import GState
from ..polarization.uniaxial import Crystal
from .decisions import SurfaceCoincidenceRecord
from .envelope import NO_SPREAD, Spread
from .hits import HeldData

if TYPE_CHECKING:
    from .footprint.beside import BesideLens, _Outline

# Differential rays per packet: +-x, +-y (position) and +-a, +-b (direction) at the source plane.
DIFFERENTIAL_RAY_COUNT = 8


@dataclass(frozen=True)
class _Opening:
    """The opening that cut an annulus, seen from the chief ray where it did, on the Gaussian axes ``bx``, ``by`` there:
    its radius and centre (``centre``: (x, y) of the opening's centre relative to the chief ray), the envelope's radii
    there, and each annulus ray's offset from the chief ray there (rows of the packet; NaN for the other rays)."""

    radius: float
    centre: tuple[float, float]
    beam_radii: tuple[float, float]
    ray_offsets: Array


@dataclass(frozen=True)
class _Passed:
    """A bounded opening the packet's chief ray passed (a clear aperture, in that surface's ``(u, v)``), with where each of
    its live pupil samples crossed it (rows by source sample, ``pupil_offsets`` order; NaN where a sample was not live): the
    light beyond the opening's edge left the beam there (``pupil_cells.edge_held``)."""

    surface_id: str
    aperture: Any
    uv: Array


@dataclass(frozen=True)
class _CrystalLeg:
    """A beam travelling in a uniaxial crystal as one of its two waves (``optics/polarization/uniaxial.py``): which wave, the
    crystal at the beam's wavelength, each ray's wave vector and phase index along its ray (its optical path per mm), the
    group index and dispersion along the chief ray, the error per mm of reduced Gaussian path of carrying the beam with one
    diffraction index, and the chief ray's path length where the leg began."""

    mode: str
    crystal: Crystal
    wave: Array
    ray_index: Array
    group: tuple[float, float] | None
    gaussian_error_per_mm: float
    start_length: float

    def rows(self, rows: NDArray[np.intp]) -> _CrystalLeg:
        return replace(self, wave=self.wave[rows], ray_index=self.ray_index[rows])


@dataclass(frozen=True)
class _Twin:
    """The other of two coherent crystal waves one face split the light into (``_Packet.coherent_twin``), as it left that face:
    the face, the crystal both travel in, the length of the lineage both carry from there, the split point of the chief rays,
    the other wave's ray direction, wave vector and Gaussian state there (with its reduced q error and that error's growth per
    mm of its leg: ``crystal_gaussian``), the widest tangential spread of the incident beam's plane-wave spectrum on that face
    (``None``: not known) and the face's unit normal. The first face the two meet after it reads from this where the other one
    is (``CrystalInteractions._twins_apart``)."""

    surface_id: str
    medium: str
    lineage_len: int
    point: Array
    ray: Array
    wave: Array
    gstate: GState
    gaussian_error_mm: float
    gaussian_error_per_mm: float
    spread: float | None
    normal: Array


@dataclass(frozen=True)
class _Shadow:
    """The element whose back the chief ray met inside the beam (``Obstruction.obstruct``): the plane across the chief ray at that
    point (``origin``, unit axes ``ax``, ``ay``), the element's support outline projected along the chief ray onto it (``ring``,
    plane coordinates, counter-clockwise), the most that projection may be off by (``margin``, mm: a curved element's sag), and
    the annulus rays' positions on that plane (``ray_points``, plane coordinates; NaN: not an annulus ray). Behind it a hole
    of a later surface passes nothing of the annulus where the rays' affine map from this plane carries the whole hole inside
    the shadow (``obstruction.holes_in_shadow``). ``holed``: the element's support has holes of its own; light passing them goes on
    inside that outline, so no later hole is taken as lying in the shadow."""

    surface_id: str
    origin: Array
    ax: Array
    ay: Array
    ring: Array
    margin: float
    ray_points: Array
    holed: bool = False


@dataclass
class _Packet:
    path_id: str
    src: SourceG
    spectral_index: int
    wavelength_nm: float
    power0_W: float
    medium: str
    n: float
    o: Array
    d: Array
    e1: Array
    e2: Array
    jones: CArray
    alive: NDArray[np.bool_]
    opl: Array
    length: Array
    gstate: GState
    lineage: list[str]
    parent_path_id: str | None = None
    branch_surface_id: str | None = None
    branch_kind: str | None = None
    segments: list[RaySegment] = field(default_factory=list)
    interactions: int = 0
    children: int = 0
    pupil_total: int = 0  # pupil samples: rays 1 .. pupil_total
    differential: int = 0  # differential rays: the last ``differential`` rays (0 or DIFFERENTIAL_RAY_COUNT)
    opl_undefined: bool = False  # a thin lens, Faraday rotator or grating was crossed (per-ray OPL undefined from there on)
    # The chief ray's thin-element optical path (mm): the paraxial path -n h^2 / 2f an ideal or tabulated thin lens adds at
    # the chief ray's height h above its axis, summed over the thin lenses crossed (``AssumedInput.THIN_ELEMENT_PATH``; a
    # Faraday rotator or a grating adds none). Not part of ``opl``: it only gives an estimate of the optical path difference
    # of two beams whose thin-element passes differ (``optics/interference/two_beam.py``).
    thin_path: float = 0.0
    crossings: dict[str, int] = field(default_factory=dict)  # observation id -> crossings of it by this path so far
    # Observation planes through the hit point of the physical surface just met (scene index, sign of the incident
    # chief direction along the plane normal, that surface's scene index): a beam leaving that surface back toward the
    # incident side crosses them again there (``Observations.pending_crossings``).
    pending_observers: tuple[tuple[int, float, int], ...] = ()
    # What the plane being crossed now samples at a physical surface's hit point, for its arrival record (the crossing
    # sets it, and clears it after the plane has sampled): which surface, and the beam arriving at it or returning from it.
    coincidence: SurfaceCoincidenceRecord | None = None
    # Observation planes (scene indices) the chief ray crossed since the packet last met a physical surface (or started). The
    # rays stay where they left that surface until the chief ray meets the next one (``Observations.observation_event``): these
    # planes may still lie ahead of them; they are not met again on the leg and do not stop them (``StraightPropagation.stays``).
    leg_crossed: tuple[int, ...] = ()
    # Observation planes already recorded as crossed by part of the beam on this leg (``Tracer._leg_end``).
    leg_partial: tuple[int, ...] = ()
    # How far along the leg (from where it began, along the chief ray) the chief ray's last event is: the observation planes
    # it crossed sample the rays without moving them (``Observations.observation_event``), so every ray stays where the leg began.
    leg_t: float = 0.0
    # The chief ray fell on a central obstruction: from there it is a reference axis (no light travels along it in the
    # geometric model), the packet carries the annulus's power and its live pupil rays are the annulus (``Obstruction.pass_obstruction``).
    # ``gstate`` is then the *unobstructed* beam's Gaussian state, carried on only as the envelope that bounds where the
    # annulus can be (an arrival reports it out of model scope, ``GAUSSIAN_CENTRAL_OBSTRUCTION``).
    chief_obstructed: bool = False
    # Behind a central obstruction: the share of the incident beam the annulus carried there (its power / the unobstructed
    # beam's), and the radius of the opening that cut it, in units of the envelope's radii per Gaussian axis (the opening
    # edge maps paraxially inside that many envelope radii everywhere downstream: ``obstruction.edge_inside``).
    annulus_fraction: float = 1.0
    opening: _Opening | None = None
    # An untraced branch of light passing beside an element (beyond its support): it does not meet that element's surfaces
    # until it has met another physical surface (``Tracer._trace``); never inherited by a fork.
    passes_owner: str | None = None
    # Surfaces behind which the packet's power is out of model scope (a variable attenuator whose density varies across the
    # beam: ``ND_DENSITY_VARIES_ACROSS_BEAM``); inherited by every branch it makes (``ArrivalResult.power_out_of_scope_at``).
    power_scope: tuple[str, ...] = ()
    # Surfaces whose coating the packet met outside the wavelengths or angles its data covers: the trace went on with the
    # data's values at the nearest stated point (``Tracer._live_coating``), each such surface is in ``power_scope``, and the
    # powers behind it say so in their ``value_basis``; inherited by every branch it makes.
    held: tuple[HeldData, ...] = ()
    # the physical surfaces part of the beam met before the observation plane being sampled (``_taken_before``; that sample
    # only, never forked), and the surface whose reflection sent part of it beyond that plane at the leg's start
    met_first: tuple[str, ...] = ()
    left_beyond: tuple[str, ...] = ()
    # The chief ray's group optical path from its source (sum of n_g x length over the media it crossed, mm; ``None`` when a
    # medium's group index is not available), its group-delay dispersion (sum of k2 x length, mm^2) and whether it crossed a
    # dispersive medium (n_g != n): two beams' degree of coherence follows their relative group delay (``SurfaceHit``)
    gpl: float | None = 0.0
    gdd: float = 0.0
    dispersive: bool = False
    # how much the envelope delay can vary over the beam's ray families (``optics/rays/envelope.py``; ``None``: not bounded
    # -- it crossed a dispersive medium other than between two parallel planes), the plane where its present segment began
    # (its unit normal; ``None``: a curved surface) and the chief ray's length since
    spread: Spread | None = NO_SPREAD
    segment_normal: tuple[float, float, float] | None = None
    # the curved surface (scene index) the present segment began at (``None``: a plane, the source, or not known), and the
    # physical surface it began at (its id; ``None``: the source, or not known)
    segment_surface: int | None = None
    segment_start: str | None = None
    segment_mm: float = 0.0
    # which of the source's pupil samples the packet's pupil rays are (``pupil_offsets`` order, rays 1 .. pupil_total;
    # ``None``: all of them in order): a probe keeps two whole rings of its parent's (``Tracer._branch``)
    launch_rows: NDArray[np.intp] | None = None
    # the passes on its way whose group delay the model does not state (``optics/interference/coherence.py``: an element
    # without a thickness, a coating without a stated constant phase), as ``delay_key`` records
    delays: tuple[str, ...] = ()
    # A grating order whose power is not known: ``jones`` is zero and this is the most power it can carry (the power incident
    # on the grating, or the share its response bounds). Unknown bulk loss instead keeps Jones as the *unattenuated upper*
    # field for downstream interactions and geometry; its actual amplitude and power remain unknown.
    power_bound_W: float | None = None
    bulk_loss_unknown: bool = False
    # Missing absorption in a nonlinear crystal leaves the pump split between wavelengths unknown. The packet's bound then
    # uses the incident power without tightening it by the attenuation along a pump ray that never changes wavelength.
    conversion_loss_unknown: bool = False
    # The order's power is known but not its polarization (a TE / TM response leaves the relative phase of a mixed state open:
    # ``jones`` holds the right magnitudes with an arbitrary relative phase): a surface whose share depends on it opens its power.
    polarization_open: bool = False
    # the grating orders on its way: (surface id, order)
    grating_steps: tuple[tuple[str, int], ...] = ()
    # Per grating order of ``grating_steps`` (in its order), the groove phase the order adds at the chief ray's hit point
    # ``r``, as a path (mm): ``m (lambda / L) K . (r - r0)``, ``r0`` the grating's origin (``interactions.grating.groove_path``).
    # Not part of ``opl``: the grooves' registration to that origin is not stated, so only the difference of two beams that
    # take the same orders of one grating is known (``optics/interference/two_beam.py``).
    groove_path: tuple[float, ...] = ()
    # The packet's power is on the geometric pupil-sample basis (``Tracer._geometric_cut``): a clear aperture cut its pupil
    # rays while it had no valid Gaussian state, and its power is the incident power times the share of its equal-power
    # pupil samples that passed. The value is the sampling resolution of that power, as a fraction of it (``None``: the
    # Gaussian model's power); inherited by every branch it makes.
    sampling: float | None = None
    # The surfaces that take a bounded share of the beam before the observation plane being sampled, and the most power
    # they take together, and the least where it is certain (``Tracer._taken_before``; that sample only, never forked)
    taken_at: tuple[str, ...] = ()
    taken_upper_W: float | None = None
    taken_lower_W: float | None = None
    # In a uniaxial crystal: the wave the beam travels as (``None``: an isotropic medium, where ``n`` is the medium's index);
    # ``n`` is then the chief ray's phase index along its ray. ``gaussian_error_mm``: the reduced q-parameter error the crystal
    # legs behind it accumulated (``optics/polarization/uniaxial.py``, ``birefringent_gaussian_rel_tol``).
    crystal: _CrystalLeg | None = None
    gaussian_error_mm: float = 0.0
    # The far-field half angles (rad, M^2 included) of the Gaussian beam the pupil rays were launched from, along the
    # source's x / y axes, at the source plane: ``lambda M^2 / (pi n w)``, ``w`` the beam radius there (``None``: no pupil
    # rays launched). The rays are the beam's energy-flow tangents at the source; through a paraxial system of ray-transfer
    # block ``B`` the beam's radius is ``sqrt(w_rays^2 + (B theta)^2)``, so ``B theta`` is the diffraction spread the rays
    # do not follow (``PupilCells.sample_picture``).
    launch_spread: tuple[float, float] | None = None
    # The source's pupil-sample cells (``pupil_offsets`` order) an edge may already have cut without cutting the sample
    # (``pupil_cells.frontier_cells``): their shares are in ``sampling`` once, and a later edge near them adds nothing more.
    edge_cells: NDArray[np.bool_] | None = None
    # The bounded openings its chief ray passed, the most recent last (``OPENINGS_KEPT``; ``_Passed``): the light beyond
    # their edges left the beam there, so a later edge that holds an opening's image cuts nothing (``pupil_cells.edge_held``).
    # A branch beside an element starts before its opening is recorded, inheriting only the earlier openings.
    openings: tuple[_Passed, ...] = ()
    # The pupil samples this step retired because another planar patch of the facet surface the chief ray meets lies first
    # on their way (``clipping.facet_edge``: their light falls beyond the patch's edge); this step only, never forked.
    facet_diverged: int = 0
    # The surfaces where the chief ray fell outside the clear aperture while pupil samples passed (``ApertureClipping.promote_reference``):
    # from the first of them, row 0 is not the source's chief ray but the passing sample nearest the centroid of those that
    # passed, which carries the beam's reference geometry (position, direction, optical path, the surface sequence).
    reference_promoted: tuple[str, ...] = ()
    # Behind a promoted reference: the 4 x 4 matrix ``P`` that turns the relaunched differential rays' output differences into
    # the first-order transfer from the source plane (``D_out P``: ``P = D_in^-1 M_1``, ``M_1`` the transfer up to the
    # promotion, ``D_in`` the relaunched rays' input differences there; ``pupil_cells.first_order``). ``None``: the source's own
    # differential rays (no promotion), or no transfer behind the promotion.
    transfer_base: Array | None = None
    # The element whose back the chief ray met inside the beam, the annulus passing beside it (``Obstruction.obstruct``)
    shadow: _Shadow | None = None
    # The light passing beside the lens the chief ray is meeting now, for the branch it starts (``LightBeside``); set at each
    # physical surface, never forked.
    beside: BesideLens | None = None
    # On its first leg beside a lens: the outline of the lens it passes, and the elements it passes in that lens's shadow
    # (``LightBeside.pass_shaded``); never forked.
    lens: _Outline | None = None
    shaded: tuple[str, ...] = ()
    # The crystal faces where this light generated a second harmonic that travels on with it (``SecondHarmonic.generate``):
    # a later conversion of it would add coherently to that harmonic. Inherited by a fork.
    harmonic_at: tuple[str, ...] = ()
    # One of two crystal waves (ordinary, extraordinary) a face split this light into, both carrying more than the line's
    # negligible level (``CrystalInteractions.cross_face``): the two are one coherent field until something separates them, and a
    # later face that splits this wave again into two waves mixes them. Inherited by a fork.
    coherent_twin: bool = False
    # The other wave of that split, for the first face after it (``_Twin``; ``None``: not known). Inherited by a fork.
    twin: _Twin | None = None
    # The bounded shares surfaces took of the beam on the legs behind it: (surface id, the most power it took there in W,
    # the leg -- ``interactions`` when it was taken). A surface beside the chief ray the beam's tail may meet
    # (``FootprintBounds.tail_beside_chief``) or pupil rays meet first (``ApertureClipping.met_beside_chief``), an absorbing plane part of the beam
    # crosses (``_leg_end``). The beam's power follows its chief ray and still counts that light; every later element is
    # passive, so the light missing behind any of them is at most the light taken: each bound stays in W, unscaled, and
    # is inherited whole by every branch. An observation plane reads the beam on ``[P - S, P]`` (``_do_observe``).
    taken_path: tuple[tuple[str, float, int], ...] = ()
    # Where its pupil samples first did not follow the beam's diffraction within reach of an edge (``Tracer._not_computed``):
    # (surface id, the spread beyond them in mm, the most spread they follow there in mm, the code of the beam's lost state).
    # Its rays go on as geometry; an arrival behind states its sample radius as an estimate. Inherited by a fork.
    samples_unresolved: tuple[str, float, float, str] | None = None

    def fork(self, path_id: str, surface_id: str, kind: str) -> _Packet:
        return _Packet(
            path_id, self.src, self.spectral_index, self.wavelength_nm, self.power0_W, self.medium, self.n,
            self.o.copy(), self.d.copy(), self.e1.copy(), self.e2.copy(), self.jones.copy(), self.alive.copy(),
            self.opl.copy(), self.length.copy(), self.gstate, list(self.lineage), self.path_id, surface_id, kind,
            [], self.interactions, 0, self.pupil_total, self.differential, self.opl_undefined,
            thin_path=self.thin_path,
            pending_observers=self.pending_observers, leg_crossed=self.leg_crossed, chief_obstructed=self.chief_obstructed,
            annulus_fraction=self.annulus_fraction, opening=self.opening, power_scope=self.power_scope, held=self.held,
            gpl=self.gpl, gdd=self.gdd, dispersive=self.dispersive, spread=self.spread, segment_normal=self.segment_normal, segment_surface=self.segment_surface, segment_start=self.segment_start,
            segment_mm=self.segment_mm, launch_rows=self.launch_rows, delays=self.delays, power_bound_W=self.power_bound_W,
            bulk_loss_unknown=self.bulk_loss_unknown, conversion_loss_unknown=self.conversion_loss_unknown,
            polarization_open=self.polarization_open, grating_steps=self.grating_steps, groove_path=self.groove_path, sampling=self.sampling, crystal=self.crystal,
            gaussian_error_mm=self.gaussian_error_mm, launch_spread=self.launch_spread, edge_cells=self.edge_cells,
            openings=self.openings, reference_promoted=self.reference_promoted, transfer_base=self.transfer_base,
            shadow=self.shadow, harmonic_at=self.harmonic_at, coherent_twin=self.coherent_twin, twin=self.twin,
            taken_path=self.taken_path, samples_unresolved=self.samples_unresolved,
        )

    def take(self, surface_id: str, bound_W: float) -> None:
        """A surface took at most ``bound_W`` of the beam beside its chief ray on the present leg (``taken_path``)."""
        self.taken_path = (*self.taken_path, (surface_id, bound_W, self.interactions))

    @property
    def taken_path_at(self) -> tuple[str, ...]:
        """The surfaces of ``taken_path``, each once, in the order they took their shares."""
        return tuple(dict.fromkeys(entry[0] for entry in self.taken_path))

    def scope_behind(self) -> tuple[str, ...]:
        """The surfaces behind which the beam's power is not the light's: out of model scope (``power_scope``) or less a
        bounded share (``taken_path_at``). What reads the beam's profile or peak there states no value behind either."""
        return (*self.power_scope, *(at for at in self.taken_path_at if at not in self.power_scope))

    def pupil_slice(self) -> slice:
        return slice(1, 1 + self.pupil_total)

    def pupil_mask(self) -> NDArray[np.bool_]:
        """The packet's pupil samples (rays ``1 .. pupil_total``): the light of an obstructed packet. The chief ray and the
        differential rays are reference rays."""
        mask = np.zeros(self.o.shape[0], dtype=bool)
        mask[self.pupil_slice()] = True
        return mask

    def chief_power(self) -> float:
        return self.power0_W * power2(self.jones[0])  # (no fused multiply-add: identical bits in every runtime)
