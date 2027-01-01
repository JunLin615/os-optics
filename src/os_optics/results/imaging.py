"""Imaging analysis of a run's image plane: point spread function, MTF and encircled energy per field (``imaging``,
``ImagingRequestV1``), as an analysis document (``AnalysisResultV1``, analysis ``IMAGING``) that changes no run.

Rays. Each field (a source's spectral line) is traced again (``results.imaging_trace``) with a square grid of rays over a disc
that overfills the system's aperture stop: the apertures cut it to the vignetted pupil, launched uniformly (a point object, at
infinity for a collimated source). The disc is the request's (``launch_radius_beam_radii``), or it is found: grown from
``LAUNCH_START_RADII`` beam radii by ``LAUNCH_GROWTH`` until a full grid pitch at the rim is clear of arriving rays, up to the
request's ``max_launch_radius_beam_radii``, then fitted to the light that passes (``rays.pupil`` ``APERTURE``). A partly vignetted
field still touching the rim at the limit or after fitting is ``PUPIL_UNDERSAMPLED``. Where no aperture cuts the beam
within that reach the system's pupil is not bounded, and the field is analysed on the disc of ``LAUNCH_START_RADII`` beam
radii, exactly as a request that states that radius (``rays.pupil`` ``LAUNCH_DISC``, ``rays.pupil_search_radii``): every
number of the field is then that of a uniformly lit disc of that size, not of the system's pupil and not of the beam's own
Gaussian profile, and says so -- state ``UNKNOWN`` with reason ``PUPIL_NOT_BOUNDED`` beside the value, and a ``value_basis``
of kind ``ESTIMATE`` with the assumption ``UNIFORM_PUPIL`` (the radius used). Each ray then carries the irradiance its field keeps to the plane (a sample's amplitude,
the interfaces' and coatings' transmissions, and the bulk loss along its own path where the media state one). The two mutually
incoherent components of a partially polarized or unpolarized
source each give their own field on the same rays and optical paths (the trace carries no coating or interface phase), and
their point spread functions add in irradiance. The rays that reach the image plane define, per field:

* geometric quantities -- the image-space numerical aperture, the spot (centroid and RMS radius on the plane normal to the
  image-space axis), the geometric MTF ``|sum_j p_j exp(-i 2 pi f . (r_j - r_c))|`` (``p_j`` each ray's share of the irradiance) (basis: geometric optics, valid where the
  wavefront error is large, ``GEOMETRIC_MIN_RMS_WAVES``). The curve is stated whenever the rays form one spot. Where the
  wavefront error is below that (``GEOMETRIC_REGIME_NOT_MET``, ``OUT_OF_MODEL_SCOPE``: diffraction sets the MTF, and the
  geometric curve lies above it) or is not defined on the path (``GEOMETRIC_REGIME_UNKNOWN``, ``UNKNOWN``) the quantity keeps
  that state and its curve carries a ``value_basis``: an ``ESTIMATE`` with the regime check (``opd_rms_waves``, its limit, the
  observed value, ``within`` false or null). Such a curve decides no comparison (``Quantity.decides``);
* the wavefront -- each ray's optical path from the source's phase front less ``n`` times the projection of its offset from the
  reference point (the rays' centroid on the plane, or the source axis's ray) on its direction: the wavefront on the reference
  sphere at infinity about that point (direction space), the phase the Debye integral sums; piston removed, RMS and
  peak-to-valley in waves. The same on the finite sphere through the last surface before the plane is evidence beside it
  (``rays.opd_rms_waves_on_last_surface_sphere``): it agrees where that radius is large against the spot and the focus offset;
* diffraction quantities -- the point spread function on the plane normal to the image-space axis through the reference point,
  by the Debye integral over the traced rays (``diffraction.debye.scattered_on_grid``): each ray stands for the solid angle its
  tube fills (from its grid neighbours) and carries the phase of its optical path difference. Up to an image-space sine of
  ``SCALAR_SINE_LIMIT`` the field is scalar; above it the vector form of the same kernel is used, for unpolarized light (two
  orthogonal pupil polarizations added in irradiance, each carried as by an aplanatic lens). From it: the Strehl ratio (the peak
  against that of the same rays without their phase) and the radii holding 50 % and 80 % of the light. The MTF (tangential
  along the projection of the plane's normal and sagittal across it) is the autocorrelation of the pupil's field, which reads no
  map (``imaging_otf.PupilField``). Where the directions have no smooth map to the rays it is the Fourier transform of the point
  spread function's map with the light beyond it (``imaging_otf.map_transfer``). The record of the map says which (``transfer``),
  and the diffraction-limited MTF is that of the same pupil without its phase.

Validity and evidence. The diffraction quantities need the rays' optical paths (not after an ideal or tabulated thin lens, a
Faraday rotator or a grating: ``RAY_OPL_UNDEFINED``), neighbouring rays within half a wave of each other and a map window inside
the period the ray spacing allows (``PUPIL_UNDERSAMPLED``), and a window that holds the light (``PSF_WINDOW_TOO_SMALL``);
outside them they are ``OUT_OF_MODEL_SCOPE`` and the geometric quantities stay. Every quantity is computed again with twice the
rays per axis (``convergence``). The grid is deterministic: no random sampling, no seed.

Model scope. A field reads the light of its source's line at the plane. Where the run found that light outside an element's
published model (a model-scope finding whose arrivals on this plane include the line: ``local.validity``), every number of
the field that reads what the finding touches is the model's number outside its validity: state ``OUT_OF_MODEL_SCOPE``
(reason the finding's code), the number kept, and a ``value_basis`` of kind ``ESTIMATE`` with the finding's validity check
(the parameter, the published limits, the value the light met, the setting of a single point's tolerance, the element,
the code) beside what qualified it already. A finding about a coating's coefficients leaves the image-space cone, the
spot and the wavefront as they are (``GEOMETRY_QUANTITIES``). Another line on the same plane keeps its quantities.
When a pupil failure withholds a curve, its field's ``rays.transfer_validity`` retains the run's checks instead.

Selection. With ``convergence`` false the analysis runs once, on ``launch_grid`` rays: the doubled grid is not traced and each
value's convergence is ``NONE`` (not checked). With ``diffraction`` false the point spread function is not computed: the
diffraction quantities are ``NOT_COMPUTED`` (reason ``NOT_REQUESTED``) and the geometric and wavefront quantities are those of
the full analysis, with their states and reasons where a field lacks its wavefront or its geometric quantities (a thin
ideal lens, a source's two polarization components that part). With ``mtf_only`` true and smooth pupils on every grid, no map is made. The MTF and the
diffraction-limited MTF are the full analysis' own numbers from the pupil pairs, the Strehl ratio and the encircled radii are
``NOT_COMPUTED`` (``NOT_REQUESTED``), and no map window or pitch qualifies the curves: only the phase step between neighbouring
rays checks the pupil (a pupil without a smooth map still takes its MTF from the map, with every check). A request that keeps these at their defaults is the full analysis, and its settings do not name them. The arrays name default lines left out by the plane aperture
(``omitted_fields``) and requests with no matching line (``unmatched_wavelengths``) where either occurs.

With ``polychromatic`` true, the first selected source line sets a shared frame. The per-line curves above keep their own
frames. A second set of transfer curves combines the unit-DC complex OTFs in the shared frame and reports both pupil
grids and their absolute differences (``results.imaging_otf``). ``spectral_normalization`` ``TRANSMITTED_FLUX`` also weighs
each line by its transmitted DC, the launch-plane integral of its rays' transmission. ``polychromatic_psf`` adds the point spread function
of that sum on one map about the shared origin, and its encircled energy (``_combined_image``).

``image_plane`` ``OBSERVATION`` reads the image on the observation plane itself in place of the plane normal to the image-space axis: the
kernel takes the rays' direction cosines along the plane's own axes, and a ray's field counts by the flux it carries through the plane.

Execution. The analysis has no resource budget of its own: its execution is ``COMPLETED``, and what is known of each quantity
is its own state and reason (a field that is not a beam source: ``NOT_APPLICABLE``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
from pydantic import ValidationError

from ..analysis import completed, document
from ..contracts.analysis import AnalysisResultV1, Convergence, ConvergenceMethod, ModelBasis, Quantity, QuantityScope, ValidityCheck
from ..contracts.basis import Assumed, ValueBasis, merge_bases
from ..contracts.geometry import Pose3D
from ..contracts.imaging import LAUNCH_SEARCH_DEFAULT_RADII, ImagingRequestV1
from ..contracts.request import ValidationRequest
from ..contracts.results import ObservationResult, OutsideCrossing
from ..diffraction.metrics import maximize, radius_for_fraction
from ..diffraction.objective import sphere_field
from ..diffraction.quadrature import gauss_legendre
from ..errors.status import AssumedInput, QuantityState, ValueKind
from ..math.vectors import dot
from ..optics.rays.path_ids import root_path_id
from ..optics.rays.sampled import SampledScope
from ..units import NM_TO_MM
from .handoff import scope_marks
from .imaging_otf import (
    POINT_IMAGE_MAP,
    POLYCHROMATIC_VERSION,
    PUPIL_PAIRS,
    TRANSMITTED_FLUX,
    TRANSMITTED_FLUX_VERSION,
    CombinedImage,
    ImageFrame,
    LineSpread,
    PointImage,
    PupilField,
    Spectrum,
    map_transfer,
    selected_weights,
)
from .imaging_trace import RIM_SAMPLES, TRANSMITTED_POWER_UNKNOWN, FieldRays, launch_grid, trace_fields
from .model import ResultsError
from .own_rays import NOT_CHECKED_KEY, OwnRays, beyond, held_marks
from .pupil_field import SCALAR_SINE_LIMIT
from .pupil_transfer import _aim

IMAGING_ANALYSIS = "IMAGING"
IMAGING_ANALYSIS_VERSION = "1.2"
#: The document of a request for the combined point spread function or for the observation plane itself.
IMAGING_OPTIONS_VERSION = "1.5"
OBSERVATION = "OBSERVATION"
IMAGING_INVALID = "IMAGING_INVALID"
GEOMETRIC_MODEL_ID = "geometric_ray_bundle"
MM_TO_UM = 1000.0
SIGNIFICANT_DIGITS = 9
ROUNDING_SHARE = 10.0 ** (1 - SIGNIFICANT_DIGITS)
MAP_ROUNDING = 1e-9
#: The launch disc starts at this many beam radii and grows by ``LAUNCH_GROWTH`` until its rim is clear, up to the request's
#: ``max_launch_radius_beam_radii``; where none does, the disc of ``LAUNCH_START_RADII`` is the pupil the field is analysed on.
LAUNCH_START_RADII = 2.0
LAUNCH_GROWTH = 1.5
#: How the pupil of a field is defined (``arrays["<line>rays"]["pupil"]``): the system's apertures cut the launch disc, or the
#: launch disc itself is the pupil (the request's, or the stand-in of an unbounded system).
PUPIL_APERTURE = "APERTURE"
PUPIL_LAUNCH_DISC = "LAUNCH_DISC"
PUPIL_NOT_BOUNDED = "PUPIL_NOT_BOUNDED"
PUPIL_RAYS_MISSING = "PUPIL_RAYS_MISSING"
#: The fitted disc reaches this many grid steps beyond the outermost ray that passes.
LAUNCH_FIT_STEPS = 2.0
#: The geometric MTF stands for the MTF where the wavefront's RMS error is at least this (waves).
GEOMETRIC_MIN_RMS_WAVES = 1.0
#: Neighbouring rays may differ by at most half a wave of optical path.
MAX_NEIGHBOUR_PHASE_RAD = math.pi
#: The map window may reach at most this share of the period the ray spacing gives the summed field: the replica of a spot
#: at most half the window wide then stays a window's width away from it.
ALIAS_SHARE = 0.5
#: The window holds at least this share of the light for the MTF and encircled energy to be stated.
MIN_WINDOW_SHARE = 0.95
#: The map is normalized to unit integral over the plane, so its samples sum to at most all of the light. A share above 1 by
#: more than this means the samples do not integrate the point spread function (the map is coarser than its finest detail).
WINDOW_SHARE_ROUNDOFF = 1e-4
#: Default half width of the map: this many Airy radii, or ``WINDOW_SPOT_FACTOR`` times the geometric spot's largest radius.
WINDOW_AIRY_RADII = 16.0
WINDOW_SPOT_FACTOR = 2.0
AIRY_FACTOR = 0.61
#: Default MTF frequencies: this many steps from 0 to the cut-off.
MTF_STEPS = 32
#: Convergence tolerances between the two ray grids (the vignetted rim converges as 1 / launch_grid): relative for spot, wavefront,
#: Strehl and radii; absolute for MTF values.
RAY_TOLERANCE = 1e-2
MTF_TOLERANCE = 3e-2
#: Largest error (launch cells) of the smooth map from directions to rays at points between neighbouring rays (``_holds_between_rays``).
AIM_BETWEEN_RAYS = 0.25
#: Those points, in steps from one ray to its neighbour: between the two, and half a step before the one and past the other.
AIM_PROBES = (-0.5, 0.5, 1.5)
#: Encircled energy: annuli out to the map's half width, Gauss-Legendre nodes per annulus and azimuths. An annulus is at most
#: ``1 / cutoff`` wide (the finest period of the point spread function, about 0.8 Airy radii): a wide map gets more annuli.
ENCIRCLED_ANNULI = 32
RADIAL_NODES = 4
AZIMUTH_NODES = 32
ENCIRCLED_FRACTIONS = (0.5, 0.8)
PERCENT = 100.0
#: Passes of the peak search on the map.
PEAK_PASSES = 2
#: A ray tube's direction differences below this count as a collimated bundle (no image).
MIN_IMAGE_SINE = 1e-6
#: The light reaches the observation plane from both of its sides, or along it.
IMAGE_PLANE_GRAZED = "IMAGE_PLANE_GRAZED"
#: Directions closer than this to the plane's normal leave the tangential direction to the plane's u axis.
AXIS_TOLERANCE = 1e-9
#: Roundoff for reusing a Debye map across wavelengths, in direction components and axial offset in waves.
FRAME_ALIGNMENT_ROUNDOFF = 32 * np.finfo(float).eps
#: The diffraction quantities of a field (``diffraction``): computed from the point spread function, or not at all.
DIFFRACTION_QUANTITIES = ("strehl_ratio", "mtf_tangential", "mtf_sagittal", "diffraction_limited_mtf_tangential",
                          "diffraction_limited_mtf_sagittal", "encircled_radius_50", "encircled_radius_80",
                          "diffraction_limited_encircled_radius_80")
#: The reason of a quantity the request leaves out.
NOT_REQUESTED = "NOT_REQUESTED"
#: Why the Strehl ratio and the encircled radii are left out with ``mtf_only``.
MTF_ONLY_MESSAGE = "the request asks for the MTF alone (mtf_only true), so the Strehl ratio and encircled radii are omitted"
#: What the diffraction model of a field states when its MTF comes from its pupil with no map at all (``mtf_only``).
ASSUMPTION_MAP_FREE = ("mtf_only: the MTF comes from the pupil alone and no point spread function map is made, so no map's window, "
                       "its replicas at the rays' period or its sampling limit it")
#: The convergence of a value whose discretization was not checked (``convergence`` false).
NOT_CHECKED = Convergence(method=ConvergenceMethod.NONE)
#: The request's selections at their defaults (the full analysis): the settings name a selection only when it narrows the
#: analysis, so the full analysis' settings and their hash do not depend on the selections existing.
SELECTION_DEFAULTS = {"convergence": True, "diffraction": True, "max_launch_radius_beam_radii": LAUNCH_SEARCH_DEFAULT_RADII,
                      "polychromatic": False, "spectral_weights": None, "spectral_normalization": "PER_LINE_DC"}

#: Why a source's two polarization components (a partially polarized or unpolarized source) cannot be read together on the plane.
COMPONENT_MESSAGES = {
    "POLARIZATION_COMPONENT_ROUTES_DIFFER": "the source's two polarization components cross the plane at different points (a "
                                            "birefringent or polarization-dependent split on their way): they do not form one image",
    "POLARIZATION_COMPONENT_NOT_RETRACED": "the run delivers a polarization component to the plane that the imaging rays do not "
                                           "reach: its share of the image is not known",
}
TRANSFER_MESSAGES = {
    **COMPONENT_MESSAGES,
    "COATING_OUT_OF_RANGE": "a contributing pupil ray needs a coating response outside its range",
    "PUPIL_UNRESOLVED": "the route of at least one pupil sample could not be established",
    TRANSMITTED_POWER_UNKNOWN: "the optical response needed to weight the pupil is unknown",
    "NO_LIGHT_ON_PUPIL": "no ray keeps any light to the plane (a sample or the coatings stop it): there is no pupil field",
}
ASSUMPTIONS_DIFFRACTION = (
    "a point object lights the pupil uniformly; each ray carries the irradiance its field keeps to the plane (a sample's "
    "amplitude, the interfaces' and coatings' transmissions); a partially polarized or unpolarized source's two components are "
    "mutually incoherent: each component's pupil field is propagated to the image apart and their point spread functions add in "
    "irradiance, each by its share of the light that reaches the plane",
    "each ray stands for the solid angle its tube fills in image space and carries the phase of its optical path difference",
    "Debye integral over the rays' directions about the reference point (Fresnel number of the converging cone much above 1)",
    "the MTF is the autocorrelation of the pupil's field, read linearly between the rays; where a field's map record "
    "says POINT_IMAGE_MAP it is the transform of the map, whose missing light is spread evenly in angle and falls as 1 / r^3",
    "monochromatic: one spectral line per field",
)
ASSUMPTION_ON_PLANE = (
    "the maps lie on the observation plane itself: the kernel uses each ray's direction cosines along the plane's two axes, and a "
    "ray's field weighs by the square root of its cosine to the plane's normal, so the image is the flux through the plane per unit area"
)


class ImagingError(ResultsError):
    """A request that is not valid: no analysis is made."""


def parse_request(request: Any) -> ImagingRequestV1:
    if isinstance(request, ImagingRequestV1):
        return request
    try:
        return ImagingRequestV1.model_validate({} if request is None else request)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors(include_url=False))
        raise ImagingError(IMAGING_INVALID, problems) from None


def settings_request(parsed: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    """The request as an analysis' settings record it: without the selections that keep their defaults."""

    dump = parsed.model_dump(mode="json")
    return {k: v for k, v in dump.items() if k not in defaults or v != defaults[k]}


def _sig(value: float) -> float:
    return float(f"{value:.{SIGNIFICANT_DIGITS}g}")


def _list(values: np.ndarray, largest: float | None = None) -> list[Any]:
    largest = float(np.abs(values).max()) if largest is None else largest
    if largest <= 0.0:
        return values.tolist()
    step = largest * MAP_ROUNDING
    return (np.round(values / step) * step + 0.0).tolist()


def _convergence(coarse: float | None, fine: float | None, parameter: str, tolerance: float, relative: bool = True) -> Convergence:
    if coarse is None or fine is None:
        return Convergence(method=ConvergenceMethod.REFINEMENT, parameter=parameter, converged=False)
    difference = abs(fine - coarse)
    size = max(abs(fine), abs(coarse)) if relative else 1.0
    return Convergence(method=ConvergenceMethod.REFINEMENT, parameter=parameter, coarse=_sig(coarse), fine=_sig(fine), difference=_sig(difference),
                       resolution=_sig(max(difference, abs(fine) * ROUNDING_SHARE)), converged=difference <= tolerance * size)


# ---------------------------------------------------------------------------------------------- one field at one ray grid


def _transverse(beam: np.ndarray, plane: Any) -> tuple[np.ndarray, np.ndarray]:
    """The tangential and sagittal axes across the light: the projection of the plane's normal, and the axis across it."""

    normal = np.array(plane.normal, dtype=np.float64)
    tangential = normal - float(dot(normal, beam)) * beam
    if math.sqrt(float(dot(tangential, tangential))) < AXIS_TOLERANCE:
        tangential = np.array(plane.u_axis, dtype=np.float64) - float(dot(np.array(plane.u_axis, dtype=np.float64), beam)) * beam
    tangential = tangential / math.sqrt(float(dot(tangential, tangential)))
    return tangential, np.cross(beam, tangential)


def _on_plane(beam: np.ndarray, across: np.ndarray, plane: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The plane's normal along the light, with the tangential and sagittal axes on the plane itself. ``across`` is the tangential
    axis across the light. Both tangential axes lie in the plane of incidence."""

    normal = np.array(plane.normal, dtype=np.float64)
    cosine = float(dot(normal, beam))
    axis = -normal if cosine < 0.0 else normal
    tangential = (cosine * normal - beam) * (-1.0 if cosine < 0.0 else 1.0)
    if math.sqrt(float(dot(tangential, tangential))) < AXIS_TOLERANCE:
        tangential = across - float(dot(across, axis)) * axis
    tangential = tangential / math.sqrt(float(dot(tangential, tangential)))
    return axis, tangential, np.cross(axis, tangential)


def _plane_record(plane: Any, beam: np.ndarray, axis: np.ndarray, tangential: np.ndarray, sagittal: np.ndarray) -> dict[str, Any]:
    """The observation plane as the plane of the image, and the image's axes in the plane's own ``(u, v)``."""

    u = np.array(plane.u_axis, dtype=np.float64)
    v = np.cross(np.array(plane.normal, dtype=np.float64), u)
    return {"image_plane": OBSERVATION, "normal": [_sig(float(c)) for c in plane.normal],
            "incidence_deg": _sig(math.degrees(math.acos(min(1.0, float(dot(beam, axis)))))),
            "tangential_axis_uv": [_sig(float(dot(tangential, e))) for e in (u, v)],
            "sagittal_axis_uv": [_sig(float(dot(sagittal, e))) for e in (u, v)]}


class _Level:
    """Everything one ray grid gives for one field (module docstring)."""

    def __init__(self, rays: FieldRays, request: ImagingRequestV1, plane: Any, frame: ImageFrame | None = None) -> None:
        self.rays = rays
        self.problems: dict[str, str] = {}
        # Both geometric MTF and diffraction need the full pupil with its irradiance weights.
        if rays.out_of_range_coatings:
            self.problems["transfer"] = "COATING_OUT_OF_RANGE"
        elif rays.unresolved_pupil:
            self.problems["transfer"] = "PUPIL_UNRESOLVED"
        wavelength_mm = rays.wavelength_nm * NM_TO_MM
        self.wavelength_mm = wavelength_mm
        self.k0 = 2.0 * math.pi / wavelength_mm
        self.n = rays.medium_index
        arrived = rays.arrived
        self.count = int(arrived.sum())
        points = rays.points[arrived]
        directions = rays.directions[arrived]
        directions = directions / np.sqrt(dot(directions, directions))[:, None]
        self.reference = points.mean(axis=0) if request.reference == "CENTROID" else rays.chief_point
        # The image lies across the light, or on the observation plane. The cone and the vector field always refer to the light's own axis.
        self.on_plane = request.image_plane == OBSERVATION
        beam = directions.mean(axis=0)
        beam = beam / math.sqrt(float(dot(beam, beam)))
        across = _transverse(beam, plane)
        if frame is None:
            axis, tangential, sagittal = _on_plane(beam, across[0], plane) if self.on_plane else (beam, *across)
        else:
            # Keep the local map small, but move its origin onto the common plane before forming the wavefront.
            axis, tangential, sagittal = frame.axis, frame.tangential, frame.sagittal
            self.reference = self.reference - dot(self.reference - frame.reference, axis) * axis
        if not self.on_plane:
            beam, across = axis, (tangential, sagittal)
        self.axis, self.tangential, self.sagittal, self.beam = axis, tangential, sagittal, beam
        u, v, c = dot(directions, tangential), dot(directions, sagittal), dot(directions, axis)
        self.u, self.v, self.c = u, v, c
        self.beam_u, self.beam_v = (dot(directions, e) for e in across) if self.on_plane else (u, v)
        self.incidence_cosine = float(dot(beam, axis)) if self.on_plane else 1.0
        # each ray's irradiance on the pupil relative to its launch (|J|^2 of its field over that of the source's Jones vector): a
        # sample's amplitude map and the coatings along the way weight the pupil; 1 for every ray of a path that changes no ray's
        # field differently
        self.intensity = np.ones(self.count) if rays.irradiance is None else rays.irradiance[arrived]
        # the mutually incoherent polarization components' pupils, each propagated to the image apart (their sum: intensity)
        self.parts = [part[arrived] for part in rays.component_irradiance] or [self.intensity]
        if rays.problem is not None:  # (the source's polarization components cannot be added on this route)
            self.problems["wavefront"] = self.problems["diffraction"] = rays.problem
        # A missing response can clear the packet fields. Neither those cleared fields nor
        # a genuinely dark pupil defines weights for an MTF, even a geometric one.
        dark = not float(self.intensity.sum()) > 0.0
        if rays.unknown_transmission is not None and (dark or rays.unknown_transmission[0] == TRANSMITTED_POWER_UNKNOWN):
            self.problems.setdefault("transfer", TRANSMITTED_POWER_UNKNOWN)
        elif dark:
            self.problems.setdefault("transfer", "NO_LIGHT_ON_PUPIL")
        self.image_sine = float(np.sqrt(self.beam_u * self.beam_u + self.beam_v * self.beam_v).max())
        self.na = self.n * self.image_sine
        # the geometric spot on the image's plane through the reference point (the points themselves lie on the observation plane)
        spot = points - self.reference
        if not self.on_plane:
            tau = -dot(spot, axis) / c
            spot = spot + tau[:, None] * directions
        self.spot_a, self.spot_b = dot(spot, tangential), dot(spot, sagittal)
        ca, cb = float(self.spot_a.mean()), float(self.spot_b.mean())
        self.spot_rms = math.sqrt(float(((self.spot_a - ca) ** 2 + (self.spot_b - cb) ** 2).mean()))
        self.spot_reach = float(np.sqrt(self.spot_a * self.spot_a + self.spot_b * self.spot_b).max())
        self.spot_centroid = (ca, cb)
        if self.image_sine < MIN_IMAGE_SINE or rays.previous_point is None:
            self.problems["diffraction"] = "EXIT_PUPIL_UNDEFINED"
            self.radius = None
        else:
            self.radius = float(dot(self.reference - rays.previous_point, beam))
            if self.radius <= 0.0:
                self.problems["diffraction"] = "EXIT_PUPIL_UNDEFINED"
        self.opd = None
        # the wavefront: each ray's optical path less n times the projection of its offset from the reference point on its
        # direction -- the direction-space wavefront about the reference point (the reference sphere at infinity), the phase the
        # Debye integral sums, which no ray can miss. Beside it, as evidence, the wavefront on the finite sphere through the last
        # surface before the plane (None where a ray's line passes farther from the reference point than that radius): the two
        # agree where that radius is large against the spot and the focus offset, and part where it is not.
        self.opd_rms_last: float | None = None
        if not rays.opl_defined or rays.opl is None:
            self.problems.setdefault("wavefront", "RAY_OPL_UNDEFINED")
            self.problems.setdefault("diffraction", "RAY_OPL_UNDEFINED")
        elif self.radius is not None and "diffraction" not in self.problems:
            opl = rays.opl[arrived]
            path = opl - self.n * dot(directions, points - self.reference)
            self.mean_path = float(path.mean())
            self.opd = path - path.mean()
            last = self._opd(points, directions, opl, self.radius)
            self.opd_rms_last = None if last is None else math.sqrt(float((last * last).mean())) / wavelength_mm
        else:
            self.problems.setdefault("wavefront", "EXIT_PUPIL_UNDEFINED")
        if self.on_plane and not float(c.min()) > 0.0:
            self.problems.setdefault("diffraction", IMAGE_PLANE_GRAZED)
        self.opd_waves = None if self.opd is None else self.opd / wavelength_mm
        # each ray's solid angle from its grid neighbours
        self._tubes(rays, arrived)
        if "transfer" not in self.problems and not self.intensity[self.usable].sum() > 0.0:
            self.problems.setdefault("diffraction", "PUPIL_UNDERSAMPLED")

    def _opd(self, points: np.ndarray, directions: np.ndarray, opl: np.ndarray, radius: float) -> np.ndarray | None:
        rel = points - self.reference
        b = dot(directions, rel)
        disc = b * b - (dot(rel, rel) - radius * radius)
        if bool((disc < 0.0).any()):
            return None
        back = -b - np.sqrt(disc)  # the root behind the plane, toward the exit pupil
        path = opl + self.n * back
        return path - path.mean()

    def _tubes(self, rays: FieldRays, arrived: np.ndarray) -> None:
        grid = rays.grid
        size = grid.count
        u_map = np.full((size, size), np.nan)
        v_map = np.full((size, size), np.nan)
        self.cells = grid.index[arrived]
        columns, rows = self.cells[:, 0], self.cells[:, 1]
        u_map[rows, columns], v_map[rows, columns] = self.u, self.v
        derivatives = []
        for values in (u_map, v_map):
            pair = []
            for axis in (1, 0):
                forward = np.roll(values, -1, axis=axis)
                backward = np.roll(values, 1, axis=axis)
                edge = np.zeros((size, size), dtype=bool)
                if axis == 1:
                    edge[:, -1] = True
                    forward[edge] = np.nan
                    edge[:] = False
                    edge[:, 0] = True
                    backward[edge] = np.nan
                else:
                    edge[-1, :] = True
                    forward[edge] = np.nan
                    edge[:] = False
                    edge[0, :] = True
                    backward[edge] = np.nan
                central = 0.5 * (forward - backward)
                one_sided = np.where(np.isnan(forward), values - backward, forward - values)
                pair.append(np.where(np.isnan(central), one_sided, central))
            derivatives.append(pair)
        jacobian = np.abs(derivatives[0][0] * derivatives[1][1] - derivatives[0][1] * derivatives[1][0])
        tube = jacobian[rows, columns]
        usable = np.isfinite(tube) & (tube > 0.0)
        self.isolated = int((~usable).sum())
        self.usable = usable
        self.tube = np.where(usable, tube, 0.0)  # (in direction cosines on the image's plane)
        # (on the observation plane times the cosine to its normal: the flux through it)
        self.solid_angle = self.tube / (1.0 if self.on_plane else self.c)
        # the largest spacing of neighbouring rays in direction sines, and the largest phase step between them
        spacing = 0.0
        step = 0.0
        opd_map = np.full((size, size), np.nan)
        if self.opd is not None:
            opd_map[rows, columns] = self.opd
        for axis in (0, 1):
            for values in (u_map, v_map):
                d = np.abs(np.diff(values, axis=axis))
                if np.isfinite(d).any():
                    spacing = max(spacing, float(np.nanmax(d)))
            if self.opd is not None:
                d = np.abs(np.diff(opd_map, axis=axis))
                if np.isfinite(d).any():
                    step = max(step, float(np.nanmax(d)) * self.k0)
        self.direction_spacing = spacing
        self.neighbour_phase = step

    # ------------------------------------------------------------------------------------------------ the point spread function

    def amplitudes(self, with_phase: bool) -> tuple[np.ndarray, list[np.ndarray]]:
        """``(directions (2, J), [field amplitudes (C, J) per polarization])`` of the usable rays."""

        keep = self.usable
        total = float(self.intensity[keep].sum())
        phase = np.exp(1j * self.k0 * self.opd[keep]) if with_phase and self.opd is not None else 1.0
        directions = np.stack((self.u[keep], self.v[keep]))
        # one field per mutually incoherent polarization component (each with its own pupil irradiance; their shares of
        # the light sum to 1), whose irradiances add on the plane
        bases = [(np.sqrt(part[keep] / total * self.solid_angle[keep]) / self.wavelength_mm * self.n) * phase + 0j for part in self.parts]
        if not self.vector:
            return directions, [base[None, :] for base in bases]
        sine = np.sqrt(self.beam_u[keep] ** 2 + self.beam_v[keep] ** 2)
        theta = np.arcsin(np.minimum(sine, 1.0))
        phi = np.arctan2(-self.beam_v[keep], -self.beam_u[keep])
        ones = np.ones(theta.shape, dtype=np.complex128)
        modes = []
        for jx, jy in ((1.0, 0.0), (0.0, 1.0)):
            field, _ = sphere_field(theta, phi, jx * ones, jy * ones, ones, ones, apodize=False)
            modes.extend(field * base[None, :] * math.sqrt(0.5) for base in bases)
        return directions, modes

    @property
    def vector(self) -> bool:
        return self.na > SCALAR_SINE_LIMIT

    @property
    def total(self) -> float:
        """The integral of the summed ``|E|^2`` over the plane (Parseval over the rays): the map's normalization. On the observation
        plane the map holds the flux, whose integral is the light itself."""

        if self.on_plane:
            return 1.0
        keep = self.usable
        return float((self.intensity[keep] / self.c[keep]).sum()) / float(self.intensity[keep].sum())

    @property
    def period(self) -> float:
        """The distance (mm) at which the spacing of the rays repeats the summed field."""

        return self.wavelength_mm / (self.n * self.direction_spacing) if self.direction_spacing > 0.0 else math.inf

    def image(self, with_phase: bool = True) -> PointImage:
        directions, modes = self.amplitudes(with_phase)
        return PointImage(self.k0 * self.n, directions, modes, self.total, self.period)

    def psf_map(self, a: np.ndarray, with_phase: bool = True) -> np.ndarray:
        return self.image(with_phase).on_grid(a, a)

    def pupil(self) -> PupilField | None:
        """The field on the pupil for the transfer without a map. ``None`` where no smooth map leads from the directions to the rays:
        they are too few or on too few rows, or the pupil folds."""

        keep = self.usable
        directions, modes = self.amplitudes(with_phase=False)
        directions, cells = directions.T, self.cells[keep]
        maps = _aim(cells.astype(np.float64), directions, float((np.ptp(directions, axis=0) / np.maximum(np.ptp(cells, axis=0), 1.0)).min()))
        if maps is None:
            return None
        turn = maps[0].determinant(cells)
        if not float(turn.min() * turn.max()) > 0.0 or not _holds_between_rays(maps[1], cells, directions):
            return None
        pupil = PupilField(self.wavelength_mm / self.n, self.rays.grid.count, cells, directions, self.tube[keep],
                           np.concatenate(modes) / self.tube[keep], self.opd[keep] / self.n,
                           np.stack((self.spot_a, self.spot_b), axis=1)[keep], self.direction_spacing,
                           np.full(len(cells), (1 << RIM_SAMPLES) - 1, dtype=np.uint16), np.zeros(cells.shape), maps[1])
        return self._with_rim(pupil)

    def _with_rim(self, pupil: PupilField) -> PupilField:
        """``pupil`` with the lit part of every cell on its rim. A cell whose own ray is dark but which is lit in part is added with the
        mean direction, place and optical path of its lit points. Its field and size are those of the lit cells beside it."""

        rim = self.rays.rim
        if rim is None:
            return pupil
        node = np.full((pupil.count + 2, pupil.count + 2), -1)
        node[pupil.cells[:, 1] + 1, pupil.cells[:, 0] + 1] = np.arange(len(pupil.cells))
        columns, rows = rim.cells.T + 1
        own = node[rows, columns]
        lit = pupil.lit.copy()
        lit[own[own >= 0]] = rim.lit[own >= 0]
        beside = np.stack((node[rows, columns - 1], node[rows, columns + 1], node[rows - 1, columns], node[rows + 1, columns]))
        dark = np.ones((pupil.count, pupil.count), dtype=bool)
        dark[tuple(self.cells.T[::-1])] = False
        added = np.flatnonzero((own < 0) & (beside >= 0).any(axis=0) & (rim.lit > 0) & dark[rows - 1, columns - 1])
        if not len(added):
            return replace(pupil, lit=lit)
        beside = beside[:, added]
        share = (beside >= 0) / (beside >= 0).sum(axis=0)
        lit_rays = rim.rays.arrived
        directions = rim.rays.directions[lit_rays]
        directions = directions / np.sqrt(dot(directions, directions))[:, None]
        spot = rim.rays.points[lit_rays] - self.reference
        assert rim.rays.opl is not None
        path = rim.rays.opl[lit_rays] - self.n * dot(directions, spot) - self.mean_path
        if not self.on_plane:
            spot = spot - (dot(spot, self.axis) / dot(directions, self.axis))[:, None] * directions

        def across(vectors: np.ndarray) -> np.ndarray:
            return rim.mean(np.stack((dot(vectors, self.tangential), dot(vectors, self.sagittal)), axis=1))[added]

        def joined(own: np.ndarray, more: np.ndarray, axis: int = 0) -> np.ndarray:
            return np.concatenate((own, more), axis=axis)

        return replace(
            pupil, cells=joined(pupil.cells, rim.cells[added]), lit=joined(lit, rim.lit[added]), offset=joined(pupil.offset, rim.offset[added]),
            directions=joined(pupil.directions, across(directions)), solid=joined(pupil.solid, (pupil.solid[beside] * share).sum(axis=0)),
            fields=joined(pupil.fields, (pupil.fields[:, beside] * share).sum(axis=1), 1),
            path=joined(pupil.path, rim.mean(path[:, None])[added, 0] / self.n), spot=joined(pupil.spot, across(spot)))

    def psf_at(self, a: np.ndarray, b: np.ndarray, with_phase: bool = True) -> np.ndarray:
        return self.image(with_phase).at(a, b)

    @property
    def aspects(self) -> tuple[float, float]:
        """The scale of the light along each axis of the image over that across it (``map_transfer``)."""

        return self.incidence_cosine, 1.0 / self.incidence_cosine


def _holds_between_rays(cell_of: Callable[[np.ndarray], np.ndarray], cells: np.ndarray, directions: np.ndarray) -> bool:
    """Whether a smooth map from directions to launch cells also holds between neighbouring rays and half a cell past them.

    Two or three rows of rays do not determine a polynomial across them, and its misfit at the rays themselves does not show that."""

    node = np.full(cells.max(axis=0)[::-1] + 2, -1)
    node[cells[:, 1], cells[:, 0]] = np.arange(len(cells))
    for step in np.eye(2, dtype=np.intp):
        other = node[cells[:, 1] + step[1], cells[:, 0] + step[0]]
        near, far = np.flatnonzero(other >= 0), other[other >= 0]
        for share in AIM_PROBES:
            found = cell_of(directions[near] + share * (directions[far] - directions[near]))
            if not len(near) or np.abs(found - cells[near] - share * step).max() > AIM_BETWEEN_RAYS:
                return False
    return True


def _line_spread(level: _Level, result: dict[str, Any], request: ImagingRequestV1, plane: Any, frame: ImageFrame,
                 half: float, samples: int, line_id: str, map_free: bool = False) -> LineSpread:
    """Debye line spreads with positions relative to one physical origin on every grid and at every wavelength. ``map_free``: the
    line's pupil alone where it has one, without a map (``mtf_only``)."""

    rays = level.rays
    evidence = {"line_id": line_id, "path_id": rays.path_id, "crossing_index": rays.crossing_index}

    def failed(reason: str) -> LineSpread:
        return LineSpread({**evidence, "reason": reason})

    if rays.out_of_range_coatings:
        evidence["coating_surfaces"] = list(rays.out_of_range_coatings)
    if "transfer" in level.problems:
        return failed(level.problems["transfer"])
    if rays.crossing_index != frame.crossing or rays.route_surfaces != frame.route:
        return failed("SPECTRAL_ROUTES_DIFFER")
    if "diffraction" in level.problems:
        return failed(level.problems["diffraction"])
    if np.any(dot(rays.directions[rays.arrived], frame.axis) <= 0.0):
        return failed("SPECTRAL_AXES_INCOMPATIBLE")
    # Parallel maps in the same plane only need the phase ramp of their displacement. Otherwise
    # re-evaluate the existing direction-space Debye sum, including the axial component of the offset.
    epsilon = FRAME_ALIGNMENT_ROUNDOFF
    aligned = (np.max(np.abs(level.axis - frame.axis)) <= epsilon
               and np.max(np.abs(level.tangential - frame.tangential)) <= epsilon
               and abs(float(dot(level.reference - frame.reference, frame.axis))) <= epsilon * level.wavelength_mm)
    if not aligned:
        level = _Level(rays, request, plane, frame)
        if "diffraction" in level.problems:
            return failed(level.problems["diffraction"])
    pitch = 2.0 * half / samples
    offset = level.reference - frame.reference
    displacement = np.array([dot(offset, frame.tangential), dot(offset, frame.sagittal)])
    cutoff = 2.0 * level.na / level.wavelength_mm
    nyquist = 0.5 / pitch
    period_share = half * level.n * level.direction_spacing / level.wavelength_mm
    evidence.update(
        offset_um=(displacement * MM_TO_UM).tolist(), half_width_um=half * MM_TO_UM, samples=samples,
        cutoff_cyc_per_mm=cutoff, mtf_nyquist_cyc_per_mm=nyquist, neighbour_phase_step_rad=level.neighbour_phase,
        window_half_width_over_ray_period=period_share, kernel="vector" if level.vector else "scalar",
    )
    if level.neighbour_phase > MAX_NEIGHBOUR_PHASE_RAD:
        return failed("PUPIL_UNDERSAMPLED")
    pupil = (result["pupil"] if aligned else level.pupil()) if map_free else None
    if pupil is not None:
        # (no map: no window repeats with the rays' spacing, and no map's sampling limits the frequencies)
        for key in ("half_width_um", "samples", "mtf_nyquist_cyc_per_mm", "window_half_width_over_ray_period"):
            del evidence[key]
        evidence["transfer"] = PUPIL_PAIRS
        return LineSpread(evidence, None, None, half, displacement, pupil, aspects=level.aspects)
    if period_share > ALIAS_SHARE:
        return failed("PUPIL_UNDERSAMPLED")
    if nyquist < cutoff:
        return failed("PSF_UNDERSAMPLED")
    coordinates = (np.arange(samples) - samples // 2) * pitch if map_free else result["axis"]
    image = result["psf"] if aligned and not map_free else level.psf_map(coordinates)
    window = float(image.sum()) * pitch * pitch
    evidence["window_light_share"] = window
    if window < MIN_WINDOW_SHARE:
        return failed("PSF_WINDOW_TOO_SMALL")
    if window > 1.0 + WINDOW_SHARE_ROUNDOFF:
        return failed("PSF_UNDERSAMPLED")
    pupil = result["pupil"] if aligned else level.pupil()
    evidence["transfer"] = POINT_IMAGE_MAP if pupil is None else PUPIL_PAIRS
    return LineSpread(evidence, coordinates, np.stack((image.sum(axis=0), image.sum(axis=1))) * pitch * pitch, half, displacement, pupil,
                      aspects=level.aspects, image=level.image() if request.polychromatic_psf else None)


def _with_throughput(spread: LineSpread, level: _Level) -> LineSpread:
    """``spread`` with the light its line brings to the plane per unit launch irradiance, or why that is not established.

    The pupil amplitudes behind the spread already include each ray's bulk loss, so the transfer and its DC agree."""

    rays = level.rays
    if rays.unknown_transmission is not None:
        reason, message = rays.unknown_transmission
        return replace(spread, evidence={**spread.evidence, "transmission_reason": reason, "transmission_message": message})
    dc = rays.transmitted_area_mm2
    if dc is None:
        return replace(spread, evidence={**spread.evidence, "transmission_reason": "LAUNCH_AREA_UNKNOWN",
                                         "transmission_message": "the launch area of its rays is not known"})
    evidence = {**spread.evidence, "launch_cell_mm2": rays.launch_cell_mm2, "transmitted_dc_mm2": dc}
    if evidence.get("reason") == "NO_LIGHT_ON_PUPIL" and rays.problem is None:
        # Rays reach the plane without a field: a dark line, which needs no transfer.
        del evidence["reason"]
    return replace(spread, evidence=evidence, dc_mm2=None if "reason" in evidence else dc)


def _field_result(level: _Level, request: ImagingRequestV1, half: float, samples: int, frequencies: np.ndarray, cutoff: float,
                  pupil: PupilField | None, with_map: bool = True) -> dict[str, Any]:
    """The diffraction and geometric quantities of one field at one ray grid, on a map of half width ``half`` (mm) chosen for the
    cut-off frequency ``cutoff``. ``pupil`` is the level's own (``_Level.pupil``). Without ``with_map`` the MTF comes from that pupil
    alone and no map is made; with ``mtf_only`` a map serves the MTF only."""

    out: dict[str, Any] = {"spot_rms": level.spot_rms, "na": level.na, "count": level.count}
    if level.opd_waves is not None:
        out["opd_rms"] = math.sqrt(float((level.opd_waves * level.opd_waves).mean()))
        out["opd_pv"] = float(level.opd_waves.max() - level.opd_waves.min())
        out["opd_rms_last"] = level.opd_rms_last
    if "transfer" in level.problems:
        return out
    # geometric MTF (each ray weighted by its irradiance on the pupil)
    a0, b0 = level.spot_centroid
    share = level.intensity / float(level.intensity.sum())
    geo = []
    for along, centre in ((level.spot_a, a0), (level.spot_b, b0)):
        phase = -2.0 * math.pi * np.outer(frequencies, along - centre)
        geo.append(np.abs(np.exp(1j * phase) @ share))
    out["geometric_mtf"] = geo
    if "diffraction" in level.problems or not request.diffraction:
        return out
    # the MTF: the autocorrelation of the pupil's field, which needs no map. Where the pupil has no smooth map, the Fourier transform of
    # the map's line-spread functions with the light beyond the map (the map is normalized to unit integral over the whole plane, so
    # what its samples leave of 1 is that light)
    out["pupil"] = pupil
    out["transfer"] = POINT_IMAGE_MAP if pupil is None else PUPIL_PAIRS
    if pupil is not None:
        out["mtf"], out["reference_mtf"] = (list(np.abs(transfer)) for transfer in pupil.transfer(frequencies))
    if not with_map:
        return out
    pitch = 2.0 * half / samples
    a = (np.arange(samples) - samples // 2) * pitch
    psf = level.psf_map(a)
    window = float(psf.sum()) * pitch * pitch
    out["window_share"] = window
    out["psf"] = psf
    out["axis"] = a
    free = level.psf_map(a, with_phase=False)
    for name, image in (("mtf", psf), ("reference_mtf", free)) if pupil is None else ():
        out[name] = [np.abs(map_transfer(line * pitch * pitch, a, half, frequencies, aspect))
                     for line, aspect in zip((image.sum(axis=0), image.sum(axis=1)), level.aspects, strict=True)]
    if request.mtf_only:
        return out
    peak_index = np.unravel_index(int(np.argmax(psf)), psf.shape)
    pa, pb, peak = _peak(level.psf_at, float(a[peak_index[1]]), float(a[peak_index[0]]), pitch)
    reference_peak = float(level.psf_at(np.zeros(1), np.zeros(1), with_phase=False)[0])
    out["strehl"] = peak / reference_peak
    out["peak_position"] = (pa, pb)
    # encircled energy around the peak (as a share of all the light), from the maps by cubic-spline interpolation; not on a map
    # that does not resolve the point spread function, whose spline is not the function's
    if not resolves_psf(samples / (4.0 * half), cutoff, window):
        return out
    annuli = max(ENCIRCLED_ANNULI, math.ceil(half * 2.0 * level.na / level.wavelength_mm))
    for name, image, centre in (("encircled", psf, (pa, pb)), ("reference_encircled", free, (0.0, 0.0))):
        out[name] = _encircled(image, a, centre, half, annuli)
    return out


def _peak(at: Callable[[np.ndarray, np.ndarray], np.ndarray], pa: float, pb: float, pitch: float) -> tuple[float, float, float]:
    """Position and height of the peak of ``at`` near the map's largest sample ``(pa, pb)``."""

    peak = 0.0
    for _ in range(PEAK_PASSES):
        pa, peak = maximize(lambda x, pb=pb: at(x, np.full(x.shape, pb)), pa, pitch)
        pb, peak = maximize(lambda y, pa=pa: at(np.full(y.shape, pa), y), pb, pitch)
    return pa, pb, peak


def resolves_psf(nyquist: float, cutoff: float, window_share: float | None) -> bool:
    """Whether a map's samples stand for the point spread function: its pitch reaches the cut-off's Nyquist rate, and the samples
    sum to at most all of the light."""

    return nyquist >= cutoff and (window_share is None or window_share <= 1.0 + WINDOW_SHARE_ROUNDOFF)


def _encircled(image: np.ndarray, a: np.ndarray, centre: tuple[float, float], reach: float,
               annuli: int = ENCIRCLED_ANNULI) -> dict[str, Any]:
    """The share of the light within radius ``r`` of ``centre`` on a normalized map (Gauss-Legendre annuli over its cubic
    spline), out to ``reach`` in ``annuli`` equal annuli."""

    from scipy.ndimage import map_coordinates, spline_filter

    pitch = float(a[1] - a[0])
    edges = np.linspace(0.0, reach, annuli + 1)
    # (the spline's coefficients once for all the rings: the same values map_coordinates' own prefilter gives)
    coefficients = spline_filter(image, order=len("xyz"), output=np.float64, mode="constant")
    phi = 2.0 * math.pi * (np.arange(AZIMUTH_NODES) + 0.5) / AZIMUTH_NODES

    def ring(low: float, high: float) -> float:
        radii, weights = gauss_legendre(RADIAL_NODES, low, high)
        rr, pp = np.meshgrid(radii, phi, indexing="ij")
        columns = (centre[0] + rr * np.cos(pp) - float(a[0])) / pitch
        rows = (centre[1] + rr * np.sin(pp) - float(a[0])) / pitch
        values = map_coordinates(coefficients, np.stack((rows.ravel(), columns.ravel())), order=len("xyz"), mode="constant", cval=0.0,
                                 prefilter=False).reshape(rr.shape)
        return float((values.sum(axis=1) * radii * weights).sum()) * 2.0 * math.pi / AZIMUTH_NODES

    cumulative = [0.0]
    for low, high in zip(edges[:-1], edges[1:]):
        cumulative.append(cumulative[-1] + ring(float(low), float(high)))

    def within(radius: float) -> float:
        index = min(int(radius / (reach / annuli)), annuli - 1)
        return cumulative[index] + ring(float(edges[index]), radius)

    radii = {}
    for fraction in ENCIRCLED_FRACTIONS:
        found = None
        for index in range(1, len(cumulative)):
            if cumulative[index] >= fraction:
                found = radius_for_fraction(within, fraction, float(edges[index - 1]), float(edges[index]))
                break
        radii[fraction] = found
    return {"edges": edges, "cumulative": cumulative, "radii": radii}


# ---------------------------------------------------------------------------------------------- the analysis


#: A requested wavelength matches a spectral line within this, in nm.
WAVELENGTH_MATCH_NM = 1e-6
_Line = tuple[str, float, int]  # source, wavelength (nm), spectral index


def _matches(wavelength: float, requested: tuple[float, ...] | None) -> bool:
    return requested is None or any(abs(wavelength - w) <= WAVELENGTH_MATCH_NM for w in requested)


def _selection_notes(results: Any, observation: ObservationResult, request: ImagingRequestV1, candidates: list[_Line]) -> dict[str, Any]:
    """Explain omissions without changing the lines traced or substituting the nearest wavelength."""

    notes: dict[str, Any] = {}
    outside: dict[_Line, OutsideCrossing] = {}
    if request.fields is None and observation.outside_active_area:
        # A source with any arrival is already retraced at *all* its requested wavelengths. Join by the full path id:
        # source ids may contain punctuation, and branches and polarization components belong to the same line.
        selected = {source for source, _, _ in candidates}
        paths = {p.path_id: p for p in results.result.paths}
        for hit in sorted(observation.outside_active_area, key=lambda h: (h.path_id, -h.crossing_index)):
            if request.crossing_index is not None and hit.crossing_index != request.crossing_index:
                continue
            path = paths.get(hit.path_id)
            if path is not None and path.source_id not in selected:
                outside.setdefault((path.source_id, path.wavelength_nm, path.spectral_index), hit)
        for (source, wavelength, index), hit in sorted(outside.items()):
            if _matches(wavelength, request.wavelengths_nm):
                notes.setdefault("omitted_fields", []).append({
                    "reason": "OUTSIDE_ACTIVE_AREA", "line_id": root_path_id(source, index), "source_id": source,
                    "spectral_index": index, "wavelength_nm": wavelength, "observation_id": observation.observation_id,
                    "path_id": hit.path_id, "crossing_index": hit.crossing_index, "uv_mm": list(hit.uv_mm),
                    "miss_distance_mm": hit.miss_distance_mm,
                })
    if request.wavelengths_nm is not None:
        # An exact match to a clipped line is an aperture omission only. Prefer a selected line at the same wavelength.
        available = [*candidates, *outside]
        for target in request.wavelengths_nm:
            nearest = min(available, key=lambda line: (abs(line[1] - target), line[1], line in outside, line[0], line[2]), default=None)
            if nearest is None or abs(nearest[1] - target) > WAVELENGTH_MATCH_NM:
                notes.setdefault("unmatched_wavelengths", []).append({
                    "reason": "WAVELENGTH_NOT_MATCHED", "wavelength_nm": target,
                    "nearest_line_id": root_path_id(nearest[0], nearest[2]) if nearest else None,
                    "nearest_wavelength_nm": nearest[1] if nearest else None,
                })
    return notes


def beam_source_ids(results: Any) -> set[str]:
    """The run's beam sources: the ``source.source_id`` of each component with a ``source``, the ids that its paths, the lowered
    scene's sources and ``imaging_trace.trace_fields`` carry (``scene.lower._lower_source``), which may differ from the component's
    instance id. These are the sources the analysis traces again (``trace_fields`` keeps the scene's sources and no emitter).
    An extended emitter, a sample's emission among them, is not one, although its sampled rays are among the run's paths."""

    return {component["source"]["source_id"] for component in results.request["project"]["components"]
            if component.get("source") is not None}


def _fields(results: Any, monitor: str, request: ImagingRequestV1) -> tuple[list[_Line], dict[tuple[str, float], str], list[str], dict[str, Any]]:
    """Lines to analyse, the strongest path of each at the plane, named non-beam sources and selection diagnostics."""

    observation = results._observation(monitor)
    preferred: dict[tuple[str, float], str] = {}
    strongest: dict[tuple[str, float], float] = {}
    for arrival in observation.arrivals:
        beam = arrival.beam
        key = (beam.source_id, beam.wavelength_nm)
        power = beam.power_W or 0.0
        if key not in strongest or power > strongest[key]:
            strongest[key], preferred[key] = power, beam.path_id
    beams = beam_source_ids(results)
    beam_sources: dict[str, dict[float, int]] = {}
    for path in results.result.paths:  # (an extended emitter's sampled rays are run paths too: not a beam source's lines)
        if path.source_id in beams:
            beam_sources.setdefault(path.source_id, {}).setdefault(path.wavelength_nm, path.spectral_index)
    wanted = list(request.fields) if request.fields is not None else sorted({source for source, _ in preferred})
    candidates = []
    refused = []
    for source in wanted:
        if source not in beam_sources:
            refused.append(source)
            continue
        for wavelength, index in beam_sources[source].items():
            candidates.append((source, wavelength, index))
    lines = [line for line in candidates if _matches(line[1], request.wavelengths_nm)]
    return lines, preferred, refused, _selection_notes(results, observation, request, candidates)


#: The quantities of a field fixed by the traced geometry alone (the image-space cone; the spot, an unweighted mean over the
#: rays that arrive; the wavefront, a sum of indices times lengths): a finding about a coefficient -- a coating's power or
#: polarization data (``local.validity.MODEL_SCOPE_AFFECTS``) -- leaves them as the trace computed them. Every other
#: quantity of a field reads every kind (the MTF and the point spread function weigh each ray by the irradiance the
#: coatings keep).
GEOMETRY_QUANTITIES = frozenset({"image_space_na", "geometric_spot_rms_radius", "opd_rms_waves", "opd_pv_waves"})


Arrival = tuple[str, str, int]


def _arrivals(rows: Any) -> set[Arrival]:
    """``(observation_id, path_id, crossing_index)`` of listed arrivals."""

    return {(a["observation_id"], a["path_id"], a["crossing_index"]) for a in rows or ()
            if isinstance(a, dict) and {"observation_id", "path_id", "crossing_index"} <= a.keys()}


def _scope_findings(results: Any, monitor: str) -> list[tuple[dict[str, Any], set[Arrival]]]:
    """The run's model-scope findings whose light reaches the plane ``monitor``, each with the arrivals it reaches there
    (its ``affected_arrivals``: path and crossing); empty where the model scope was not computed (a bare Engine result)."""

    found = []
    for finding in results._scope_findings() or ():
        arrivals = {a for a in _arrivals(finding.get("affected_arrivals")) if a[0] == monitor}
        if arrivals:
            found.append((finding, arrivals))
    return found


def _finding_without_light(results: Any, route: tuple[str, ...]) -> bool:
    """Whether a model-scope finding on an element of ``route`` names light that reaches no plane. A line that ends on the
    route may have met the element outside its model, which then does not establish that the line is dark."""

    for finding in results._scope_findings() or ():
        reached = [finding.get("affected_arrivals"), *(met.get("affected_arrivals") for met in finding.get("validity_reach") or ())]
        if not all(reached) and any(surface.startswith(finding["instance_id"] + "/") for surface in route):
            return True
    return False


def _field_light(results: Any, monitor: str, source: str, index: int, preferred: str | None, crossing: int | None) -> set[Arrival]:
    """The arrivals at ``monitor`` the field of the line (``source``, spectral ``index``) analyses: the route the trace
    follows (``imaging_trace.trace_fields``: the run's strongest path of the line at the plane, ``preferred``, in both of the
    line's polarization components) at the crossing asked for, else the last one the run records on that route."""

    if preferred is None:
        return set()
    second = root_path_id(source, index, 1)
    branch = preferred[len(second):] if preferred.startswith(second) else preferred[len(root_path_id(source, index)):]
    ids = {root_path_id(source, index, component) + branch for component in (0, 1)}
    crossings = [a.crossing_index for a in results._observation(monitor).arrivals if a.beam.path_id in ids]
    if not crossings:
        return set()
    at = crossing if crossing is not None else max(crossings)
    return {(monitor, path_id, at) for path_id in ids}


def _scopes(traces: list[FieldRays]) -> list[SampledScope]:
    """How the rays of one field's traces used the elements: the surfaces each trace met, and the legs of the finest grid's rays.
    The rays on a pupil's rim count where the analysis read them."""

    scopes = [(rays.grid.count, rays.scope) for rays in traces if rays.scope is not None]
    finest = max((count for count, _ in scopes), default=0)
    rims = [rim.rays.scope for rays in traces for rim in rays.found_rim if rim is not None]
    return [scope if count == finest else SampledScope(meets=scope.meets) for count, scope in scopes] + [
        SampledScope(meets=scope.meets) for scope in rims if scope is not None]


def _field_marks(findings: list[tuple[dict[str, Any], set[Arrival]]], light: set[Arrival]
                 ) -> list[tuple[str, frozenset[Any], tuple[ValidityCheck, ...]]]:
    """The findings that reach the light a field analyses (``_field_light``): ``(code, the kinds of quantity it touches, the
    validity checks it states of that light)`` -- per check, the light met at its value (``validity_reach``); a finding
    that does not say per check, or whose checks name none of this light, gives all of its checks; with the stand-ins the
    finding states that light was computed with (``ScopeChecks.assumed``)."""

    from ..local.validity import ScopeChecks, finding_quantity_kinds, held_assumptions

    marks = []
    for finding, arrivals in findings:
        if arrivals.isdisjoint(light):
            continue
        code = finding["code"]
        checks = [ValidityCheck.model_validate(c) for c in finding.get("validity") or ()]
        reach = finding.get("validity_reach") or ()
        if len(reach) == len(checks):
            checks = [c for c, met in zip(checks, reach, strict=True)
                      if not light.isdisjoint(_arrivals(met.get("affected_arrivals")))] or checks
        assumed = held_assumptions(finding, checks)
        if not checks:  # (a finding a run of an earlier Engine listed without its checks)
            checks = [ValidityCheck(parameter=code.lower(), within=False, at=(finding["instance_id"],), code=code)]
        marks.append((code, finding_quantity_kinds(code), ScopeChecks(checks, assumed)))
    return marks


def outside_model(quantity: Quantity, marks: list[tuple[str, frozenset[Any], tuple[ValidityCheck, ...]]],
                  geometry: frozenset[str] = GEOMETRY_QUANTITIES) -> Quantity:
    """``quantity`` with the findings of ``marks`` that touch what it reads (``geometry``: the quantity ids that read the light's
    geometry only; every other one reads every kind): a number of the field is the model's number outside its validity --
    state ``OUT_OF_MODEL_SCOPE`` (reason the finding's code, or its own where it was out of scope already), the number kept,
    its ``value_basis`` an ``ESTIMATE`` with the findings' checks (and the stand-ins they state: ``ScopeChecks.assumed``)
    beside what qualified it. A quantity without a number stays as it is."""

    from ..validation.quantity_kinds import ALL_QUANTITY_KINDS, QuantityKind

    if quantity.value is None and quantity.values_ref is None:
        return quantity
    reads = frozenset({QuantityKind.GEOMETRY}) if quantity.quantity_id.rsplit(".", 1)[-1] in geometry else ALL_QUANTITY_KINDS
    applying = [(code, checks) for code, kinds, checks in marks if kinds & reads]
    if not applying:
        return quantity
    scope = ValueBasis(kind=ValueKind.ESTIMATE, validity=tuple(check for _, checks in applying for check in checks),
                       assumed=tuple(dict.fromkeys(a for _, checks in applying for a in getattr(checks, "assumed", ()))))
    out_of_scope = quantity.state is QuantityState.OUT_OF_MODEL_SCOPE
    return Quantity.model_validate({**quantity.model_dump(mode="python"), "state": QuantityState.OUT_OF_MODEL_SCOPE,
                                    "reason": quantity.reason if out_of_scope else applying[0][0],
                                    "value_basis": merge_bases(quantity.value_basis, scope, monotone=None)})


def _trace(results: Any, monitor: str, source: str, preferred: dict[tuple[str, float], str], count: int, radius: float,
           crossing: int | None) -> dict[float, FieldRays]:
    arriving = {arrival.beam.path_id for arrival in results._observation(monitor).arrivals}
    traced = trace_fields(results.request, monitor, {source}, preferred, launch_grid(count, radius), crossing, arriving,
                          patterns=results.patterns)
    return {wavelength: rays for (src, wavelength), rays in traced.items() if src == source}


def _launch_rim_arrivals(rays: FieldRays) -> int:
    """Count arrivals within one pitch of the launch circle, including between the grid axes.

    The outermost row or column alone misses the oblique parts of a circular boundary. An empty
    band leaves at least one blocked neighbour outward in each grid direction at this sampling.
    """

    x, y = rays.grid.offsets.T
    return int(np.count_nonzero(rays.arrived & (np.hypot(x, y) >= rays.grid.radius - rays.grid.step)))


#: The rays of every line of a source at the plane: ``(source, preferred, count, radius, crossing) -> {wavelength: FieldRays}``.
Traces = Callable[[str, dict[tuple[str, float], str], int, float, "int | None"], dict[float, FieldRays]]


def imaging(results: Any, monitor: str, request: Any, *, catalog: Any = None) -> AnalysisResultV1:
    """The imaging analysis of the run ``results`` at the observation plane ``monitor`` (module docstring). ``catalog``: ``results.own_rays``."""

    analysis = ImagingAnalysis(results, monitor, parse_request(request), catalog=catalog)
    for line in analysis.lines:
        analysis.add(*line)
    return analysis.document()


def _field_coordinates(results: Any) -> dict[str, dict[str, Any]]:
    """Use the actual source poses in the trace. A system aperture defines the object axis and conjugate.
    Otherwise the first beam is a relative reference, independent of field selection or what reaches the plane."""
    poses = {}
    for component in results.request["project"]["components"]:
        source = component.get("source")
        if source is not None:
            owner = Pose3D.model_validate(component.get("pose", {})).to_pose()
            poses[source["source_id"]] = owner.compose(Pose3D.model_validate(source.get("local_pose", {})).to_pose())
    if not poses:
        return {}
    aperture = (results.project or {}).get("system_aperture")
    if aperture and aperture["object_conjugate"] == "FINITE":
        return {sid: {"field_reference": "DESIGN_Z", "object_height_mm": math.hypot(*pose.translation[:2])}
                for sid, pose in poses.items()}
    if aperture:
        axis = np.array([0., 0., 1.])
        reference = {"field_reference": "DESIGN_Z"}
    else:
        first = next(iter(poses))
        axis = poses[first].rotation[:, 2]
        reference = {"field_reference": "SOURCE_AXIS", "field_reference_source_id": first}
    fields = {}
    for sid, pose in poses.items():
        beam = pose.rotation[:, 2]
        angle = math.atan2(math.hypot(*np.cross(axis, beam)), dot(axis, beam))
        fields[sid] = {**reference, "field_angle_deg": math.degrees(angle)}
    return fields


class ImagingAnalysis:
    """One imaging analysis, line by line: ``add`` every entry of ``lines`` in order, then read ``document``.

    ``traces`` supplies the rays (default: each call traces the run again) and ``plane`` the frame they are read in (default: the
    run's own plane). ``catalog``: ``results.own_rays``. ``displacement`` goes into the settings, so an analysis at another position has another settings hash."""

    def __init__(self, results: Any, monitor: str, parsed: ImagingRequestV1, *, traces: Traces | None = None, plane: Any = None,
                 displacement: dict[str, Any] | None = None, catalog: Any = None) -> None:
        if results.request is None:
            raise ResultsError("REQUEST_NOT_AVAILABLE", "this run carries no Engine request (engine_request.json): its light cannot be traced again")
        self.results, self.monitor, self.request = results, monitor, parsed
        self.traces: Traces = traces if traces is not None else partial(_trace, results, monitor)
        self.plane = plane if plane is not None else results._observation(monitor).plane
        self.lines, self.preferred, refused, selection_notes = _fields(results, monitor, parsed)
        self.spectra = _spectra(results, parsed, self.lines, self.preferred, refused) if parsed.polychromatic else {}
        self.settings = {"request": settings_request(parsed, SELECTION_DEFAULTS), "monitor": monitor, "random_seed": None,
                         "sampling": "a square grid of rays over the launch disc, deterministic", **(displacement or {})}
        # The system aperture belongs to the Project and does not enter the beam run's input hash.
        aperture = (results.project or {}).get("system_aperture")
        if aperture:
            self.settings["object_conjugate"] = aperture["object_conjugate"]
        self.models: list[ModelBasis] = [ModelBasis(
            model_id=GEOMETRIC_MODEL_ID, name="geometric ray bundle of the traced rays", version=IMAGING_ANALYSIS_VERSION,
            assumptions=("the traced rays of a uniformly lit pupil; the geometric MTF stands for the MTF where the wavefront error is large",))]
        self.quantities: list[Quantity] = []
        self.arrays: dict[str, Any] = {"conventions": {
            "plane": "the point spread function, the spot and the MTF lie on the plane normal to the image-space axis (the rays' mean direction) through the reference point",
            "axes": "tangential: the projection of the image plane's normal on that plane (the image plane's u axis on axis); sagittal: axis x tangential",
            "units": "um for positions, cycles/mm for frequencies, waves at the field's wavelength for the wavefront, 1/um^2 for the normalized point spread function",
        }}
        if parsed.image_plane == OBSERVATION:
            self.arrays["conventions"] |= {
                "plane": "the point spread function, the spot and the MTF lie on the observation plane itself, about the reference point on it; "
                         "the point spread function is the flux through that plane per unit of its area",
                "axes": "tangential: the plane of incidence of the rays' mean direction on the observation plane (the plane's u axis at normal "
                        "incidence); sagittal: across it on the plane. rays.plane gives both in the plane's own (u, v)",
            }
        self.arrays.update(selection_notes)
        for source in refused:
            self.quantities.append(Quantity(quantity_id=f"{source}.field", name="imaging field", scope=QuantityScope(source_id=source, observation_id=monitor),
                                            state=QuantityState.NOT_APPLICABLE, reason="FIELD_NOT_A_BEAM_SOURCE", basis=GEOMETRIC_MODEL_ID,
                                            message=f"{source} is not a beam source of this run (an extended emitter, or no such source)"))
        self.findings = _scope_findings(results, monitor)
        self.own_rays = OwnRays(results, catalog)

    def add(self, source: str, wavelength: float, index: int) -> None:
        """Analyse one line."""

        quantities, start = self.quantities, len(self.quantities)
        read: list[FieldRays | None] = []

        def traces(*request: Any) -> dict[float, FieldRays]:
            traced = self.traces(*request)
            read.append(traced.get(wavelength))
            return traced

        _analyse_field(self.results, self.monitor, self.request, self.plane, source, wavelength, index, self.preferred, self.models, quantities,
                       self.arrays, self.spectra.get(source), traces=traces)
        marks = _field_marks(self.findings, _field_light(self.results, self.monitor, source, index, self.preferred.get((source, wavelength)),
                                                         self.request.crossing_index)) if self.findings else []
        # (the pupil rays of this analysis's own traces, beside the run's beams the findings judge)
        own = self.own_rays.of_scopes(_scopes([rays for rays in read if rays is not None]), source, index, wavelength)
        marks += scope_marks(beyond([{"code": code, "validity": [c.model_dump(mode="json") for c in checks]} for code, _, checks in marks], own))
        marks += held_marks(h for rays in read if rays is not None for h in rays.held)
        if marks:
            quantities[start:] = [outside_model(q, marks) for q in quantities[start:]]
            # A withheld curve has no number to which a value_basis could attach. Preserve
            # the run's checks with the affected field, separate from the grid diagnostics.
            withheld = [q.quantity_id for q in quantities[start:] if q.reason in ("COATING_OUT_OF_RANGE", "PUPIL_UNRESOLVED")]
            if withheld:
                self.arrays[f"{source}#{index}.rays"]["transfer_validity"] = {
                    "quantity_ids": withheld,
                    "checks": [c.model_dump(mode="json") for _, kinds, checks in marks if kinds for c in checks],
                }

    def document(self) -> AnalysisResultV1:
        """The analysis document of the lines added, with the combined spectra."""

        parsed = self.request
        for spectrum in self.spectra.values():
            spectrum.report(parsed, self.monitor, self.models, self.quantities, self.arrays, MTF_STEPS, MTF_TOLERANCE)
            if parsed.polychromatic_psf:
                _combined_image(spectrum, parsed, self.monitor, self.quantities, self.arrays)
        if self.own_rays.problem is not None:
            self.arrays[NOT_CHECKED_KEY] = self.own_rays.problem
        identity = self.results.identity()
        version = IMAGING_ANALYSIS_VERSION
        if parsed.polychromatic:
            version = TRANSMITTED_FLUX_VERSION if parsed.spectral_normalization == TRANSMITTED_FLUX else POLYCHROMATIC_VERSION
        if parsed.polychromatic_psf or parsed.image_plane == OBSERVATION:
            version = IMAGING_OPTIONS_VERSION
        fields = _field_coordinates(self.results)
        scoped = [q.model_copy(update={"scope": q.scope.model_copy(update=fields[q.scope.source_id])})
                  if q.scope.source_id in fields else q for q in self.quantities]
        return document(IMAGING_ANALYSIS, version, self.settings, completed(), engine_input_hash=identity.get("engine_input_hash"),
                        run_result_hash=identity.get("result_hash"), models=self.models, quantities=scoped, arrays=self.arrays,
                        engine_build_id=self.results.engine_build_id, configuration_id=identity.get("configuration_id"))


def _spectra(results: Any, parsed: ImagingRequestV1, lines: list[tuple[str, float, int]], preferred: dict[tuple[str, float], str],
             refused: list[str]) -> dict[str, Spectrum]:
    """The combined spectrum of each source asked for, with ``lines`` sorted into the order the sources and lines share a frame in."""

    spectra: dict[str, Spectrum] = {}
    components = ValidationRequest.model_validate(results.request).project.components
    sources = {item.source.source_id: item.source for item in components if item.source is not None}
    wanted = parsed.fields or sorted({source for source, _ in preferred})
    # The first selected source line fixes the common reference, independent of path or weight ordering.
    order = {source: pos for pos, source in enumerate(wanted)}
    lines.sort(key=lambda line: (order[line[0]], line[2]))
    for source in wanted:
        if source in refused:
            continue
        if source not in sources or source in spectra:
            raise ImagingError(IMAGING_INVALID, f"polychromatic fields must identify distinct sources of the request ({source})")
        selected = {i: w for src, w, i in lines if src == source}
        try:
            weights = selected_weights(sources[source], parsed, selected, WAVELENGTH_MATCH_NM)
        except ValueError as exc:
            raise ImagingError(IMAGING_INVALID, str(exc)) from None
        spectra[source] = Spectrum(source, weights, by_flux=parsed.spectral_normalization == TRANSMITTED_FLUX)
    return spectra


def _analyse_field(results: Any, monitor: str, request: ImagingRequestV1, plane: Any, source: str, wavelength: float, index: int,
                   preferred: dict[tuple[str, float], str], models: list[ModelBasis], quantities: list[Quantity], arrays: dict[str, Any],
                   spectrum: Spectrum | None = None, *, traces: Traces) -> None:
    # a line's ids carry its spectral index, the run's identity of the line (as in its path ids, <source>#<index>); the wavelength
    # is in the scope at full precision: two lines closer than any display format stay distinct
    prefix = f"{source}#{index}."
    scope = QuantityScope(source_id=source, observation_id=monitor, wavelength_nm=wavelength)
    diffraction_id = f"{prefix}diffraction"

    def add(name: str, label: str, unit: str | None, value: float | None, *, basis: str, convergence: Convergence | None = None,
            reason: str | None = None, message: str = "", state: QuantityState | None = None, values_ref: str | None = None,
            value_basis: ValueBasis | None = None, depends_on: tuple[str, ...] = ()) -> None:
        """A quantity of this field: without a number, its state and reason; with one, ``KNOWN`` -- or, with ``value_basis``
        (what the number is where it is not simply the model's value), the stated state and reason beside the number."""

        if value is None and values_ref is None:
            quantities.append(Quantity(quantity_id=prefix + name, name=label, unit=unit, scope=scope, state=state or QuantityState.OUT_OF_MODEL_SCOPE,
                                       reason=reason or "NOT_DETERMINED", message=message, basis=basis))
            return
        # (the stand-in pupil of an unbounded system qualifies every number of the field, beside what else qualifies it)
        entry = value_basis if stand_in is None else merge_bases(stand_in, value_basis, monotone=None)
        if entry is not None:
            quantities.append(Quantity(quantity_id=prefix + name, name=label, unit=unit, scope=scope, state=state or QuantityState.UNKNOWN,
                                       value=None if value is None else _sig(value), values_ref=values_ref, basis=basis, convergence=convergence,
                                       reason=reason or PUPIL_NOT_BOUNDED, message=message, value_basis=entry, depends_on=depends_on))
            return
        quantities.append(Quantity(quantity_id=prefix + name, name=label, unit=unit, scope=scope, state=QuantityState.KNOWN,
                                   value=None if value is None else _sig(value), values_ref=values_ref, basis=basis, convergence=convergence))

    def trace(radius: float, size: int) -> FieldRays | None:
        return traces(source, preferred, size, radius, request.crossing_index).get(wavelength)

    def undersampled(detail: str) -> None:
        add("field", "imaging field", None, None, basis=GEOMETRIC_MODEL_ID, state=QuantityState.OUT_OF_MODEL_SCOPE,
            reason="PUPIL_UNDERSAMPLED", message=f"{detail}: increase max_launch_radius_beam_radii or launch_grid")

    # One clipped ray establishes vignetting, but an off-axis pupil can still extend beyond the
    # opposite side of the disc. Keep the original search sequence for a fully open disc.
    count = request.launch_grid
    point_sine = next(c["source"].get("point_pupil_sine") for c in results.request["project"]["components"]
                      if c.get("source") and c["source"]["source_id"] == source)
    stated = request.launch_radius_beam_radii is not None or point_sine is not None
    radius = request.launch_radius_beam_radii or LAUNCH_START_RADII
    if point_sine is not None:
        radius = min(radius, 1.)
    limit = request.max_launch_radius_beam_radii
    stand_in: ValueBasis | None = None
    traced = trace(radius, count)
    partially_open = False
    while not stated and traced is not None and traced.arrived.any():
        if traced.arrived.all():
            if radius * LAUNCH_GROWTH > limit:
                break
        elif not _launch_rim_arrivals(traced):
            break
        else:
            partially_open = True
            if radius >= limit:
                undersampled(f"the vignetted pupil still reaches the launch rim at {radius:g} beam radii")
                return
        radius = min(radius * LAUNCH_GROWTH, limit)
        traced = trace(radius, count)
    if traced is not None and traced.problem == PUPIL_RAYS_MISSING:
        add("field", "imaging field", None, None, basis=GEOMETRIC_MODEL_ID, state=QuantityState.OUT_OF_MODEL_SCOPE,
            reason=PUPIL_RAYS_MISSING,
            message="the tracer did not launch the imaging pupil grid for this field (for example, a beam whose waist "
                    "is outside the paraxial Gaussian scope): no pupil rays are available for imaging analysis")
        return
    if partially_open and (traced is None or not traced.arrived.any() or traced.arrived.all()):
        undersampled("enlarging the launch disc lost the sampled pupil boundary")
        return
    if traced is None or not bool(traced.arrived.any()):
        if spectrum is not None and spectrum.by_flux and traced is not None and traced.extinguished_routes:
            # Dark needs every ray of the pupil extinguished, also those the search for its edge would have reached.
            wider = traced if stated else trace(limit, count)
            spectrum.extinguished[index] = () if wider is None else tuple(
                route for route in traced.extinguished_routes
                if route in wider.extinguished_routes and not _finding_without_light(results, route))
        add("field", "imaging field", None, None, basis=GEOMETRIC_MODEL_ID, state=QuantityState.UNKNOWN, reason="NO_ARRIVAL",
            message="no traced ray of this field reaches the image plane: its path ends before it (a beam an aperture truncates is not followed), "
                    "or it reaches another plane")
        return
    searched = radius
    pupil = PUPIL_LAUNCH_DISC if bool(traced.arrived.all()) else PUPIL_APERTURE
    if not stated and pupil == PUPIL_LAUNCH_DISC:
        # no aperture cuts the disc within the search: the system's pupil is not bounded. The field is analysed on the disc the
        # search starts from, exactly as a request that states it, and every number says it stands on that stand-in pupil
        radius = LAUNCH_START_RADII
        stand_in = ValueBasis(kind=ValueKind.ESTIMATE, assumed=(Assumed(input=AssumedInput.UNIFORM_PUPIL, value=LAUNCH_START_RADII, unit="beam_radii"),))
        traced = trace(radius, count)
    elif not stated:
        launched = traced.grid.offsets[traced.arrived]
        fitted = float(np.sqrt((launched * launched).sum(axis=1)).max()) + LAUNCH_FIT_STEPS * traced.grid.step
        if fitted < radius:
            radius = fitted
            traced = trace(radius, count)
    # (the doubled grid, traced only for the convergence evidence)
    check = request.convergence
    finer = trace(radius, 2 * count) if check else traced
    if (traced is not None and traced.problem == PUPIL_RAYS_MISSING) or (finer is not None and finer.problem == PUPIL_RAYS_MISSING):
        add("field", "imaging field", None, None, basis=GEOMETRIC_MODEL_ID, state=QuantityState.OUT_OF_MODEL_SCOPE,
            reason=PUPIL_RAYS_MISSING,
            message="the tracer did not launch the imaging pupil grid for this field (for example, a beam whose waist "
                    "is outside the paraxial Gaussian scope): no pupil rays are available for imaging analysis")
        return
    if traced is None or finer is None or not bool(traced.arrived.any()) or not bool(finer.arrived.any()):
        if not stated and pupil == PUPIL_APERTURE:
            undersampled("fitting or refining the launch grid lost the sampled pupil")
            return
        add("field", "imaging field", None, None, basis=GEOMETRIC_MODEL_ID, state=QuantityState.UNKNOWN, reason="NO_ARRIVAL",
            message="the fitted launch disc leaves no ray on the image plane")
        return
    grids = (traced, finer) if check else (traced,)
    rim_counts = [_launch_rim_arrivals(grid) for grid in grids]
    if not stated and pupil == PUPIL_APERTURE and any(rim_counts):
        undersampled(f"the fitted pupil reaches the launch rim at {radius:g} beam radii")
        return
    levels = [_Level(grid, request, plane) for grid in grids]
    coarse_level, fine_level = levels[0], levels[-1]
    refine = f"launch_grid {count} doubled"

    def evidence(coarse_value: float | None, fine_value: float | None, parameter: str, tolerance: float,
                 relative: bool = True) -> Convergence:
        return _convergence(coarse_value, fine_value, parameter, tolerance, relative) if check else NOT_CHECKED

    def refined(difference: float | None, tolerance: float) -> Convergence:
        if not check:
            return NOT_CHECKED
        if difference is None:
            return Convergence(method=ConvergenceMethod.REFINEMENT, parameter=refine, converged=False)
        return Convergence(method=ConvergenceMethod.REFINEMENT, parameter=refine, difference=_sig(difference), converged=difference <= tolerance)

    arrays[f"{prefix}rays"] = {"launch_radius_beam_radii": _sig(radius), "pupil": pupil, "pupil_search_radii": None if stated else _sig(searched),
                               "launch_grid": [count, 2 * count] if check else [count],
                               "rays_arrived": [lv.count for lv in levels], "launch_rim_arrivals": rim_counts,
                               "rays_without_neighbours": [lv.isolated for lv in levels], "path_id": fine_level.rays.path_id,
                               "crossing_index": fine_level.rays.crossing_index, "reference_point_mm": [_sig(float(c)) for c in fine_level.reference],
                               "image_axis": [_sig(float(c)) for c in fine_level.beam], "tangential_axis": [_sig(float(c)) for c in fine_level.tangential],
                               "reference_sphere_radius_mm": None if fine_level.radius is None else _sig(fine_level.radius)}
    if point_sine is not None:
        arrays[f"{prefix}rays"]["point_pupil_sine"] = point_sine * radius
        del arrays[f"{prefix}rays"]["launch_radius_beam_radii"]
    plane_record = None
    if fine_level.on_plane:
        plane_record = _plane_record(plane, fine_level.beam, fine_level.axis, fine_level.tangential, fine_level.sagittal)
        arrays[f"{prefix}rays"]["plane"] = plane_record
    if any("transfer" in lv.problems for lv in levels):
        arrays[f"{prefix}rays"]["transfer_issues"] = [
            {"launch_grid": size, "reason": lv.problems["transfer"], "coating_surfaces": list(lv.rays.out_of_range_coatings)}
            for size, lv in zip(arrays[f"{prefix}rays"]["launch_grid"], levels, strict=True) if "transfer" in lv.problems
        ]
    # (the source's two polarization components cannot be read as one beam here, at either sampling)
    components = fine_level.rays.problem or coarse_level.rays.problem
    if components is None:
        add("image_space_na", "numerical aperture of the traced image-space cone", None, fine_level.na, basis=GEOMETRIC_MODEL_ID,
            convergence=evidence(coarse_level.na, fine_level.na, refine, RAY_TOLERANCE))
        add("geometric_spot_rms_radius", "RMS radius of the ray spot about its centroid", "um", fine_level.spot_rms * MM_TO_UM, basis=GEOMETRIC_MODEL_ID,
            convergence=evidence(coarse_level.spot_rms * MM_TO_UM, fine_level.spot_rms * MM_TO_UM, refine, RAY_TOLERANCE))
    else:
        for name, label, unit in (("image_space_na", "numerical aperture of the traced image-space cone", None),
                                  ("geometric_spot_rms_radius", "RMS radius of the ray spot about its centroid", "um")):
            add(name, label, unit, None, basis=GEOMETRIC_MODEL_ID, reason=components, message=COMPONENT_MESSAGES[components])

    # the map window and the frequencies
    lam = fine_level.wavelength_mm
    cutoff = 2.0 * fine_level.na / lam
    airy = AIRY_FACTOR * lam / max(fine_level.na, MIN_IMAGE_SINE)
    half = request.psf_half_width_um / MM_TO_UM if request.psf_half_width_um is not None else \
        max(WINDOW_AIRY_RADII * airy / max(fine_level.incidence_cosine, MIN_IMAGE_SINE), WINDOW_SPOT_FACTOR * fine_level.spot_reach)
    samples = request.psf_samples
    # (doubled until the map resolves the cut-off, the last step to the limit rather than stopping short of it)
    while samples / (4.0 * half) < cutoff and samples < request.limits.psf_samples:
        samples = min(2 * samples, request.limits.psf_samples)
    nyquist = samples / (4.0 * half)
    frequencies = np.array(request.frequencies_cyc_per_mm, dtype=np.float64) if request.frequencies_cyc_per_mm is not None else \
        np.linspace(0.0, cutoff, MTF_STEPS + 1)
    # A map coarser than the cut-off's Nyquist pitch folds the transfer above ``2 nyquist - cutoff`` onto lower frequencies,
    # and its samples neither integrate nor interpolate the point spread function.
    # (the field's pupils, for the MTF without a map. With mtf_only and a pupil on every grid no map is made, and no map's sampling
    # limits the frequencies)
    pupils = [lv.pupil() if request.diffraction and not {"transfer", "diffraction"} & lv.problems.keys() else None for lv in levels]
    map_free = request.mtf_only and all(pupil is not None for pupil in pupils)
    undersampled = nyquist < cutoff and not map_free
    resolved = np.ones(frequencies.shape, dtype=bool) if map_free else frequencies <= min(nyquist, 2.0 * nyquist - cutoff)
    results_by_level = [_field_result(lv, request, half, samples, frequencies, cutoff, pupil, with_map=not map_free)
                        for lv, pupil in zip(levels, pupils, strict=True)]
    coarse, fine = results_by_level[0], results_by_level[-1]
    if spectrum is not None:
        if spectrum.frame is None:
            spectrum.frame = ImageFrame(index, fine_level.reference, fine_level.axis, fine_level.tangential, fine_level.sagittal,
                                        fine_level.rays.crossing_index, fine_level.rays.route_surfaces, fine_level.beam, plane_record)
        spectrum.samples[index] = [
            _line_spread(lv, result, request, plane, spectrum.frame, half, samples, prefix[:-1], map_free)
            for lv, result in zip(levels, results_by_level, strict=True)
        ]
        if spectrum.by_flux:
            spectrum.samples[index] = [_with_throughput(spread, lv) for spread, lv in zip(spectrum.samples[index], levels, strict=True)]

    # the wavefront
    if fine_level.opd_waves is not None and coarse_level.opd_waves is not None:
        add("opd_rms_waves", "RMS optical path difference on the reference sphere", "waves", fine["opd_rms"], basis=GEOMETRIC_MODEL_ID,
            convergence=evidence(coarse["opd_rms"], fine["opd_rms"], refine, RAY_TOLERANCE, relative=False))
        add("opd_pv_waves", "peak-to-valley optical path difference on the reference sphere", "waves", fine["opd_pv"], basis=GEOMETRIC_MODEL_ID,
            convergence=evidence(coarse["opd_pv"], fine["opd_pv"], refine, RAY_TOLERANCE, relative=False))
        arrays[f"{prefix}rays"]["reference_sphere"] = "INFINITY"
        # (the same wavefront on the finite sphere through the last surface: null where a ray misses it)
        arrays[f"{prefix}rays"]["last_surface_sphere_radius_mm"] = _sig(fine_level.radius)
        arrays[f"{prefix}rays"]["opd_rms_waves_on_last_surface_sphere"] = None if fine.get("opd_rms_last") is None else _sig(fine["opd_rms_last"])
    else:
        reason = fine_level.problems.get("wavefront", "RAY_OPL_UNDEFINED")
        for name in ("opd_rms_waves", "opd_pv_waves"):
            add(name, name.replace("_", " "), "waves", None, basis=GEOMETRIC_MODEL_ID, reason=reason,
                message=COMPONENT_MESSAGES[reason] if reason in COMPONENT_MESSAGES
                else "the rays' optical paths are not defined here (after an ideal or tabulated thin lens, a Faraday rotator or a grating), or no exit pupil exists")

    # the geometric MTF, in its regime
    rms = fine.get("opd_rms")
    geometric_ok = rms is not None and rms >= GEOMETRIC_MIN_RMS_WAVES
    geometric_check = ValidityCheck(parameter="opd_rms_waves", minimum=GEOMETRIC_MIN_RMS_WAVES, observed=None if rms is None else _sig(rms),
                                    within=None if rms is None else geometric_ok)
    models.append(ModelBasis(model_id=f"{prefix}geometric_mtf", name="geometric MTF of the ray spot", version=IMAGING_ANALYSIS_VERSION,
                             assumptions=("|sum over the rays of p_j exp(-i 2 pi f (r_j - r_c))|, p_j each ray's share of the irradiance on the pupil",), validity=(geometric_check,)))
    arrays[f"{prefix}frequencies_cyc_per_mm"] = [_sig(float(f)) for f in frequencies]
    # (outside the regime the curve is the stated model's number beyond its validity limit: an estimate, with the check)
    outside_regime = None if geometric_ok else ValueBasis(kind=ValueKind.ESTIMATE, validity=(geometric_check,))
    transfer_problem = components or fine_level.problems.get("transfer")
    for index, name in enumerate(("tangential", "sagittal")):
        if transfer_problem is not None:
            add(f"geometric_mtf_{name}", f"geometric MTF, {name}", None, None, basis=f"{prefix}geometric_mtf", reason=transfer_problem,
                message=TRANSFER_MESSAGES[transfer_problem])
            continue
        key = f"{prefix}geometric_mtf_{name}"
        arrays[key] = [_sig(float(v)) for v in fine["geometric_mtf"][index]]
        difference = None
        if "geometric_mtf" in coarse:
            difference = float(np.abs(fine["geometric_mtf"][index] - coarse["geometric_mtf"][index]).max())
        if geometric_ok:
            add(f"geometric_mtf_{name}", f"geometric MTF, {name}", None, None, basis=f"{prefix}geometric_mtf", values_ref=key,
                convergence=refined(difference, MTF_TOLERANCE))
        elif rms is None:
            add(f"geometric_mtf_{name}", f"geometric MTF, {name}", None, None, basis=f"{prefix}geometric_mtf", values_ref=key,
                convergence=refined(difference, MTF_TOLERANCE), reason="GEOMETRIC_REGIME_UNKNOWN", state=QuantityState.UNKNOWN,
                value_basis=outside_regime, depends_on=("opd_rms_waves",),
                message=f"the wavefront error is not determined here ({fine_level.problems.get('wavefront', 'no wavefront')})")
        else:
            add(f"geometric_mtf_{name}", f"geometric MTF, {name}", None, None, basis=f"{prefix}geometric_mtf", values_ref=key,
                convergence=refined(difference, MTF_TOLERANCE), reason="GEOMETRIC_REGIME_NOT_MET", state=QuantityState.OUT_OF_MODEL_SCOPE,
                value_basis=outside_regime, depends_on=("opd_rms_waves",),
                message=f"diffraction sets the MTF here: read mtf_{name}")

    # what leaves the field without a wavefront (and so without a point spread function)
    problem = transfer_problem or fine_level.problems.get("diffraction")
    # the diffraction quantities, in their domain -- when the request asks for them
    if not request.diffraction:
        for name in DIFFRACTION_QUANTITIES:
            quantities.append(Quantity(quantity_id=prefix + name, name=name.replace("_", " "), scope=scope, state=QuantityState.NOT_COMPUTED,
                                       reason=NOT_REQUESTED, message="the request leaves out the diffraction quantities (diffraction false)"))
        return
    checks = [ValidityCheck(parameter="neighbour_phase_step_rad", maximum=MAX_NEIGHBOUR_PHASE_RAD, observed=_sig(fine_level.neighbour_phase),
                            within=fine_level.neighbour_phase <= MAX_NEIGHBOUR_PHASE_RAD)]
    period = fine_level.period
    window = fine.get("window_share")
    if not map_free:  # (without a map no window repeats with the rays' spacing, and none holds the light)
        checks.append(ValidityCheck(parameter="window_half_width_over_ray_period", maximum=ALIAS_SHARE,
                                    observed=_sig(half / period) if math.isfinite(period) else 0.0, within=half <= ALIAS_SHARE * period))
        checks.append(ValidityCheck(parameter="window_light_share", minimum=MIN_WINDOW_SHARE, maximum=1.0 + WINDOW_SHARE_ROUNDOFF,
                                    observed=None if window is None else _sig(window),
                                    within=None if window is None else MIN_WINDOW_SHARE <= window <= 1.0 + WINDOW_SHARE_ROUNDOFF))
    checks.append(ValidityCheck(parameter="image_space_na", maximum=None if fine_level.vector else SCALAR_SINE_LIMIT, observed=_sig(fine_level.na), within=True))
    vector = fine_level.vector
    models.append(ModelBasis(model_id=diffraction_id, name=("vector" if vector else "scalar") + " Debye integral over the traced rays",
                             version=IMAGING_ANALYSIS_VERSION,
                             assumptions=ASSUMPTIONS_DIFFRACTION + ((ASSUMPTION_ON_PLANE,) if fine_level.on_plane else ())
                             + ((ASSUMPTION_MAP_FREE,) if map_free else ()) + (("unpolarized light: two orthogonal pupil polarizations, each carried as by an aplanatic lens, added in irradiance",)
                                                                    if vector else ("scalar field: image-space sine at most the scalar limit",)),
                             validity=tuple(checks)))
    if problem is None and not checks[0].within:
        problem = "PUPIL_UNDERSAMPLED"
    if problem is None and not map_free and not checks[1].within:
        problem = "PUPIL_UNDERSAMPLED"
    # (a map coarser than the cut-off's Nyquist pitch does not resolve the point spread function: its spline, and so the
    # encircled energy, is not the function's. Its sums, the window share and the transfer below 2 nyquist - cutoff, stay
    # exact down to half that rate; a share above 1 says they are not)
    over_one = window is not None and window > 1.0 + WINDOW_SHARE_ROUNDOFF
    sums_exact = 2.0 * nyquist > cutoff and not over_one
    window_problem = problem is None and sums_exact and window is not None and window < MIN_WINDOW_SHARE
    unresolved = not map_free and not resolves_psf(nyquist, cutoff, window)
    sampling_problem = problem is None and not window_problem and unresolved
    pitch_um = 2.0 * half / samples * MM_TO_UM
    sampling_message = "" if not unresolved else (f"the map's pitch {pitch_um:.3g} um does not resolve the point spread function (Nyquist {nyquist:.4g} cycles/mm "
                        f"below the cut-off {cutoff:.4g}, {samples} samples per axis at most): narrow psf_half_width_um" if undersampled else
                        f"the map's samples sum to {window:.4g} of the light, more than all of it: they do not integrate the point "
                        "spread function; narrow psf_half_width_um")
    if problem is not None:
        message = {"RAY_OPL_UNDEFINED": "the rays' optical paths are not defined on this path: no wavefront, no diffraction",
                   "EXIT_PUPIL_UNDEFINED": "the light is collimated at this plane or no surface precedes it: there is no image to diffract into",
                   IMAGE_PLANE_GRAZED: "some of the light crosses the observation plane from its other side or runs along it: it forms no image on it",
                   "RAY_MISSES_REFERENCE": "a ray does not meet the reference sphere",
                   **TRANSFER_MESSAGES,
                   "PUPIL_UNDERSAMPLED": f"the rays sample the pupil too coarsely for this aberration or window (phase step {fine_level.neighbour_phase:.3g} rad): "
                                         "raise launch_grid or narrow psf_half_width_um"}[problem]
        for name in DIFFRACTION_QUANTITIES:
            add(name, name.replace("_", " "), None, None, basis=diffraction_id, reason=problem, message=message)
        arrays[f"{prefix}geometric_reason"] = problem
        return
    kernel = "vector" if vector else "scalar"
    if request.mtf_only:
        quantities.append(Quantity(quantity_id=prefix + "strehl_ratio", name="strehl ratio", scope=scope, state=QuantityState.NOT_COMPUTED,
                                   reason=NOT_REQUESTED, message=MTF_ONLY_MESSAGE))
        # (the map's record only where a map was made for the MTF: a pupil without a smooth map to its rays)
        arrays[f"{prefix}psf"] = {"cutoff_cyc_per_mm": _sig(cutoff), "kernel": kernel, "transfer": fine["transfer"]} if map_free else {
            "window_light_share": [_sig(res["window_share"]) if "window_share" in res else None for res in results_by_level],
            "half_width_um": _sig(half * MM_TO_UM), "samples": samples, "mtf_nyquist_cyc_per_mm": _sig(nyquist), "cutoff_cyc_per_mm": _sig(cutoff),
            "kernel": kernel, "transfer": fine["transfer"]}
    else:
        add("strehl_ratio", "peak of the point spread function over that of the same rays without their phase", None, fine["strehl"], basis=diffraction_id,
            convergence=evidence(coarse.get("strehl"), fine["strehl"], refine, RAY_TOLERANCE))
        arrays[f"{prefix}psf"] = {"window_light_share": [_sig(res["window_share"]) if "window_share" in res else None for res in results_by_level], "half_width_um": _sig(half * MM_TO_UM),
                                  "samples": samples, "peak_um": [_sig(fine["peak_position"][0] * MM_TO_UM), _sig(fine["peak_position"][1] * MM_TO_UM)],
                                  "mtf_nyquist_cyc_per_mm": _sig(nyquist), "cutoff_cyc_per_mm": _sig(cutoff), "kernel": kernel,
                                  "transfer": fine["transfer"]}
    if request.include_psf_map:
        arrays[f"{prefix}psf"]["map_per_um2"] = _list(fine["psf"] / (MM_TO_UM * MM_TO_UM))
        arrays[f"{prefix}psf"]["axis_um"] = [_sig(float(v) * MM_TO_UM) for v in fine["axis"]]
    for name, key in (("mtf", "mtf"), ("diffraction_limited_mtf", "reference_mtf")):
        for index, direction in enumerate(("tangential", "sagittal")):
            array_key = f"{prefix}{name}_{direction}"
            values = fine[key][index]
            arrays[array_key] = [_sig(float(v)) if ok else None for v, ok in zip(values, resolved)]
            difference = None
            if key in coarse:
                difference = float(np.abs(values - coarse[key][index])[resolved].max()) if resolved.any() else 0.0
            if window_problem:
                add(f"{name}_{direction}", f"{name.replace('_', ' ')}, {direction}", None, None, basis=diffraction_id, reason="PSF_WINDOW_TOO_SMALL",
                    message=f"the map holds {window:.3g} of the light: widen psf_half_width_um")
                continue
            if sampling_problem and not sums_exact:
                add(f"{name}_{direction}", f"{name.replace('_', ' ')}, {direction}", None, None, basis=diffraction_id, reason="PSF_UNDERSAMPLED",
                    message=sampling_message)
                continue
            label = f"{name.replace('_', ' ')}, {direction}" + ("" if map_free else " (null beyond the frequencies the map resolves)")
            add(f"{name}_{direction}", label, None, None, basis=diffraction_id, values_ref=array_key, convergence=refined(difference, MTF_TOLERANCE))
    if request.mtf_only:
        for name in ("encircled_radius_50", "encircled_radius_80", "diffraction_limited_encircled_radius_80"):
            quantities.append(Quantity(quantity_id=prefix + name, name=name.replace("_", " "), scope=scope,
                                       state=QuantityState.NOT_COMPUTED, reason=NOT_REQUESTED, message=MTF_ONLY_MESSAGE))
        return
    for fraction in ENCIRCLED_FRACTIONS:
        percent = int(round(fraction * PERCENT))
        values = [res["encircled"]["radii"][fraction] if "encircled" in res else None for res in results_by_level]
        label = f"radius around the peak holding {percent} % of the light"
        if sampling_problem:
            add(f"encircled_radius_{percent}", label, "um", None, basis=diffraction_id, reason="PSF_UNDERSAMPLED", message=sampling_message)
            continue
        if window_problem or values[-1] is None:
            add(f"encircled_radius_{percent}", label, "um", None, basis=diffraction_id, reason="PSF_WINDOW_TOO_SMALL",
                message=f"{percent} % of the light is not within the map's half width")
            continue
        add(f"encircled_radius_{percent}", label, "um", values[-1] * MM_TO_UM, basis=diffraction_id,
            convergence=evidence(None if values[0] is None else values[0] * MM_TO_UM, values[-1] * MM_TO_UM, refine, RAY_TOLERANCE))
    reference = [res["reference_encircled"]["radii"][ENCIRCLED_FRACTIONS[-1]] if "reference_encircled" in res else None
                 for res in results_by_level]
    if unresolved:
        add("diffraction_limited_encircled_radius_80", "diffraction-limited 80 % radius", "um", None, basis=diffraction_id,
            reason="PSF_UNDERSAMPLED", message=sampling_message)
    elif reference[-1] is not None:
        add("diffraction_limited_encircled_radius_80", "radius holding 80 % of the light of the same rays without their phase", "um", reference[-1] * MM_TO_UM,
            basis=diffraction_id, convergence=evidence(None if reference[0] is None else reference[0] * MM_TO_UM, reference[-1] * MM_TO_UM, refine, RAY_TOLERANCE))
    else:
        add("diffraction_limited_encircled_radius_80", "diffraction-limited 80 % radius", "um", None, basis=diffraction_id, reason="PSF_WINDOW_TOO_SMALL",
            message="80 % of the light is not within the map's half width")
    if "encircled" not in fine:
        return
    edges = fine["encircled"]["edges"]
    arrays[f"{prefix}encircled_energy"] = {"radius_um": [_sig(float(r) * MM_TO_UM) for r in edges],
                                          "fraction": [_sig(v) for v in fine["encircled"]["cumulative"]],
                                          "diffraction_limited_fraction": [_sig(v) for v in fine["reference_encircled"]["cumulative"]]}


def _combined_image(spectrum: Spectrum, request: ImagingRequestV1, monitor: str, quantities: list[Quantity], arrays: dict[str, Any]) -> None:
    """The point spread function of the lines together, on one map about the common reference point, and its encircled energy.

    Its Fourier transform is the combined transfer. Each line is summed again on this map, because the lines' own maps differ in centre
    and width."""

    prefix = f"{spectrum.source}#poly."
    scope = QuantityScope(source_id=spectrum.source, observation_id=monitor)
    radii = {fraction: f"encircled_radius_{int(round(fraction * PERCENT))}" for fraction in ENCIRCLED_FRACTIONS}
    labels = {"psf": "polychromatic point spread function",
              **{name: f"radius around the peak holding {fraction * PERCENT:.0f} % of the combined light" for fraction, name in radii.items()}}

    def withheld(names: Any, reason: str, message: str, state: QuantityState = QuantityState.OUT_OF_MODEL_SCOPE) -> None:
        for name in names:
            quantities.append(Quantity(quantity_id=prefix + name, name=labels[name], unit=None if name == "psf" else "um", scope=scope,
                                       basis=prefix + "diffraction", state=state, reason=reason, message=message))

    def stated(name: str, convergence: Convergence, **value: Any) -> None:
        quantities.append(Quantity(quantity_id=prefix + name, name=labels[name], unit=None if name == "psf" else "um", scope=scope,
                                   basis=prefix + "diffraction", state=spectrum.qualified[0], reason=spectrum.qualified[1],
                                   value_basis=spectrum.value_basis, convergence=convergence, **value))

    if spectrum.missing is not None:
        withheld(labels, *spectrum.missing)
        return
    lines = spectrum.lit
    spreads = [spectrum.samples[index][-1] for index in lines]
    shift = max(float(np.abs(spread.displacement_mm).max()) for spread in spreads)
    half = (request.psf_half_width_um / MM_TO_UM if request.psf_half_width_um is not None else max(spread.half_mm for spread in spreads) + shift)
    cutoff = max(spread.evidence["cutoff_cyc_per_mm"] for spread in spreads)
    samples = request.psf_samples
    while samples / (4.0 * half) < cutoff and samples < request.limits.psf_samples:
        samples = min(2 * samples, request.limits.psf_samples)
    pitch = 2.0 * half / samples
    a = (np.arange(samples) - samples // 2) * pitch
    refine = f"launch_grid {request.launch_grid} doubled"

    def at_grid(level: int) -> dict[str, Any] | tuple[str, str]:
        """The map and its encircled energy at one launch grid, or why that grid gives none."""

        shares = spectrum.shares(level)
        parts = []
        for index in lines:
            spread = spectrum.samples[index][level]
            if spread.dc_mm2 == 0.0:
                continue
            assert spread.image is not None and spread.displacement_mm is not None
            parts.append((shares[index], spread.image, spread.displacement_mm))
        reach = max((half + float(np.abs(moved).max())) / image.period_mm for _, image, moved in parts)
        if reach > ALIAS_SHARE:
            return "PUPIL_UNDERSAMPLED", (f"the rays repeat the point image within the common map (its reach is {reach:.3g} of their period, at most "
                                          f"{ALIAS_SHARE:g}): raise launch_grid or narrow psf_half_width_um")
        combined = CombinedImage(parts)
        image = combined.on_grid(a)
        window = float(image.sum()) * pitch * pitch
        if not resolves_psf(samples / (4.0 * half), cutoff, window):
            return "PSF_UNDERSAMPLED", (f"the common map of {samples} samples per axis does not resolve the point spread function: narrow "
                                        "psf_half_width_um")
        row, column = np.unravel_index(int(np.argmax(image)), image.shape)
        pa, pb, _ = _peak(combined.at, float(a[column]), float(a[row]), pitch)
        # (rings that stay on the map: with lateral colour the peak can lie well off the reference point)
        rim = max(half - max(abs(pa), abs(pb)), pitch)
        return {"map": image, "window": window, "peak": (pa, pb),
                "encircled": _encircled(image, a, (pa, pb), rim, max(ENCIRCLED_ANNULI, math.ceil(rim * cutoff)))}

    levels = [at_grid(level) if usable else None for level, usable in enumerate(spectrum.usable)]
    fine = levels[-1]
    if not isinstance(fine, dict):
        assert fine is not None  # (a spectrum without a usable finest grid is missing)
        withheld(labels, *fine)
        return
    coarse = levels[0] if len(levels) > 1 and isinstance(levels[0], dict) else None
    peak = float(fine["map"].max())
    if not request.convergence:
        convergence = NOT_CHECKED
    else:
        difference = None if coarse is None else float(np.abs(fine["map"] - coarse["map"]).max()) / peak
        convergence = Convergence(method=ConvergenceMethod.REFINEMENT, parameter=refine + ", largest change over the peak",
                                  difference=None if difference is None else _sig(difference),
                                  converged=difference is not None and difference <= MTF_TOLERANCE)
    arrays[prefix + "psf"] = {
        "window_light_share": [_sig(level["window"]) if isinstance(level, dict) else None for level in levels], "half_width_um": _sig(half * MM_TO_UM),
        "samples": samples, "peak_um": [_sig(p * MM_TO_UM) for p in fine["peak"]], "axis_um": [_sig(float(v) * MM_TO_UM) for v in a],
        "map_per_um2": _list(fine["map"] / (MM_TO_UM * MM_TO_UM)),
    }
    stated("psf", convergence, values_ref=prefix + "psf")
    encircled = fine["encircled"]
    for fraction, name in radii.items():
        radius = encircled["radii"][fraction]
        if fine["window"] < MIN_WINDOW_SHARE or radius is None:
            withheld((name,), "PSF_WINDOW_TOO_SMALL", f"the common map holds {fine['window']:.3g} of the light, and the circles about its peak that "
                     f"stay on it {encircled['cumulative'][-1]:.3g}: widen psf_half_width_um")
            continue
        before = None if coarse is None else coarse["encircled"]["radii"][fraction]
        stated(name, _convergence(None if before is None else before * MM_TO_UM, radius * MM_TO_UM, refine, RAY_TOLERANCE)
               if request.convergence else NOT_CHECKED, value=_sig(radius * MM_TO_UM))
    arrays[prefix + "encircled_energy"] = {"radius_um": [_sig(float(r) * MM_TO_UM) for r in encircled["edges"]],
                                           "fraction": [_sig(v) for v in encircled["cumulative"]]}


__all__ = ["IMAGING_ANALYSIS", "IMAGING_INVALID", "ImagingError", "imaging", "parse_request"]
