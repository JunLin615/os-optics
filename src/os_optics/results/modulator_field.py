"""The light a placed spatial light modulator returns, from its pixels: the ``MODULATOR_FIELD`` kernel.

This module computes; ``results`` callers wire it to a run (they resolve the device, its pattern, the beams reaching its
active face and an observation plane, and build the analysis document with ``os_optics.analysis.document``). It takes

* the device (``ModulatorModelV1``, its Engine interaction ``contracts.optics.ModulatorInteraction`` or its lowered
  ``scene.model.ModulatorG``: the same grid, response and tilts; ``device_of``),
* the pattern it shows (an array ``[rows][columns]`` of the full pixel array, or one value for every pixel) and what its
  values are (``PHASE_RAD``, ``LEVELS``, ``BINARY``),
* the TEM00 beams on its active face, in the device frame (``IncidentBeam``),
* the request (``contracts.modulator_field.ModulatorFieldRequestV1``) and, for a ``COLLECTION`` output, the observation
  plane in the device frame (``CollectionPlane``),

and returns plain arrays and a dict of JSON-ready scalars (``ModulatorFieldResult``).

Frame and signs: the device conventions (``design_catalog.modulator``, ``optics/modulator.py``). Device +X is u, +Y is v,
+Z the outward normal; light arrives from +Z and leaves toward +Z. Pixel ``(row r, column c)`` is centred at ``x = (c -
(Nx - 1) / 2) pitch_x``, ``y = ((Ny - 1) / 2 - r) pitch_y`` (row 0 at +Y). Time dependence ``exp(-i w t)``, a wave
``exp(+i k d . r)``; a pixel multiplies the reflected field by ``amplitude exp(+i phase)``.

Field model (scalar, Fraunhofer):

1. The region of interest is the smallest rectangle of pixels holding every pixel within ``roi_beam_radii`` beam radii of a
   beam's centre (its footprint on the face, widened by the tilt), clipped to the array; every array reported keeps the
   original pixel indices (``roi``).
2. Each beam's field ``g = sqrt(2 |d_z| / (pi w1 w2)) exp(-(t1^2 / w1^2 + t2^2 / w2^2)) exp(i k (d_x dx + d_y dy + t1^2 /
   (2 R1) + t2^2 / (2 R2)))`` for unit power (``t1``, ``t2``: the in-plane offset along the beam's axes; ``|d_z|``: the
   cosine of incidence, the flux through the face) is integrated over each pixel's active aperture (step 3): apart from the
   incident tilt it is expanded about each pixel centre in the Legendre polynomials orthonormal over the aperture, ``g(x_n
   + u, y_n + v) = sum_m g_m,n P_mx(2 u / a_x) P_my(2 v / a_y)``, each moment ``g_m,n`` the mean of ``g P_mx P_my`` over the
   aperture (``_aperture_moments``: Gauss-Legendre, ``APERTURE_QUADRATURE_NODES`` per axis), to the least total degree, at
   most ``APERTURE_MOMENT_MAX_DEGREE`` (4), whose omitted moments carry at most ``APERTURE_MOMENT_RTOL`` (``1e-10``) of the
   beam's power on the region's apertures. ``a_x a_y sum_m |g_m,n|^2`` is the field's power on the aperture, and each moment
   radiates its own envelope (step 4). The omitted part's far field holds at most that share of the power over all
   directions (Parseval), so a relative power ``s`` moves by at most about ``2 sqrt(1e-10 s)`` through it. Measured against
   an independent quadrature of the apertures (``tests/test_modulator_aperture.py``) the orders of a uniform pattern under a
   beam of 8 pitches agree within ``1e-4`` relative down to shares of ``7e-6`` (the field at the pixel centres, held over
   each pixel, put the first order 16 % high). A curved beam whose wavefront's tilt makes its phase change by more than
   about 0.7 rad across a pixel at its radius (``k a w / |R|`` above about 0.7; ``2.5e-9`` of its power omitted at 1,
   ``1.6e-6`` at 2) is not resolved to that tolerance by degree 4: the scalars name each such beam with its omitted share ``e``
   and the bound ``2 sqrt(e) + e`` on how far it moves a relative power (``validity.aperture_moments_unresolved``,
   ``APERTURE_MOMENTS_UNRESOLVED``, present only then), and above ``APERTURE_MOMENT_MAX_ERROR`` (1e-2) every value but the
   incident power is out of the model's domain (``aperture_moments_in_domain`` false). The incident power on the array
   stays the beam's pixel-sampled power, the field at the pixel centres times the pitch cell. The model's domain stays a beam
   radius along each pixel axis (``_pixel_radii``) of at least ``BEAM_RADIUS_MIN_PITCHES`` (4) pitches; degree 4 resolves a
   flat beam to the tolerance down to about 2.5. Below,
   every value but the incident power is out of the model's domain (``validity.beam_resolved`` false,
   ``BEAM_BELOW_PIXEL_SCALE``): the field varies within a pixel. A beam narrower than ``BEAM_SAMPLES_PER_RADIUS`` centre
   samples per radius (2 pitches) has its irradiance integrated over each pixel instead (each pixel's amplitude the root of
   its mean irradiance, its phase the centre's, its only moment), so its power on the array is its integral over the
   pixels, never above the beam's power.
3. The active aperture of a pixel is the centred rectangle ``a = pitch sqrt(fill_factor)`` per axis (the contract's
   rectangle of the pixel's aspect ratio); light on the gaps is not delivered.
4. ``LCOS_PHASE``: the field across the beam is split as the trace splits it (``optics.modulator.modulated_basis``):
   along ``a_t``, the direction across the beam nearest the modulated axis (``modulated_polarization_angle_deg`` from +X
   toward +Y), and ``b_t = d x a_t``. The beam's ``jones`` gives the field's x and y; its z follows, ``-(d_x E_x + d_y
   E_y) / d_z``. The ``a_t`` component is multiplied by ``amplitude exp(i phase)`` of each pixel (a ``LEVELS`` pattern
   through the phase response at the light's wavelength); the ``b_t`` component is reflected unmodulated. The two are
   mutually incoherent in the maps (they are orthogonal polarizations); an unpolarized beam puts half its power in each.
   A beam whose polarization is not known (``polarization_known`` false: in a run, light the trace follows with its power
   bounded and no field, or with an open relative phase) is taken as an equal split for the maps, which are then an
   estimate, and every summed relative power states its bounds over every polarization (``*_bounds``, reason
   ``POLARIZATION_UNKNOWN``): its two components add in irradiance, so the value lies between the beam all along ``a_t``
   and all along ``b_t``, ``value +/- sum |P_a - P_b| / 2`` over such beams. A table response that states each level's
   reflection matrix ``M`` (``optics.modulator.level_jones``) maps every pixel's ``(a_t, b_t)`` field by its level's ``M``
   instead (``_matrix_fields``): a stated polarization leaves as the coherent ``field_a`` / ``field_b`` outputs, an
   unpolarized beam as the incoherent halves from each incident polarization (``field_ab`` / ``field_ba`` too where ``M``
   couples them), and a beam of unknown polarization is bounded by the least and the most over every polarization of the
   share a stated one would put there, each output with its own normalization ``kappa_o(J)`` as a stated polarization takes
   it (``_Spread``, ``_polarization_extremes``). Each pixel's aperture radiates about the specular direction, each aperture
   moment ``m`` its own envelope: ``E_m(alpha, beta) = (a_x a_y / lambda) e_mx(a_x (alpha - alpha_0) / lambda)
   e_my(a_y (beta - beta_0) / lambda)``, ``e_m(z)`` the mean over the aperture of ``P_m exp(-i pi z xi)``, ``(-i)^m sqrt(2 m + 1)
   j_m(pi z)`` (``_envelope``; ``j_m`` the spherical Bessel function): ``sinc(z)`` for the zeroth, the field's mean over
   the aperture.
5. ``DMD_BINARY_TILT``: a mirror in state ``s`` (1: on, 0: off) radiates its aperture's pattern about the direction the
   tilted mirror reflects the beam into (``reflect(d, n_s)``, ``n_s`` from ``optics.modulator.dmd_normals``):
   ``E_s,m(alpha, beta) = (a_x a_y / lambda) e_mx(a_x (alpha - alpha_s) / lambda) e_my(a_y (beta - beta_s) / lambda)`` from
   each aperture moment (step 4); the two states add coherently, each with its flux-conserving amplitude factor (power
   normalization): ``F = c_on sum_m E_on,m AF_on,m + c_off sum_m E_off,m AF_off,m``.
6. The array factor ``AF_s,m(alpha, beta) = sum_n c_n,m exp(-i k ((alpha - alpha_0) x_n + (beta - beta_0) y_n))`` of each
   field's moment ``m`` over the region's pixels is a matrix Fourier transform onto the requested grid: two matrix
   products, ``E_beta C E_alpha^T``, any grid, no transform-size limit.
7. ``LCOS_PHASE`` with a pattern's sub-pixel field at the light's wavelength (``optics.modulator.SubpixelFieldG``: ``(s_x,
   s_y)`` samples per pixel, ``_Sub``): the samples take the pixels' place. They tile each pixel's active aperture in equal
   parts ``a / s`` wide, centred at ``x_c + ((j + 1/2) / s_x - 1/2) a_x``, ``y_r + (1/2 - (i + 1/2) / s_y) a_y``; each beam is
   integrated over each sample's aperture (step 2 on a lattice of ``pitch / s``, its moments over the aperture ``a / s``,
   each sample lit over that share of the pitch cell), each sample's field is its a-a element times the ``a_t`` component
   (the ``b_t`` component unmodulated) or its
   matrix times ``(a_t, b_t)`` as in step 4, and it radiates its own aperture's envelope from its own position, one
   matrix Fourier transform over the sample positions per moment. The normalization's propagating integral takes each
   moment of each sample of a pixel as a state on the pixel lattice (``_subpixel_propagating_total``). A field equal on
   every sample of a pixel is the per-pixel model's: the samples' envelopes sum to the pixel's, ``sum_j (a / s) sinc(a alpha
   / (s lambda)) exp(-i k alpha dx_j) = a sinc(a alpha / lambda)``, and the samples' moments hold the same field over the
   aperture, so both give the aperture's integral of the beam to the moments' tolerance. The domain (step 2) stays four
   pixel pitches.

Power normalization. ``relative`` values are fractions of the power incident on the pixel array (the region's pixel-sampled
power of each beam). The density over direction cosines is the obliquity-weighted scalar Fraunhofer density
``gamma |F|^2`` (``gamma = sqrt(1 - alpha^2 - beta^2)``, zero for evanescent directions), each independent field (an LCOS
component; a DMD's two states together) scaled so that its total over all propagating directions equals its total power
on the active apertures (``Parseval: sum_n sum_m |c_n,m|^2 a_x a_y`` over its aperture moments, step 2)::

    rho(alpha, beta) = sum_fields kappa gamma |F|^2 / P_array,   kappa = sum_n,m |c_n,m|^2 a_x a_y / integral_{alpha^2+beta^2<1} gamma |F|^2

A DMD field's two states conserve their flux each: a tilted mirror sends out the power it receives, while a wave leaving at
``gamma_s`` (the cosine of state ``s``'s reflected direction about the device normal) carries ``gamma_s`` times its field's power
through the face, so one ``kappa`` for both would weight the off cluster by ``gamma_off / gamma_on`` (cos 48 deg for +/-12 deg
mirrors lit at 24 deg) and give the difference to the on cluster. Each state takes the amplitude factor ``c_s``, ``c_s^2``
proportional to ``P_s / T_ss`` (``P_s = sum_{n in s} sum_m |c_n,m|^2 a_x a_y`` its power on its active apertures, ``T_ss`` its
own propagating integral, its moments together; to first order ``sqrt(gamma_in / gamma_s)``, the tilted facet's flux correction), so that each state alone
carries ``P_s`` over the propagating directions; ``kappa`` then brings the coherent sum, the states' interference included, to
the field's power. The factors are relative to the smallest (that state keeps 1 exactly), so a field of one state (a uniform
pattern, an LCOS component) is computed exactly as without them; the summary reports them (``beams[].state_scale``).

so the relative power over all propagating directions is the delivered fraction: ``fill_factor`` for a DMD,
``fill_factor (|J_a|^2 <amplitude^2> + |J_b|^2)`` for an LCOS (``<amplitude^2>`` weighted by each pixel's mean incident
irradiance over its aperture). No power
is lost to evanescent waves or to the obliquity factor. The propagating integral uses the pixel lattice's periodicity:
``|AF|^2`` is a trigonometric polynomial whose lags are the pixel offsets, so the integral is ``G_x G_y sum_lags R_lag
w_lag`` with ``R`` the autocorrelation of the pixel field (a zero-padded FFT) and ``w`` the Fourier coefficients of the
obliquity-weighted envelope summed over all lattice replicas (``G = lambda / pitch``), one pair of envelopes for each pair of
states (a DMD's mirror states and the fields' aperture moments: ``T_ji`` is ``conj(T_ij)``). ``w`` is taken from 64 to 1024 samples
per lattice period and axis (``_zone_samples``: 512 at a pitch of 2 wavelengths, 128 at 16), and every lag that both the field
and the samples have enters. Each correlation is taken at those lags alone (``_propagating_terms``: a
transform of the region's pixels plus the largest lag per axis, not twice the pixels), and the pairs of one real envelope
product share one transform. The aperture moments make many pairs (up to 120 at degree 4), most of them small: a pair whose
``sqrt(P_i P_j)`` is a small share of the field's power takes its weights at fewer samples (``_pair_zone``: halved while four
times that share stays within ``NORMALIZATION_PAIR_ZONE_RTOL``, 1e-2), and the change between its own sample counts enters the
estimate. Over all directions the states are orthogonal, so ``T_ij = -D_ij`` with ``D`` the positive integral of ``(1 - gamma)
|...|^2`` (``gamma`` zero outside the propagating directions) and ``|T_ij| <= sqrt(D_ii D_jj)``: the pairs of the smallest such
bounds are left out while their bounds sum to at most ``NORMALIZATION_PAIR_RTOL`` (``1e-6``) of the integral, those within one
mirror state to at most that share of the state's own integral (which alone sets its scale), and the estimate
takes their sum in (not through stated reflection matrices, whose bounds over the polarizations take every pair, ``_ratio``). The transforms held at once stay within ``SPECTRA_BYTES`` (128 MB; past it some are taken again) and the
weights computed at once within ``WEIGHT_GROUP_SAMPLES``. With as many
samples as twice the field's pixels that is the mean of ``|AF|^2`` times the envelope, never negative. What is left is the horizon's share: the obliquity ends there as a square root, whose lags fall slowly. Against
an independent quadrature of the hemisphere the integral is within 4e-4 (relative) for a blaze or a checkerboard that sends its
light to the horizon and within 1e-6 where the light stays off it. The change between sample counts estimates the error
(``_estimate``), relative to the integral itself: a field that is nearly evanescent (a checkerboard below ``lambda / sqrt 2``
pitch) has a small integral, all of it at the horizon. The scalars name each normalization that is not resolved
(``validity.normalization_unresolved``, ``NORMALIZATION_UNRESOLVED``, present only then): a field whose estimate is above
``NORMALIZATION_RTOL`` (1 %) or whose integral is at or below ``NORMALIZATION_ROUNDING`` of its power, and an output of a beam of
unknown polarization through a coupling matrix whose forms or null field are such (``_Ratio``, ``_null_record``). The values are
not changed. An integrated output outside the delivered power fails a check of its own (``OUTPUT_POWER_OUTSIDE_BUDGET``).
Several beams add in irradiance, weighted by their power on the array.

``absolute`` values are the relative values times the incident power on the array times the reflectance: ``KNOWN`` when
every beam's power and the reflectance are stated, else an upper bound with the reason ``REFLECTANCE_NOT_STATED`` (the
reflectance taken as 1) and / or ``INCIDENT_POWER_UNKNOWN`` (a beam's power bound used), else unavailable
(``INCIDENT_POWER_UNKNOWN``). The scalars ``normalization`` state which.

Outputs (``contracts/modulator_field.py``): ``FOURIER_LENS`` irradiance ``rho / f^2`` (1/mm^2 relative) on ``u = f (alpha -
alpha_0)``, ``v = f (beta - beta_0)`` with ``(alpha_0, beta_0)`` the reference beam's specular direction (the strongest
beam's); ``DIRECTIONS`` the density ``rho`` and the bin powers ``rho d_alpha d_beta``; ``ORDERS`` the bin powers summed per
order cell (``|alpha - alpha_p| <= lambda / (2 P_x pitch_x)``, likewise along beta), sampled at ``max(MIN_SAMPLES_PER_ORDER,
ceil(N / P))`` points per cell (``N`` the region's pixels along that axis: one lattice period holds ``N`` samples, which
sums its trigonometric polynomial exactly), and at 256 per lattice period where ``N`` is less and the table small
(``ORDER_PERIOD_SAMPLES``: the obliquity's end at the horizon); a table of more bins than one evaluation holds
(``MAX_GRID_POINTS``: a period of one pixel under a wide beam) is taken one lattice period at a time, each beam's array factors
on the first period alone, which repeat over the others up to a phase its fields share (``_order_cells``), the same bins and
sums, up to ``ORDER_TABLE_MAX_POINTS`` bins; ``COLLECTION`` the bin powers whose ray from the beam's hit point lands inside
the plane's aperture (bins of ``lambda / (N pitch)``, finer where the aperture's directions span fewer than
``COLLECTION_MIN_BINS_ACROSS`` of them; ``step`` per beam), valid in the far field only (below); ``DEVICE_PLANE`` the reflected relative field at the pixel centres
(its aperture moments' values there), normalized as the far field is: ``sum |E|^2 a_x a_y`` is the delivered relative power to
within the field's change over a pixel, the midpoint rule's error of that integral (LCOS ``field_a`` / ``field_b`` along ``a_t`` /
``b_t``; ``field_x`` / ``field_y`` the x and y of the field, its z following as for ``jones``, where every beam states its
polarization; with a sub-pixel field, at the samples, ``[sample rows][sample columns]`` at ``x_mm`` / ``y_mm``, with
``a / s`` in that sum and the samples' elements ``subpixel_aa`` .. ``subpixel_bb``). Maps are ``[rows][columns]`` with rows along v
(beta) ascending and columns along u (alpha) ascending. Complex fields carry ``sqrt`` of their share of ``rho`` (the
focal field also the lens factor ``-i / f``), one per beam (axis 0) and per field (LCOS ``field_a`` / ``field_b``, DMD
``field``).

Validity: scalar diffraction of a thin pixelated plane (no fringing between pixels, no pixel crosstalk, no
polarization change apart from the LCOS projection), each beam at least ``BEAM_RADIUS_MIN_PITCHES`` pitches across
(``BEAM_BELOW_PIXEL_SCALE``, step 2). ``FOURIER_LENS`` is paraxial about the reference direction: its marginal sine (the
region's half diagonal over f plus the grid's largest sine) above ``SCALAR_SINE_LIMIT`` puts the maps out of the model's
domain (``NA_ABOVE_SCALAR_LIMIT``). ``COLLECTION`` projects each direction straight from the beam's hit point, the far field
of the light leaving the device: on a plane in a beam's near field the light has still to spread into its directions
(``_far_field``). Each outgoing beam is a Gaussian beam of the incident ``q = z + i z_R`` scaled by the footprint's stretch
``m^2 = (gamma_out / gamma_in)^2``; at a distance ``L`` the projection gives it the squared radius ``w0^2 (L / z_R)^2``,
the propagation ``w0^2 (1 + ((z + L) / z_R)^2)``. Over the plane's box of distances and outgoing cosines the ratio of the two
and the most two Gaussians of those widths can differ over any area (their total variation distance, per axis, summed)
bound the projection's error, a fraction of the delivered light (``collection.far_field.error_bound``); above
``COLLECTION_FAR_FIELD_MAX_ERROR`` (1 %) the collected values are out of the model's domain (``COLLECTION_NOT_FAR_FIELD``). For
a beam whose waist lies on the device at normal incidence that is a plane nearer than ``COLLECTION_FAR_FIELD_RAYLEIGH_RANGES``
(6.92) Rayleigh ranges; a beam converging or diverging on the device needs more (its waist's distance enters to first order).
Measured against Gaussian propagation (waist on, before or past the device, disks centred or off the spot) the projection
stays within its bound (+1.5e-3, its bins' quadrature) and within 0.6 % wherever it states the far field. The orders are taken
as separate beams (the plane far enough for them not to overlap).
"""

from __future__ import annotations

import math
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy import fft as sfft
from scipy.special import spherical_jn

from .._vendor.shared_contracts.design_catalog.modulator import JONES_PASSIVITY_TOL, LinearPhaseResponseV1, ModulatorModelV1
from ..contracts.modulator_field import (
    CollectionOutputV1,
    DevicePlaneOutputV1,
    DirectionsOutputV1,
    FourierLensOutputV1,
    ModulatorFieldRequestV1,
    OrdersOutputV1,
)
from ..contracts.optics import ModulatorInteraction, ModulatorLinearResponse
from ..manifest.canonical import hash_exact
from ..optics import apertures
from ..optics.modulator import (
    JONES_FIELDS,
    JonesLevels,
    ModulatorResponseG,
    PixelRoi,
    SubpixelFieldG,
    crop,
    dmd_normals,
    illuminated_roi,
    in_plane_axis,
    levels_problem,
    modulated_basis,
    pattern_jones,
    pattern_phases,
    pixel_centers,
    response_at,
    subpixel_at,
    subpixel_jones,
    subpixel_offsets,
    subpixel_problem,
)
from ..scene.model import ApertureG, ModulatorG
from ..units import NM_TO_MM
from .pupil_field import NA_ABOVE_SCALAR_LIMIT, SCALAR_SINE_LIMIT, WAVELENGTH_TOLERANCE_NM

Array = NDArray[np.float64]
CArray = NDArray[np.complex128]

MODULATOR_FIELD_ANALYSIS = "MODULATOR_FIELD"
MODULATOR_FIELD_ANALYSIS_VERSION = "1.0"
#: The ``ModelBasis.model_id`` of the analysis.
MODEL_ID = "scalar_fraunhofer_pixelated_modulator"
MODEL_NAME = "Scalar Fraunhofer diffraction of a pixelated modulator lit by TEM00 beams"
ASSUMPTIONS = (
    "scalar diffraction of a thin pixelated plane: no fringing fields, pixel crosstalk or polarization change besides the LCOS projection",
    "each pixel's active aperture is the centred rectangle pitch * sqrt(fill_factor) per axis; light on the gaps is not delivered",
    "the incident field is integrated over each pixel's active aperture, by its Legendre moments to 1e-10 of its power (a beam radius of at least four pitches)",
    "a micromirror radiates its aperture's pattern about the direction its tilted face reflects the beam into",
    "obliquity-weighted density gamma |F|^2, each field's propagating total equal to its power on the active apertures",
    "each micromirror state sends into the propagating directions the power its mirrors receive (flux conserved per state)",
    "beams add in irradiance; an LCOS's modulated and orthogonal components add in irradiance",
)
#: What a field stated finer than one pixel puts in place of ``ASSUMPTIONS``' first and third (``_assumptions``).
SUBPIXEL_ASSUMPTIONS = (
    "scalar diffraction of a thin plane whose reflected field the pattern's sub-pixel field states at s_x x s_y samples per pixel: "
    "the fringing and crosstalk it states enter, structure finer than a sample does not",
    "the incident field is integrated over each sample's aperture, by its Legendre moments to 1e-10 of its power (a beam radius of at least four pitches)",
)
#: The assumption a response that states its reflection matrix adds (``ASSUMPTIONS``' first holds for the rest).
JONES_ASSUMPTION = ("each pixel maps the incident (a, b) field by its level's stated reflection matrix, relative to an ideal mirror: "
                    "the polarization change is the stated one, the same at every angle the light meets the device")

# refusal codes (ModulatorFieldError.code)
MODULATOR_FIELD_INVALID = "MODULATOR_FIELD_INVALID"
WAVELENGTH_REQUIRED = "MODULATOR_FIELD_WAVELENGTH_REQUIRED"
NO_BEAMS = "MODULATOR_FIELD_NO_BEAMS"
NO_LIGHT_ON_ARRAY = "MODULATOR_FIELD_NO_LIGHT_ON_ARRAY"
BEAM_INVALID = "MODULATOR_FIELD_BEAM_INVALID"
BEAM_POWER_UNKNOWN = "MODULATOR_FIELD_BEAM_POWER_UNKNOWN"
RESPONSE_MISSING = "MODULATOR_FIELD_RESPONSE_MISSING"
PATTERN_INVALID = "MODULATOR_FIELD_PATTERN_INVALID"
PATTERN_CONTENT_UNSUPPORTED = "MODULATOR_FIELD_PATTERN_CONTENT_UNSUPPORTED"
GRID_TOO_LARGE = "MODULATOR_FIELD_GRID_TOO_LARGE"
COLLECTION_REQUIRED = "MODULATOR_FIELD_COLLECTION_REQUIRED"
COLLECTION_INVALID = "MODULATOR_FIELD_COLLECTION_INVALID"
# reasons of an absolute value that is a bound or unavailable
REFLECTANCE_NOT_STATED = "REFLECTANCE_NOT_STATED"
INCIDENT_POWER_UNKNOWN = "INCIDENT_POWER_UNKNOWN"
# reason of an LCOS value bounded over every polarization (a beam's polarization not known)
POLARIZATION_UNKNOWN = "POLARIZATION_UNKNOWN"
# reason of values outside the model's domain: a beam narrower than BEAM_RADIUS_MIN_PITCHES pixels
BEAM_BELOW_PIXEL_SCALE = "BEAM_BELOW_PIXEL_SCALE"
# reason of collected values outside the model's domain: the plane lies in the near field of a beam (_far_field_error)
COLLECTION_NOT_FAR_FIELD = "COLLECTION_NOT_FAR_FIELD"
# reason of values that rest on a normalization the propagating integral's quadrature does not resolve
# (``validity.normalization_unresolved``, present only then): a field whose propagating integral is at or below
# ``NORMALIZATION_ROUNDING`` of its power (FIELD_NOT_PROPAGATING) or whose error estimate is above ``NORMALIZATION_RTOL`` of the
# integral (QUADRATURE_NOT_CONVERGED), or an output of a beam of unknown polarization through a coupling matrix whose null field's
# is (NULL_FIELD_NOT_PROPAGATING) or whose forms' error is (QUADRATURE_NOT_CONVERGED). Each record's ``intervals_hold`` says
# whether the intervals still enclose the physical values. The independent output budget check also covers the other integrals.
NORMALIZATION_UNRESOLVED = "MODULATOR_NORMALIZATION_UNRESOLVED"
#: A propagating integral at or below this fraction of its field's power on the apertures is not resolved: a sum of terms of
#: that field's size, it is then zero to rounding or below it (``NORMALIZATION_UNRESOLVED``).
NORMALIZATION_ROUNDING = 512.0 * float(np.finfo(np.float64).eps)
#: Check the integrated output of a matrix or sampled field against the delivered power. The 0.2% allowance
#: matches the largest discrepancy in the reference hemisphere tests. It is a diagnostic, not an error bound.
OUTPUT_POWER_RTOL = 2e-3
OUTPUT_POWER_OUTSIDE_BUDGET = "OUTPUT_POWER_OUTSIDE_BUDGET"
#: The most a propagating integral's error estimate (``_estimate``) may be, relative to the integral, for the normalization to
#: count as resolved: the size the model allows its other approximations (``BEAM_RADIUS_MIN_PITCHES``,
#: ``COLLECTION_FAR_FIELD_MAX_ERROR``).
NORMALIZATION_RTOL = 1e-2
FIELD_NOT_PROPAGATING = "FIELD_NOT_PROPAGATING"
NULL_FIELD_NOT_PROPAGATING = "NULL_FIELD_NOT_PROPAGATING"
QUADRATURE_NOT_CONVERGED = "QUADRATURE_NOT_CONVERGED"
# states of the absolute values and of the beam weights
KNOWN = "KNOWN"
BOUNDED = "BOUNDED"
UNAVAILABLE = "UNAVAILABLE"
STATED = "STATED"
UPPER_BOUNDS = "UPPER_BOUNDS"

LCOS = "lcos_phase"
DMD = "dmd_binary_tilt"
CONTENTS = {LCOS: ("phase_rad", "levels"), DMD: ("binary",)}

#: The least and the most samples per lattice period, along each axis, of the obliquity-weighted envelope whose Fourier
#: coefficients give the propagating integral (powers of two, ``_zone_samples``). The horizon, where the obliquity falls to zero
#: as a square root, gives the envelope lags of every order, falling slowly: the more samples, the more lags enter and the less
#: they alias.
NORMALIZATION_ZONE_SAMPLES_MIN = 64
NORMALIZATION_ZONE_SAMPLES_MAX = 1024
#: The envelope evaluations one propagating integral's weights may take above ``NORMALIZATION_ZONE_SAMPLES_MIN`` samples. A pitch
#: of 2 wavelengths gets 512 samples, one of 16 wavelengths 128: there the horizon holds a small part of the light.
NORMALIZATION_ZONE_BUDGET = 1 << 24
#: A beam's radius along each pixel axis (its amplitude's 1/e half width there) is at least this many pitches, else its
#: values are out of the model's domain (``BEAM_BELOW_PIXEL_SCALE``; module docstring, step 2: the aperture moments resolve
#: a flat beam to their tolerance down to about 2.5 pitches).
BEAM_RADIUS_MIN_PITCHES = 4.0
#: The fewest samples per beam radius along each pixel axis of a beam's irradiance integrated over each pixel; a beam
#: coarser than this on the pixel centres is integrated over its aperture (``_aperture_moments``).
BEAM_SAMPLES_PER_RADIUS = 2.0
#: A resolved beam's field over each pixel's active aperture is expanded in Legendre polynomials orthonormal over the aperture
#: (its aperture moments, module docstring, step 2), up to the least total degree whose omitted moments carry at most this
#: share of its power on the region's apertures, and at most ``APERTURE_MOMENT_MAX_DEGREE``.
APERTURE_MOMENT_RTOL = 1e-10
APERTURE_MOMENT_MAX_DEGREE = 4
# reason of a beam whose aperture moments stop at APERTURE_MOMENT_MAX_DEGREE with more than APERTURE_MOMENT_RTOL of its power
# omitted (``validity.aperture_moments_unresolved``, present only then): a strongly curved beam (module docstring, step 2)
APERTURE_MOMENTS_UNRESOLVED = "MODULATOR_APERTURE_MOMENTS_UNRESOLVED"
#: The most the omitted aperture moments may move a relative power, ``2 sqrt(omitted share) + omitted share`` (Parseval, for a
#: share of at most 1), for the values to be in the model's domain (``APERTURE_MOMENTS_UNRESOLVED``): the size the model allows
#: its other approximations (``NORMALIZATION_RTOL``, ``COLLECTION_FAR_FIELD_MAX_ERROR``). Above it every value but the incident
#: power is out of the model's domain; at or below it the values stand and the validity check states the miss.
APERTURE_MOMENT_MAX_ERROR = 1e-2
#: The Gauss-Legendre nodes per aperture axis that the moments and the aperture irradiance are integrated with.
APERTURE_QUADRATURE_NODES = APERTURE_MOMENT_MAX_DEGREE + 3
#: A beam whose direction runs within this of the modulated axis has no modulated field direction (grazing incidence).
BASIS_ZERO_TOLERANCE = 1e-12
#: The most values of the obliquity taken at once (``_lattice_weights``: in strips of alpha samples, for memory).
WEIGHT_CHUNK_SAMPLES = 1 << 22
#: The fewest samples per order cell of an order table.
MIN_SAMPLES_PER_ORDER = 4
#: The fewest samples per lattice period and axis of an order table of at most ``ORDER_FINE_POINTS`` directions. As many samples
#: as the region has pixels sum ``|AF|^2`` exactly, but not its product with the obliquity, which ends at the horizon as a
#: square root: a small region's orders there need more.
ORDER_PERIOD_SAMPLES = 256
ORDER_FINE_POINTS = 1 << 20
#: The most points one evaluation computes (a collection grid, a narrow beam's samples, one part of an order table).
MAX_GRID_POINTS = 4194304
#: The most direction bins of an order table. A table of more than ``MAX_GRID_POINTS`` is taken one lattice period at a time
#: (``_order_cells``): each beam's array factors once, on the first period, every other period as a shift of it.
ORDER_TABLE_MAX_POINTS = 1 << 28
#: Points per side of the bounding box of an aperture traced to directions (the box of a projected aperture).
COLLECTION_EDGE_POINTS = 64
#: Bins added on each side of a collection grid beyond the aperture's directions.
COLLECTION_MARGIN_BINS = 2
#: The fewest bins a collection grid puts across the directions of the plane's active area along each axis: its bins are
#: ``lambda / (N pitch)`` (the region's resolution) or finer, so that an area whose directions span only a few of those bins
#: is not counted in whole bins (at 64 bins across, a disk on a Gaussian beam is summed within 1e-3 of its integral).
COLLECTION_MIN_BINS_ACROSS = 64
#: The most a ``COLLECTION``'s far-field projection may be off, as a fraction of the light the device delivers, for the
#: collected power to be in the model's domain (``_far_field_error``): above it the collected values are out of the model's
#: domain (``COLLECTION_NOT_FAR_FIELD``). For a beam whose waist lies on the device at normal incidence this is a plane at
#: least ``COLLECTION_FAR_FIELD_RAYLEIGH_RANGES`` Rayleigh ranges away.
COLLECTION_FAR_FIELD_MAX_ERROR = 0.01
#: The distance, in Rayleigh ranges of a beam whose waist lies on the device at normal incidence, at which the far-field
#: error bound reaches ``COLLECTION_FAR_FIELD_MAX_ERROR`` (documentation: the check itself uses each beam's own state).
COLLECTION_FAR_FIELD_RAYLEIGH_RANGES = 6.92
#: A beam's axis_x is perpendicular to its direction within this cosine; its direction is a unit vector within this.
AXIS_TOLERANCE = 1e-6
#: The analysis's beams are mutually incoherent: the field of each is reported on its own.
COMPOSITION = "INCOHERENT"


class ModulatorFieldError(Exception):
    """A request that is not valid, or a device, pattern or illumination no field can be built from: no analysis is made."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class IncidentBeam:
    """A TEM00 beam on the modulator's active face, in the device frame: the chief ray meets the face (``z = 0``) at
    ``position_mm`` ``(x, y)`` travelling along the unit ``direction`` (its z component negative: the light arrives from
    +Z); ``radius_mm`` are the 1/e^2 intensity radii along the transverse unit ``axis_x`` and ``direction x axis_x``, and
    ``curvature_radius_mm`` their wavefront radii (positive diverging; ``None``: flat). ``jones``: the x and y components of
    the field across the beam in the device frame (its z component follows, the field being transverse to ``direction``;
    ``None``: unpolarized light, an equal incoherent mix of any two orthogonal states). ``polarization_known`` false: the
    beam's polarization is not known (``jones`` is not read): the LCOS split, and every value resting on it, is bounded over
    every polarization. ``power_w`` the beam's power when known, else ``power_upper_w`` a bound when one is known.
    ``wavelength_nm``: vacuum wavelength."""

    position_mm: tuple[float, float]
    direction: tuple[float, float, float]
    radius_mm: tuple[float, float]
    axis_x: tuple[float, float, float]
    wavelength_nm: float
    curvature_radius_mm: tuple[float | None, float | None] = (None, None)
    jones: tuple[complex, complex] | None = None
    power_w: float | None = None
    power_upper_w: float | None = None
    label: str = ""
    polarization_known: bool = True

    @classmethod
    def from_q(cls, *, position_mm: tuple[float, float], direction: tuple[float, float, float], axis_x: tuple[float, float, float],
               q_mm: tuple[complex, complex], wavelength_nm: float, **rest: Any) -> IncidentBeam:
        """A beam from its complex beam parameters ``q = z + i z_R`` (mm, in air, ``M^2 = 1``) along ``axis_x`` and the
        second axis: ``1 / q = 1 / R - i lambda / (pi w^2)``."""

        lam = wavelength_nm * NM_TO_MM
        radii, curvatures = [], []
        for q in q_mm:
            modulus2 = q.real * q.real + q.imag * q.imag
            radii.append(math.sqrt(lam * modulus2 / (math.pi * q.imag)))
            curvatures.append(None if q.real == 0.0 else modulus2 / q.real)
        return cls(position_mm=position_mm, direction=direction, radius_mm=(radii[0], radii[1]), axis_x=axis_x,
                   wavelength_nm=wavelength_nm, curvature_radius_mm=(curvatures[0], curvatures[1]), **rest)


@dataclass(frozen=True)
class CollectionPlane:
    """An observation plane in the device frame: its origin, unit normal and unit ``u_axis`` (its v axis is ``normal x
    u_axis``) and its active ``aperture`` in its ``(u, v)`` coordinates (bounded)."""

    origin_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    u_axis: tuple[float, float, float]
    aperture: ApertureG


@dataclass(frozen=True)
class ModulatorFieldResult:
    """``scalars``: JSON-ready values (numbers, strings, lists, dicts); ``arrays``: named NumPy arrays (complex fields
    complex)."""

    scalars: dict[str, Any]
    arrays: dict[str, NDArray[Any]]


@dataclass(frozen=True)
class _Device:
    mechanism: str
    pixel_count: tuple[int, int]
    pitch_mm: tuple[float, float]
    fill_factor: float
    reflectance: float | None
    responses: tuple[ModulatorResponseG, ...] = ()
    modulated_angle_deg: float | None = None
    on_tilt_deg: float | None = None
    off_tilt_deg: float | None = None
    tilt_axis_angle_deg: float | None = None
    #: the normalization weights of this device's lattice under one light, which the fields of a beam share
    weights: _Weights = field(default_factory=lambda: _Weights(), compare=False, repr=False)


class _Weights:
    """The normalization weights of the latest light (``_lattice_weights``, ``_subpixel_weights``): every field of a beam is
    integrated with the same ones, so each is computed once. Another light's take their place. The latest weights of any
    device are also kept across analyses (``_SharedWeights``): a pattern or polarization changed under the same light reuses
    them."""

    def __init__(self) -> None:
        self._light: tuple[Any, ...] = ()
        self._held: dict[tuple[Any, ...], Any] = {}

    def of(self, compute: Callable[..., Any], light: tuple[Any, ...], *key: Any) -> Any:
        """``compute(*light, *key)``, ``light`` the light's direction on the lattice (direction, pitch, aperture, wavelength)."""

        if light != self._light:
            self._light, self._held = light, {}
        if (compute, *key) not in self._held:
            self._held[(compute, *key)] = _SHARED_WEIGHTS.of(compute, light, key)
        return self._held[(compute, *key)]


class _SharedWeights:
    """The latest normalization weights computed, of every light and device, up to ``SHARED_WEIGHTS_BYTES`` in all (the least
    recently used leave first). The weights depend on their arguments and on the sampling's settings alone, which the key
    holds, and their arrays are read-only."""

    def __init__(self) -> None:
        self._held: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def of(self, compute: Callable[..., Any], light: tuple[Any, ...], key: tuple[Any, ...]) -> Any:
        value = self.get(compute, light, key)
        if value is None:
            value = compute(*light, *key)
            self.put(compute, light, key, value)
        return value

    def get(self, compute: Callable[..., Any], light: tuple[Any, ...], key: tuple[Any, ...]) -> Any:
        """The weights held for ``compute(*light, *key)``, else ``None``."""

        with self._lock:
            index = (compute, light, key, _WEIGHT_SETTINGS)
            if index in self._held:
                self._held.move_to_end(index)
                return self._held[index][0]
        return None

    def put(self, compute: Callable[..., Any], light: tuple[Any, ...], key: tuple[Any, ...], value: Any) -> None:
        index = (compute, light, key, _WEIGHT_SETTINGS)
        size = 0
        for levels in value.values() if isinstance(value, dict) else (value,):
            for level in levels:
                size += level.nbytes
        with self._lock:
            if index not in self._held and size <= SHARED_WEIGHTS_BYTES:
                self._held[index] = (value, size)
                self._bytes += size
                while self._bytes > SHARED_WEIGHTS_BYTES:
                    _, (_, dropped) = self._held.popitem(last=False)
                    self._bytes -= dropped


def _lattice_coefficients(light_dir: tuple[float, float], pitch: tuple[float, float], aperture: tuple[float, float], wavelength: float,
                          pairs: tuple[_Pair, ...], zone: int, shape: tuple[int, int]) -> dict[_Pair, tuple[_Gathered, ...]]:
    """The Fourier coefficients (``_coefficients``) of each pair of envelopes' weights (``_lattice_weights``) at the lags of a
    field of ``shape`` (``_gather``): what ``_pair_sums`` holds of them across analyses, one pair at a time
    (``_SharedWeights``, keyed by this function)."""

    samples = _lattice_weights(light_dir, pitch, aperture, wavelength, pairs, zone)
    return {pair: _gather(_coefficients(samples[pair][0]), shape) for pair in pairs}


#: The most bytes of normalization weights kept across analyses (``_SharedWeights``).
SHARED_WEIGHTS_BYTES = 64 << 20
_SHARED_WEIGHTS = _SharedWeights()


@dataclass
class _State:
    """One field of a beam over the region: its pixel values (demodulated about the beam's specular direction), the
    direction its aperture pattern is centred on and the amplitude factor its radiation takes in the coherent sum
    (``scale``: a DMD mirror state's per-state flux normalization, module docstring; 1 for a field of one state)."""

    values: CArray
    centre: tuple[float, float]
    scale: float = 1.0
    # (a field stated finer than one pixel: the sample (i, j) of every pixel these values are, ``_Sub``)
    sub_index: tuple[int, int] | None = None
    # (the aperture moment ``(m_x, m_y)`` these values are, ``_aperture_moments``: they radiate its envelope, ``_envelope``)
    order: tuple[int, int] = (0, 0)
    # (the mirror state these values belong to, 0 on and 1 off: the states that share one ``scale``, ``_conserve_per_state``)
    group: int = 0


@dataclass
class _Field:
    name: str
    states: list[_State]
    kappa: float = 1.0
    power: float = 0.0


@dataclass(frozen=True)
class _Sub:
    """A field stated finer than one pixel over the region (``SubpixelFieldG``): ``(s_x, s_y)`` samples per pixel, each
    sample's aperture (``a / s`` per axis) and its offsets from the pixel centre (along x per sample column, along y per
    sample row: row 0 at +y), the samples' x and y over the region, and its values cropped to the region."""

    stated: SubpixelFieldG
    oversampling: tuple[int, int]
    aperture: tuple[float, float]
    offsets_x: Array
    offsets_y: Array
    xs: Array
    ys: Array
    values: CArray

    @property
    def whole_matrix(self) -> bool:
        return self.values.ndim == 4


@dataclass
class _Light:
    beam: IncidentBeam
    direction: Array
    axes: tuple[Array, Array]
    incident: CArray
    power_on_array: float
    fields: list[_Field] = field(default_factory=list)
    weight: float = 1.0
    phase_constant: complex = 1.0 + 0.0j
    directions: dict[str, list[float]] = field(default_factory=dict)
    fractions: dict[str, float | None] = field(default_factory=dict)
    # LCOS: the modulated and orthogonal field directions across the beam (``optics.modulator.modulated_basis``)
    basis: tuple[Array, Array] | None = None
    # STATED, UNPOLARIZED or UNKNOWN; for UNKNOWN on an LCOS the fractions' bounds over every polarization
    polarization: str = "STATED"
    fraction_bounds: dict[str, list[float]] = field(default_factory=dict)
    # LCOS of unknown polarization through a stated reflection matrix: half the width of its delivered fraction's interval
    delivered_half_width: float | None = None
    # LCOS of unknown polarization through a stated matrix that couples the polarizations: per output (``a``, ``b``) its
    # normalization ``kappa(J)`` as a function of the polarization ``J`` (``_ratio``; ``None``: that output carries no light)
    ratios: dict[str, _Ratio | None] | None = None
    # the aperture moments ``incident`` holds along its first axis (``_aperture_moments``)
    orders: tuple[tuple[int, int], ...] = ((0, 0),)
    # irradiance samples per pixel along x and y (1: the pixel centre), the beam's radius along x and y in pitches
    samples: tuple[int, int] = (1, 1)
    radius_pitches: tuple[float, float] = (math.inf, math.inf)
    # the share of the beam's power on the apertures its aperture moments omit (``_aperture_moments``; ``None``: a beam
    # narrower than ``BEAM_SAMPLES_PER_RADIUS`` samples per radius, whose irradiance is integrated over each pixel instead)
    moments_omitted: float | None = None
    # the normalizations the quadrature does not resolve (``NORMALIZATION_UNRESOLVED``; empty: every one resolved)
    unresolved: list[dict[str, Any]] = field(default_factory=list)

    @property
    def open_split(self) -> bool:
        """An LCOS beam whose split between the modulated and orthogonal components is not known."""

        return self.polarization == "UNKNOWN" and self.basis is not None


def parse_request(request: Any) -> ModulatorFieldRequestV1:
    if isinstance(request, ModulatorFieldRequestV1):
        return request
    try:
        return ModulatorFieldRequestV1.model_validate(request)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors(include_url=False))
        raise ModulatorFieldError(MODULATOR_FIELD_INVALID, f"the modulator-field request is not valid: {problems}") from None


def _response_of(response: Any) -> ModulatorResponseG:
    if isinstance(response, ModulatorResponseG):
        return response
    linear = isinstance(response, (LinearPhaseResponseV1, ModulatorLinearResponse))
    data_kind = str(response.data_kind).lower()
    if linear:
        return ModulatorResponseG("linear", float(response.wavelength_nm), int(response.levels), data_kind, stroke_rad=float(response.stroke_rad))
    amplitude = None if response.amplitude is None else tuple(float(a) for a in response.amplitude)
    jones = {name: tuple(float(v) for v in getattr(response, name)) for name in JONES_FIELDS if getattr(response, name) is not None}
    return ModulatorResponseG("table", float(response.wavelength_nm), len(response.phase_rad), data_kind,
                              phase_rad=tuple(float(p) for p in response.phase_rad), amplitude=amplitude, **jones)


def device_of(model: ModulatorModelV1 | ModulatorInteraction | ModulatorG) -> _Device:
    """The device arithmetic needs of a modulator definition: the Project / catalog model, its Engine interaction or its
    lowered form (they describe the same device)."""

    if isinstance(model, ModulatorModelV1):
        lcos = model.mechanism == "LCOS_PHASE"
        reflectance = model.reflectance if lcos else model.mirror_reflectance
        responses = model.phase_responses or ()
    elif isinstance(model, ModulatorInteraction):
        lcos = model.mechanism == LCOS
        reflectance = model.reflectance if lcos else model.mirror_reflectance
        responses = model.responses or ()
    elif isinstance(model, ModulatorG):  # (its reflectance is the LCOS's or the mirrors', whichever the device states)
        lcos, reflectance, responses = model.mechanism == LCOS, model.reflectance, model.responses
    else:
        raise ModulatorFieldError(MODULATOR_FIELD_INVALID, f"a modulator is a ModulatorModelV1, ModulatorInteraction or ModulatorG, not {type(model).__name__}")

    def number(value: Any) -> float | None:
        return None if value is None else float(value)

    return _Device(mechanism=LCOS if lcos else DMD, pixel_count=(int(model.pixel_count[0]), int(model.pixel_count[1])),
                   pitch_mm=(float(model.pitch_mm[0]), float(model.pitch_mm[1])), fill_factor=float(model.fill_factor),
                   reflectance=number(reflectance), responses=tuple(_response_of(r) for r in responses),
                   modulated_angle_deg=number(model.modulated_polarization_angle_deg), on_tilt_deg=number(model.on_tilt_deg), off_tilt_deg=number(model.off_tilt_deg),
                   tilt_axis_angle_deg=number(model.tilt_axis_angle_deg))


def _content(content: str, device: _Device) -> str:
    name = str(content).lower()
    if name not in CONTENTS[device.mechanism]:
        raise ModulatorFieldError(PATTERN_CONTENT_UNSUPPORTED, f"a {device.mechanism} modulator shows {' or '.join(c.upper() for c in CONTENTS[device.mechanism])} "
                                                               f"patterns, not {str(content).upper()}")
    return name


def _pattern(pattern: Any, content: str, device: _Device, response: ModulatorResponseG | None) -> float | NDArray[Any]:
    """The pattern checked against the device and its content (module docstring of ``design_catalog.modulator``)."""

    columns, rows = device.pixel_count
    if isinstance(pattern, np.ndarray):
        if pattern.shape != (rows, columns):
            raise ModulatorFieldError(PATTERN_INVALID, f"the pattern has shape {list(pattern.shape)}; the device's is [rows, columns] = [{rows}, {columns}]")
        kind = pattern.dtype.kind
        if content == "phase_rad" and (kind != "f" or not bool(np.all(np.isfinite(pattern)))):
            raise ModulatorFieldError(PATTERN_INVALID, "a PHASE_RAD pattern holds finite floating-point phases in rad")
        if content == "levels" and kind not in "iu":
            raise ModulatorFieldError(PATTERN_INVALID, "a LEVELS pattern holds integer drive levels")
        if content == "binary" and (kind not in "biu" or not bool(np.all((pattern == 0) | (pattern == 1)))):
            raise ModulatorFieldError(PATTERN_INVALID, "a BINARY pattern holds 0 (off) or 1 (on) per mirror")
        values: float | NDArray[Any] = pattern
    else:
        value = float(pattern)
        if not math.isfinite(value) or (content == "binary" and value not in (0.0, 1.0)):
            raise ModulatorFieldError(PATTERN_INVALID, f"a uniform {content.upper()} pattern cannot show {pattern!r}")
        values = value
    if content == "levels" and response is not None:
        problem = levels_problem(np.atleast_1d(np.asarray(values, dtype=np.float64)), response)
        if problem is not None:
            raise ModulatorFieldError(PATTERN_INVALID, f"the LEVELS pattern does not fit the response: {problem}")
    return values


def _select(beams: Sequence[IncidentBeam], wavelength_nm: float | None) -> tuple[float, list[IncidentBeam]]:
    if not beams:
        raise ModulatorFieldError(NO_BEAMS, "no beam reaches the modulator's active face")
    if wavelength_nm is None:
        lines: list[float] = []
        for beam in beams:
            if all(abs(beam.wavelength_nm - line) > WAVELENGTH_TOLERANCE_NM for line in lines):
                lines.append(beam.wavelength_nm)
        if len(lines) > 1:
            raise ModulatorFieldError(WAVELENGTH_REQUIRED, f"beams of {len(lines)} wavelengths reach the modulator "
                                                           f"({', '.join(f'{w:g}' for w in sorted(lines))} nm): state wavelength_nm")
        wavelength_nm = lines[0]
    chosen = [beam for beam in beams if abs(beam.wavelength_nm - wavelength_nm) <= WAVELENGTH_TOLERANCE_NM]
    if not chosen:
        raise ModulatorFieldError(NO_BEAMS, f"no beam of {wavelength_nm:g} nm reaches the modulator's active face")
    return wavelength_nm, chosen


def _unit(vector: Sequence[float]) -> Array:
    v = np.asarray(vector, dtype=np.float64)
    return v / math.sqrt(float(np.dot(v, v)))


def _beam_frame(beam: IncidentBeam) -> tuple[Array, Array, Array]:
    """``(direction, axis_1, axis_2)``: the beam's unit direction and transverse axes, right-handed."""

    d = np.asarray(beam.direction, dtype=np.float64)
    if not np.all(np.isfinite(d)) or abs(math.sqrt(float(np.dot(d, d))) - 1.0) > AXIS_TOLERANCE or d[2] >= 0.0:
        raise ModulatorFieldError(BEAM_INVALID, f"beam {beam.label!r}: its direction is a unit vector toward -Z (arriving on the active face)")
    a1 = np.asarray(beam.axis_x, dtype=np.float64)
    if abs(math.sqrt(float(np.dot(a1, a1))) - 1.0) > AXIS_TOLERANCE or abs(float(np.dot(a1, d))) > AXIS_TOLERANCE:
        raise ModulatorFieldError(BEAM_INVALID, f"beam {beam.label!r}: axis_x is a unit vector across its direction")
    if not all(r > 0.0 and math.isfinite(r) for r in beam.radius_mm):
        raise ModulatorFieldError(BEAM_INVALID, f"beam {beam.label!r}: its radii are positive")
    d, a1 = _unit(d), _unit(a1 - float(np.dot(a1, d)) * d)
    return d, a1, np.cross(d, a1)


def _footprint_reach(beam: IncidentBeam, axes: tuple[Array, Array], radii: float) -> tuple[float, float]:
    """Half extents along x and y of the footprint ellipse ``t1^2 / w1^2 + t2^2 / w2^2 <= radii^2`` on the face."""

    (a1x, a1y), (a2x, a2y) = (axes[0][0], axes[0][1]), (axes[1][0], axes[1][1])
    det = a1x * a2y - a1y * a2x
    w1, w2 = beam.radius_mm
    return (radii * math.sqrt((a2y * a2y * w1 * w1 + a1y * a1y * w2 * w2) / (det * det)),
            radii * math.sqrt((a2x * a2x * w1 * w1 + a1x * a1x * w2 * w2) / (det * det)))


def _roi(lights: list[tuple[IncidentBeam, Array, Array, Array]], device: _Device, radii: float) -> PixelRoi:
    us, vs = [], []
    for beam, _d, a1, a2 in lights:
        ex, ey = _footprint_reach(beam, (a1, a2), radii)
        rx, ry = _pixel_radii(beam, a1, a2)
        if BEAM_SAMPLES_PER_RADIUS * device.pitch_mm[0] > rx or BEAM_SAMPLES_PER_RADIUS * device.pitch_mm[1] > ry:
            # (a beam integrated over each pixel: every pixel any part of which lies within the reach)
            ex, ey = ex + 0.5 * device.pitch_mm[0], ey + 0.5 * device.pitch_mm[1]
        x0, y0 = beam.position_mm
        us += [x0 - ex, x0 + ex, x0, x0]
        vs += [y0, y0, y0 - ey, y0 + ey]
    roi = illuminated_roi(np.asarray(us), np.asarray(vs), np.zeros(len(us)), device.pixel_count, device.pitch_mm)
    if roi is None:
        raise ModulatorFieldError(NO_LIGHT_ON_ARRAY, "no beam's footprint reaches the pixel array")
    return roi


def _pixel_radii(beam: IncidentBeam, a1: Array, a2: Array) -> tuple[float, float]:
    """The beam's radius along x and along y on the face: the 1/e half width of its amplitude along that axis (at any fixed
    position along the other), ``1 / sqrt(a1_x^2 / w1^2 + a2_x^2 / w2^2)`` along x, likewise along y."""

    w1, w2 = beam.radius_mm
    return (1.0 / math.sqrt(a1[0] * a1[0] / (w1 * w1) + a2[0] * a2[0] / (w2 * w2)),
            1.0 / math.sqrt(a1[1] * a1[1] / (w1 * w1) + a2[1] * a2[1] / (w2 * w2)))


def _incident(beam: IncidentBeam, d: Array, a1: Array, a2: Array, x: Array, y: Array, k: float, pitch: tuple[float, float],
              aperture: tuple[float, float]) -> tuple[CArray, tuple[tuple[int, int], ...], CArray, tuple[int, int], tuple[float, float], float | None]:
    """The beam's unit-power field over the pixels ``[rows][columns]`` without its specular tilt (module docstring, step 2):
    the tilt ``exp(i k (alpha_0 x + beta_0 y))`` is the demodulation the array factor is taken about. Returns its aperture
    moments ``[moment][rows][columns]`` over each pixel's active ``aperture`` and the moments they are (``_aperture_moments``),
    its field at the pixel centres, its irradiance samples per pixel along x and y and its radius along x and y in pitches
    (``_pixel_radii``).

    A beam narrower than ``BEAM_SAMPLES_PER_RADIUS`` pixel-centre samples per radius along an axis has its irradiance
    integrated over each pixel instead (the midpoint rule on ``s_x x s_y`` equal parts of it, at least that many samples per
    radius): each pixel's amplitude is the root of its mean irradiance, its phase the field's at its centre, its one moment
    that value. Its power on the array is then the beam's integral over the pixels, never above the beam's power, where centre
    samples alone would hold an arbitrary multiple of it."""

    w1, w2 = beam.radius_mm
    flux = 2.0 * abs(float(d[2])) / (math.pi * w1 * w2)
    rx, ry = _pixel_radii(beam, a1, a2)
    samples = (max(1, math.ceil(BEAM_SAMPLES_PER_RADIUS * pitch[0] / rx)), max(1, math.ceil(BEAM_SAMPLES_PER_RADIUS * pitch[1] / ry)))

    def offsets(dx: Array, dy: Array) -> tuple[Array, Array]:
        return a1[0] * dx + a1[1] * dy, a2[0] * dx + a2[1] * dy

    dx = x[None, :] - beam.position_mm[0]
    dy = y[:, None] - beam.position_mm[1]
    t1, t2 = offsets(dx, dy)
    phase = np.zeros(np.broadcast(t1, t2).shape)
    for t, radius in ((t1, beam.curvature_radius_mm[0]), (t2, beam.curvature_radius_mm[1])):
        if radius is not None:
            phase = phase + k * t * t / (2.0 * radius)
    radii = (rx / pitch[0], ry / pitch[1])
    if samples == (1, 1):
        g = np.sqrt(flux) * np.exp(-(t1 * t1 / (w1 * w1) + t2 * t2 / (w2 * w2))) * np.exp(1j * phase)
        moments, orders, omitted = _aperture_moments(beam, a1, a2, x, y, k, aperture, g)
        return moments, orders, g, samples, radii, omitted
    _check_points(x.size * y.size * samples[0] * samples[1], "sampling a beam narrower than the pixels")
    parts_x = ((np.arange(samples[0]) + 0.5) / samples[0] - 0.5) * pitch[0]
    parts_y = ((np.arange(samples[1]) + 0.5) / samples[1] - 0.5) * pitch[1]
    irradiance = np.zeros(phase.shape)
    for oy in parts_y.tolist():
        for ox in parts_x.tolist():
            s1, s2 = offsets(dx + ox, dy + oy)
            irradiance += np.exp(-2.0 * (s1 * s1 / (w1 * w1) + s2 * s2 / (w2 * w2)))
    g = np.sqrt(flux * irradiance / (samples[0] * samples[1])) * np.exp(1j * phase)
    return g[None].copy(), ((0, 0),), g, samples, radii, None


def _moment_orders(degree: int) -> list[tuple[int, int]]:
    """The aperture moments ``(m_x, m_y)`` of total degree ``degree``, ``m_x`` descending."""

    return [(degree - m, m) for m in range(degree + 1)]


def _legendre(order: int, points: Array) -> Array:
    """The Legendre polynomial of ``order`` orthonormal over ``[-1, 1]`` in the mean, ``sqrt(2 m + 1) P_m``, at ``points``."""

    return math.sqrt(2.0 * order + 1.0) * np.polynomial.legendre.legval(points, [0.0] * order + [1.0])


def _aperture_moments(beam: IncidentBeam, a1: Array, a2: Array, x: Array, y: Array, k: float, aperture: tuple[float, float],
                      centre: CArray) -> tuple[CArray, tuple[tuple[int, int], ...], float]:
    """The beam's field over each pixel's active aperture (``a_x x a_y`` about each centre ``(x, y)``) as its moments in the
    Legendre polynomials orthonormal over the aperture (module docstring, step 2): ``g(x_n + u, y_n + v) = sum_m g_m,n
    P_mx(2 u / a_x) P_my(2 v / a_y)`` (``P`` as ``_legendre``), ``g_m,n`` the mean of ``g P_mx P_my`` over the aperture, so that
    ``a_x a_y sum_m |g_m,n|^2`` is the field's power on it and the aperture radiates ``a_x a_y sum_m g_m,n E_mx(alpha) E_my(beta)``
    (``_envelope``). Taken up to the least total degree whose omitted moments carry at most ``APERTURE_MOMENT_RTOL`` of the
    beam's power on the region's apertures (``APERTURE_MOMENT_MAX_DEGREE`` at most), by Gauss-Legendre quadrature of
    ``APERTURE_QUADRATURE_NODES`` nodes per axis. The field's logarithm is a quadratic form ``L`` in the offset from the beam's
    centre (its Gaussian amplitude and wavefront curvature), so at a node ``(u, v)`` of the pixel at ``(X, Y)`` from it the field
    is the centre's times ``exp(2 X (q_xx u + q_xy v)) exp(2 Y (q_xy u + q_yy v)) exp(L(u, v))``: a factor per column, one per
    row and one per node, and each moment of every pixel is one matrix product over the nodes. ``centre``: the field at the
    pixel centres."""

    zetas = [complex(-1.0 / (w * w), 0.0 if radius is None else k / (2.0 * radius)) for w, radius in zip(beam.radius_mm, beam.curvature_radius_mm)]
    qxx = zetas[0] * a1[0] * a1[0] + zetas[1] * a2[0] * a2[0]
    qxy = zetas[0] * a1[0] * a1[1] + zetas[1] * a2[0] * a2[1]
    qyy = zetas[0] * a1[1] * a1[1] + zetas[1] * a2[1] * a2[1]
    nodes, node_weights = np.polynomial.legendre.leggauss(APERTURE_QUADRATURE_NODES)
    u = (0.5 * aperture[0] * nodes)[:, None]  # [node along x, node along y]
    v = (0.5 * aperture[1] * nodes)[None, :]
    mean = (0.25 * node_weights[:, None] * node_weights[None, :]).ravel()  # (the quadrature of the aperture's mean)
    along_columns = np.exp(2.0 * (x - beam.position_mm[0])[:, None] * (qxx * u + qxy * v).ravel()[None, :])  # [columns, nodes]
    along_rows = np.exp(2.0 * (y - beam.position_mm[1])[:, None] * (qxy * u + qyy * v).ravel()[None, :])  # [rows, nodes]
    at_nodes = np.exp(qxx * u * u + 2.0 * qxy * u * v + qyy * v * v).ravel()
    irradiance = (centre * np.conj(centre)).real * (((along_rows * np.conj(along_rows)).real * (mean * (at_nodes * np.conj(at_nodes)).real)[None, :])
                                                    @ (along_columns * np.conj(along_columns)).real.T)
    total = float(np.sum(irradiance))
    legendre = [_legendre(m, nodes) for m in range(APERTURE_MOMENT_MAX_DEGREE + 1)]

    def moment(order: tuple[int, int]) -> CArray:
        weights = mean * at_nodes * (legendre[order[0]][:, None] * legendre[order[1]][None, :]).ravel()
        return centre * ((along_rows * weights[None, :]) @ along_columns.T)

    # (the degree first, from each moment's power, then the moments into one array: never two copies of them, for memory)
    orders: list[tuple[int, int]] = []
    held = 0.0
    for degree in range(APERTURE_MOMENT_MAX_DEGREE + 1):
        for order in _moment_orders(degree):
            value = moment(order)
            orders.append(order)
            held += float(np.sum((value * np.conj(value)).real))
        if total - held <= APERTURE_MOMENT_RTOL * total:
            break
    omitted = max(total - held, 0.0) / total if total > 0.0 else 0.0
    if len(orders) == 1:
        return value[None], tuple(orders), omitted
    moments = np.empty((len(orders), *centre.shape), dtype=np.complex128)
    for n, order in enumerate(orders):
        moments[n] = moment(order)
    return moments, tuple(orders), omitted


def _reflect(d: Array, n: Array) -> Array:
    return d - 2.0 * float(np.dot(d, n)) * n


#: ``(-i)^m`` by ``m`` modulo 4.
_MINUS_I_POWERS = (1.0 + 0.0j, -1j, -1.0 + 0.0j, 1j)


def _envelope(alpha: Array, centre: float, width: float, wavelength: float, order: int = 0) -> Array:
    """The pattern an aperture of ``width`` radiates about ``centre`` along one axis from its moment ``order``
    (``_aperture_moments``): the mean over the aperture of ``P_m(2 u / width) exp(-i k (alpha - centre) u)``, ``(-i)^m sqrt(2 m +
    1) j_m(pi width (alpha - centre) / lambda)`` (``j_m`` the spherical Bessel function), ``sinc(width (alpha - centre) /
    lambda)`` for the zeroth (real)."""

    if order == 0:
        return np.sinc(width * (alpha - centre) / wavelength)
    return (_MINUS_I_POWERS[order % 4] * math.sqrt(2.0 * order + 1.0)) * spherical_jn(order, math.pi * width * (alpha - centre) / wavelength)


def _centre_value(order: tuple[int, int]) -> float:
    """``P_mx(0) P_my(0)`` (``_legendre``): a moment's share of the field at the aperture's centre."""

    return float(_legendre(order[0], np.zeros(1))[0] * _legendre(order[1], np.zeros(1))[0])


def _moment_states(values: CArray, centre: tuple[float, float], orders: tuple[tuple[int, int], ...], group: int = 0) -> list[_State]:
    """One state per aperture moment of a field's moments ``values`` ``[moment][rows][columns]`` (``_aperture_moments``)."""

    return [_State(np.ascontiguousarray(values[m]), centre, order=order, group=group) for m, order in enumerate(orders)]


def _array_factor(values: CArray, x: Array, y: Array, s_alpha: Array, s_beta: Array, k: float,
                  kernels: dict[tuple[int, int], tuple[CArray, CArray]] | None = None) -> CArray:
    """``sum_n c_n exp(-i k (s_alpha x_n + s_beta y_n))`` on the grid ``[beta][alpha]``: two matrix products. ``kernels`` keeps
    their exponentials for the next values on the same positions and grid (a beam's fields and aperture moments)."""

    key = (id(x), id(y))
    if kernels is not None and key in kernels:
        e_alpha, e_beta = kernels[key]
    else:
        e_alpha = np.exp(-1j * k * np.outer(s_alpha, x))
        e_beta = np.exp(-1j * k * np.outer(s_beta, y))
        if kernels is not None:
            kernels[key] = (e_alpha, e_beta)
    return (e_beta @ values) @ e_alpha.T


def _replicas(light_dir: tuple[float, float], pitch: tuple[float, float], wavelength: float) -> tuple[Array, Array]:
    """The lattice replicas along each axis that reach the propagating directions from a period starting at the light's."""

    gx, gy = wavelength / pitch[0], wavelength / pitch[1]
    alpha0, beta0 = light_dir
    return (np.arange(math.floor((-1.0 - alpha0) / gx) - 1, math.ceil((1.0 - alpha0) / gx) + 1),
            np.arange(math.floor((-1.0 - beta0) / gy) - 1, math.ceil((1.0 - beta0) / gy) + 1))


def _zone_samples(evaluations: int) -> int:
    """The samples per lattice period and axis for weights of ``evaluations`` envelope evaluations per sample: the largest power
    of two within ``NORMALIZATION_ZONE_BUDGET``, between the least and the most. The light and the lattice alone set it, never
    the pattern: every field of a beam is integrated by one quadrature."""

    zone = NORMALIZATION_ZONE_SAMPLES_MIN
    while zone < NORMALIZATION_ZONE_SAMPLES_MAX and 4 * zone * zone * evaluations <= NORMALIZATION_ZONE_BUDGET:
        zone *= 2
    return zone


#: The sampling settings the weights depend on beside their arguments (``_SharedWeights``' keys).
_WEIGHT_SETTINGS = (_zone_samples, NORMALIZATION_ZONE_SAMPLES_MIN, NORMALIZATION_ZONE_SAMPLES_MAX, NORMALIZATION_ZONE_BUDGET)


def _lattice_plan(light_dir: tuple[float, float], pitch: tuple[float, float], wavelength: float) -> tuple[Array, Array, NDArray[np.bool_], int]:
    """The lattice replicas along x and y that reach the propagating directions (``_replicas``), the cells of them whose
    directions nearest the normal propagate (``[y replica][x replica]``) and the weights' samples per lattice period and
    axis (``_zone_samples``) under the light ``light_dir``."""

    gx, gy = wavelength / pitch[0], wavelength / pitch[1]
    alpha0, beta0 = light_dir
    mx, my = _replicas(light_dir, pitch, wavelength)
    near_x = np.maximum(np.maximum(alpha0 + gx * mx, -(alpha0 + gx * (mx + 1))), 0.0)
    near_y = np.maximum(np.maximum(beta0 + gy * my, -(beta0 + gy * (my + 1))), 0.0)
    inside = near_x[None, :] ** 2 + near_y[:, None] ** 2 < 1.0
    return mx, my, inside, _zone_samples(int(np.count_nonzero(inside)))


#: A pair of envelopes as the normalization weights see it (``_envelope_pair``): along x the two (centre, moment) and along
#: y the two, each pair in ascending order.
_Pair = tuple[tuple[tuple[float, int], tuple[float, int]], tuple[tuple[float, int], tuple[float, int]]]


def _envelope_pair(first: _State, second: _State) -> _Pair:
    """The real envelope product ``e_i e_j`` of two states (``_lattice_weights``): it is the same for either order of them, and
    for the two states that swap their moments along one axis where their centres agree along it."""

    along_x = sorted(((first.centre[0], first.order[0]), (second.centre[0], second.order[0])))
    along_y = sorted(((first.centre[1], first.order[1]), (second.centre[1], second.order[1])))
    return (along_x[0], along_x[1]), (along_y[0], along_y[1])


def _lattice_weights(light_dir: tuple[float, float], pitch: tuple[float, float], aperture: tuple[float, float], wavelength: float,
                     pairs: tuple[_Pair, ...], zone: int) -> dict[_Pair, tuple[Array]]:
    """The obliquity-weighted envelope products summed over every lattice replica, ``sum_m gamma e_i e_j``, sampled at
    ``zone`` points per lattice period along each axis from the light's direction, for each pair of envelopes
    ``pairs`` (``_envelope_pair``: ``e`` the real part of an envelope, ``(-i)^-m E_m``, ``_envelope``; its pair of states
    takes the product times ``(-i)^(m_i - m_j)``, ``_propagating_terms``), ``[beta][alpha]`` (each alone in a tuple, read-only;
    ``_pair_sums`` takes their Fourier coefficients, ``_coefficients``). The obliquity is summed against the x factors
    along each x replica first, one matrix product per alpha sample for every pair's x factors at once, then against the y
    factors, in strips of alpha samples of at most ``WEIGHT_CHUNK_SAMPLES`` values."""

    if not pairs:
        return {}
    gx, gy = wavelength / pitch[0], wavelength / pitch[1]
    alpha0, beta0 = light_dir
    mx, my, inside, _ = _lattice_plan(light_dir, pitch, wavelength)
    mx, my = mx[np.any(inside, axis=0)], my[np.any(inside, axis=1)]  # (a replica no propagating cell lies on adds nothing)
    alpha = alpha0 + np.arange(zone) * (gx / zone) + gx * mx[:, None]  # [x replica, sample]
    beta = beta0 + np.arange(zone) * (gy / zone) + gy * my[:, None]  # [y replica, sample]

    def real(values: CArray, order: int) -> Array:
        return (values * _MINUS_I_POWERS[order % 4].conjugate()).real

    along_x = list(dict.fromkeys(pair[0] for pair in pairs))
    along_y = list(dict.fromkeys(pair[1] for pair in pairs))
    env_x = {key: real(_envelope(alpha, key[0], aperture[0], wavelength, key[1]), key[1]) for key in dict.fromkeys(k for p in along_x for k in p)}
    env_y = {key: real(_envelope(beta, key[0], aperture[1], wavelength, key[1]), key[1]) for key in dict.fromkeys(k for p in along_y for k in p)}
    factors_x = np.ascontiguousarray(np.stack([env_x[a] * env_x[b] for a, b in along_x]).transpose(2, 1, 0))  # [alpha sample, x replica, x pair]
    factors_y = [env_y[a] * env_y[b] for a, b in along_y]  # each [y replica, sample]
    index_x, index_y = {key: n for n, key in enumerate(along_x)}, {key: n for n, key in enumerate(along_y)}
    rows = my.size
    one_minus = (1.0 - beta * beta).reshape(-1)  # [(y replica, beta sample)]
    weights = [np.empty((zone, zone)) for _ in pairs]  # (each pair's [beta, alpha] its own array: each is held on its own)
    strip = max(1, WEIGHT_CHUNK_SAMPLES // (one_minus.size * max(mx.size, len(along_x))))
    for start in range(0, zone, strip):
        stop = min(zone, start + strip)
        a = alpha[:, start:stop]
        gamma = np.sqrt(np.maximum(one_minus[None, :, None] - (a * a).T[:, None, :], 0.0))  # [alpha sample, (y replica, beta), x replica]
        summed = (gamma @ factors_x[start:stop]).reshape(stop - start, rows, zone, len(along_x))  # [alpha, y replica, beta, x pair]
        for n, (first, second) in enumerate(pairs):
            weights[n][:, start:stop] = np.einsum("arb,rb->ba", summed[..., index_x[first]], factors_y[index_y[second]])
    for values in weights:
        values.flags.writeable = False
    return {pair: (weights[n],) for n, pair in enumerate(pairs)}


def _coefficients(weights: NDArray[Any]) -> tuple[CArray, ...]:
    """The Fourier coefficients of ``weights`` (its last two axes) from all of its samples, from every second and from every
    fourth of them."""

    out = []
    for step in (1, 2, 4):
        values = weights[..., ::step, ::step]
        out.append(np.fft.fft2(values) / (values.shape[-1] * values.shape[-1]))
        out[-1].flags.writeable = False
    return tuple(out)


@dataclass(frozen=True)
class _Gathered:
    """The weights' Fourier coefficients at the lags a field of one shape has and the samples resolve (``_gather``):
    ``values[..., r, c]`` at the lags ``(lag_r[r], lag_c[c])``."""

    lag_r: NDArray[np.int64]
    lag_c: NDArray[np.int64]
    values: CArray

    def at(self, *index: int) -> _Gathered:
        return _Gathered(self.lag_r, self.lag_c, self.values[index])

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes)


def _gather(levels: tuple[CArray, ...], shape: tuple[int, int]) -> tuple[_Gathered, ...]:
    """Each sample count's Fourier coefficients (``_coefficients``, their last two axes) at the lags of ``_lag_sums`` for a field
    of ``shape``: all that the sums read."""

    out = []
    for coefficients in levels:
        zone = coefficients.shape[-1]
        lags = np.arange(-(zone // 2) + 1, zone // 2)
        lag_r, lag_c = lags[np.abs(lags) < shape[0]], lags[np.abs(lags) < shape[1]]
        values = np.ascontiguousarray(coefficients[..., ((-lag_r) % zone)[:, None], (lag_c % zone)[None, :]])
        values.flags.writeable = False
        out.append(_Gathered(lag_r, lag_c, values))
    return tuple(out)


def _lag_sums(correlation: CArray, weights: Sequence[CArray | _Gathered], shape: tuple[int, int]) -> CArray:
    """``sum_l R_l w_l`` over the lags the field has and the samples resolve, ``R`` the zero-padded circular ``correlation`` of a
    field of ``shape`` and ``w`` each of the sample counts of ``weights`` (``_coefficients``, or as ``_gather`` took them for
    that shape), whose differences estimate the error (``_estimate``)."""

    out = np.empty(3, dtype=np.complex128)
    for level, coefficients in enumerate(weights):
        gathered = coefficients if isinstance(coefficients, _Gathered) else _gather((coefficients,), shape)[0]
        out[level] = np.sum(correlation[np.ix_(gathered.lag_r % correlation.shape[0], gathered.lag_c % correlation.shape[1])] * gathered.values)
    return out


def _estimate(levels: Array) -> float:
    """The error estimate of a propagating integral from its three sample counts (``_lag_sums``): the change at the last doubling
    of the samples, or half of the change at the one before it where that is larger. The integral converges at least that fast,
    unevenly: one small change can be chance."""

    return max(abs(float(levels[0] - levels[1])), 0.5 * abs(float(levels[1] - levels[2])))


def _relative(levels: Array) -> float:
    """``_estimate`` relative to the integral (infinite where the integral is not positive)."""

    return _estimate(levels) / float(levels[0]) if levels[0] > 0.0 else math.inf


#: The most, relative to the sum of a field's states' own propagating integrals, that the pairs of states a normalization leaves
#: out may add to its integral together (``_propagating_terms``); the integral's error estimate takes it in.
NORMALIZATION_PAIR_RTOL = 1e-6
#: A pair of states whose integrands are small beside the field's takes its weights at fewer samples per lattice period
#: (``_pair_zone``): halved while four times the pair's ``sqrt(P_i P_j)`` stays within this share of the states' summed power,
#: down to ``NORMALIZATION_ZONE_SAMPLES_MIN``. A pair's error relative to its ``sqrt(P_i P_j)`` grows about fourfold per halving
#: (at most about 2e-5 at the light's samples for moments to degree 4 at pitches of 2 and 16 wavelengths), so each pair errs by
#: at most about 2e-7 of the power; the error estimate takes each pair's own change between its sample counts.
NORMALIZATION_PAIR_ZONE_RTOL = 1e-2
#: The most samples of normalization weights computed at once (``_pair_sums``: its pairs of envelopes in groups of this many
#: samples, for memory; each pair's Fourier coefficients are taken from them one pair at a time).
WEIGHT_GROUP_SAMPLES = 1 << 22
#: The most bytes of a field's states' transforms held at once (``_Spectra``); past it some are taken again, the pairs taken in
#: an order that holds the most of their states (``_Spectra.order``).
SPECTRA_BYTES = 1 << 27
#: A weight sampling whose own transform holds at least this share of a finer sampling's points takes that one's
#: (``_transform_sizes``).
TRANSFORM_SHARE = 0.8


@dataclass
class _Terms:
    """The propagating pair terms of a field's states (``_propagating_terms``) summed per pair of their groups (a DMD's mirror
    states, ``_State.group``): ``sums[(g, h)]``, ``g <= h``, is ``sum_{i in g, j in h} T_ij`` at each sample count (for
    ``g == h`` both orders of each pair of states, so real), and ``omitted[(g, h)]`` the most the pairs left out of it can add
    to it in modulus."""

    sums: dict[tuple[int, int], CArray] = field(default_factory=dict)
    omitted: dict[tuple[int, int], float] = field(default_factory=dict)


class _Spectra:
    """The zero-padded transforms of a field's states at one transform size, each taken when first asked for and held, the
    least recently used dropped past ``SPECTRA_BYTES``; asked at another size, the held ones are dropped (for memory)."""

    def __init__(self, states: list[_State]) -> None:
        self.states, self.size = states, (0, 0)
        self._held: OrderedDict[int, CArray] = OrderedDict()

    def capacity(self, size: tuple[int, int]) -> int:
        """How many transforms of ``size`` are held at once (at least two: a pair's)."""

        return max(2, SPECTRA_BYTES // (np.dtype(np.complex128).itemsize * size[0] * size[1]))

    def order(self, groups: dict[Any, list[tuple[int, int]]], size: tuple[int, int]) -> list[Any]:
        """The keys of ``groups`` (each its pairs of states) in an order that takes few transforms again: each next the one
        whose states are the most of them held, as ``of`` would hold them."""

        held = list(self._held) if size == self.size else []
        capacity, remaining, out = self.capacity(size), list(groups), []
        needs = {key: list(dict.fromkeys(n for pair in groups[key] for n in pair)) for key in groups}
        while remaining:
            best = min(remaining, key=lambda key: len([n for n in needs[key] if n not in held]))
            remaining.remove(best)
            out.append(best)
            for n in needs[best]:
                if n in held:
                    held.remove(n)
                held.append(n)
            del held[:max(0, len(held) - capacity)]
        return out

    def of(self, index: int, size: tuple[int, int]) -> CArray:
        if size != self.size:
            self.size, self._held = size, OrderedDict()
        if index in self._held:
            self._held.move_to_end(index)
            return self._held[index]
        while len(self._held) >= self.capacity(size):
            self._held.popitem(last=False)
        values = self.states[index].values
        spectrum = np.zeros(size, dtype=np.complex128)
        spectrum[:values.shape[0]] = sfft.fft(values, n=size[1], axis=1)
        self._held[index] = sfft.fft(spectrum, axis=0, overwrite_x=True)
        return self._held[index]


def _pair_zone(zone: int, magnitude: float, reference: float) -> int:
    """The samples per lattice period of the weights of a pair of states whose integrands are at most ``magnitude``
    (``sqrt(P_i P_j)``) of a field whose states' powers sum to ``reference`` (``NORMALIZATION_PAIR_ZONE_RTOL``), from the
    light's ``zone``."""

    while zone > NORMALIZATION_ZONE_SAMPLES_MIN and 4.0 * magnitude <= NORMALIZATION_PAIR_ZONE_RTOL * reference:
        zone //= 2
        magnitude *= 4.0
    return zone


def _reach(zone: int, shape: tuple[int, int]) -> tuple[int, int]:
    """The largest lag along each axis that weights of ``zone`` samples resolve for a field of ``shape`` (``_gather``)."""

    return min(zone // 2 - 1, shape[0] - 1), min(zone // 2 - 1, shape[1] - 1)


def _transform_size(zone: int, shape: tuple[int, int]) -> tuple[int, int]:
    """The transform size that holds a field of ``shape``'s correlation exactly at the lags ``_reach``."""

    reach = _reach(zone, shape)
    return sfft.next_fast_len(shape[0] + reach[0]), sfft.next_fast_len(shape[1] + reach[1])


def _transform_sizes(zones: set[int], shape: tuple[int, int]) -> dict[int, tuple[int, int]]:
    """The transform size each weight sampling of ``zones`` takes: its own (``_transform_size``), or that of a finer one where
    its own holds at least ``TRANSFORM_SHARE`` of that one's points, so that their pairs share the states' transforms."""

    sizes: dict[int, tuple[int, int]] = {}
    for zone in sorted(zones, reverse=True):
        own = _transform_size(zone, shape)
        sizes[zone] = next((size for size in sizes.values() if own[0] * own[1] >= TRANSFORM_SHARE * size[0] * size[1]), own)
    return sizes


def _low_lags(product: CArray, reach: tuple[int, int]) -> CArray:
    """The inverse transform of ``product`` at the lags ``-reach .. reach`` along each axis alone, ``[lag_r + reach_r][lag_c +
    reach_c]``: along the columns over every row, then along the rows over those columns alone."""

    (lr, lc), (pr, pc) = reach, product.shape
    half = sfft.ifft(product, axis=1, overwrite_x=True)
    narrow = sfft.ifft(half[:, np.r_[pc - lc:pc, 0:lc + 1]], axis=0, overwrite_x=True)
    return narrow[np.r_[pr - lr:pr, 0:lr + 1]]


def _propagating_terms(states: list[_State], light_dir: tuple[float, float], device: _Device, aperture: tuple[float, float],
                       wavelength: float, omit: bool = False) -> _Terms:
    """``T_ij = integral over alpha^2 + beta^2 < 1 of gamma E_i AF_i conj(E_j AF_j)`` for every pair of ``states`` (their
    ``scale`` not applied), at each of the sample counts of ``_lag_sums``, summed per pair of the states' groups (``_Terms``):
    ``sum_ij scale_i scale_j T_ij`` is the propagating total of ``gamma |sum_s scale_s E_s AF_s|^2`` and ``T_ii`` that of state
    ``i`` alone (module docstring, power normalization).

    ``T_ij = sum_lags R_ij w_ij`` over the lags the weights resolve, at most ``zone / 2 - 1`` pixels along each axis
    (``_gather``), so the correlation ``R_ij`` is taken there alone: a transform of ``N + reach`` points per axis (``N`` the
    field's pixels) holds those lags of the zero-padded correlation exactly. A pair of small integrands takes fewer samples
    (``_pair_zone``). Pairs whose real envelope products are equal (``_envelope_pair``) share one inverse transform of their
    summed cross spectra.

    ``omit``: over all directions the states are orthogonal (distinct moments of one aperture, or the disjoint pixels of two
    mirror states), so ``T_ij = -D_ij`` for ``i != j``, ``D`` the integral of ``(1 - gamma) |...|^2`` over every direction
    (``gamma`` zero outside the propagating ones), a positive form: ``|T_ij| <= sqrt(D_ii D_jj)``, ``D_ii`` state ``i``'s power
    on its apertures less ``T_ii`` (its change between sample counts added). The pairs of the smallest such bounds are left
    out while their bounds sum to at most ``NORMALIZATION_PAIR_RTOL`` of ``sum_i T_ii``, and those within one group to at most
    that share of the group's own ``sum_i T_ii`` (its scale, ``_conserve_per_state``); ``_Terms.omitted`` keeps the bounds."""

    rows, columns = states[0].values.shape
    light = (light_dir, device.pitch_mm, aperture, wavelength)
    zone = _lattice_plan(light_dir, device.pitch_mm, wavelength)[3]
    scale = (wavelength / device.pitch_mm[0]) * (wavelength / device.pitch_mm[1]) * (aperture[0] * aperture[1] / wavelength) ** 2
    powers = [_state_power(s, aperture) / scale for s in states]
    reference = math.fsum(powers)
    spectra = _Spectra(states)
    pairs = [(i, j) if states[i].group <= states[j].group else (j, i) for i in range(len(states)) for j in range(i, len(states))]
    zones = {(i, j): _pair_zone(zone, math.sqrt(powers[i] * powers[j]), reference) for i, j in pairs}
    sizes = _transform_sizes(set(zones.values()), (rows, columns))
    terms = _Terms()

    def add(members: list[tuple[int, int]], levels: CArray) -> None:
        i, j = members[0]
        key = (states[i].group, states[j].group)
        value = levels if i == j or key[0] != key[1] else levels + np.conj(levels)
        terms.sums[key] = value if key not in terms.sums else terms.sums[key] + value

    if omit and len(states) > 1:
        # (the bounds from the states' own integrals at the coarsest sampling any pair takes: those whose own sampling it is
        # enter the terms as they are)
        coarsest = min(zones.values())
        # (the weakest first: the strongest, which pair with the most, are held after it)
        diagonal = [(i, i) for i in reversed(range(len(states)))]
        own = _pair_sums(diagonal, dict.fromkeys(diagonal, coarsest), sizes, spectra, light, (rows, columns))
        integrals = {members[0][0]: levels.real for members, levels in own}
        for members, levels in own:
            if zones[members[0]] == coarsest:
                add(members, levels)
        pairs = [pair for pair in pairs if pair[0] != pair[1] or zones[pair] != coarsest]
        deficits = [max(powers[i] - float(integrals[i][0]), 0.0) + _estimate(integrals[i]) for i in range(len(states))]
        # (a group's own pairs against its own integral too, which alone sets its scale: a mirror state of a small share
        # keeps its pairs)
        own_integrals: dict[int, list[float]] = {}
        for i, levels in integrals.items():
            own_integrals.setdefault(states[i].group, []).append(float(levels[0]))
        budgets = {group: NORMALIZATION_PAIR_RTOL * math.fsum(values) for group, values in own_integrals.items()}
        budget = NORMALIZATION_PAIR_RTOL * math.fsum(float(levels[0]) for levels in integrals.values())
        spent, own_spent, kept = 0.0, dict.fromkeys(budgets, 0.0), []
        for bound, (i, j) in sorted((2.0 * math.sqrt(deficits[i] * deficits[j]) if i != j else math.inf, (i, j)) for i, j in pairs):
            key = (states[i].group, states[j].group)
            if spent + bound <= budget and (key[0] != key[1] or own_spent[key[0]] + bound <= budgets[key[0]]):
                spent += bound
                if key[0] == key[1]:
                    own_spent[key[0]] += bound
                terms.omitted[key] = terms.omitted.get(key, 0.0) + (bound if key[0] == key[1] else 0.5 * bound)
            else:
                kept.append((i, j))
        pairs = kept
    for members, levels in _pair_sums(pairs, zones, sizes, spectra, light, (rows, columns)):
        add(members, levels)
    return terms


def _pair_sums(pairs: list[tuple[int, int]], zones: dict[tuple[int, int], int], sizes: dict[int, tuple[int, int]], spectra: _Spectra,
               light: tuple[Any, ...], shape: tuple[int, int]) -> list[tuple[list[tuple[int, int]], CArray]]:
    """``_propagating_terms``' pair terms of ``pairs``, at each sample count (each sampling's transforms of ``sizes``,
    ``_transform_sizes``): the pairs of one weight sampling (``zones``), one
    real envelope product and one pair of groups (``_envelope_pair``; a pair of states and its own term apart) together, each
    with its pairs."""

    states = spectra.states
    together: dict[int, dict[tuple[Any, ...], list[tuple[int, int]]]] = {}
    for i, j in pairs:
        key = (_envelope_pair(states[i], states[j]), states[i].group, states[j].group, i == j)
        together.setdefault(zones[(i, j)], {}).setdefault(key, []).append((i, j))
    out = []
    # (the sampling whose spectra are held first, then the others from the finest)
    order = sorted(together, key=lambda z: (sizes[z] != spectra.size, -z))
    for zone in order:
        reach, size = _reach(zone, shape), sizes[zone]
        # (by their latest state, then their first: the states that pair with many, the strongest, stay held)
        keys = spectra.order(together[zone], size)
        step = max(1, WEIGHT_GROUP_SAMPLES // (zone * zone))
        for start in range(0, len(keys), step):
            group = keys[start:start + step]
            # (each pair of envelopes' coefficients at this field's lags are held across analyses, _SharedWeights; the samples
            # of those not held are taken at once, and each one's coefficients kept only while a later pair needs them)
            uses = Counter(key[0] for key in group)
            held = {pair: _SHARED_WEIGHTS.get(_lattice_coefficients, light, (pair, zone, shape)) for pair in uses}
            samples = _lattice_weights(*light, tuple(pair for pair, value in held.items() if value is None), zone)
            for key in group:
                members = together[zone][key]
                coefficients = held[key[0]]
                if coefficients is None:
                    coefficients = held[key[0]] = _gather(_coefficients(samples.pop(key[0])[0]), shape)
                    _SHARED_WEIGHTS.put(_lattice_coefficients, light, (key[0], zone, shape), coefficients)
                uses[key[0]] -= 1
                if not uses[key[0]]:
                    held[key[0]] = None
                product = np.empty(size, dtype=np.complex128)
                for n, (i, j) in enumerate(members):
                    phase = _MINUS_I_POWERS[(states[i].order[0] + states[i].order[1] - states[j].order[0] - states[j].order[1]) % 4]
                    cross = np.conjugate(spectra.of(j, size), out=product if n == 0 else None)
                    cross *= spectra.of(i, size)
                    if phase != 1.0:
                        cross *= phase
                    if n:
                        product += cross
                correlation = _low_lags(product, reach)
                levels = np.empty(3, dtype=np.complex128)
                for level, gathered in enumerate(coefficients):
                    r0, c0 = reach[0] + int(gathered.lag_r[0]), reach[1] + int(gathered.lag_c[0])
                    levels[level] = np.sum(correlation[r0:r0 + gathered.lag_r.size, c0:c0 + gathered.lag_c.size] * gathered.values)
                out.append((members, levels))
    return out


def _propagating_total(states: list[_State], terms: _Terms, device: _Device, aperture: tuple[float, float], wavelength: float) -> Array:
    """``integral over alpha^2 + beta^2 < 1 of gamma |sum_s scale_s E_s AF_s|^2`` from the pair terms (``_propagating_terms``), at
    each of their sample counts (the first is the integral, ``_estimate`` its error)."""

    gx, gy = wavelength / device.pitch_mm[0], wavelength / device.pitch_mm[1]
    prefactor = aperture[0] * aperture[1] / wavelength
    scales = {s.group: s.scale for s in states}
    total = np.zeros(3, dtype=np.complex128)
    for (g, h), term in terms.sums.items():
        value = term if g == h else term + np.conj(term)
        total += value if scales[g] == 1.0 and scales[h] == 1.0 else scales[g] * scales[h] * value
    return total.real * (gx * gy * prefactor * prefactor)


def _omitted(states: list[_State], terms: _Terms, device: _Device, aperture: tuple[float, float], wavelength: float) -> float:
    """The most the pairs ``_propagating_terms`` left out can move ``_propagating_total``."""

    gx, gy = wavelength / device.pitch_mm[0], wavelength / device.pitch_mm[1]
    prefactor = aperture[0] * aperture[1] / wavelength
    scales = {s.group: s.scale for s in states}
    return math.fsum(scales[g] * scales[h] * (1.0 if g == h else 2.0) * bound for (g, h), bound in terms.omitted.items()) * (gx * gy * prefactor * prefactor)


def _state_power(state: _State, aperture: tuple[float, float]) -> float:
    """A state's power on its active apertures (``sum_n |c_n|^2 a_x a_y``)."""

    return float(np.sum((state.values * np.conj(state.values)).real)) * aperture[0] * aperture[1]


def _group_integral(terms: _Terms, group: int) -> Array:
    """The propagating integral, at each sample count, of the states of ``group`` of a field together (their ``scale`` not
    applied): their moments' pair terms summed (``_Terms``)."""

    return terms.sums.get((group, group), np.zeros(3, dtype=np.complex128)).real


def _conserve_per_state(states: list[_State], terms: _Terms, light_dir: tuple[float, float],
                        device: _Device, aperture: tuple[float, float], wavelength: float) -> float:
    """Scale the states of one coherent field so that each state alone sends into the propagating directions the power on
    its own active apertures (module docstring, power normalization): ``scale_s^2`` proportional to ``P_s / T_ss``, taken
    relative to the smallest of these (that state keeps ``scale`` 1 exactly; the common factor is the field's ``kappa``). A
    state is its mirror state's aperture moments together (``_State.group``). Returns the largest relative error estimate of
    the states' own integrals (``_relative``)."""

    groups = list(dict.fromkeys(s.group for s in states))
    factors, error = {}, 0.0
    for group in groups:
        members = [i for i, s in enumerate(states) if s.group == group]
        power = math.fsum(_state_power(states[i], aperture) for i in members)
        levels = _group_integral(terms, group)
        error = max(error, _relative(levels) + (terms.omitted.get((group, group), 0.0) / float(levels[0]) if levels[0] > 0.0 else 0.0))
        integral = float(levels[0])
        if min(power, integral) < np.finfo(float).tiny:
            # A Gaussian tail can have nonzero amplitude where its square underflows. Both parts of P_s / T_ss
            # are quadratic in amplitude. Rescale only this ratio, keeping the original field for interference.
            shift = -math.frexp(max(float(np.max(np.abs(states[i].values))) for i in members))[1]
            scaled = [_State(np.ldexp(states[i].values.real, shift) + 1j * np.ldexp(states[i].values.imag, shift), states[i].centre,
                             order=states[i].order) for i in members]
            power = math.fsum(_state_power(state, aperture) for state in scaled)
            integral = float(_group_integral(_propagating_terms(scaled, light_dir, device, aperture, wavelength), 0)[0])
        factors[group] = power / integral
    reference = min(factors.values())
    for s in states:
        s.scale = 1.0 if factors[s.group] == reference else math.sqrt(factors[s.group] / reference)
    return error


def _split(state: _State, sub: _Sub) -> list[_State]:
    """A field's values over the samples as one state per sample of a pixel (``_State.sub_index``), each on the pixel
    lattice: sample ``(i, j)`` of every pixel is ``values[i::s_y, j::s_x]``."""

    sx, sy = sub.oversampling
    return [_State(np.ascontiguousarray(state.values[i::sy, j::sx]), state.centre, sub_index=(i, j), order=state.order, group=state.group)
            for i in range(sy) for j in range(sx)]


def _fine_values(states: list[_State], sub: _Sub, order: tuple[int, int] | None = None) -> CArray:
    """The values over the samples of the states ``_split`` made (a state left out: zeros): of the aperture moment ``order``,
    or (``None``) the field at the sample centres, every moment's share there (``_centre_value``)."""

    sx, sy = sub.oversampling
    out = np.zeros((sub.ys.size, sub.xs.size), dtype=np.complex128)
    for s in states:
        i, j = s.sub_index  # type: ignore[misc]
        if order is None:
            out[i::sy, j::sx] += s.values if s.order == (0, 0) else _centre_value(s.order) * s.values
        elif s.order == order:
            out[i::sy, j::sx] = s.values
    return out


def _subpixel_weights(light_dir: tuple[float, float], pitch: tuple[float, float], aperture: tuple[float, float], wavelength: float,
                      oversampling: tuple[int, int], k: float, orders: tuple[tuple[int, int], tuple[int, int]] = ((0, 0), (0, 0)),
                      shape: tuple[int, int] | None = None) -> tuple[CArray | _Gathered, ...]:
    """The weights of ``_subpixel_propagating_total`` for each offset ``(d_i, d_j)`` between two samples of a pixel, ``[d_i + s_y -
    1, d_j + s_x - 1]``: the obliquity-weighted product of the sample envelopes of the aperture moments ``orders``, ``E_i
    conj(E_j)`` (``E_s^2`` for the zeroth), times the offset's phase, summed over every lattice replica and sampled at
    ``_zone_samples`` points per lattice period along each axis, as their Fourier coefficients (``_coefficients``); with
    ``shape``, at the lags of a field of that shape alone (``_gather``)."""

    gx, gy = wavelength / pitch[0], wavelength / pitch[1]
    alpha0, beta0 = light_dir
    sx, sy = oversampling
    ax, ay = aperture
    mx, my = _replicas(light_dir, pitch, wavelength)
    columns_apart, rows_apart = np.arange(-(sx - 1), sx), np.arange(-(sy - 1), sy)
    zone = _zone_samples(my.size * columns_apart.size * (mx.size + rows_apart.size))
    zeroth = orders == ((0, 0), (0, 0))
    alpha = alpha0 + (np.arange(zone) * (gx / zone))[:, None] + gx * mx
    beta = beta0 + (np.arange(zone) * (gy / zone))[:, None] + gy * my
    if zeroth:
        env_x, env_y = _envelope(alpha, alpha0, ax, wavelength) ** 2, _envelope(beta, beta0, ay, wavelength) ** 2
    else:
        (first_x, first_y), (second_x, second_y) = orders
        env_x = _envelope(alpha, alpha0, ax, wavelength, first_x) * np.conj(_envelope(alpha, alpha0, ax, wavelength, second_x))
        env_y = _envelope(beta, beta0, ay, wavelength, first_y) * np.conj(_envelope(beta, beta0, ay, wavelength, second_y))
    along_x = env_x[:, :, None] * np.exp(-1j * k * ax * (alpha - alpha0)[:, :, None] * columns_apart)
    along_y = env_y[:, None, :] * np.exp(1j * k * ay * (beta - beta0)[:, None, :] * rows_apart[:, None])
    weights = np.empty((rows_apart.size, columns_apart.size, zone, zone), dtype=np.complex128)  # (sample rows run along -y)
    for e in range(zone):
        gamma = np.sqrt(np.maximum(1.0 - (alpha * alpha)[:, None, :] - (beta[e] * beta[e])[:, None], 0.0))  # [xi, m_y, m_x]
        summed = np.matmul(gamma.astype(np.complex128), along_x)  # [xi, m_y, d_j]
        weights[:, :, e, :] = np.tensordot(along_y[e], summed, axes=(1, 1)).transpose(0, 2, 1)
    levels = _coefficients(weights)
    return levels if shape is None else _gather(levels, shape)


def _subpixel_propagating_total(states: list[_State], light_dir: tuple[float, float], device: _Device, sub: _Sub, wavelength: float,
                                k: float) -> Array:
    """``integral over alpha^2 + beta^2 < 1 of gamma |E_s AF|^2`` (at each sample count, ``_propagating_total``) for a
    field stated at ``(s_x, s_y)`` samples per pixel: the
    lattice quadrature of ``_propagating_terms`` with each sample of a pixel a state of its own. Sample ``(i, j)`` sits at
    ``(dx_j, dy_i)`` from its pixel's centre, so its array factor is the pixel lattice's times ``exp(-i k ((alpha - alpha_0)
    dx_j + (beta - beta_0) dy_i))``: a pair of samples ``(i, j)``, ``(i', j')`` takes the weights of the obliquity-weighted
    sample envelope ``E_s^2`` times ``exp(-i k ((alpha - alpha_0) (j - j') a_x / s_x - (beta - beta_0) (i - i') a_y / s_y))``,
    which depend on the offset between the two alone: the cross spectra of the pairs are summed per offset, one inverse
    transform each. For a field equal on every sample of a pixel the samples' envelopes sum to the pixel's (``sum_j E_s
    exp(...) = E``) and the total is the per-pixel one, term by term."""

    if sub.oversampling == (1, 1):
        # Identical sampling should use the same arithmetic on every platform.
        terms = _propagating_terms(states, light_dir, device, sub.aperture, wavelength)
        return _propagating_total(states, terms, device, sub.aperture, wavelength)

    gx, gy = wavelength / device.pitch_mm[0], wavelength / device.pitch_mm[1]
    sx, sy = sub.oversampling
    ax, ay = sub.aperture
    rows, columns = states[0].values.shape
    shape = (2 * rows, 2 * columns)
    spectra = [np.fft.fft2(s.values, s=shape) for s in states]
    # (a pair of moments ``a < b`` stands for both orders of it: the other's term is its conjugate, the same real part)
    index = {order: n for n, order in enumerate(sorted({s.order for s in states}))}
    cross: dict[tuple[tuple[int, int], tuple[int, int], int, int], CArray] = {}
    for first, spectrum in zip(states, spectra):
        for second, other in zip(states, spectra):
            if index[first.order] > index[second.order]:
                continue
            key = (first.order, second.order, first.sub_index[0] - second.sub_index[0], first.sub_index[1] - second.sub_index[1])  # type: ignore[index]
            product = spectrum * np.conj(other) if first.order == second.order else 2.0 * (spectrum * np.conj(other))
            cross[key] = product if key not in cross else cross[key] + product
    total = np.zeros(3, dtype=np.complex128)
    for (first_order, second_order, di, dj), spectrum in cross.items():
        pair = (first_order, second_order)
        weights = device.weights.of(_subpixel_weights, (light_dir, device.pitch_mm, sub.aperture, wavelength), sub.oversampling, k, pair,
                                    (rows, columns))
        total += _lag_sums(np.fft.ifft2(spectrum), [level.at(di + sy - 1, dj + sx - 1) for level in weights], (rows, columns))
    prefactor = ax * ay / wavelength
    return total.real * (gx * gy * prefactor * prefactor)


def _null_record(label: str, output: str, ratio: _Ratio) -> dict[str, Any]:
    """The ``NORMALIZATION_UNRESOLVED`` record of an output of a beam of unknown polarization through a coupling matrix. Where its
    forms' error is above ``NORMALIZATION_RTOL`` (``_Ratio.error``), the estimate, and its intervals may not hold. Where only its
    null field ``h_0`` is not resolved (``_Ratio.unresolved``), ``null_polarization`` ``u_0`` in ``(a_t, b_t)`` as ``[re, im]``
    pairs and ``d_0`` over ``h_0``'s power on the apertures and over ``d_1``: its intervals hold (``_Residual``)."""

    if ratio.error > NORMALIZATION_RTOL:
        return {"beam": label, "output": output, "cause": QUADRATURE_NOT_CONVERGED, "relative_error_estimate": ratio.error,
                "intervals_hold": False}
    residual = ratio.residual
    assert residual is not None
    return {"beam": label, "output": output, "cause": NULL_FIELD_NOT_PROPAGATING,
            "null_polarization": [[float(c.real), float(c.imag)] for c in residual.frame[:, 0]],
            "null_propagating_over_power": residual.d0 / residual.p0, "null_over_leading": residual.d0 / residual.d1,
            "intervals_hold": True}


def _lights(beams: list[IncidentBeam], device: _Device, pattern: float | NDArray[Any], content: str, response: ModulatorResponseG | None,
            roi: PixelRoi, frames: list[tuple[IncidentBeam, Array, Array, Array]], wavelength: float, k: float,
            x: Array, y: Array, sub: _Sub | None = None) -> list[_Light]:
    area = device.pitch_mm[0] * device.pitch_mm[1]
    fill = device.fill_factor
    aperture = (device.pitch_mm[0] * math.sqrt(fill), device.pitch_mm[1] * math.sqrt(fill))
    values = crop(pattern, roi)
    xs, ys, sample_pitch = x, y, device.pitch_mm
    if sub is not None:  # (the samples: each a part of a pixel's aperture, lit over its part of the pitch cell)
        sx, sy = sub.oversampling
        area, aperture, xs, ys = area / (sx * sy), sub.aperture, sub.xs, sub.ys
        sample_pitch = (device.pitch_mm[0] / sx, device.pitch_mm[1] / sy)
    if device.mechanism == LCOS and sub is not None:
        matrix: JonesLevels | None = subpixel_jones(sub.values)
        if not sub.whole_matrix:  # (the a-a form: the b axis reflected unmodulated, the ideal element's arithmetic)
            transmission = matrix.aa  # type: ignore[union-attr]
            amplitude = np.sqrt(transmission.real * transmission.real + transmission.imag * transmission.imag)
            matrix = None
        axis_a = in_plane_axis(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), device.modulated_angle_deg or 0.0)
    elif device.mechanism == LCOS:
        phase, amplitude = pattern_phases(content, values, response)
        transmission = amplitude * np.exp(1j * phase)
        matrix = pattern_jones(content, np.asarray(values), response)  # (None: the ideal element)
        axis_a = in_plane_axis(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), device.modulated_angle_deg or 0.0)
    else:
        matrix = None
        state = np.asarray(values) != 0
        normal = np.array([0.0, 0.0, 1.0])
        on_n, off_n, _axis = dmd_normals(normal, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), device.tilt_axis_angle_deg,  # type: ignore[arg-type]
                                         device.on_tilt_deg, device.off_tilt_deg)  # type: ignore[arg-type]
    lights = []
    for beam, d, a1, a2 in frames:
        g, orders, at_centres, samples, radius_pitches, omitted = _incident(beam, d, a1, a2, xs, ys, k, sample_pitch, aperture)
        if sub is not None:  # (the domain is stated in pixel pitches)
            radius_pitches = (radius_pitches[0] / sub.oversampling[0], radius_pitches[1] / sub.oversampling[1])
        # (g: the field's aperture moments, [moment][rows][columns]; the pixel-sampled power on the array, and each pixel's mean
        # irradiance over its aperture, which weights its share of the delivered fractions)
        power = float(np.sum((at_centres * np.conj(at_centres)).real)) * area
        intensity = np.zeros(g.shape[1:])
        for moment in g:
            intensity += (moment * np.conj(moment)).real
        alpha0, beta0 = float(d[0]), float(d[1])
        polarization = "UNKNOWN" if not beam.polarization_known else "UNPOLARIZED" if beam.jones is None else "STATED"
        light = _Light(beam=beam, direction=d, axes=(a1, a2), incident=at_centres, power_on_array=power,
                       phase_constant=complex(np.exp(-1j * k * (alpha0 * beam.position_mm[0] + beta0 * beam.position_mm[1]))),
                       polarization=polarization, orders=orders, samples=samples, radius_pitches=radius_pitches, moments_omitted=omitted)
        light.directions["specular"] = [alpha0, beta0, -float(d[2])]
        if device.mechanism == LCOS:
            # the trace's decomposition (optics.modulator.modulated_basis): a_t, the field direction across the beam nearest
            # the modulated axis, and b_t = d x a_t
            basis_a, basis_b, along = modulated_basis(d[None, :], axis_a, BASIS_ZERO_TOLERANCE)
            if not bool(along[0]):
                raise ModulatorFieldError(BEAM_INVALID, f"beam {beam.label!r}: it runs along the modulated axis (grazing incidence)")
            light.basis = (basis_a[0], basis_b[0])
            if polarization != "STATED":  # (UNPOLARIZED: half in each; UNKNOWN: the same split as an estimate, its sums bounded)
                ja = jb = complex(math.sqrt(0.5))
            else:
                jx, jy = complex(beam.jones[0]), complex(beam.jones[1])  # type: ignore[index]
                jz = -(float(d[0]) * jx + float(d[1]) * jy) / float(d[2])  # (the field is transverse to d)
                norm = math.sqrt(abs(jx) ** 2 + abs(jy) ** 2 + abs(jz) ** 2)
                if norm == 0.0:
                    raise ModulatorFieldError(BEAM_INVALID, f"beam {beam.label!r}: its Jones vector is zero")
                ja = (jx * light.basis[0][0] + jy * light.basis[0][1] + jz * light.basis[0][2]) / norm
                jb = (jx * light.basis[1][0] + jy * light.basis[1][1] + jz * light.basis[1][2]) / norm
            if matrix is not None:
                _matrix_fields(light, matrix, ja, jb, g, intensity, fill, power)
            else:
                # (a component the beam does not carry has no light: its field is never built. The modulated one takes the
                # moments' own memory, which nothing else reads after it)
                orthogonal = jb * g if jb != 0.0 else None
                if ja != 0.0:
                    g *= ja * transmission
                    light.fields.append(_Field("field_a", _moment_states(g, (alpha0, beta0), orders)))
                if orthogonal is not None:
                    light.fields.append(_Field("field_b", _moment_states(orthogonal, (alpha0, beta0), orders)))
                weighted = float(np.sum(intensity * (amplitude * amplitude))) / float(np.sum(intensity)) if power > 0.0 else 0.0
                if light.open_split:
                    light.fractions = {"modulated": None, "orthogonal": None}
                    light.fraction_bounds = {"modulated": [0.0, fill * weighted], "orthogonal": [0.0, fill]}
                else:
                    light.fractions = {"modulated": fill * abs(ja) ** 2 * weighted, "orthogonal": fill * abs(jb) ** 2}
        else:
            outgoing = {"on": _reflect(d, on_n), "off": _reflect(d, off_n)}
            light.directions.update({name: [float(o[0]), float(o[1]), float(o[2])] for name, o in outgoing.items()})
            off_values = g * ~state
            g *= state  # (the on state takes the moments' own memory, which nothing else reads after it)
            states = (_moment_states(g, (float(outgoing["on"][0]), float(outgoing["on"][1])), orders, 0)
                      + _moment_states(off_values, (float(outgoing["off"][0]), float(outgoing["off"][1])), orders, 1))
            light.fields.append(_Field("field", states))
            on = float(np.sum(intensity * state)) / float(np.sum(intensity)) if power > 0.0 else 0.0
            light.fractions = {"on": fill * on, "off": fill * (1.0 - on)}
        # (the moments are kept only where the polarization's forms need them, _ratio: the fields hold their own)
        moments = g if light.open_split and matrix is not None and matrix.coupled else None
        del g
        for f in light.fields:
            f.power = math.fsum(float(np.sum((s.values * np.conj(s.values)).real)) for s in f.states) * aperture[0] * aperture[1]
            if f.power <= 0.0:
                continue
            error = 0.0  # (relative: of the field's integral and, for a DMD, of each state's own)
            if sub is not None:
                f.states = [part for s in f.states for part in _split(s, sub) if bool(np.any(part.values != 0.0))]
            else:
                f.states = [s for s in f.states if bool(np.any(s.values != 0.0))]
            if sub is not None and sub.oversampling != (1, 1):
                levels = _subpixel_propagating_total(f.states, (alpha0, beta0), device, sub, wavelength, k)
            else:  # (one sample per pixel: the per-pixel arithmetic, the same to the bit)
                # (through stated reflection matrices every pair is taken: the bounds over the polarizations, _ratio, take them
                # all, and a stated polarization's values lie inside them to rounding)
                terms = _propagating_terms(f.states, (alpha0, beta0), device, aperture, wavelength, omit=matrix is None)
                if len({st.group for st in f.states}) > 1:
                    error = _conserve_per_state(f.states, terms, (alpha0, beta0), device, aperture, wavelength)
                levels = _propagating_total(f.states, terms, device, aperture, wavelength)
                omitted = _omitted(f.states, terms, device, aperture, wavelength)
                if omitted > 0.0:
                    error = max(error, _relative(levels) + omitted / float(levels[0]) if levels[0] > 0.0 else math.inf)
            total, error = float(levels[0]), max(error, _relative(levels))
            f.kappa = f.power / total if total != 0.0 else 0.0
            if total <= NORMALIZATION_ROUNDING * f.power:
                # (a field the quadrature finds no propagating light in: its kappa, and every value it scales, is not a power)
                light.unresolved.append({"beam": beam.label, "field": f.name, "cause": FIELD_NOT_PROPAGATING,
                                         "propagating_over_power": total / f.power, "intervals_hold": False})
            elif error > NORMALIZATION_RTOL:
                light.unresolved.append({"beam": beam.label, "field": f.name, "cause": QUADRATURE_NOT_CONVERGED,
                                         "propagating_over_power": total / f.power, "relative_error_estimate": error, "intervals_hold": False})
        if light.open_split and matrix is not None and matrix.coupled:
            # (each output's kappa depends on the polarization: its range bounds the summed powers, _maps. The intervals come from
            # these forms, not from the halves' own kappas: they hold whatever those are)
            assert moments is not None
            light.ratios = {output: _ratio(first * moments, second * moments, (alpha0, beta0), device, aperture, wavelength, k, sub, orders)
                            for output, first, second in (("a", matrix.aa, matrix.ab), ("b", matrix.ba, matrix.bb))}
            for record in light.unresolved:
                record["intervals_hold"] = True
            light.unresolved.extend(_null_record(beam.label, output, ratio) for output, ratio in light.ratios.items()
                                    if ratio is not None and (ratio.unresolved or ratio.error > NORMALIZATION_RTOL))
        light.fields = [f for f in light.fields if f.power > 0.0]
        lights.append(light)
    return lights


#: The relative size, ``lambda_0 / lambda_1``, of the smaller eigenvalue of an output's propagating form ``T`` at or below which
#: ``_ratio`` takes the output as carrying one field (``_Residual``); above it the pair ``(P, T)`` is positive definite to well
#: past rounding and ``_ratio`` takes ``kappa`` over its generalized eigenvalues. ``T``'s entries come from four propagating
#: integrals and carry an absolute error of a few ``eps * lambda_1`` (the cross term by polarization, its Stokes values by
#: ``m_0 + m . s``), so ``lambda_0`` and ``T(s)`` near its null are meaningful once ``lambda_0`` is hundreds of ``eps
#: lambda_1``: there a form error ``delta`` moves ``v`` by about ``delta`` times ``kappa`` and ``Q / T``, both of order one, and
#: ``T`` stays positive on every cell. Below it ``T`` is of rank one to rounding but ``kappa`` still moves by up to about
#: ``sqrt(lambda_0 / lambda_1)``, which ``_Residual`` bounds explicitly.
KAPPA_RANK_FLOOR = 512.0 * float(np.finfo(np.float64).eps)
#: How far, relative to the largest value it can take, a summed power's interval over the polarizations of a beam through a
#: coupling matrix may exceed that power's exact extremes (``_polarization_extremes``); it never falls inside them.
POLARIZATION_BOUND_RTOL = 1e-8
#: The most sphere cells ``_polarization_extremes`` bounds at once (the quarters of those whose bounds reach furthest), and the
#: most rounds of them: past the last it keeps the bound it holds (still an enclosure, only less tight).
POLARIZATION_BOUND_MAX_CELLS = 4096
POLARIZATION_BOUND_MAX_ROUNDS = 40
#: The cells ``_polarization_extremes`` starts from: rows in the polar angle by columns in the azimuth of the Stokes sphere.
POLARIZATION_BOUND_START_CELLS = (8, 16)


def _stokes(a: Any, b: Any, x: Any) -> Array:
    """The Hermitian form ``[[a, x], [conj x, b]]`` of a unit polarization ``J = (j_a, j_b)`` as a function of its Stokes vector
    ``s = (|j_a|^2 - |j_b|^2, 2 Re(conj j_a j_b), 2 Im(conj j_a j_b))`` on the unit sphere: ``J^H Q J = m_0 + m . s`` with
    ``m = (0.5 (a + b), 0.5 (a - b), Re x, -Im x)`` (returned as ``(m_0, m_1, m_2, m_3)``)."""

    a, b, x = float(np.real(a)), float(np.real(b)), complex(x)
    return np.array([0.5 * (a + b), 0.5 * (a - b), x.real, -x.imag])


@dataclass(frozen=True)
class _Residual:
    """How far an output whose propagating form is of rank one to rounding (``_ratio``) moves its share ``v_o(J) = kappa(J)
    Q(J)`` of a summed power from ``kappa_1 Q(J)``, ``kappa_1`` the constant it is taken at. In the frame of ``T``'s
    eigenvectors, ``J = alpha u_1 + beta u_0`` (``frame`` their columns, ``u_0`` then ``u_1``), the output's field is ``alpha
    h_1 + beta h_0`` and its forms, each recomputed from ``h_1`` and ``h_0`` so that every entry keeps its accuracy relative to
    the fields it couples, are ``T = [[d_1, t_10], [conj t_10, d_0]]``, ``P = [[p_1, p_10], [conj p_10, p_0]]`` and ``N = P -
    kappa_1 T = [[n_11, n_10], [conj n_10, n_00]]`` (``n_11`` rounding; the fields store the moduli of the off-diagonal entries).
    With ``a = |alpha|``, ``b = |beta|``, on each piece of a partition of ``a`` in ``[0, 1]`` (each factor at its worst end of
    the piece) the least of two bounds holds:

    * the forms': ``|kappa(J) - kappa_1| = |N(J)| / T(J) <= (a^2 |n_11| + 2 a b |n_10| + b^2 |n_00|) / (a^2 d_1 + b^2 d_0 - 2 a
      b |t_10|)``, at most ``spread`` (the generalized eigenvalues' furthest from ``kappa_1``), times ``Q(J) <= (a sqrt(Q(u_1)) +
      b sqrt(Q(u_0)))^2`` (``Q`` non-negative). Where ``d_0`` is not positive, ``T`` cannot resolve ``h_0`` (its quadrature
      puts ``h_0``'s propagating integral at or below zero; ``-d_0`` is at least how far it is from the non-negative form it
      approximates) and ``|d_0|`` is taken off ``T(J)`` once more; a piece on which that lower bound of ``T`` is not positive has
      no finite forms' bound;
    * power conservation's: the normalization makes the output's propagating total its power on the apertures, so a summed
      power never holds more of the output than all of it, ``0 <= v_o(J) <= delivered P(J)`` (``delivered`` the factor that
      turns the output's power on the apertures into its relative power, ``_output_forms``), whatever ``T`` and ``Q`` are near
      ``h_0``; with ``0 <= kappa_1 Q(J)``, ``|v_o(J) - kappa_1 Q(J)| <= max(delivered P(J), kappa_1 Q(J))``, ``P(J) <= a^2 p_1 + 2
      a b |p_10| + b^2 p_0``.

    The second keeps the bound finite where ``T(J)`` vanishes near ``u_0`` (an ``h_0`` that is nearly evanescent, ``d_0`` zero
    or not resolved), where the first does not: there ``v_o`` is the output's power ``P(J)`` times the share of its own few
    propagating directions in the summed power, which ``T`` and ``Q`` cannot resolve. ``rounding`` (relative to ``kappa_1``) is
    added where ``h_0`` is only the rounding of the combination that makes it (``RANK_FIELD_ROUNDING``): its forms then no
    longer say how a stated polarization's own rounding moves ``kappa``, which stays within that."""

    frame: CArray
    kappa: float
    d1: float
    d0: float
    t10: float
    p1: float
    p0: float
    p10: float
    n11: float
    n10: float
    n00: float
    spread: float
    rounding: float = 0.0
    cross: complex = 0j  # (t_10 itself: T(J) = a^2 d_1 + b^2 d_0 + 2 Re(conj(alpha) beta t_10))

    @property
    def moves(self) -> bool:
        """Whether the forms say ``kappa`` moves at all (else only ``rounding`` widens ``kappa_1``)."""

        return not (self.n11 == 0.0 and self.n10 == 0.0 and self.n00 == 0.0)

    def roots(self, q: Array) -> tuple[float, float, float]:
        """``(sqrt(Q(u_0)), sqrt(Q(u_1)), allowance)``: ``Q`` at ``T``'s eigenvectors from its Stokes form ``q``, each with the
        rounding allowance ``RESIDUAL_STOKES_ROUNDING`` of ``q``'s size (the allowance itself is the third)."""

        allowance = RESIDUAL_STOKES_ROUNDING * (abs(float(q[0])) + float(np.sqrt(np.sum(q[1:] ** 2))))
        root_0, root_1 = (math.sqrt(max(float(q[0] + q[1:] @ _stokes_of(self.frame[:, i])), 0.0) + allowance) for i in (0, 1))
        return root_0, root_1, allowance

    def reach(self, a_lo: Array, a_hi: Array, q_most: Array) -> Array:
        """The forms' bound on ``|kappa(J) - kappa_1| Q(J)`` over the polarizations with ``a = |J . u_1|`` in ``[a_lo, a_hi]``,
        ``q_most`` the most ``Q`` takes there: ``inf`` where ``T``'s lower bound there is not positive and ``spread`` is not
        finite, ``0`` where ``q_most`` is (``v_o = kappa Q`` is then zero whatever ``kappa`` is: never ``0 * inf``)."""

        b_hi = np.sqrt(np.maximum(1.0 - a_lo * a_lo, 0.0))
        n_most = a_hi * a_hi * self.n11 + 2.0 * a_hi * b_hi * self.n10 + b_hi * b_hi * self.n00
        t_least = self.t_least(a_lo, a_hi)
        ratio = np.full(np.shape(t_least), self.spread)
        positive = t_least > 0.0
        ratio[positive] = np.minimum(n_most[positive] / t_least[positive], self.spread)
        moved = np.zeros(np.shape(t_least))
        lit = q_most > 0.0
        moved[lit] = q_most[lit] * ratio[lit]
        return moved

    def power_most(self, a_lo: Array, a_hi: Array) -> Array:
        """The most of the output's power on the apertures, ``P(J) <= a^2 p_1 + 2 a b |p_10| + b^2 p_0``, over ``a`` in ``[a_lo,
        a_hi]``, widened by ``RESIDUAL_MARGIN``."""

        b_hi = np.sqrt(np.maximum(1.0 - a_lo * a_lo, 0.0))
        return (a_hi * a_hi * self.p1 + 2.0 * a_hi * b_hi * self.p10 + b_hi * b_hi * self.p0) * (1.0 + RESIDUAL_MARGIN)

    def bound(self, q: Array, delivered: float) -> float:
        """The most of ``|v_o(J) - kappa_1 Q(J)|`` over the unit polarizations, ``q`` the Stokes form of ``Q`` (``_stokes``) and
        ``delivered`` the output's relative power per unit of its power on the apertures (``_Ratio.delivered``): on each piece
        of a partition of ``a`` the least of the forms' bound (``reach``) and power conservation's, ``max(delivered P(J),
        kappa_1 Q(J))``. Finite whenever ``delivered`` is; never ``nan``."""

        root_0, root_1, _allowance = self.roots(q)
        noise = self.rounding * (root_0 + root_1) ** 2
        if not self.moves:
            return noise
        if self.d0 > 0.0:
            start = RESIDUAL_FIRST_PIECE * math.sqrt(self.d0 / self.d1)
        else:  # (T(J) > 0 needs a^2 d_1 above |d_0| and rounding: start well below that)
            start = RESIDUAL_FIRST_PIECE * math.sqrt(max(-self.d0, KAPPA_RANK_FLOOR * self.d1) / self.d1)
        a = np.concatenate([[0.0], np.geomspace(max(start, RESIDUAL_SMALLEST_PIECE), 1.0, RESIDUAL_BOUND_PIECES)])
        a_lo, a_hi = a[:-1], a[1:]
        q_most = (a_hi * root_1 + np.sqrt(np.maximum(1.0 - a_lo * a_lo, 0.0)) * root_0) ** 2
        conserved = np.maximum(delivered * self.power_most(a_lo, a_hi) if math.isfinite(delivered) else np.full(a_lo.size, math.inf),
                               self.kappa * q_most)
        return float(np.max(np.minimum(self.reach(a_lo, a_hi, q_most), conserved))) * (1.0 + RESIDUAL_MARGIN) + noise

    def on_caps(self, q: Array, delivered: float, power: Array, centres: Array, radius: Array, widen: float) -> dict[str, Array]:
        """``v_o`` on each cap (``_share_on_caps``; ``q`` / ``power`` the Stokes forms of ``Q`` and ``P``) as ``v_o = P(J) w(J)``,
        ``w = Q / T`` the share of the output's propagating light in the summed power: ``w = w_1 + M(J) / (d_1 T(J))`` with ``w_1
        = Q(u_1) / d_1`` and ``M = d_1 Q - Q(u_1) T`` (zero on ``u_1``; ``|M(J)| <= 2 a b |m_10| + b^2 |m_00|``, its entries in
        ``T``'s frame), so ``v_o = w_1 P(J) + P(J) (w(J) - w_1)``: linear in the Stokes vector (``linear``, exact over the cap)
        plus at most ``P``'s most times ``|M| / (d_1 T)`` over the cap (``slack``, ``a``'s range over the cap exact from ``a^2 =
        |J . u_1|^2``, linear in the Stokes vector). A cap takes instead ``kappa_1 Q(J)`` with ``widen`` (``bound``, over the
        whole sphere) where that slack is the smaller (``constant``), and where neither is finite (``T`` not bounded below on the
        cap) or less than power conservation's ``0 <= v_o <= delivered P`` (``P``'s range exact), the latter (``held``: ``high``).
        ``centre_low`` / ``centre_high`` bound ``v_o`` at each centre by all three. Never ``nan``."""

        u1, u0 = self.frame[:, 1], self.frame[:, 0]
        along = _stokes(abs(u1[0]) ** 2, abs(u1[1]) ** 2, u1[0] * np.conj(u1[1]))
        form = np.array([[q[0] + q[1], q[2] - 1j * q[3]], [q[2] + 1j * q[3], q[0] - q[1]]], dtype=np.complex128)
        q11, q00 = float((np.conj(u1) @ form @ u1).real), float((np.conj(u0) @ form @ u0).real)
        q10 = complex(np.conj(u1) @ form @ u0)
        _root_0, _root_1, allowance = self.roots(q)
        share = q11 / self.d1
        m10, m00 = abs(self.d1 * q10 - q11 * self.cross), abs(self.d1 * q00 - q11 * self.d0)
        error = 2.0 * (self.d1 * allowance + abs(q11) * RESIDUAL_STOKES_ROUNDING * (self.d1 + self.p1 + self.p0))
        cap = delivered * (1.0 + RESIDUAL_MARGIN)

        def deviation(c: Array, r: Any) -> tuple[Array, Array, Array, Array]:
            a2_low, a2_high = _linear_range(along[0], along[1:], c, r)
            a_lo, a_hi = np.sqrt(np.clip(a2_low, 0.0, 1.0)), np.sqrt(np.clip(a2_high, 0.0, 1.0))
            b_hi = np.sqrt(np.maximum(1.0 - a_lo * a_lo, 0.0))
            m_most = 2.0 * a_hi * b_hi * m10 + b_hi * b_hi * m00 + error
            t_least = self.t_least(a_lo, a_hi)
            e = np.full(np.shape(m_most), math.inf)
            e[m_most == 0.0] = 0.0
            fine = (m_most > 0.0) & (t_least > 0.0)
            e[fine] = m_most[fine] / (self.d1 * t_least[fine]) * (1.0 + RESIDUAL_MARGIN)
            p_low, p_high = _linear_range(power[0], power[1:], c, r)
            return e, np.maximum(p_low, 0.0), np.maximum(p_high, 0.0), share * (power[0] + c @ power[1:])

        e, _p_low, p_high, _at = deviation(centres, radius)
        slack = np.full(np.shape(e), math.inf)
        finite = np.isfinite(e)
        slack[finite] = p_high[finite] * e[finite]
        constant = widen < slack
        slack = np.minimum(slack, widen)
        held_high = cap * p_high if math.isfinite(cap) else np.full(np.shape(e), math.inf)
        held = ~np.isfinite(slack) | (slack >= held_high)
        e_c, p_c, _p_c, linear_c = deviation(centres, 0.0)
        reach_c = np.full(np.shape(e_c), math.inf)
        finite_c = np.isfinite(e_c)
        reach_c[finite_c] = p_c[finite_c] * e_c[finite_c]
        kept_c = self.kappa * (q[0] + centres @ q[1:])
        most_c = cap * p_c if math.isfinite(cap) else np.full(np.shape(p_c), math.inf)
        centre_low = np.maximum(np.maximum(linear_c - reach_c, kept_c - widen), 0.0)
        centre_high = np.minimum(np.minimum(linear_c + reach_c, kept_c + widen), most_c)
        return {"share": np.array(share), "kappa": np.array(self.kappa), "held": held, "constant": constant & ~held,
                "slack": np.where(held, 0.0, slack), "high": np.where(held, held_high, 0.0),
                "centre_low": np.minimum(centre_low, centre_high), "centre_high": np.maximum(centre_low, centre_high)}

    def t_least(self, a_lo: Array, a_hi: Array) -> Array:
        """The least of ``T(J)`` over ``a`` in ``[a_lo, a_hi]`` (``reach``)."""

        b_lo, b_hi = np.sqrt(np.maximum(1.0 - a_hi * a_hi, 0.0)), np.sqrt(np.maximum(1.0 - a_lo * a_lo, 0.0))
        rounding_t = RESIDUAL_STOKES_ROUNDING * (self.d1 + self.p1 + self.p0)
        if self.d0 > 0.0:
            return a_lo * a_lo * self.d1 + b_lo * b_lo * self.d0 - 2.0 * a_hi * b_hi * self.t10 - rounding_t
        # (the computed d_0, at or below zero, taken off T once more: -d_0 is at least its quadrature's error there)
        return a_lo * a_lo * self.d1 + 2.0 * self.d0 - 2.0 * a_hi * b_hi * self.t10 - rounding_t


#: How many pieces of ``|alpha|`` in ``[0, 1]`` ``_Residual.bound`` takes: ``[0, a_1]`` and then geometric up to 1, from ``a_1 =
#: RESIDUAL_FIRST_PIECE sqrt(d_0 / d_1)`` (there ``T(J) >= b^2 d_0 - 2 a_1 |t_10|`` stays near ``d_0``, ``|t_10| <= sqrt(d_1 d_0)``)
#: or, where ``d_0`` is not positive, from ``RESIDUAL_FIRST_PIECE`` times the square root of ``max(-d_0, KAPPA_RANK_FLOOR d_1) /
#: d_1`` (below it ``T(J)`` is not resolved and power conservation bounds the share), never below ``RESIDUAL_SMALLEST_PIECE``.
RESIDUAL_BOUND_PIECES = 400
RESIDUAL_FIRST_PIECE = 1e-3
RESIDUAL_SMALLEST_PIECE = 1e-150
#: The rounding ``_Residual.bound`` allows each value of ``Q`` it evaluates from its Stokes form (a few ``eps`` of its size), and
#: the relative margin it adds to its bound and to the generalized eigenvalues' reach.
RESIDUAL_STOKES_ROUNDING = 8.0 * float(np.finfo(np.float64).eps)
RESIDUAL_MARGIN = 1e-9
#: The relative size of ``h_0`` (``sqrt(P(h_0) / (P(h_0) + P(h_1)))``) at or below which ``_rank_one`` takes it as the rounding
#: of the combination ``u_0 . (first, second)``, a few ``eps`` per value (and ``u_0`` itself good to a few ``eps``): the two
#: fields are then proportional to their own rounding, a stated polarization cannot tell them from one field, and the
#: normalization is constant to rounding, widened by ``KAPPA_RANK_FLOOR`` of ``kappa_1`` (``_Residual.rounding``).
RANK_FIELD_ROUNDING = 64.0 * float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class _Ratio:
    """An output's normalization ``kappa(s) = P(s) / T(s)`` over the polarizations (``_ratio``): ``power`` / ``total`` the Stokes
    forms (``_stokes``) of its power on the apertures and its propagating integral, or ``constant`` where the output carries one
    field to rounding (its propagating form of rank one, ``KAPPA_RANK_FLOOR``) with ``residual`` bounding how far ``kappa``
    still moves from it; ``span`` its least and most over the sphere (the pair's generalized eigenvalues; the constant's for
    one field, ``residual`` covering the rest); ``delivered`` the output's relative power per unit of its power on the
    apertures (the beam's weight over its power on the array, set by ``_output_forms``), which bounds its share of any summed
    power (``_Residual``). ``error``: the forms' error estimate, the most ``T(J)`` may be off relative to itself over the
    polarizations (of the leading field alone where ``residual`` bounds the rest). ``unresolved``: the output's null field ``h_0``
    has a propagating integral ``d_0`` the quadrature does not resolve (at or below ``NORMALIZATION_ROUNDING`` of its power on
    the apertures, or an error estimate above ``NORMALIZATION_RTOL``): the intervals still enclose the physical value."""

    power: Array
    total: Array | None
    constant: float | None
    span: tuple[float, float]
    residual: _Residual | None = None
    delivered: float = math.inf
    unresolved: bool = False
    error: float = 0.0


def _stokes_of(j: CArray) -> Array:
    """The Stokes vector ``(|j_a|^2 - |j_b|^2, 2 Re(conj j_a j_b), 2 Im(conj j_a j_b))`` of a unit polarization (``_stokes``)."""

    cross = complex(np.conj(j[0]) * j[1])
    return np.array([float(abs(j[0]) ** 2 - abs(j[1]) ** 2), 2.0 * cross.real, 2.0 * cross.imag])


def _field_total(values: CArray, centre: tuple[float, float], device: _Device, aperture: tuple[float, float], wavelength: float,
                 k: float, sub: _Sub | None, orders: tuple[tuple[int, int], ...] = ((0, 0),)) -> Array:
    """A field's propagating integral, at each sample count, exactly as ``_lights`` takes it for its normalization (zero for a
    field without light): ``values`` its aperture moments ``orders`` (``_aperture_moments``; ``[rows][columns]``: the zeroth
    alone)."""

    if not bool(np.any(values != 0.0)):
        return np.zeros(3)
    moments = _moment_states(values if values.ndim == 3 else values[None], centre, orders)
    if sub is not None:
        states = [part for s in moments for part in _split(s, sub) if bool(np.any(part.values != 0.0))]
        return _subpixel_propagating_total(states, centre, device, sub, wavelength, k)
    states = [s for s in moments if bool(np.any(s.values != 0.0))]
    return _propagating_total(states, _propagating_terms(states, centre, device, aperture, wavelength), device, aperture, wavelength)


def _ratio(first: CArray, second: CArray, centre: tuple[float, float], device: _Device, aperture: tuple[float, float],
           wavelength: float, k: float, sub: _Sub | None, orders: tuple[tuple[int, int], ...] = ((0, 0),)) -> _Ratio | None:
    """The normalization ``kappa(J) = P(J) / T(J)`` over every unit polarization ``J`` of the output field ``j_1 first + j_2
    second`` (an LCOS output through a stated matrix, ``first`` / ``second`` its fields from the incident ``a`` / ``b``, as their
    aperture moments ``orders``: sums over them are sums over the apertures, ``_aperture_moments``), as a
    stated polarization takes it (``_lights``): its power on the apertures ``P(J) = J^H P J`` and its propagating integral ``T(J)
    = J^H T J`` are both Hermitian forms in ``J`` (``T`` the real part of a sesquilinear quadrature, recovered from four
    integrals by polarization), so ``kappa`` ranges over the generalized eigenvalues of the pair ``(P, T)``. ``None``: the output
    carries no light."""

    area = aperture[0] * aperture[1]
    p11 = float(np.sum((first * np.conj(first)).real)) * area
    p22 = float(np.sum((second * np.conj(second)).real)) * area
    p12 = complex(np.sum(np.conj(first) * second)) * area

    def total(values: CArray) -> Array:
        return _field_total(values, centre, device, aperture, wavelength, k, sub, orders)

    t11, t22 = total(first), total(second)
    both = t11 + t22
    t12 = 0.5 * (total(first + second) - both) - 0.5j * (total(first + 1j * second) - both)
    forms = np.array([[t11, t12], [np.conj(t12), t22]], dtype=np.complex128)  # [2, 2, sample count]
    form_t = forms[:, :, 0]
    form_p = np.array([[p11, p12], [p12.conjugate(), p22]], dtype=np.complex128)
    eigen, vectors = np.linalg.eigh(form_t)
    if eigen[1] <= 0.0:
        return None
    if eigen[0] <= KAPPA_RANK_FLOOR * eigen[1]:
        return _rank_one(first, second, vectors, area, total, _stokes(p11, p22, p12))
    whiten = vectors / np.sqrt(eigen)[None, :]
    ratios = np.linalg.eigvalsh(np.conj(whiten.T) @ form_p @ whiten)
    # (the change of T(J) between sample counts relative to T(J), at its most over the polarizations: _estimate)
    changes = [float(np.max(np.abs(np.linalg.eigvalsh(np.conj(whiten.T) @ (forms[:, :, n] - forms[:, :, n + 1]) @ whiten)))) for n in (0, 1)]
    return _Ratio(_stokes(p11, p22, p12), _stokes(t11[0], t22[0], t12[0]), None, (float(ratios[0]), float(ratios[1])),
                  error=max(changes[0], 0.5 * changes[1]))


def _rank_one(first: CArray, second: CArray, frame: CArray, area: float, total: Any, power: Array) -> _Ratio | None:
    """``_ratio`` of an output whose propagating form is of rank one to rounding: ``kappa`` taken as the constant ``kappa_1 =
    P(u_1) / T(u_1)`` of the field ``h_1`` along ``T``'s leading eigenvector, with an explicit bound on how far it moves
    (``_Residual``). Every form entry is recomputed in that frame from ``h_1 = u_1 . (first, second)`` and ``h_0 = u_0 .
    (first, second)``: ``d_i`` the propagating integral of ``h_i`` alone and ``t_10`` by polarization with ``h_0`` scaled by
    ``s = sqrt(d_1 / d_0)`` (``T(h_1 + s h_0) = d_1 + s^2 d_0 + 2 s Re t_10``), so that ``d_0`` and ``t_10`` keep their
    accuracy relative to ``d_0`` and ``sqrt(d_1 d_0)`` however small the ratio, and ``P``'s entries are sums over the fields."""

    h1 = frame[0, 1] * first + frame[1, 1] * second
    h0 = frame[0, 0] * first + frame[1, 0] * second
    leading = total(h1)
    d1, error = float(leading[0]), _relative(leading)
    p1 = float(np.sum((h1 * np.conj(h1)).real)) * area
    if d1 <= 0.0:
        return None
    kappa = p1 / d1
    constant = _Ratio(power, None, kappa, (kappa, kappa), error=error)
    if not bool(np.any(h0 != 0.0)):  # (the output is exactly one field: kappa is constant)
        return constant
    p0 = float(np.sum((h0 * np.conj(h0)).real)) * area
    if p0 <= RANK_FIELD_ROUNDING * RANK_FIELD_ROUNDING * (p0 + p1):
        residual = _Residual(np.array(frame), kappa, d1, 0.0, 0.0, p1, p0, 0.0, 0.0, 0.0, 0.0, 0.0, KAPPA_RANK_FLOOR * kappa)
        return _Ratio(power, None, kappa, (kappa, kappa), residual, error=error)
    null = total(h0)
    d0 = float(null[0])
    p10 = complex(np.sum(np.conj(h1) * h0)) * area
    converged = _relative(null) <= NORMALIZATION_RTOL
    unresolved = d0 <= NORMALIZATION_ROUNDING * p0 or not converged  # (h_0's propagating integral not resolved)
    if not converged:
        d0 = min(d0, -_estimate(null))  # (the least it may be)
        # (h_0 radiates nothing propagating that T resolves: kappa has no finite bound near u_0, but the share does, by power
        # conservation, _Residual. t_10 by polarization at h_0's own size, an absolute error of a few eps of d_1 and p_0.)
        both = d1 + float(null[0])
        t10 = complex(total(h1 + h0)[0] - both, -(total(h1 + 1j * h0)[0] - both)) / 2.0
        residual = _Residual(np.array(frame), kappa, d1, d0, abs(t10), p1, p0, abs(p10), abs(p1 - kappa * d1), abs(p10 - kappa * t10),
                             abs(p0 - kappa * d0), math.inf, cross=t10)
        return _Ratio(power, None, kappa, (kappa, kappa), residual, unresolved=unresolved, error=error)
    scaled = math.sqrt(d1 / d0)
    both = d1 + scaled * scaled * d0
    t10 = complex(total(h1 + scaled * h0)[0] - both, -(total(h1 + 1j * scaled * h0)[0] - both)) / (2.0 * scaled)
    spread = math.inf
    rho = t10 / math.sqrt(d1 * d0)
    if abs(rho) < 1.0:
        within = np.array([[1.0, rho], [rho.conjugate(), 1.0]], dtype=np.complex128)
        relative = np.array([[p1 / d1, p10 / math.sqrt(d1 * d0)], [p10.conjugate() / math.sqrt(d1 * d0), p0 / d0]], dtype=np.complex128)
        eigen, vectors = np.linalg.eigh(within)
        if eigen[0] > 0.0:
            whiten = vectors / np.sqrt(eigen)[None, :]
            ratios = np.linalg.eigvalsh(np.conj(whiten.T) @ relative @ whiten)
            spread = max(float(ratios[1]) - kappa, kappa - float(ratios[0]), 0.0) * (1.0 + RESIDUAL_MARGIN)
    residual = _Residual(np.array(frame), kappa, d1, d0, abs(t10), p1, p0, abs(p10), abs(p1 - kappa * d1), abs(p10 - kappa * t10),
                         abs(p0 - kappa * d0), spread, cross=t10)
    return _Ratio(power, None, kappa, (kappa, kappa), residual, unresolved=unresolved, error=error)


def _linear_range(m0: Any, mv: Array, centres: Array, radius: Array) -> tuple[Array, Array]:
    """The least and the most of ``m0 + m . s`` over each spherical cap (unit ``centres`` ``(n, 3)``, angular ``radius``): ``m .
    s = |m| cos(angle(m, s))``, and the angle from ``m`` ranges over the cap's angle from it plus or minus its radius. ``m0`` /
    ``mv`` one form (``()`` / ``(3,)``) or one per cap (``(n,)`` / ``(n, 3)``)."""

    norm = np.sqrt(np.sum(mv * mv, axis=-1))
    safe = np.where(norm > 0.0, norm, 1.0)
    angle = np.arccos(np.clip(np.sum(centres * mv, axis=-1) / safe, -1.0, 1.0))
    return m0 + norm * np.cos(np.minimum(angle + radius, math.pi)), m0 + norm * np.cos(np.maximum(angle - radius, 0.0))


def _share_on_caps(terms: list[tuple[_Ratio, Array]], centres: Array, radius: Array) -> tuple[Array, Array, Array, Array]:
    """``v``'s least and most at each cap's centre ``c`` and over the cap (``_polarization_extremes``). With ``kappa(s) =
    kappa(c) + N(s) / T(s)``, ``N = P - kappa(c) T`` linear in ``s`` and zero at ``c``, and ``w = Q / T``, each output's share is
    exactly ``kappa(c) Q(s) + w(c) N(s) + N(s) (w(s) - w(c))``: the first two terms are linear in ``s`` (their sum's range over
    the cap is exact, ``_linear_range``) and the last is bounded by ``max |N|`` times ``max |w - w(c)|`` (``Q`` and ``T`` each in
    its exact range, ``T`` positive), of second order in the cap's radius. An output taken as one field whose normalization
    still moves (``_Residual.moves``) enters with its own least and most (``_Residual.on_caps``); every other output's value at
    ``c`` is exact."""

    count = centres.shape[0]
    value, m0, mv, rest = np.zeros(count), np.zeros(count), np.zeros((count, 3)), np.zeros(count)
    value_low, value_high, extra_low, extra_high = np.zeros(count), np.zeros(count), np.zeros(count), np.zeros(count)
    for ratio, q in terms:
        q_at = q[0] + centres @ q[1:]
        if ratio.total is None and ratio.residual is not None and ratio.residual.moves:
            cells = ratio.residual.on_caps(q, ratio.delivered, ratio.power, centres, radius, ratio.residual.bound(q, ratio.delivered))
            constant = cells["constant"]
            linear = ~cells["held"] & ~constant
            value_low += cells["centre_low"]
            value_high += cells["centre_high"]
            m0[linear] += float(cells["share"]) * ratio.power[0]
            mv[linear] += float(cells["share"]) * ratio.power[1:][None, :]
            m0[constant] += float(cells["kappa"]) * q[0]
            mv[constant] += float(cells["kappa"]) * q[1:][None, :]
            rest += cells["slack"]
            extra_high += cells["high"]  # (held: between zero and delivered P on the cap)
            continue
        if ratio.total is None:
            value += ratio.constant * q_at
            m0 += ratio.constant * q[0]
            mv += ratio.constant * q[1:][None, :]
            continue
        p, t = ratio.power, ratio.total
        t_at = t[0] + centres @ t[1:]
        kappa = (p[0] + centres @ p[1:]) / t_at
        share = q_at / t_at
        n0, nv = p[0] - kappa * t[0], p[1:][None, :] - kappa[:, None] * t[1:][None, :]
        value += kappa * q_at
        m0 += kappa * q[0] + share * n0
        mv += kappa[:, None] * q[1:][None, :] + share[:, None] * nv
        n_low, n_high = _linear_range(n0, nv, centres, radius)
        q_low, q_high = _linear_range(q[0], q[1:], centres, radius)
        t_low, t_high = _linear_range(t[0], t[1:], centres, radius)
        # (``T`` is positive on every cell above ``KAPPA_RANK_FLOOR``; a cell it could not hold positive gets no finite bound)
        w_low = np.maximum(q_low, 0.0) / t_high
        w_high = np.divide(np.maximum(q_high, 0.0), t_low, out=np.full(t_low.shape, math.inf), where=t_low > 0.0)
        reach = np.maximum(np.abs(n_low), np.abs(n_high))
        # (no reach: N is zero on the cell and so is that term, whatever w does; never 0 * inf)
        rest += np.multiply(reach, np.maximum(w_high - share, share - w_low), out=np.zeros(count), where=reach > 0.0)
    low, high = _linear_range(m0, mv, centres, radius)
    return value + value_low, value + value_high, low - rest + extra_low, high + rest + extra_high


def _polarization_extremes(terms: list[tuple[_Ratio, Array]]) -> tuple[float, float]:
    """The least and the most over every unit polarization (Stokes ``s`` on the sphere) of ``v(s) = sum_o kappa_o(s) Q_o(s)``,
    the share an LCOS beam through a coupling matrix puts into a summed power: each output ``o`` with its normalization
    ``kappa_o`` (``_Ratio``) and its summed form ``Q_o`` (``_stokes``, non-negative). An enclosure: with ``kappa_o`` between its
    generalized eigenvalues, ``v`` lies between ``sum_o kappa_lo Q_o`` and ``sum_o kappa_hi Q_o``, whose extremes are exact;
    within that, a branch and bound over cells of the sphere (spherical rectangles, each within a cap about its centre) bounds
    ``v`` on each cell (``_share_on_caps``), keeps the best centre value found and refines every cell whose bound still exceeds
    it by more than ``POLARIZATION_BOUND_RTOL`` of the scale. An output that carries one field to rounding (``KAPPA_RANK_FLOOR``)
    enters with its constant ``kappa_1``, and the result is widened by the most its ``|kappa_o - kappa_1| Q_o`` can reach
    (``_Residual.bound``). The result holds every ``v(s)``, and exceeds the exact extremes by at most that tolerance and those
    widenings unless the refinement limits stop it."""

    def combined(kappas: list[float]) -> Array:
        form = np.zeros(4)
        for kappa, (_ratio_o, q) in zip(kappas, terms):
            form = form + kappa * q
        return form

    low_form, high_form = combined([r.span[0] for r, _q in terms]), combined([r.span[1] for r, _q in terms])
    least = float(low_form[0] - math.sqrt(float(np.sum(low_form[1:] ** 2))))
    most = float(high_form[0] + math.sqrt(float(np.sum(high_form[1:] ** 2))))
    widen = math.fsum(r.residual.bound(q, r.delivered) for r, q in terms if r.residual is not None)
    scale = max(abs(most), abs(least))
    moving = any(r.residual is not None and r.residual.moves for r, _q in terms)
    if scale == 0.0 or (all(r.total is None for r, _q in terms) and not moving):  # (no light, or v linear in s)
        return least - widen, most + widen
    # (the search takes a moving output with its own bounds on each cell, so it only adds the rounding widenings)
    fixed = math.fsum(r.residual.bound(q, r.delivered) for r, q in terms if r.residual is not None and not r.residual.moves)
    tolerance = POLARIZATION_BOUND_RTOL * scale
    return (max(least - widen, _search(terms, -1.0, tolerance) - fixed), min(most + widen, _search(terms, 1.0, tolerance) + fixed))


def _search(terms: list[tuple[_Ratio, Array]], sign: float, tolerance: float) -> float:
    """The most of ``v`` (``sign`` 1) or the least (``sign`` -1) over the sphere, from above / below (``_polarization_extremes``)."""

    rows, columns = POLARIZATION_BOUND_START_CELLS
    theta = np.repeat(np.arange(rows) * (math.pi / rows), columns)
    phi = np.tile(np.arange(columns) * (math.tau / columns), rows)
    d_theta, d_phi = np.full(theta.size, math.pi / rows), np.full(theta.size, math.tau / columns)
    best = reached = -math.inf  # (reached: the most any cell done with may hold)
    open_cells = np.empty((5, 0))  # (theta, phi, d_theta, d_phi and the bound of every cell still to refine)
    for _round in range(POLARIZATION_BOUND_MAX_ROUNDS):
        mid_t, mid_p = theta + 0.5 * d_theta, phi + 0.5 * d_phi
        sin_t = np.sin(mid_t)
        centres = np.stack([np.cos(mid_t), sin_t * np.cos(mid_p), sin_t * np.sin(mid_p)], axis=1)
        # (a point of the cell is within d_theta / 2 along its meridian, then within sin(theta) d_phi / 2 along its parallel)
        top = np.where((theta <= 0.5 * math.pi) & (theta + d_theta >= 0.5 * math.pi), 1.0, np.maximum(np.sin(theta), np.sin(theta + d_theta)))
        radius = 0.5 * d_theta + 0.5 * d_phi * top
        value_low, value_high, low_v, high_v = _share_on_caps(terms, centres, radius)
        # (best: a value v certainly reaches, at a centre: the least there that the centre's bounds allow)
        best = max(best, float(np.max(value_low if sign > 0.0 else -value_high)))
        open_cells = np.concatenate([open_cells, np.stack([theta, phi, d_theta, d_phi, high_v if sign > 0.0 else -low_v])], axis=1)
        settled = open_cells[4] <= best + tolerance
        reached = max(reached, best, float(np.max(open_cells[4], initial=-math.inf, where=settled)))
        open_cells = open_cells[:, ~settled]
        if open_cells.shape[1] == 0:
            return sign * reached
        order = np.argsort(-open_cells[4], kind="stable")
        chosen, open_cells = open_cells[:, order[:POLARIZATION_BOUND_MAX_CELLS // 4]], open_cells[:, order[POLARIZATION_BOUND_MAX_CELLS // 4:]]
        theta, phi, d_theta, d_phi, bounds = chosen[0], chosen[1], 0.5 * chosen[2], 0.5 * chosen[3], chosen[4]
        theta = np.concatenate([theta, theta + d_theta, theta, theta + d_theta])
        phi = np.concatenate([phi, phi, phi + d_phi, phi + d_phi])
        d_theta, d_phi = np.tile(d_theta, 4), np.tile(d_phi, 4)
    return sign * max(reached, float(np.max(bounds)))  # (the cells last chosen, whose quarters are not bounded yet, reach furthest)


def _row_interval(first: CArray, second: CArray, weight: Array) -> tuple[float, float, float]:
    """``(lower, upper, mean)``: the extreme eigenvalues of the weighted Hermitian form ``<r^H r>`` of the rows ``r = (first,
    second)`` over the pixels (``weight`` the incident irradiance) and its mean eigenvalue (half its trace): the share of the
    incident power a unit polarization ``J`` puts into ``r . J`` ranges over ``[lower, upper]``."""

    total = float(np.sum(weight))
    p = float(np.sum(weight * (first * np.conj(first)).real)) / total
    q = float(np.sum(weight * (second * np.conj(second)).real)) / total
    off = complex(np.sum(weight * np.conj(first) * second)) / total
    mean, half = 0.5 * (p + q), math.sqrt(0.25 * (p - q) ** 2 + abs(off) ** 2)
    return max(mean - half, 0.0), mean + half, mean


def _matrix_fields(light: _Light, matrix: JonesLevels, ja: complex, jb: complex, g: CArray, intensity: Array, fill: float, power: float) -> None:
    """The fields and fractions of an LCOS beam on pixels that state their reflection matrices (module docstring, step 4):
    of a stated polarization, the coherent outputs ``field_a = (aa j_a + ab j_b) g`` and ``field_b = (ba j_a + bb j_b) g``;
    of an unpolarized beam, or one of unknown polarization (taken as unpolarized, its sums bounded), the incoherent
    halves from each incident polarization: ``field_a = aa g / sqrt 2`` and ``field_b = bb g / sqrt 2`` and, where the matrix
    couples them, ``field_ab = ab g / sqrt 2`` (the a output from the incident b) and ``field_ba = ba g / sqrt 2``."""

    centre = (float(light.direction[0]), float(light.direction[1]))
    if light.polarization == "STATED":
        outputs = [("field_a", (matrix.aa * ja + matrix.ab * jb) * g), ("field_b", (matrix.ba * ja + matrix.bb * jb) * g)]
    else:
        half = math.sqrt(0.5)
        outputs = [("field_a", half * matrix.aa * g), ("field_b", half * matrix.bb * g)]
        if matrix.coupled:
            outputs += [("field_ab", half * matrix.ab * g), ("field_ba", half * matrix.ba * g)]
    for name, values in outputs:
        light.fields.append(_Field(name, _moment_states(values, centre, light.orders)))
    if power <= 0.0:
        light.fractions = {"modulated": 0.0, "orthogonal": 0.0}
        return

    def share(values: CArray) -> float:
        return float(np.sum(intensity * (values * np.conj(values)).real)) / float(np.sum(intensity))

    if light.polarization == "STATED":
        light.fractions = {"modulated": fill * share(matrix.aa * ja + matrix.ab * jb), "orthogonal": fill * share(matrix.ba * ja + matrix.bb * jb)}
        return
    low_a, high_a, mean_a = _row_interval(matrix.aa, matrix.ab, intensity)
    low_b, high_b, mean_b = _row_interval(matrix.ba, matrix.bb, intensity)
    if not light.open_split:
        light.fractions = {"modulated": fill * mean_a, "orthogonal": fill * mean_b}
        return
    light.fractions = {"modulated": None, "orthogonal": None}
    light.fraction_bounds = {"modulated": [fill * low_a, fill * high_a], "orthogonal": [fill * low_b, fill * high_b]}
    # (the delivered share J^H <M^H M> J: its columns' form)
    total = float(np.sum(intensity))
    col_a = float(np.sum(intensity * ((matrix.aa * np.conj(matrix.aa)).real + (matrix.ba * np.conj(matrix.ba)).real))) / total
    col_b = float(np.sum(intensity * ((matrix.ab * np.conj(matrix.ab)).real + (matrix.bb * np.conj(matrix.bb)).real))) / total
    cross = complex(np.sum(intensity * (np.conj(matrix.aa) * matrix.ab + np.conj(matrix.ba) * matrix.bb))) / total
    light.delivered_half_width = fill * math.sqrt(0.25 * (col_a - col_b) ** 2 + abs(cross) ** 2)


def _weights(lights: list[_Light]) -> str:
    """Each beam's share of the light on the array (its power times its fraction on the array); ``STATED`` when every
    beam's power is stated, ``UPPER_BOUNDS`` when a bound stands in for one."""

    basis = STATED
    raw = []
    for light in lights:
        beam = light.beam
        power = beam.power_w if beam.power_w is not None else beam.power_upper_w
        if beam.power_w is None:
            basis = UPPER_BOUNDS
        if power is None:
            if len(lights) > 1:
                raise ModulatorFieldError(BEAM_POWER_UNKNOWN, f"beam {beam.label!r} states no power and no bound: several beams add "
                                                              "in proportion to their powers")
            power = 1.0
        raw.append(power * light.power_on_array)
    total = math.fsum(raw)
    if total <= 0.0:
        raise ModulatorFieldError(NO_LIGHT_ON_ARRAY, "no beam's power reaches the pixel array")
    for light, value in zip(lights, raw):
        light.weight = value / total
    return basis


def _normalization(lights: list[_Light], device: _Device) -> dict[str, Any]:
    """How absolute values follow from relative ones (module docstring)."""

    known = [light.beam.power_w for light in lights]
    upper = [light.beam.power_w if light.beam.power_w is not None else light.beam.power_upper_w for light in lights]
    reflectance = device.reflectance
    reasons = []
    if reflectance is None:
        reasons.append(REFLECTANCE_NOT_STATED)
    if any(p is None for p in known):
        reasons.append(INCIDENT_POWER_UNKNOWN)
    incident = None if any(p is None for p in known) else math.fsum(p * light.power_on_array for p, light in zip(known, lights))  # type: ignore[operator]
    incident_upper = None if any(p is None for p in upper) else math.fsum(p * light.power_on_array for p, light in zip(upper, lights))  # type: ignore[operator]
    if not reasons:
        state, scale, upper_scale = KNOWN, incident * reflectance, None  # type: ignore[operator]
    elif incident_upper is not None:
        state, scale, upper_scale = BOUNDED, None, incident_upper * (1.0 if reflectance is None else reflectance)
    else:
        state, scale, upper_scale = UNAVAILABLE, None, None
    return {"relative": "fraction of the power incident on the pixel array",
            "density": "gamma |F|^2, each field's total over the propagating directions equal to its power on the active apertures",
            "absolute_state": state, "absolute_reasons": reasons if state != KNOWN else [], "absolute_scale_W": scale,
            "absolute_upper_scale_W": upper_scale, "reflectance": reflectance, "incident_power_on_array_W": incident,
            "incident_power_on_array_upper_W": incident_upper}


def _absolute(relative: float, normalization: dict[str, Any], bounds: list[float | None] | None = None) -> dict[str, Any]:
    """The absolute power of a relative one; of one bounded over the polarization (``bounds``, an open side ``None``) its
    interval."""

    def scaled(side: float | None, scale: float) -> float | None:
        return None if side is None else side * scale

    if bounds is not None:
        if normalization["absolute_state"] == KNOWN:
            return {"absolute_lower_W": scaled(bounds[0], normalization["absolute_scale_W"]),
                    "absolute_upper_W": scaled(bounds[1], normalization["absolute_scale_W"])}
        if normalization["absolute_state"] == BOUNDED:
            return {"absolute_upper_W": scaled(bounds[1], normalization["absolute_upper_scale_W"])}
        return {}
    if normalization["absolute_state"] == KNOWN:
        return {"absolute_W": relative * normalization["absolute_scale_W"]}
    if normalization["absolute_state"] == BOUNDED:
        return {"absolute_upper_W": relative * normalization["absolute_upper_scale_W"]}
    return {}


@dataclass
class _Spread:
    """How far an LCOS beam of unknown polarization can put a summed density from its estimate (``_maps``). Without coupling,
    ``diff`` the density of its light from the incident ``a`` less that from the incident ``b`` (``0.5 (A - B)`` of ``_spread``).
    Through a stated matrix that couples the polarizations, ``mean`` the beam's estimate density and per output its
    normalization (``_Ratio``) and the densities ``(A, B, X)`` of its 2 x 2 form ``Q_o = [[A, X], [conj X, B]]`` in the
    polarization (``_output_forms``)."""

    diff: Array | None = None
    mean: Array | None = None
    outputs: list[tuple[_Ratio, tuple[Array, Array, CArray]]] = field(default_factory=list)

    def interval(self, select: Any = None, scale: float = 1.0) -> tuple[float, float]:
        """How far below and above its estimate the sum over ``select`` (all of the grid when ``None``; a cell's index) can lie
        over every polarization: ``|sum diff|`` each way; through a coupling matrix the estimate less the least of the summed
        share over the polarizations, and its most less the estimate (``_polarization_extremes``)."""

        def summed(values: Any) -> Any:
            return np.sum(values if select is None else values[select]) * scale

        if self.mean is None:
            half = abs(float(summed(self.diff)))
            return half, half
        mean = float(summed(self.mean))
        if not self.outputs:
            return 0.0, 0.0
        least, most = _polarization_extremes([(ratio, _stokes(*(summed(v) for v in form))) for ratio, form in self.outputs])
        return max(mean - least, 0.0), max(most - mean, 0.0)

    def binned(self, fold: Any) -> _Spread:
        """Every density through ``fold`` (a sum into cells)."""

        return _Spread(None if self.diff is None else fold(self.diff), None if self.mean is None else fold(self.mean),
                       [(ratio, (fold(form[0]), fold(form[1]), fold(form[2]))) for ratio, form in self.outputs])


def _maps(lights: list[_Light], alpha: Array, beta: Array, device: _Device, wavelength: float, k: float, x: Array, y: Array,
          want_fields: bool, sub: _Sub | None = None, shift: tuple[float, float] = (0.0, 0.0),
          factors: dict[tuple[int, int, int], CArray] | None = None) -> tuple[Array, dict[str, CArray], list[_Spread]]:
    """The relative density ``rho`` on the grid ``[beta][alpha]``, when asked each beam's complex fields (module docstring),
    and per LCOS beam of unknown polarization the difference of its modulated and orthogonal densities (``_spread``). A
    field stated finer than one pixel (``sub``) radiates from its samples, each with its own aperture's envelope.

    ``factors`` (a table taken one lattice period at a time, ``_order_cells``): the grid is ``(alpha, beta)`` moved by
    ``shift``, a whole number of lattice periods ``lambda / pitch`` along each axis, and the array factors are taken on the
    unmoved grid and kept in ``factors`` for the next shift. Over the pixel lattice an array factor repeats each period up to
    one phase that every field of a beam shares, ``exp(-i k (m_x G_x x_0 + m_y G_y y_0))``, so the densities and the output
    forms are those of the moved grid; the complex fields would lack that phase (none is asked). A field stated finer than one
    pixel is taken as its samples' pixel lattices, each with its offset's phase on the moved grid (``_State.sub_index``)."""

    assert factors is None or not want_fields
    fill = device.fill_factor
    aperture = (device.pitch_mm[0] * math.sqrt(fill), device.pitch_mm[1] * math.sqrt(fill)) if sub is None else sub.aperture
    prefactor = aperture[0] * aperture[1] / wavelength
    alpha_at, beta_at = (alpha, beta) if factors is None else (alpha + shift[0], beta + shift[1])
    gamma = np.sqrt(np.maximum(1.0 - (alpha_at * alpha_at)[None, :] - (beta_at * beta_at)[:, None], 0.0))
    density = np.zeros((beta.size, alpha.size))
    fields: dict[str, list[CArray]] = {}
    spreads: list[_Spread] = []
    for index, light in enumerate(lights):
        alpha0, beta0 = float(light.direction[0]), float(light.direction[1])
        kernels: dict[tuple[int, int], tuple[CArray, CArray]] = {}  # (this beam's array-factor exponentials, _array_factor)
        coupled = light.ratios is not None and any(f.name in ("field_ab", "field_ba") for f in light.fields)
        far: dict[str, CArray] = {}  # (coupled: each half's far field, without its normalization, for the output forms)
        if light.open_split:
            spreads.append(_Spread(mean=np.zeros((beta.size, alpha.size))) if coupled else _Spread(np.zeros((beta.size, alpha.size))))
        for field_index, f in enumerate(light.fields):
            total = np.zeros((beta.size, alpha.size), dtype=np.complex128)
            if sub is not None and factors is None:  # (every sample shares its envelope: one transform over the sample positions per moment)
                centre = f.states[0].centre
                for order in dict.fromkeys(s.order for s in f.states):
                    envelope = (_envelope(beta, centre[1], aperture[1], wavelength, order[1])[:, None]
                                * _envelope(alpha, centre[0], aperture[0], wavelength, order[0])[None, :])
                    total += envelope * _array_factor(_fine_values(f.states, sub, order), sub.xs, sub.ys, alpha - alpha0, beta - beta0, k, kernels)
            elif sub is not None:
                centre = f.states[0].centre
                for order in dict.fromkeys(s.order for s in f.states):
                    part = np.zeros((beta.size, alpha.size), dtype=np.complex128)
                    for state_index, s in enumerate(f.states):
                        if s.order != order:
                            continue
                        i, j = s.sub_index  # type: ignore[misc]
                        key = (index, field_index, state_index)
                        if key not in factors:  # type: ignore[operator]
                            factors[key] = _array_factor(s.values, x, y, alpha - alpha0, beta - beta0, k, kernels)  # type: ignore[index]
                        offset = (np.exp(-1j * k * (beta_at - beta0) * sub.offsets_y[i])[:, None]
                                  * np.exp(-1j * k * (alpha_at - alpha0) * sub.offsets_x[j])[None, :])
                        part += offset * factors[key]  # type: ignore[index]
                    envelope = (_envelope(beta_at, centre[1], aperture[1], wavelength, order[1])[:, None]
                                * _envelope(alpha_at, centre[0], aperture[0], wavelength, order[0])[None, :])
                    total += part * envelope
            for state_index, s in enumerate(f.states if sub is None else ()):
                envelope = (_envelope(beta_at, s.centre[1], aperture[1], wavelength, s.order[1])[:, None]
                            * _envelope(alpha_at, s.centre[0], aperture[0], wavelength, s.order[0])[None, :])
                if factors is None:
                    factor = _array_factor(s.values, x, y, alpha - alpha0, beta - beta0, k, kernels)
                else:
                    key = (index, field_index, state_index)
                    if key not in factors:
                        factors[key] = _array_factor(s.values, x, y, alpha - alpha0, beta - beta0, k, kernels)
                    factor = factors[key]
                term = envelope * factor
                total += term if s.scale == 1.0 else s.scale * term
            total *= prefactor * light.phase_constant
            share = light.weight * f.kappa / light.power_on_array
            part = share * gamma * (total * np.conj(total)).real
            density += part
            if light.open_split:
                if coupled:
                    spreads[-1].mean += part  # type: ignore[operator]
                    far[f.name] = total
                else:
                    spreads[-1].diff += part if f.name == "field_a" else -part  # type: ignore[operator]
            if want_fields:
                fields.setdefault(f.name, []).append(np.sqrt(share * gamma) * total)
        if light.open_split and coupled:
            spreads[-1].outputs = _output_forms(light, far, gamma)
    names = [f.name for light in lights for f in light.fields]
    stacked = {name: np.stack(fields[name]) if len(fields[name]) == len(lights) else _padded(fields[name], lights, name)
               for name in dict.fromkeys(names)} if want_fields else {}
    return density, stacked, spreads


def _output_forms(light: _Light, far: dict[str, CArray], gamma: Array) -> list[tuple[_Ratio, tuple[Array, Array, CArray]]]:
    """Per output of an LCOS beam through a stated matrix that couples the polarizations, its normalization and the densities of
    its form (``_Spread.outputs``). A stated unit polarization ``J`` puts the output ``o``'s field ``sqrt 2 (j_a F_1 + j_b F_2)``
    there (``F_1`` / ``F_2`` the far fields of its halves from the incident ``a`` / ``b``, ``_matrix_fields``), taken with its
    own normalization ``kappa_o(J)`` (``_lights``): its share of the density is ``kappa_o(J) J^H Q_o J`` with ``Q_o = 2 (w / P)
    gamma [[|F_1|^2, conj F_1 F_2], [F_1 conj F_2, |F_2|^2]]`` (``w`` the beam's weight, ``P`` its power on the array), a
    non-negative form, so any sum of it over directions is ``kappa_o(J)`` times the summed form."""

    zero = np.zeros(gamma.shape, dtype=np.complex128)
    weight = 2.0 * light.weight / light.power_on_array * gamma
    outputs = []
    for output, (from_a, from_b) in (("a", ("field_a", "field_ab")), ("b", ("field_ba", "field_b"))):
        ratio = light.ratios.get(output) if light.ratios is not None else None
        if ratio is None or (from_a not in far and from_b not in far):
            continue
        # (over every propagating direction the output's share is its kappa times its propagating integral in these units:
        # light.weight / light.power_on_array times its power on the apertures, P(J), the bound on any summed share)
        ratio = replace(ratio, delivered=light.weight / light.power_on_array)
        first, second = far.get(from_a, zero), far.get(from_b, zero)
        outputs.append((ratio, (weight * (first * np.conj(first)).real, weight * (second * np.conj(second)).real, weight * np.conj(first) * second)))
    return outputs


def _spread(spreads: list[_Spread], select: Any = None, scale: float = 1.0) -> tuple[float, float]:
    """How far a relative power summed over ``select`` of the grid (all of it when ``None``) can lie from its value, over
    every polarization of the LCOS beams whose polarization is not known: the value takes each such beam as an equal split
    (``0.5 (A + B)``, ``A`` / ``B`` the power it would put there all modulated / all orthogonal) and the beam's true share
    lies between ``A`` and ``B``, so ``sum |0.5 A - 0.5 B|`` over the beams, below and above; ``scale`` is the bin's measure.
    Through a stated matrix that couples the polarizations the light from the incident ``a`` and ``b`` interferes and each
    output's normalization depends on the polarization (``_output_forms``): the reach below / above is the estimate less the
    least of the share over the polarizations / its most less the estimate (``_Spread.interval``). Returns ``(below, above)``, summed over the beams (their polarizations are independent)."""

    reaches = [d.interval(select, scale) for d in spreads]
    return math.fsum(r[0] for r in reaches), math.fsum(r[1] for r in reaches)


def _bounds(value: float, reach: float | tuple[float, float]) -> list[float | None]:
    """The interval of ``value`` that can lie ``reach`` (a half width, or how far ``(below, above)``) from it. A relative power
    is never negative, so a lower side that is not finite is zero; an upper side that is not finite is open (``None``), never
    ``inf`` or ``nan`` (a last resort: the bounds are finite by construction, ``_Residual.bound``)."""

    below, above = (reach, reach) if isinstance(reach, float) else reach
    lower, upper = value - below, value + above
    return [max(0.0, lower) if math.isfinite(lower) else 0.0, upper if math.isfinite(upper) else None]


def _check_output_budget(scalars: dict[str, Any], unresolved: list[dict[str, Any]]) -> None:
    """A positive propagating integral can still give an impossible output. Keep the computed power for inspection."""

    if any(not record["intervals_hold"] for record in unresolved):
        return  # already an estimate
    if "collection" in scalars:
        source, key = scalars["collection"], "relative_power"
    elif "table_relative_power" in scalars:
        source, key = scalars, "table_relative_power"
    elif "grid_relative_power" in scalars:
        source, key = scalars, "grid_relative_power"
    else:
        return  # the device plane has no integrated output
    power, delivered = source[key], scalars["delivered_relative_power"]
    lo = hi = power
    limit = delivered
    if unresolved:
        # The equal split may be unreliable while its polarization bounds still hold. Test the intervals
        # themselves so one beam's unresolved field cannot hide an impossible total from other beams.
        lo, hi = source.get(key + "_bounds", (power, power))
        limit = scalars.get("delivered_relative_power_bounds", (delivered, delivered))[1]
    if (hi is not None and hi < 0.0) or (limit is not None and lo > limit * (1.0 + OUTPUT_POWER_RTOL)):
        unresolved.append({"output": scalars["output"], "cause": OUTPUT_POWER_OUTSIDE_BUDGET, "intervals_hold": False,
                           "relative_power": power, "delivered_relative_power": delivered})


def _padded(present: list[CArray], lights: list[_Light], name: str) -> CArray:
    """One field map per beam (axis 0): a beam without that field (no light in it) has zeros."""

    shape = present[0].shape
    out, index = [], 0
    for light in lights:
        if any(f.name == name for f in light.fields):
            out.append(present[index])
            index += 1
        else:
            out.append(np.zeros(shape, dtype=np.complex128))
    return np.stack(out)


def _grid(half: float, samples: int) -> Array:
    return np.linspace(-half, half, samples)


def _pair(value: Any) -> tuple[Any, Any]:
    return (value[0], value[1]) if isinstance(value, tuple) else (value, value)


def _check_points(count: int, what: str, limit: int = MAX_GRID_POINTS) -> None:
    if count > limit:
        raise ModulatorFieldError(GRID_TOO_LARGE, f"{what} needs {count} direction bins, more than {limit}: narrow the "
                                                  "beam or the region it reaches, or ask for fewer orders")


def _sine(alpha: Array, beta: Array) -> float:
    return math.sqrt(float(np.max(alpha * alpha)) + float(np.max(beta * beta)))


def _fourier_lens(output: FourierLensOutputV1, lights: list[_Light], reference: _Light, ctx: dict[str, Any], scalars: dict[str, Any],
                  arrays: dict[str, NDArray[Any]], want_fields: bool) -> None:
    f = output.focal_length_mm
    half_u, half_v = _pair(output.half_extent_mm)
    n_u, n_v = _pair(output.samples)
    u, v = _grid(half_u, n_u), _grid(half_v, n_v)
    alpha0, beta0 = float(reference.direction[0]), float(reference.direction[1])
    density, fields, spreads = _maps(lights, alpha0 + u / f, beta0 + v / f, ctx["device"], ctx["wavelength"], ctx["k"], ctx["x"], ctx["y"], want_fields,
                                     ctx.get("sub"))
    irradiance = density / (f * f)
    du, dv = u[1] - u[0], v[1] - v[0]
    arrays.update({"u_mm": u, "v_mm": v, "relative_irradiance_per_mm2": irradiance})
    for name, value in fields.items():
        arrays[name] = value * (-1j / f)
    corners = ctx["corners"] - np.array(reference.beam.position_mm)[None, :]
    pupil_sine = float(np.max(np.sqrt(np.sum(corners * corners, axis=1)))) / f
    field_sine = math.sqrt(half_u * half_u + half_v * half_v) / f
    marginal = pupil_sine + field_sine
    grid_power = float(np.sum(irradiance) * du * dv)
    scalars["grid"] = {"u_mm": [float(u[0]), float(u[-1])], "v_mm": [float(v[0]), float(v[-1])], "shape": [n_v, n_u],
                       "step_mm": [float(du), float(dv)], "order": "row-major: rows are v ascending, columns u ascending",
                       "focal_length_mm": f}
    _grid_power(scalars, grid_power, spreads, du * dv / (f * f))
    scalars["validity"].update({"pupil_sine": pupil_sine, "field_sine": field_sine, "marginal_ray_sine": marginal, "limit": SCALAR_SINE_LIMIT,
                                "in_domain": marginal <= SCALAR_SINE_LIMIT, "reason": None if marginal <= SCALAR_SINE_LIMIT else NA_ABOVE_SCALAR_LIMIT,
                                "output_marginal_sine": _sine(alpha0 + u / f, beta0 + v / f)})


def _directions(output: DirectionsOutputV1, lights: list[_Light], reference: _Light, ctx: dict[str, Any], scalars: dict[str, Any],
                arrays: dict[str, NDArray[Any]], want_fields: bool) -> None:
    half_a, half_b = _pair(output.half_extent_sine)
    n_a, n_b = _pair(output.samples)
    sa, sb = _grid(half_a, n_a), _grid(half_b, n_b)
    alpha0, beta0 = float(reference.direction[0]), float(reference.direction[1])
    density, fields, spreads = _maps(lights, alpha0 + sa, beta0 + sb, ctx["device"], ctx["wavelength"], ctx["k"], ctx["x"], ctx["y"], want_fields,
                                     ctx.get("sub"))
    da, db = sa[1] - sa[0], sb[1] - sb[0]
    arrays.update({"alpha": alpha0 + sa, "beta": beta0 + sb, "relative_density": density, "relative_bin_power": density * (da * db)})
    arrays.update(fields)
    grid_power = float(np.sum(density) * da * db)
    scalars["grid"] = {"alpha": [float(alpha0 + sa[0]), float(alpha0 + sa[-1])], "beta": [float(beta0 + sb[0]), float(beta0 + sb[-1])],
                       "shape": [n_b, n_a], "step": [float(da), float(db)], "order": "row-major: rows are beta ascending, columns alpha ascending"}
    _grid_power(scalars, grid_power, spreads, da * db)
    scalars["validity"]["output_marginal_sine"] = _sine(alpha0 + sa, beta0 + sb)


def _grid_power(scalars: dict[str, Any], grid_power: float, spreads: list[_Spread], bin_measure: float) -> None:
    bounds = _bounds(grid_power, _spread(spreads, scale=bin_measure)) if spreads else None
    scalars["grid_relative_power"] = grid_power
    if bounds is not None:
        scalars["grid_relative_power_bounds"] = bounds
    scalars["grid_power"] = _absolute(grid_power, scalars["normalization"], bounds)


def _orders(output: OrdersOutputV1, lights: list[_Light], reference: _Light, ctx: dict[str, Any], scalars: dict[str, Any]) -> None:
    device: _Device = ctx["device"]
    wavelength = ctx["wavelength"]
    period_x, period_y = output.period_px
    max_p, max_q = _pair(output.max_order)
    roi: PixelRoi = ctx["roi"]
    step_x, step_y = wavelength / (period_x * device.pitch_mm[0]), wavelength / (period_y * device.pitch_mm[1])
    cells_x, cells_y = 2 * max_p + 1, 2 * max_q + 1

    def samples(least: int) -> tuple[int, int]:
        return tuple(max(MIN_SAMPLES_PER_ORDER, math.ceil(max(least, pixels) / period))  # type: ignore[return-value]
                     for pixels, period in ((roi.columns, period_x), (roi.rows, period_y)))

    per_x, per_y = samples(ORDER_PERIOD_SAMPLES)
    if cells_x * per_x * cells_y * per_y > ORDER_FINE_POINTS:  # (a large table: the pixels' own resolution)
        per_x, per_y = samples(1)
    points = cells_x * per_x * cells_y * per_y
    _check_points(points, "the order table", ORDER_TABLE_MAX_POINTS)
    sa = (np.arange(cells_x * per_x) + 0.5) * (step_x / per_x) - (max_p + 0.5) * step_x
    sb = (np.arange(cells_y * per_y) + 0.5) * (step_y / per_y) - (max_q + 0.5) * step_y
    alpha0, beta0 = float(reference.direction[0]), float(reference.direction[1])
    measure = (step_x / per_x) * (step_y / per_y)
    if points <= MAX_GRID_POINTS:
        density, _, spreads = _maps(lights, alpha0 + sa, beta0 + sb, device, wavelength, ctx["k"], ctx["x"], ctx["y"], False, ctx.get("sub"))
        cells = density.reshape(cells_y, per_y, cells_x, per_x).sum(axis=(1, 3)) * measure
        # (per beam of unknown polarization, the difference of its modulated and orthogonal powers in each cell)
        cell_spreads = [d.binned(lambda a: a.reshape(cells_y, per_y, cells_x, per_x).sum(axis=(1, 3)) * measure) for d in spreads]
    else:  # (more bins than one evaluation holds: one lattice period at a time)
        cells, cell_spreads = _order_cells(lights, (alpha0 + sa, beta0 + sb), (period_x, period_y), (per_x, per_y), (cells_y, cells_x), ctx)
        cells = cells * measure
        cell_spreads = spreads = [d.binned(lambda a: a * measure) for d in cell_spreads]
    rows = []
    for iq in range(cells_y):
        for ip in range(cells_x):
            p, q = ip - max_p, iq - max_q
            alpha, beta = alpha0 + p * step_x, beta0 + q * step_y
            gamma2 = 1.0 - alpha * alpha - beta * beta
            power = float(cells[iq, ip])
            row = {"p": p, "q": q, "alpha": alpha, "beta": beta, "gamma": math.sqrt(gamma2) if gamma2 > 0.0 else None,
                   "propagating": gamma2 > 0.0, "relative_power": power}
            bounds = _bounds(power, _spread(cell_spreads, (iq, ip))) if spreads else None
            if bounds is not None:
                row["relative_power_bounds"] = bounds
            rows.append({**row, **_absolute(power, scalars["normalization"], bounds)})
    table_power = float(np.sum(cells))
    table_bounds = _bounds(table_power, _spread(cell_spreads)) if spreads else None
    scalars["orders"] = rows
    scalars["order_grid"] = {"period_px": [period_x, period_y], "max_order": [max_p, max_q], "step": [step_x, step_y],
                             "samples_per_order": [per_x, per_y],
                             "convention": "alpha_pq = alpha_0 + p lambda / (P_x pitch_x), beta_pq = beta_0 + q lambda / (P_y pitch_y); q > 0 toward +Y (rows run along -Y)"}
    scalars["table_relative_power"] = table_power
    if table_bounds is not None:
        scalars["table_relative_power_bounds"] = table_bounds
    scalars["table_power"] = _absolute(table_power, scalars["normalization"], table_bounds)
    scalars["validity"]["output_marginal_sine"] = _sine(alpha0 + sa, beta0 + sb)


def _cell_sums(values: Array, rows: Array, columns: Array, shape: tuple[int, int]) -> Array:
    """``values`` summed into the cells ``shape``: ``rows`` / ``columns`` the cell of each of its rows / columns, ascending."""

    row_starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    column_starts = np.flatnonzero(np.r_[True, columns[1:] != columns[:-1]])
    out = np.zeros(shape, dtype=values.dtype)
    out[np.ix_(rows[row_starts], columns[column_starts])] = np.add.reduceat(np.add.reduceat(values, row_starts, axis=0), column_starts, axis=1)
    return out


def _add_spreads(held: list[_Spread], new: list[_Spread]) -> list[_Spread]:
    """The spreads of two parts of a table added cell by cell (``_Spread.binned`` sums of the same beams)."""

    if not held:
        return new
    return [_Spread(None if a.diff is None else a.diff + b.diff, None if a.mean is None else a.mean + b.mean,  # type: ignore[operator]
                    [(ratio, tuple(x + y for x, y in zip(form, other)))  # type: ignore[misc]
                     for (ratio, form), (_ratio_b, other) in zip(a.outputs, b.outputs)]) for a, b in zip(held, new)]


def _order_cells(lights: list[_Light], grid: tuple[Array, Array], period: tuple[int, int], per: tuple[int, int], shape: tuple[int, int],
                 ctx: dict[str, Any]) -> tuple[Array, list[_Spread]]:
    """The summed densities (not yet times the bin measure) of the order cells ``shape`` ``[cells_y][cells_x]`` on ``grid`` (the
    table's direction cosines along alpha and beta, ``per`` samples per cell) and the cells' spreads, for a table of more bins
    than one evaluation holds (``MAX_GRID_POINTS``). ``period`` cells are one lattice period ``lambda / pitch`` along each axis:
    the table is taken one period at a time, the array factors of each beam on the first period (in strips of rows within
    ``MAX_GRID_POINTS`` for all of them, ``_maps``' ``factors``) and every other period as a shift of it. The bins and their
    sums are those of the table taken at once."""

    device: _Device = ctx["device"]
    sub: _Sub | None = ctx.get("sub")
    (alpha, beta), (period_x, period_y), (per_x, per_y), (cells_y, cells_x) = grid, period, per, shape
    gx, gy = ctx["wavelength"] / device.pitch_mm[0], ctx["wavelength"] / device.pitch_mm[1]
    block_x, block_y = min(period_x, cells_x) * per_x, min(period_y, cells_y) * per_y  # (samples in one period)
    blocks_x, blocks_y = math.ceil(cells_x / period_x), math.ceil(cells_y / period_y)
    held = sum(len(f.states) for light in lights for f in light.fields)  # (array factors kept per strip)
    strip = max(1, MAX_GRID_POINTS // (block_x * max(held, 1)))
    cells = np.zeros(shape)
    spreads: list[_Spread] = []
    for r0 in range(0, block_y, strip):
        rows = np.arange(r0, min(r0 + strip, block_y))
        factors: dict[tuple[int, int, int], CArray] = {}
        for by in range(blocks_y):
            sample_rows = by * block_y + rows
            keep_rows = sample_rows < cells_y * per_y
            if not bool(keep_rows.any()):
                continue
            for bx in range(blocks_x):
                sample_columns = bx * block_x + np.arange(block_x)
                keep_columns = sample_columns < cells_x * per_x
                density, _, parts = _maps(lights, alpha[:block_x], beta[rows], device, ctx["wavelength"], ctx["k"], ctx["x"], ctx["y"], False, sub,
                                          shift=(bx * gx, by * gy), factors=factors)
                row_cells, column_cells = sample_rows[keep_rows] // per_y, sample_columns[keep_columns] // per_x

                def fold(values: Array, keep_rows: Array = keep_rows, keep_columns: Array = keep_columns, row_cells: Array = row_cells,
                         column_cells: Array = column_cells) -> Array:
                    return _cell_sums(values[np.ix_(keep_rows, keep_columns)], row_cells, column_cells, shape)

                cells += fold(density)
                spreads = _add_spreads(spreads, [d.binned(fold) for d in parts])
    return cells, spreads


def _collection(output: CollectionOutputV1, plane: CollectionPlane | None, lights: list[_Light], ctx: dict[str, Any], scalars: dict[str, Any]) -> None:
    if plane is None:
        raise ModulatorFieldError(COLLECTION_REQUIRED, f"a COLLECTION output needs observation plane {output.observation_id!r} in the device frame")
    if not apertures.bounded(plane.aperture):
        raise ModulatorFieldError(COLLECTION_INVALID, f"observation plane {output.observation_id!r} has no bounded active area to collect through")
    device: _Device = ctx["device"]
    wavelength, roi = ctx["wavelength"], ctx["roi"]
    origin, normal = np.asarray(plane.origin_mm, dtype=np.float64), _unit(plane.normal)
    u_axis = _unit(plane.u_axis)
    v_axis = np.cross(normal, u_axis)
    u_lo, u_hi, v_lo, v_hi = apertures.bounds(plane.aperture)
    t = np.linspace(0.0, 1.0, COLLECTION_EDGE_POINTS)
    edge_u = np.concatenate([u_lo + (u_hi - u_lo) * t, np.full(t.size, u_hi), u_hi - (u_hi - u_lo) * t, np.full(t.size, u_lo)])
    edge_v = np.concatenate([np.full(t.size, v_lo), v_lo + (v_hi - v_lo) * t, np.full(t.size, v_hi), v_hi - (v_hi - v_lo) * t])
    edge = origin[None, :] + edge_u[:, None] * u_axis[None, :] + edge_v[:, None] * v_axis[None, :]
    lattice_a = wavelength / (roi.columns * device.pitch_mm[0])
    lattice_b = wavelength / (roi.rows * device.pitch_mm[1])
    collected, reaches, bins, steps = [], [], 0, []
    for light in lights:
        start = np.array([light.beam.position_mm[0], light.beam.position_mm[1], 0.0])
        towards = edge - start[None, :]
        if bool(np.any(towards[:, 2] <= 0.0)):
            raise ModulatorFieldError(COLLECTION_INVALID, f"observation plane {output.observation_id!r}'s active area does not lie wholly in front of the modulator")
        directions = towards / np.sqrt(np.sum(towards * towards, axis=1))[:, None]
        span_a = float(np.max(directions[:, 0]) - np.min(directions[:, 0]))
        span_b = float(np.max(directions[:, 1]) - np.min(directions[:, 1]))
        step_a = min(lattice_a, span_a / COLLECTION_MIN_BINS_ACROSS) if span_a > 0.0 else lattice_a
        step_b = min(lattice_b, span_b / COLLECTION_MIN_BINS_ACROSS) if span_b > 0.0 else lattice_b
        steps.append([step_a, step_b])
        a_lo = float(np.min(directions[:, 0])) - COLLECTION_MARGIN_BINS * step_a
        a_hi = float(np.max(directions[:, 0])) + COLLECTION_MARGIN_BINS * step_a
        b_lo = float(np.min(directions[:, 1])) - COLLECTION_MARGIN_BINS * step_b
        b_hi = float(np.max(directions[:, 1])) + COLLECTION_MARGIN_BINS * step_b
        n_a, n_b = math.ceil((a_hi - a_lo) / step_a), math.ceil((b_hi - b_lo) / step_b)
        _check_points(n_a * n_b, "the collection grid")
        alpha = a_lo + (np.arange(n_a) + 0.5) * step_a
        beta = b_lo + (np.arange(n_b) + 0.5) * step_b
        gamma = np.sqrt(np.maximum(1.0 - (alpha * alpha)[None, :] - (beta * beta)[:, None], 0.0))
        # a ray start + s o meets the plane at s = (origin - start) . normal / (o . normal)
        o_dot_n = alpha[None, :] * normal[0] + beta[:, None] * normal[1] + gamma * normal[2]
        reach = float(np.dot(origin - start, normal))
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(o_dot_n != 0.0, reach / o_dot_n, -1.0)
        hit = [start[i] + s * o for i, o in enumerate((np.broadcast_to(alpha[None, :], s.shape), np.broadcast_to(beta[:, None], s.shape), gamma))]
        offset = [hit[i] - origin[i] for i in range(3)]
        pu = offset[0] * u_axis[0] + offset[1] * u_axis[1] + offset[2] * u_axis[2]
        pv = offset[0] * v_axis[0] + offset[1] * v_axis[1] + offset[2] * v_axis[2]
        inside = (s > 0.0) & (gamma > 0.0) & apertures.inside(plane.aperture, pu, pv, 0.0)
        density, _, spreads = _maps([light], alpha, beta, device, wavelength, ctx["k"], ctx["x"], ctx["y"], False, ctx.get("sub"))
        collected.append(float(np.sum(density[inside])) * step_a * step_b)
        reaches.append(_spread(spreads, inside, step_a * step_b))
        bins += n_a * n_b
    power = math.fsum(collected)
    bounds = (_bounds(power, (math.fsum(r[0] for r in reaches), math.fsum(r[1] for r in reaches))) if any(light.open_split for light in lights)
              else None)
    far_field = _far_field(lights, plane, origin, normal, u_axis, v_axis, edge, wavelength)
    scalars["collection"] = {"observation_id": output.observation_id, "relative_power": power, **_absolute(power, scalars["normalization"], bounds),
                             "per_beam_relative_power": collected, "bins": bins, "step": steps,
                             "method": "direction bins projected straight from each beam's hit point to the plane", "far_field": far_field}
    if bounds is not None:
        scalars["collection"]["relative_power_bounds"] = bounds
    scalars["validity"].update({"collection_far_field_error": far_field["error_bound"], "collection_far_field_limit": COLLECTION_FAR_FIELD_MAX_ERROR,
                                "collection_far_field": far_field["in_domain"],
                                "collection_reason": None if far_field["in_domain"] else COLLECTION_NOT_FAR_FIELD})


def _gaussian_spread_error(ratio: float) -> float:
    """The most two centred 1-D Gaussian distributions whose variances differ by ``ratio`` differ by over any set (their total
    variation distance): ``erf(c / sqrt(2)) - erf(c / (s sqrt(2)))`` with ``s = sqrt(ratio)`` (or its reciprocal, at least 1)
    and ``c^2 = 2 s^2 ln s / (s^2 - 1)`` where their densities cross."""

    s = math.sqrt(max(ratio, 1.0 / ratio))
    if s == 1.0:
        return 0.0
    c = math.sqrt(2.0 * s * s * math.log(s) / (s * s - 1.0))
    return math.erf(c / math.sqrt(2.0)) - math.erf(c / (s * math.sqrt(2.0)))


def _far_field(lights: list[_Light], plane: CollectionPlane, origin: Array, normal: Array, u_axis: Array, v_axis: Array, edge: Array,
               wavelength: float) -> dict[str, Any]:
    """How far a ``COLLECTION``'s far-field projection may be from the light's propagation to the plane (module docstring,
    collection): per beam and per axis, the squared radius the projection gives an outgoing Gaussian at the distance ``L``
    against its true one, ``(z_R^2 + (z + L)^2) / L^2`` for ``q = z + i z_R`` there; the outgoing beam's ``q`` is the incident
    one times ``m^2`` (``m = gamma_out / gamma_in``, the footprint's stretch), so over the plane's box (its distances ``L``
    and the cosines ``gamma_out`` of the directions toward it) the ratio is ``1 + 2 z v + |q|^2 v^2`` for ``v = m^2 / L`` in
    ``[m_lo^2 / L_max, m_hi^2 / L_min]``. Its extremes give the most a Gaussian's power through any area can differ
    (``_gaussian_spread_error`` per axis, summed over the two); the bound is the largest over the beams, a fraction of the
    light the device delivers."""

    box = apertures.bounds(plane.aperture)
    worst, details = 0.0, []
    for light in lights:
        start = np.array([light.beam.position_mm[0], light.beam.position_mm[1], 0.0])
        towards = edge - start[None, :]
        distances = np.sqrt(np.sum(towards * towards, axis=1))
        cosines = towards[:, 2] / distances
        reach = float(np.dot(origin - start, normal))
        foot = start + reach * normal - origin  # (the plane's point nearest the hit point)
        fu, fv = float(np.dot(foot, u_axis)), float(np.dot(foot, v_axis))
        inside_box = box[0] <= fu <= box[1] and box[2] <= fv <= box[3]
        l_min = abs(reach) if inside_box else float(np.min(distances))
        l_max = float(np.max(distances))
        cos_hi = float(np.max(cosines))
        along = reach / float(normal[2]) if normal[2] != 0.0 else -1.0  # (the device normal from the hit point meets the plane there)
        if along > 0.0:
            hit = start + np.array([0.0, 0.0, along]) - origin
            hu, hv = float(np.dot(hit, u_axis)), float(np.dot(hit, v_axis))
            if box[0] <= hu <= box[1] and box[2] <= hv <= box[3]:
                cos_hi = 1.0  # (the direction along the normal reaches the box: gamma_out up to 1)
        cos_lo = float(np.min(cosines))
        gamma_in = abs(float(light.direction[2]))
        m2_lo, m2_hi = min(1.0, cos_lo * cos_lo / (gamma_in * gamma_in)), max(1.0, cos_hi * cos_hi / (gamma_in * gamma_in))
        v_lo, v_hi = m2_lo / l_max, m2_hi / l_min
        error, rayleigh = 0.0, 0.0
        for w, radius in zip(light.beam.radius_mm, light.beam.curvature_radius_mm):
            inverse = complex(0.0 if radius is None else 1.0 / radius, -wavelength / (math.pi * w * w))
            q = 1.0 / inverse
            z, z_r = q.real, q.imag
            modulus2 = z * z + z_r * z_r
            candidates = [v_lo, v_hi]
            vertex = -z / modulus2
            if v_lo < vertex < v_hi:
                candidates.append(vertex)
            ratios = [1.0 + 2.0 * z * v + modulus2 * v * v for v in candidates]
            error += max(_gaussian_spread_error(r) for r in ratios)
            rayleigh = max(rayleigh, z_r * m2_hi)
        details.append({"distance_mm": [l_min, l_max], "outgoing_cosine": [cos_lo, cos_hi], "rayleigh_range_mm": rayleigh,
                        "distance_over_rayleigh_range": l_min / rayleigh, "error_bound": error})
        worst = max(worst, error)
    return {"error_bound": worst, "limit": COLLECTION_FAR_FIELD_MAX_ERROR, "in_domain": worst <= COLLECTION_FAR_FIELD_MAX_ERROR,
            "reason": None if worst <= COLLECTION_FAR_FIELD_MAX_ERROR else COLLECTION_NOT_FAR_FIELD, "beams": details}


def _device_plane(lights: list[_Light], ctx: dict[str, Any], arrays: dict[str, NDArray[Any]]) -> None:
    device: _Device = ctx["device"]
    roi: PixelRoi = ctx["roi"]
    arrays["columns"] = np.arange(roi.column0, roi.column0 + roi.columns)
    arrays["rows"] = np.arange(roi.row0, roi.row0 + roi.rows)
    sub: _Sub | None = ctx.get("sub")
    xs, ys = (ctx["x"], ctx["y"]) if sub is None else (sub.xs, sub.ys)  # (a field finer than one pixel: at its samples)
    arrays["x_mm"], arrays["y_mm"] = xs, ys
    polarized = all(light.polarization == "STATED" for light in lights)
    coupled = any(f.name in ("field_ab", "field_ba") for light in lights for f in light.fields)
    components: dict[str, list[CArray]] = {}
    for light in lights:
        tilt = np.exp(1j * ctx["k"] * (light.direction[0] * xs[None, :] + light.direction[1] * ys[:, None])) * light.phase_constant
        scale = math.sqrt(light.weight / light.power_on_array) if light.power_on_array > 0.0 else 0.0
        by_name = {f.name: (_sum_states(f) if sub is None else _fine_values(f.states, sub)) * tilt * scale for f in light.fields}
        if device.mechanism == LCOS:
            fa = by_name.get("field_a", np.zeros(tilt.shape, dtype=np.complex128))
            fb = by_name.get("field_b", np.zeros(tilt.shape, dtype=np.complex128))
            components.setdefault("field_a", []).append(fa)
            components.setdefault("field_b", []).append(fb)
            if coupled:  # (the incoherent halves a stated coupling sends from the incident b into a, and from a into b)
                for name in ("field_ab", "field_ba"):
                    components.setdefault(name, []).append(by_name.get(name, np.zeros(tilt.shape, dtype=np.complex128)))
            if polarized:  # (the x and y components of fa a_t + fb b_t)
                basis_a, basis_b = light.basis  # type: ignore[misc]
                components.setdefault("field_x", []).append(fa * basis_a[0] + fb * basis_b[0])
                components.setdefault("field_y", []).append(fa * basis_a[1] + fb * basis_b[1])
        else:
            scalar = by_name.get("field", np.zeros(tilt.shape, dtype=np.complex128))
            components.setdefault("field", []).append(scalar)
            if polarized:
                jx, jy = complex(light.beam.jones[0]), complex(light.beam.jones[1])  # type: ignore[index]
                norm = math.sqrt(abs(jx) ** 2 + abs(jy) ** 2)
                components.setdefault("field_x", []).append(scalar * (jx / norm))
                components.setdefault("field_y", []).append(scalar * (jy / norm))
    for name, maps in components.items():
        arrays[name] = np.stack(maps)
    if device.mechanism == DMD:
        arrays["state"] = (np.asarray(ctx["values"]) != 0).astype(np.int8)
    else:
        arrays["phase_rad"], arrays["amplitude"] = ctx["phase"], ctx["amplitude"]
        matrix: JonesLevels | None = ctx.get("jones")
        if matrix is not None:  # (each pixel's stated reflection matrix, [rows][columns])
            arrays.update({"jones_aa": matrix.aa, "jones_ab": matrix.ab, "jones_ba": matrix.ba, "jones_bb": matrix.bb})
        if sub is not None:  # (each sample's stated element or matrix, [sample rows][sample columns])
            finer = subpixel_jones(sub.values)
            arrays["subpixel_aa"] = finer.aa
            if sub.whole_matrix:
                arrays.update({"subpixel_ab": finer.ab, "subpixel_ba": finer.ba, "subpixel_bb": finer.bb})


def _sum_states(f: _Field) -> CArray:
    """A field's values at the pixel centres over the region (its mirror states lie on disjoint pixels): each aperture moment's
    share there (``_centre_value``)."""

    total = np.zeros(f.states[0].values.shape, dtype=np.complex128)
    for s in f.states:
        total += s.values if s.order == (0, 0) else _centre_value(s.order) * s.values
    return total


def _state_scales(light: _Light) -> dict[str, float]:
    """A DMD beam's per-state amplitude factors (``_conserve_per_state``): ``on`` and ``off`` where both states are lit."""

    scales = {s.group: s.scale for s in (light.fields[0].states if light.fields else [])}
    return {"on": scales[0], "off": scales[1]} if len(scales) == 2 else {}


def _response_record(response: ModulatorResponseG | None) -> dict[str, Any] | None:
    if response is None:
        return None
    record: dict[str, Any] = {"kind": response.kind, "wavelength_nm": response.wavelength_nm, "levels": response.levels, "data_kind": response.data_kind}
    if response.kind == "linear":
        record["stroke_rad"] = response.stroke_rad
    else:
        record["phase_rad"] = list(response.phase_rad)
        record["amplitude"] = None if response.amplitude is None else list(response.amplitude)
        record.update({name: list(values) for name, values in response.jones_fields().items()})  # (stated only: else as before)
    return record


def _subpixel(fields: tuple[SubpixelFieldG, ...], wavelength_nm: float, device: _Device, response: ModulatorResponseG | None,
              roi: PixelRoi, x: Array, y: Array) -> _Sub | None:
    """The field stated finer than one pixel at the light's wavelength, over the region (``None``: none is stated there),
    checked (``optics.modulator.subpixel_problem``; its a-a form beside a response that states its reflection matrix is
    refused: the two would leave each sample's b row undefined)."""

    stated = subpixel_at(fields, wavelength_nm)
    if stated is None:
        return None
    if device.mechanism != LCOS:
        raise ModulatorFieldError(PATTERN_CONTENT_UNSUPPORTED, "a field stated finer than one pixel is an LCOS_PHASE pattern's")
    if stated.values is None:
        raise ModulatorFieldError(PATTERN_INVALID, f"the sub-pixel field {stated.sha256} at {wavelength_nm:g} nm was not given its array")
    problem = subpixel_problem(stated.values, stated.oversampling, device.pixel_count, JONES_PASSIVITY_TOL)
    if problem is not None:
        raise ModulatorFieldError(PATTERN_INVALID, f"the sub-pixel field at {wavelength_nm:g} nm: {problem}")
    values = np.asarray(stated.values, dtype=np.complex128)
    if values.ndim == 2 and response is not None and response.states_jones:
        raise ModulatorFieldError(PATTERN_INVALID, f"the sub-pixel field at {wavelength_nm:g} nm states the a-a element alone, and the response there "
                                                   "states its reflection matrix: state each sample's whole matrix")
    sx, sy = stated.oversampling
    fill = device.fill_factor
    full = (device.pitch_mm[0] * math.sqrt(fill), device.pitch_mm[1] * math.sqrt(fill))
    offsets_x, offsets_y = subpixel_offsets(sx, full[0]), -subpixel_offsets(sy, full[1])  # (sample row 0 at the pixel's +y side)
    region = values[roi.row0 * sy:(roi.row0 + roi.rows) * sy, roi.column0 * sx:(roi.column0 + roi.columns) * sx]
    return _Sub(stated=stated, oversampling=(sx, sy), aperture=(full[0] / sx, full[1] / sy), offsets_x=offsets_x, offsets_y=offsets_y,
                xs=(x[:, None] + offsets_x[None, :]).ravel(), ys=(y[:, None] + offsets_y[None, :]).ravel(), values=region)


def _subpixel_record(sub: _Sub, phase: Array, amplitude: Array, jones: JonesLevels | None) -> dict[str, Any]:
    """The summary's account of a field stated finer than one pixel: its wavelength, sampling, form, digest and origin, the
    samples' aperture, and the RMS over the region's pixels of the difference between each pixel's mean a-a sample and the
    a-a element its pattern value states per pixel (how far the field's pixel means stray from the per-pixel model)."""

    sx, sy = sub.oversampling
    aa = subpixel_jones(sub.values).aa
    total = np.zeros(phase.shape, dtype=np.complex128)
    for i in range(sy):
        for j in range(sx):
            total = total + aa[i::sy, j::sx]
    per_pixel = jones.aa if jones is not None else amplitude * np.exp(1j * phase)
    difference = total / (sx * sy) - per_pixel
    rms = math.sqrt(float(np.mean(difference.real * difference.real + difference.imag * difference.imag))) if difference.size else 0.0
    return {"wavelength_nm": sub.stated.wavelength_nm, "oversampling": [sx, sy], "form": "MATRIX" if sub.whole_matrix else "AA",
            "sha256": sub.stated.sha256, "data_kind": sub.stated.data_kind, "sample_aperture_mm": [sub.aperture[0], sub.aperture[1]],
            "pixel_mean_rms_difference": rms}


def subpixel_assumptions(assumptions: Sequence[str]) -> list[str]:
    """``assumptions`` with ``SUBPIXEL_ASSUMPTIONS`` in place of the per-pixel field's (``ASSUMPTIONS``' first and third)."""

    swap = {ASSUMPTIONS[0]: SUBPIXEL_ASSUMPTIONS[0], ASSUMPTIONS[2]: SUBPIXEL_ASSUMPTIONS[1]}
    return [swap.get(a, a) for a in assumptions]


def _moment_error(omitted: float) -> float:
    """The most, about, that aperture moments omitting ``omitted`` of a beam's power on the apertures move a relative power of
    at most 1: ``|a + b|^2 - |a|^2`` over every direction is at most ``2 |a| |b| + |b|^2`` (Parseval)."""

    return 2.0 * math.sqrt(omitted) + omitted


def _moments_unresolved(lights: list[_Light]) -> list[dict[str, Any]]:
    """One record per beam with light on the array whose aperture moments omit more than ``APERTURE_MOMENT_RTOL`` of its power
    on the apertures at ``APERTURE_MOMENT_MAX_DEGREE`` (``APERTURE_MOMENTS_UNRESOLVED``)."""

    return [{"beam": light.beam.label, "degree": max(order[0] + order[1] for order in light.orders), "omitted_share": light.moments_omitted,
             "error": _moment_error(light.moments_omitted)}
            for light in lights if light.weight > 0.0 and light.moments_omitted is not None and light.moments_omitted > APERTURE_MOMENT_RTOL]


def modulator_field(device: ModulatorModelV1 | ModulatorInteraction | ModulatorG, pattern: Any, content: str, beams: Sequence[IncidentBeam],
                    request: Any, *, collection: CollectionPlane | None = None,
                    subpixel_fields: Sequence[SubpixelFieldG] = ()) -> ModulatorFieldResult:
    """The light ``device`` showing ``pattern`` (``content`` ``PHASE_RAD`` / ``LEVELS`` / ``BINARY``) returns from ``beams``,
    as ``request`` asks (module docstring). ``subpixel_fields``: the fields the pattern produces finer than one pixel (each
    with its array, ``SubpixelFieldG.values``); the one at the light's wavelength takes the place of the pixels' values
    (module docstring, step 7). Raises ``ModulatorFieldError`` when no field can be built."""

    req = parse_request(request)
    dev = device_of(device)
    content = _content(content, dev)
    wavelength_nm, chosen = _select(list(beams), req.wavelength_nm)
    response = None
    if content == "levels":
        response = response_at(dev.responses, wavelength_nm)
        if response is None:
            stated = ", ".join(f"{r.wavelength_nm:g}" for r in dev.responses) or "none"
            raise ModulatorFieldError(RESPONSE_MISSING, f"a LEVELS pattern needs the phase response at {wavelength_nm:g} nm; the device states {stated} nm")
    values = _pattern(pattern, content, dev, response)
    wavelength = wavelength_nm * NM_TO_MM
    k = math.tau / wavelength
    frames = [(beam, *_beam_frame(beam)) for beam in chosen]
    roi = _roi(frames, dev, req.roi_beam_radii)
    columns = np.arange(roi.column0, roi.column0 + roi.columns)
    rows = np.arange(roi.row0, roi.row0 + roi.rows)
    x, _ = pixel_centers(columns, np.zeros(columns.size), dev.pixel_count, dev.pitch_mm)
    _, y = pixel_centers(np.zeros(rows.size), rows, dev.pixel_count, dev.pitch_mm)
    sub = _subpixel(tuple(subpixel_fields), wavelength_nm, dev, response, roi, x, y)
    lights = _lights(chosen, dev, values, content, response, roi, frames, wavelength, k, x, y, sub)
    weights = _weights(lights)
    lights_with_light = [light for light in lights if light.fields]
    reference = max(lights, key=lambda light: light.weight)
    normalization = _normalization(lights, dev)
    normalization["beam_weights"] = weights
    roi_values = crop(values, roi)
    half_x, half_y = roi.columns * dev.pitch_mm[0] * 0.5, roi.rows * dev.pitch_mm[1] * 0.5
    centre_x, centre_y = float(np.mean(x)), float(np.mean(y))
    corners = np.array([[centre_x - half_x, centre_y - half_y], [centre_x + half_x, centre_y - half_y],
                        [centre_x - half_x, centre_y + half_y], [centre_x + half_x, centre_y + half_y]])
    # (a beam of unknown polarization delivers between its all-modulated and all-orthogonal fractions; its value is their mean)
    delivered = math.fsum(light.weight * (math.fsum(bound for pair in light.fraction_bounds.values() for bound in pair) * 0.5 if light.open_split
                                          else math.fsum(light.fractions.values())) for light in lights)  # type: ignore[arg-type]
    delivered_spread = math.fsum(light.weight * (0.5 * abs(light.fraction_bounds["modulated"][1] - light.fraction_bounds["orthogonal"][1])
                                                 if light.delivered_half_width is None else light.delivered_half_width)
                                 for light in lights if light.open_split)
    unknown = [light.beam.label for light in lights if light.open_split]
    radius_pitches = min(min(light.radius_pitches) for light in lights)
    scalars: dict[str, Any] = {
        "analysis": MODULATOR_FIELD_ANALYSIS, "analysis_version": MODULATOR_FIELD_ANALYSIS_VERSION, "model_id": MODEL_ID,
        "mechanism": dev.mechanism.upper(), "wavelength_nm": wavelength_nm, "output": req.output.kind,
        "pattern": {"content": content.upper(), "kind": "ARRAY" if isinstance(values, np.ndarray) else "UNIFORM",
                    "uniform_value": None if isinstance(values, np.ndarray) else values},
        "response": _response_record(response),
        "response_digest": None if response is None else hash_exact(_response_record(response)),
        "roi": {"column0": roi.column0, "row0": roi.row0, "columns": roi.columns, "rows": roi.rows, "roi_beam_radii": req.roi_beam_radii,
                "x_mm": [float(x[0]), float(x[-1])], "y_mm": [float(y[0]), float(y[-1])]},
        "pixel_aperture_mm": [dev.pitch_mm[0] * math.sqrt(dev.fill_factor), dev.pitch_mm[1] * math.sqrt(dev.fill_factor)],
        "fill_factor": dev.fill_factor, "composition": COMPOSITION, "reference_beam": lights.index(reference),
        "reference_direction": reference.directions["specular"],
        "beams": [{"label": light.beam.label, "weight": light.weight, "power_on_array_fraction": light.power_on_array,
                   "directions": light.directions, "fractions": light.fractions,
                   **({"fraction_bounds": light.fraction_bounds} if light.open_split else {}), "polarization": light.polarization,
                   "radius_pitches": list(light.radius_pitches), "pixel_samples": list(light.samples),
                   "propagating_renormalization": {f.name: f.kappa for f in light.fields},
                   **({"state_scale": _state_scales(light)} if dev.mechanism == DMD else {})} for light in lights],
        "delivered_relative_power": delivered, "normalization": normalization,
        "validity": {"scalar_model": True, "pitch_over_wavelength": [dev.pitch_mm[0] / wavelength, dev.pitch_mm[1] / wavelength],
                     "roi_half_widths_mm": [half_x, half_y],
                     "beam_radius_pitches": radius_pitches, "beam_radius_min_pitches": BEAM_RADIUS_MIN_PITCHES,
                     "beam_resolved": radius_pitches >= BEAM_RADIUS_MIN_PITCHES,
                     "beam_reason": None if radius_pitches >= BEAM_RADIUS_MIN_PITCHES else BEAM_BELOW_PIXEL_SCALE},
        "assumptions": list(ASSUMPTIONS),
    }
    if dev.mechanism == LCOS:
        scalars["validity"]["polarization_unknown_beams"] = unknown
    elif dev.mechanism == DMD:
        mixed = [i for i, beam in enumerate(scalars["beams"]) if beam["weight"] > 0 and beam["state_scale"]]
        if mixed:
            scalars["validity"]["micromirror_interception"] = {
                "beam_indices": mixed, "power_basis": "DEVICE_PLANE", "tilted_area_weighted": False,
            }
            scalars["assumptions"].append(
                "When a beam lights both mirror states, each state receives its share of the power on the device plane. "
                "It omits the change in intercepted power with the angle of incidence on each tilted mirror."
            )
    if unknown:
        scalars["delivered_relative_power_bounds"] = _bounds(delivered, delivered_spread)
    arrays: dict[str, NDArray[Any]] = {}
    phase, amplitude = (pattern_phases(content, roi_values, response) if dev.mechanism == LCOS else (None, None))
    jones = pattern_jones(content, np.asarray(roi_values), response) if dev.mechanism == LCOS else None
    if jones is not None:
        scalars["reflection_matrix"] = "STATED"
        scalars["assumptions"].append(JONES_ASSUMPTION)
    if sub is not None:
        scalars["subpixel_field"] = _subpixel_record(sub, phase, amplitude, jones)  # type: ignore[arg-type]
        scalars["assumptions"] = subpixel_assumptions(scalars["assumptions"])
    ctx = {"device": dev, "wavelength": wavelength, "k": k, "x": x, "y": y, "roi": roi, "corners": corners, "values": roi_values,
           "phase": phase, "amplitude": amplitude, "jones": jones, "sub": sub}
    output = req.output
    if not lights_with_light and not isinstance(output, DevicePlaneOutputV1):
        raise ModulatorFieldError(NO_LIGHT_ON_ARRAY, "the modulator delivers no light from these beams")
    if isinstance(output, FourierLensOutputV1):
        _fourier_lens(output, lights, reference, ctx, scalars, arrays, req.include_complex_field)
    elif isinstance(output, DirectionsOutputV1):
        _directions(output, lights, reference, ctx, scalars, arrays, req.include_complex_field)
    elif isinstance(output, OrdersOutputV1):
        _orders(output, lights, reference, ctx, scalars)
    elif isinstance(output, CollectionOutputV1):
        _collection(output, collection, lights, ctx, scalars)
    else:
        _device_plane(lights, ctx, arrays)

    moments = _moments_unresolved(lights)
    if moments:  # (only then: an analysis whose moments meet their tolerance keeps its payload and hash)
        omitted = max(record["omitted_share"] for record in moments)
        error = _moment_error(omitted)
        scalars["validity"].update({"aperture_moments_resolved": False, "aperture_moments_reason": APERTURE_MOMENTS_UNRESOLVED,
                                    "aperture_moment_rtol": APERTURE_MOMENT_RTOL, "aperture_moment_omitted_share": omitted,
                                    "aperture_moment_error": error, "aperture_moment_max_error": APERTURE_MOMENT_MAX_ERROR,
                                    "aperture_moments_in_domain": error <= APERTURE_MOMENT_MAX_ERROR,
                                    "aperture_moments_unresolved": moments})
    unresolved = [record for light in lights for record in light.unresolved]
    _check_output_budget(scalars, unresolved)
    if unresolved:  # (only then: a resolved analysis keeps its payload and hash)
        scalars["validity"].update({"normalization_resolved": False, "normalization_reason": NORMALIZATION_UNRESOLVED,
                                    "normalization_intervals_hold": all(record["intervals_hold"] for record in unresolved),
                                    "normalization_unresolved": unresolved})
    return ModulatorFieldResult(scalars=scalars, arrays=arrays)


__all__ = [
    "APERTURE_MOMENTS_UNRESOLVED", "ASSUMPTIONS", "BEAM_BELOW_PIXEL_SCALE", "JONES_ASSUMPTION", "BEAM_RADIUS_MIN_PITCHES", "BOUNDED", "COLLECTION_FAR_FIELD_MAX_ERROR",
    "COLLECTION_FAR_FIELD_RAYLEIGH_RANGES", "COLLECTION_NOT_FAR_FIELD", "CollectionPlane", "INCIDENT_POWER_UNKNOWN", "IncidentBeam",
    "KNOWN", "MODEL_ID", "MODULATOR_FIELD_ANALYSIS", "MODULATOR_FIELD_ANALYSIS_VERSION", "ModulatorFieldError", "ModulatorFieldResult",
    "NORMALIZATION_UNRESOLVED", "POLARIZATION_UNKNOWN", "REFLECTANCE_NOT_STATED", "SUBPIXEL_ASSUMPTIONS", "UNAVAILABLE",
    "device_of", "modulator_field", "parse_request", "subpixel_assumptions",
]
