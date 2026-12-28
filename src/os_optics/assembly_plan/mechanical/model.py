"""The public mechanical catalog: ``opensci.public_mechanical_catalog`` 1.0 through 1.4 (a contract the Engine itself owns).

The document lists the mechanical hardware a local assembly plan may use, one entry per OpenSci identity
(``OS-MECH-*``; a customer's own hardware document uses ``USER-MECH-*``), described only by the engineering parameters
the assembly resolver reads, neutral visual primitives and a colour, and -- per parameter -- the kind of source the
value rests on (``PublicBasisV1``; never the value of that source). It carries no source company, source part number,
price, cost, currency, physical shipping fact, evidence attribute name, raw evidence value or CAD asset digest.

Two publishers write the format:

* ``OPENSCI``: the OpenSci release (``mechanical_version`` ``m<catalog_revision>.<12 hex>``, ``OS-MECH-*`` identities,
  at least one breadboard, the derivation policy). It is distributed as osc1 canonical bytes, and its ``sha256`` over
  those exact bytes is the release identity every plan binds.
* ``USER``: hardware a customer describes (``mechanical_version`` a short lower-case label, ``USER-MECH-*``
  identities, no policy: the OpenSci policy, else the ``PublicResolverPolicyV1`` defaults, applies). Any UTF-8 JSON
  layout is accepted; its ``sha256`` is taken over the bytes as given.

``content_digest`` is the osc1 digest of the parsed JSON document without ``content_digest`` (not of a model dump):
the OpenSci generator writes every field whose value is not None explicitly, defaults included, and omits None-valued
keys, and a reader treats an absent optional key as None. An identity whose members disagree is published as ONE
conservative profile (``IdentityProfileV1``; envelope union, thickness and insertion intersection, smallest clear
aperture and travel, ...); the Engine reads the profile only.

Part frames (``frames = "opensci.mechanical_part_frames.v1"``) are yaw-only with +z up. POST: origin at the bottom face
centre, the top stud face at z = length. POST_HOLDER: origin at the bottom face centre on the post axis, the bore
opening at z = height, the fork along +x. MOUNT: origin at the post-interface point; +x is the optical axis of the
held optic (a reflector: its outward face normal); the seat centre is at ``(seat_stop_x or 0, 0, centre_height)``.
BREADBOARD: origin at a board corner on its bottom face; the top at z = thickness; holes at
``(edge + i * pitch, edge + j * pitch)`` on the top.

Everything here is pure: documents arrive as bytes or parsed JSON (the local store, the ``--mechanical`` files and the
``OS_OPTICS_MECHANICAL_CATALOG`` variable are read by ``os_optics.catalog.mechanical``), and ``MechanicalSources`` is
the set of documents one command uses.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import ConfigDict, Field, StrictBool, StringConstraints, ValidationError, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from ..._vendor.shared_contracts.base import OmitAbsentFields, StrictContractModel
from ..._vendor.shared_contracts.common.frozen_string_map import FrozenStringMap
from ..._vendor.shared_contracts.common.hashes import Sha256Digest
from ..._vendor.shared_contracts.common.osc1 import Osc1Error, canonicalize_osc1_bytes, canonicalize_osc1_text, osc1_digest
from ..._vendor.shared_contracts.common.timestamps import UtcTimestamp
from ..collision import CollisionCatalog, CollisionGeometry

MECHANICAL_CATALOG_SCHEMA_ID = "opensci.public_mechanical_catalog"
MECHANICAL_CATALOG_SCHEMA_VERSION = "1.4"
#: The document schema versions this Engine reads (a newer minor version is refused, never read partly).
SUPPORTED_MECHANICAL_SCHEMA_VERSIONS = ("1.0", "1.1", "1.2", "1.3", "1.4")
MECHANICAL_PART_FRAMES = "opensci.mechanical_part_frames.v1"
MECHANICAL_MANIFEST_SCHEMA_ID = "opensci.public_mechanical_catalog.manifest"
MECHANICAL_MANIFEST_VERSION = "1.0"
#: The field ``MechanicalCatalogManifestV1.release_path_template`` names exactly once.
RELEASE_PATH_FIELD = "{mechanical_version}"

PUBLISHER_OPENSCI = "OPENSCI"
PUBLISHER_USER = "USER"
OPENSCI_SKU_PATTERN = r"^OS-MECH(-[A-Z0-9]+)+$"
USER_SKU_PATTERN = r"^USER-MECH(-[A-Z0-9]+)+$"
ANY_SKU_PATTERN = r"^(OS|USER)-MECH(-[A-Z0-9]+)+$"
OPENSCI_VERSION_PATTERN = r"^m[1-9][0-9]*\.[0-9a-f]{12}$"
USER_VERSION_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
#: The scene's ``DisplayText`` grammar (an identity name is shown in scenes and drawings).
DISPLAY_NAME_PATTERN = r"^[A-Za-z0-9 ,.()/+=\-x]+$"
THREAD_PATTERN = r"^[A-Za-z0-9./\-x]+$"

MAX_SKU_CHARS = 120
MAX_VERSION_CHARS = 80
MAX_NAME_CHARS = 160
MAX_DESCRIPTION_CHARS = 240
MAX_THREAD_CHARS = 40
MAX_IDENTITIES = 4096
MAX_VISUAL_PRIMITIVES = 64
#: At most this many USER documents (besides one OPENSCI document) are used together.
MAX_USER_DOCUMENTS = 8
MAX_DOCUMENT_BYTES = 16 * 1024 * 1024
MAX_REPORTED_PROBLEMS = 10

# Resolver policy defaults and bounds (the private resolver policy's, without its price fields).
DEFAULT_PREFERRED_BEAM_HEIGHT_MM = 125.0
DEFAULT_BEAM_HEIGHT_STEP_MM = 0.5
DEFAULT_MIN_BEAM_HEIGHT_MM = 25.0
DEFAULT_MAX_BEAM_HEIGHT_MM = 400.0
DEFAULT_BOARD_EDGE_MARGIN_MM = 12.5
DEFAULT_INTER_CHAIN_CLEARANCE_MM = 0.5
DEFAULT_BEAM_CLEARANCE_MM = 0.0
DEFAULT_PARALLEL_TOLERANCE = 1e-9
DEFAULT_HORIZONTAL_TOLERANCE = 1e-6
DEFAULT_MAX_CHAIN_PLACEMENTS = 12000
DEFAULT_MAX_GEOMETRY_CHECKS = 3_000_000
DEFAULT_MAX_MOUNT_ATTEMPTS = 64
DEFAULT_MAX_TRANSLATIONS = 64
DEFAULT_MAX_LAYOUT_BACKTRACKS = 256
DEFAULT_DIAGNOSIS_MAX_GEOMETRY_CHECKS = 400_000
DEFAULT_MAX_BEAM_BRANCHES = 16
DEFAULT_MAX_BEAM_POINTS = 64
DEFAULT_OBLIQUE_BEAM_FOOTPRINT_MM = 1.0
DEFAULT_FALLBACK_CLEAR_APERTURE_RATIO = 0.85
DEFAULT_OBLIQUE_GLASS_INDEX = 1.4
DEFAULT_MAX_TILT_DEG = 30.0
MAX_TILT_BOUND_DEG = 30.0
DEFAULT_SIZE_TOLERANCE_MM = 0.1
MIN_BEAM_POINTS = 2
#: Floats that must agree (identity-defining parameters) agree within this (mm); the generator's rule, used by tests.
FACT_AGREEMENT_MM = 1e-6
QUARTER_TURN_DEG = 90
HALF_TURN_DEG = 180
_FULL_TURN_DEG = 360

Positive = Annotated[float, Field(gt=0, strict=True)]
FinitePositive = Annotated[Positive, Field(allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, strict=True)]
Finite = Annotated[float, Field(strict=True)]
UnitInterval = Annotated[float, Field(ge=0, le=1, strict=True)]
Vector3 = tuple[Finite, Finite, Finite]
Thread = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_THREAD_CHARS, pattern=THREAD_PATTERN)]
IdentitySku = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_SKU_CHARS, pattern=ANY_SKU_PATTERN)]
OpenSciPostSku = Annotated[str, StringConstraints(strict=True, max_length=MAX_SKU_CHARS, pattern=OPENSCI_SKU_PATTERN)]
CompatiblePostSkus = Annotated[tuple[OpenSciPostSku, ...], Field(min_length=1, max_length=MAX_IDENTITIES,
                                                                json_schema_extra={"uniqueItems": True})]
MechanicalVersion = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_VERSION_CHARS)]
OpenSciMechanicalVersion = Annotated[str, StringConstraints(strict=True, pattern=OPENSCI_VERSION_PATTERN)]
DisplayName = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_NAME_CHARS, pattern=DISPLAY_NAME_PATTERN)]
LocalName = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_NAME_CHARS)]
Description = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_DESCRIPTION_CHARS)]
Publisher = Literal["OPENSCI", "USER"]


# ------------------------------------------------------------------------------------------------------------ errors


class MechanicalErrorCode(StrEnum):
    """Why a mechanical document or a set of them cannot be used.

    * ``MECHANICAL_CATALOG_INVALID``: not a valid ``opensci.public_mechanical_catalog`` document (``problems`` lists
      the validation errors), or more documents than may be used together.
    * ``MECHANICAL_SCHEMA_UNSUPPORTED``: a schema version this Engine does not read (``details.supported``).
    * ``MECHANICAL_CATALOG_DIGEST_MISMATCH``: ``content_digest`` differs from the document's own digest.
    * ``MECHANICAL_CATALOG_NOT_CANONICAL``: an OPENSCI document whose bytes are not its osc1 canonical form.
    * ``MECHANICAL_IDENTITY_DUPLICATE``: two documents used together describe the same identity.
    * ``MECHANICAL_CATALOG_NOT_AVAILABLE``: a document a command needs (the one a plan binds) is not on this device.
    * ``MECHANICAL_FILE_UNREADABLE``: a file a caller named cannot be read.
    """

    MECHANICAL_CATALOG_INVALID = "MECHANICAL_CATALOG_INVALID"
    MECHANICAL_SCHEMA_UNSUPPORTED = "MECHANICAL_SCHEMA_UNSUPPORTED"
    MECHANICAL_CATALOG_DIGEST_MISMATCH = "MECHANICAL_CATALOG_DIGEST_MISMATCH"
    MECHANICAL_CATALOG_NOT_CANONICAL = "MECHANICAL_CATALOG_NOT_CANONICAL"
    MECHANICAL_IDENTITY_DUPLICATE = "MECHANICAL_IDENTITY_DUPLICATE"
    MECHANICAL_CATALOG_NOT_AVAILABLE = "MECHANICAL_CATALOG_NOT_AVAILABLE"
    MECHANICAL_FILE_UNREADABLE = "MECHANICAL_FILE_UNREADABLE"


class MechanicalCatalogError(ValueError):
    """A mechanical document problem: ``code`` (``MechanicalErrorCode``), ``message``, ``details``, ``problems``."""

    def __init__(self, code: MechanicalErrorCode | str, message: str, details: Mapping[str, Any] | None = None,
                 problems: Iterable[Mapping[str, Any]] = ()) -> None:
        self.code = MechanicalErrorCode(code)
        self.message = message
        self.details = dict(details or {})
        self.problems = [dict(p) for p in problems]
        super().__init__(f"{self.code.value}: {message}")

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code.value, "message": self.message, "details": self.details, "problems": self.problems}


# ------------------------------------------------------------------------------------------------------------ enums


class MechanicalKindV1(StrEnum):
    """The identity kinds of schemas 1.0 through 1.4."""

    POST = "POST"
    POST_HOLDER = "POST_HOLDER"
    FORK_CLAMP = "FORK_CLAMP"
    MOUNT = "MOUNT"
    LENS_TUBE = "LENS_TUBE"
    TUBE_CLAMP = "TUBE_CLAMP"
    IRIS_DIAPHRAGM = "IRIS_DIAPHRAGM"
    LASER_CLAMP = "LASER_CLAMP"
    DETECTOR_ADAPTER = "DETECTOR_ADAPTER"
    OBSERVATION_SCREEN = "OBSERVATION_SCREEN"
    THREAD_ADAPTER = "THREAD_ADAPTER"
    ADAPTER = "ADAPTER"
    OTHER = "OTHER"
    TRANSLATION_STAGE = "TRANSLATION_STAGE"
    BREADBOARD = "BREADBOARD"


class PublicBasisV1(StrEnum):
    """What a published parameter value rests on (never the value of that source).

    ``DATASHEET`` a structured manufacturer datasheet fact; ``REVIEWED_REFERENCE`` a reviewed engineering reference fact;
    ``CAD_DERIVED`` measured from a CAD model by a recorded derivation; ``FAMILY_RULE`` an explicit reviewed family rule;
    ``PREVIEW_ASSUMPTION`` an assumed value for preview-grade realization (always disclosed, no fact)."""

    DATASHEET = "DATASHEET"
    REVIEWED_REFERENCE = "REVIEWED_REFERENCE"
    CAD_DERIVED = "CAD_DERIVED"
    FAMILY_RULE = "FAMILY_RULE"
    PREVIEW_ASSUMPTION = "PREVIEW_ASSUMPTION"


BASIS_VALUES = frozenset(b.value for b in PublicBasisV1)
#: The bases that are facts (everything but an assumption).
FACT_BASES = frozenset({PublicBasisV1.DATASHEET, PublicBasisV1.REVIEWED_REFERENCE, PublicBasisV1.CAD_DERIVED,
                        PublicBasisV1.FAMILY_RULE})
#: Weakest first: a merged parameter takes the weakest basis of its members.
BASIS_STRENGTH_ORDER = (PublicBasisV1.PREVIEW_ASSUMPTION, PublicBasisV1.FAMILY_RULE, PublicBasisV1.CAD_DERIVED,
                        PublicBasisV1.REVIEWED_REFERENCE, PublicBasisV1.DATASHEET)


def weakest_basis(bases: Iterable[PublicBasisV1 | str]) -> PublicBasisV1 | None:
    """The weakest of ``bases`` (``BASIS_STRENGTH_ORDER``); None for none."""

    found = {PublicBasisV1(b) for b in bases}
    return next((b for b in BASIS_STRENGTH_ORDER if b in found), None)


class MountKindV1(StrEnum):
    FIXED = "FIXED"
    KINEMATIC = "KINEMATIC"
    XY_TRANSLATION = "XY_TRANSLATION"
    ROTATION = "ROTATION"
    CUBE_PLATFORM = "CUBE_PLATFORM"
    SELF_CENTERING = "SELF_CENTERING"
    RECTANGULAR_FILTER = "RECTANGULAR_FILTER"


class OpticShapeV1(StrEnum):
    ROUND = "ROUND"
    RECTANGULAR = "RECTANGULAR"
    CUBE = "CUBE"


class MechanismKindV1(StrEnum):
    TIP_TILT = "TIP_TILT"
    TRANSVERSE_TRANSLATION = "TRANSVERSE_TRANSLATION"
    AXIAL_ROTATION = "AXIAL_ROTATION"


class PostFasteningV1(StrEnum):
    """How a delivered mount is fixed to its post: the post's stud in the mount's tapped base hole (``PLAIN_STUD``), the
    mount's cap screw through its base into the post's top thread (``CAP_SCREW_THROUGH_BASE``), or the mount standing
    on the face with the tapped hole (``STUD_INTO_TAPPED_FACE``)."""

    CAP_SCREW_THROUGH_BASE = "CAP_SCREW_THROUGH_BASE"
    PLAIN_STUD = "PLAIN_STUD"
    STUD_INTO_TAPPED_FACE = "STUD_INTO_TAPPED_FACE"


#: The mechanisms a mount kind provides, exactly.
MOUNT_KIND_MECHANISMS = {
    MountKindV1.FIXED: frozenset(), MountKindV1.CUBE_PLATFORM: frozenset(),
    MountKindV1.KINEMATIC: frozenset({MechanismKindV1.TIP_TILT}),
    MountKindV1.XY_TRANSLATION: frozenset({MechanismKindV1.TRANSVERSE_TRANSLATION}),
    MountKindV1.ROTATION: frozenset({MechanismKindV1.AXIAL_ROTATION}),
}

_LASER_CLAMP_DATASHEET_KEYS = frozenset({
    "clamp_diameter_range_mm", "base_tilt_range_deg", "contact_points_per_ring",
    "screw_tip_material", "adjuster_thread", "support_thread", "ring_fastener_thread",
})

_TRANSLATION_STAGE_DATASHEET_KEYS = frozenset({
    "control", "drive", "guide", "locking", "total_travel_mm",
    "base_fastener", "output_thread", "thread_scope",
})

#: The parameters (basis keys) of each kind: exactly what the assembly resolver reads.
PARAM_KEYS = {
    MechanicalKindV1.ADAPTER: frozenset(),
    MechanicalKindV1.OTHER: frozenset(),
    MechanicalKindV1.FORK_CLAMP: frozenset({"compatible_tube_diameter_mm", "fork.opening_diameter_mm", "fork.step_diameter_mm",
                                            "fork.step_height_mm", "slot.width_mm", "slot.end_centers_mm", "fastener.thread",
                                            "fastener.included", "envelope"}),
    MechanicalKindV1.POST: frozenset({
        "diameter_mm", "length_mm", "top_thread", "top_stud_removable", "upper_tapped_thread",
        "upper_thread_marked_depth_mm", "upper_effective_thread_depth_mm",
    }),
    MechanicalKindV1.POST_HOLDER: frozenset({"post_diameter_mm", "height_mm", "tube_diameter_mm", "insertion_min_mm",
                                             "insertion_max_mm", "base.slot", "base.thread", "envelope",
                                             "contact_coverage_mm", "through_depth_mm", "base.diameter_mm", "base.thickness_mm"}),
    MechanicalKindV1.MOUNT: frozenset({
        "centre_height_mm", "envelope", "holds.size_mm", "holds.thickness", "holds.thickness_min_mm",
        "holds.thickness_max_mm", "holds.transmissive", "holds.clear_aperture_mm", "holds.retainer_depth_mm",
        "holds.rear_depth_mm", "cube_seat.support_height_mm", "cube_seat.groove_width_mm",
        "lens_seat", "gimbal", "clear_edge", "three_point", "self_centering", "rectangular_filter", "rotation_reference",
        "rectangular_filter.base_width_mm", "rectangular_filter.seat_height_mm", "rectangular_filter.clamp_spacing_mm",
        "rectangular_filter.reference_gap_mm", "rectangular_filter.reference_centre_x_mm",
        "rectangular_filter.nominal_max_thickness_mm", "rectangular_filter.contact_kind", "rectangular_filter.bottom_hole",
        "self_centering.diameter_range_mm", "self_centering.bottom_tap", "self_centering.jaws", "cube_seat.intrusion_mm", "cube_seat.model_version_conflict", "visual", "post_thread", "seat_stop_x_mm", "mechanism.TIP_TILT.travel",
        "mechanism.TRANSVERSE_TRANSLATION.travel", "mechanism.AXIAL_ROTATION.travel"}),
    MechanicalKindV1.LENS_TUBE: frozenset({
        "length_mm", "outer_diameter_mm", "bore.thread", "bore.gender", "bore.pitch_mm",
        "bore.nominal_length_mm", "bore.front_depth_mm", "bore.rear_depth_mm", "ring_thread",
        "bore_diameter_mm", "ring_opening_mm", "ring_thickness_mm", "ring_starts_mm",
    }),
    MechanicalKindV1.TUBE_CLAMP: frozenset({
        "clamp_inner_diameter_mm", "centre_height_mm", "body_thickness_mm", "overall_width_mm",
        "overall_height_mm", "outer_diameter_mm", "mounting_holes", "mounting_lower_cylinder_span_cad_mm",
        "mounting_clearance_diameter_cad_mm", "mounting_counterbore_diameter_cad_mm",
    }),
    MechanicalKindV1.TRANSLATION_STAGE: _TRANSLATION_STAGE_DATASHEET_KEYS | frozenset({
        "axis_keys", "guide_axes", "output_origin_mm", "output_normal", "output_size_mm",
        "base_counterbores_uv_mm", "output_taps_uv_mm", "auxiliary_uv_mm", "auxiliary_spec",
        "base_through_uv_mm", "base_bore_diameter_mm", "output_taps",
    }),
    MechanicalKindV1.DETECTOR_ADAPTER: frozenset({
        "overall_size_mm", "mounting_pitch_mm", "stage_clearance_diameter_mm",
        "stage_counterbore_diameter_mm", "stage_counterbore_depth_mm",
    }),
    MechanicalKindV1.OBSERVATION_SCREEN: frozenset({
        "screen_size_mm", "screen_thickness_mm", "screen_material", "clamp_included",
        "post_included", "post_holder_included", "included_post_diameter_mm", "included_post_length_mm",
    }),
    MechanicalKindV1.THREAD_ADAPTER: frozenset({
        "optic_diameter_mm", "internal_thread", "external_thread",
        "body_thickness_mm", "spanner_hole_pitch_mm", "retaining_ring_count",
    }),
    MechanicalKindV1.LASER_CLAMP: _LASER_CLAMP_DATASHEET_KEYS | frozenset({
        "ring_centres_x_mm", "ring_axis_height_mm", "ring_width_mm", "ring_bore_diameter_mm",
        "tip_plane_radius_mm", "base_length_mm", "base_width_mm", "base_thickness_mm",
        "base_stack_height_mm", "end_plate_thickness_mm", "support_hole_x_mm", "support_pilot_diameter_mm",
        "centre_hole_x_mm", "lower_centre_bore_mm", "upper_centre_bore_mm", "ring_station_x_mm",
        "ring_hole_offset_y_mm", "lower_passage_diameter_mm", "lower_entry_diameter_mm",
        "upper_recess_diameter_mm", "upper_recess_depth_mm", "upper_passage_diameter_mm",
        "foot_pilot_diameter_mm", "knob_x_mm", "knob_radius_mm", "knob_drop_mm", "pose_min_mm", "pose_max_mm",
    }),
    MechanicalKindV1.IRIS_DIAPHRAGM: frozenset({
        "aperture_range_mm", "centre_height_mm", "body_diameter_mm", "body_thickness_mm",
        "axis_offset_mm", "core_radius_mm", "bottom_thread", "adjustment_method",
    }),
    MechanicalKindV1.BREADBOARD: frozenset({"size_x_mm", "size_y_mm", "thickness_mm", "pitch_mm", "edge_offset_mm",
                                            "thread", "envelope"}),
}


# ------------------------------------------------------------------------------------------------------------ shapes


class BoxV1(StrictContractModel):
    """An axis-aligned box in a part's own frame (mm), ``min_mm < max_mm`` on every axis."""

    min_mm: Vector3
    max_mm: Vector3

    @model_validator(mode="after")
    def _ordered(self) -> BoxV1:
        if any(lo >= hi for lo, hi in zip(self.min_mm, self.max_mm, strict=True)):
            raise ValueError("a box needs min_mm < max_mm on every axis")
        return self


class VisualPrimitiveV1(StrictContractModel):
    """A neutral visual primitive in the part's own frame (mm): a BOX (``min_mm``, ``max_mm``) or a CYLINDER / tube
    (``base_mm``, ``axis``, ``length_mm``, ``radius_mm``, ``inner_radius_mm`` below ``radius_mm``)."""

    kind: Literal["BOX", "CYLINDER"]
    finish: Literal["BODY", "DARK", "GLASS", "METAL"]
    min_mm: Vector3 | None = None
    max_mm: Vector3 | None = None
    base_mm: Vector3 | None = None
    axis: Literal["x", "y", "z"] | None = None
    length_mm: Positive | None = None
    radius_mm: Positive | None = None
    inner_radius_mm: NonNegative = 0.0

    @model_validator(mode="after")
    def _shape(self) -> VisualPrimitiveV1:
        box = (self.min_mm, self.max_mm)
        cylinder = (self.base_mm, self.axis, self.length_mm, self.radius_mm)
        if self.kind == "BOX":
            if any(v is None for v in box) or any(v is not None for v in cylinder) or self.inner_radius_mm:
                raise ValueError("a BOX has min_mm and max_mm only")
            if any(lo >= hi for lo, hi in zip(self.min_mm, self.max_mm, strict=True)):  # type: ignore[arg-type]
                raise ValueError("a BOX needs min_mm < max_mm on every axis")
        else:
            if any(v is None for v in cylinder) or any(v is not None for v in box):
                raise ValueError("a CYLINDER has base_mm, axis, length_mm and radius_mm only")
            if self.inner_radius_mm >= self.radius_mm:  # type: ignore[operator]
                raise ValueError("a tube's inner_radius_mm must be below radius_mm")
        return self

    def payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)

    def sort_key(self) -> str:
        """The canonical order of a primitive list: by the osc1 text of the payload."""

        return canonicalize_osc1_text(self.payload())


def canonical_visual(primitives: Iterable[VisualPrimitiveV1]) -> tuple[VisualPrimitiveV1, ...]:
    """``primitives`` deduplicated (equal payloads) and in canonical order (the generator's rule)."""

    unique = {p.sort_key(): p for p in primitives}
    return tuple(unique[key] for key in sorted(unique))


class IdentityProfileV1(StrictContractModel):
    """``SINGLE``: one member, or all members agree. ``CONSERVATIVE``: the published values are the conservative merge
    of several members; ``conservative_parameters`` names the parameters whose value differs from some member's."""

    kind: Literal["SINGLE", "CONSERVATIVE"]
    conservative_parameters: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _parameters(self) -> IdentityProfileV1:
        params = self.conservative_parameters
        if list(params) != sorted(set(params)):
            raise ValueError("conservative_parameters must be sorted and unique")
        if (self.kind == "CONSERVATIVE") != bool(params):
            raise ValueError("conservative_parameters is non-empty exactly for a CONSERVATIVE profile")
        return self


class ForkBaseV1(StrictContractModel):
    """An integrated clamping fork: a slot along the holder's +x whose centreline runs from ``slot_start_mm`` to
    ``slot_end_mm`` (distances from the post axis), fixed by one screw into a board hole on that centreline."""

    kind: Literal["INTEGRATED_FORK"]
    slot_start_mm: Positive
    slot_end_mm: Positive
    slot_width_mm: Positive
    thread: Thread
    body: BoxV1

    @model_validator(mode="after")
    def _slot(self) -> ForkBaseV1:
        if self.slot_end_mm <= self.slot_start_mm:
            raise ValueError("a fork slot ends after it starts")
        return self


class MountMechanismV1(StrictContractModel):
    """An adjustment of the mount in its own frame: ``TIP_TILT`` rotations about +y and +z over ``[-travel, +travel]``
    degrees; ``TRANSVERSE_TRANSLATION`` translations along +y and +z over ``[-travel, +travel]`` mm;
    ``AXIAL_ROTATION`` rotation about +x, ``travel`` the half range in degrees (180 = a full turn)."""

    kind: MechanismKindV1
    travel: Positive
    control: Literal["MANUAL"]
    adjustment: Literal["FINE_ADJUSTER", "CONTINUOUS_CLAMPED"]


class MountHoldsV1(StrictContractModel):
    """What a mount accepts. ROUND: ``size_mm`` is the optic diameter; RECTANGULAR: its short edge; CUBE: the cube edge.
    ``thickness_*``: the optic's axial thickness range, a None bound unlimited on that side; both None on a ROUND or
    RECTANGULAR mount means the range is not recorded (plan derivation then rejects the mount). ``clear_aperture_mm``
    None: unknown (plan derivation assumes ``policy.fallback_clear_aperture_ratio`` of the size and discloses it);
    ``retainer_depth_mm`` / ``rear_depth_mm`` None: taken from the envelope."""

    shape: OpticShapeV1
    size_mm: Positive
    size_tolerance_mm: NonNegative = DEFAULT_SIZE_TOLERANCE_MM
    thickness_min_mm: NonNegative | None = None
    thickness_max_mm: Positive | None = None
    transmissive: Annotated[bool, Field(strict=True)]
    clear_aperture_mm: Positive | None = None
    retainer_depth_mm: NonNegative | None = None
    rear_depth_mm: NonNegative | None = None

    @model_validator(mode="after")
    def _thickness(self) -> MountHoldsV1:
        lo, hi = self.thickness_min_mm, self.thickness_max_mm
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("thickness_min_mm must not exceed thickness_max_mm")
        return self


# ------------------------------------------------------------------------------------------------------------ identities


class MechanicalIdentityBaseV1(OmitAbsentFields, StrictContractModel):
    """Fields every identity carries. ``basis`` maps a parameter of the kind (``PARAM_KEYS``) to its
    ``PublicBasisV1``; a parameter without an entry is NOT_RECORDED (``basis_of`` returns None)."""

    KIND: ClassVar[MechanicalKindV1]
    _omit_when_none = ("collision",)

    opensci_sku: IdentitySku
    display_name: DisplayName
    display_name_zh_cn: LocalName
    description: Description | None = None
    description_zh_cn: Description | None = None
    profile: IdentityProfileV1
    basis: FrozenStringMap = Field(default_factory=FrozenStringMap)
    visual: tuple[VisualPrimitiveV1, ...] = Field(min_length=1, max_length=MAX_VISUAL_PRIMITIVES)
    color_rgb: tuple[UnitInterval, UnitInterval, UnitInterval]
    collision: CollisionGeometry | None = None

    @model_validator(mode="after")
    def _identity_rules(self) -> MechanicalIdentityBaseV1:
        keys = PARAM_KEYS[self.KIND]
        unknown = sorted(set(self.basis) - keys)
        if unknown:
            raise ValueError(f"basis names parameters a {self.KIND.value} does not have: {unknown}")
        bad = sorted(k for k, v in self.basis.items() if v not in BASIS_VALUES)
        if bad:
            raise ValueError(f"basis values must be one of {[b.value for b in PublicBasisV1]} (parameters {bad})")
        unknown = sorted(set(self.profile.conservative_parameters) - keys)
        if unknown:
            raise ValueError(f"conservative_parameters names parameters a {self.KIND.value} does not have: {unknown}")
        keys_in_order = [p.sort_key() for p in self.visual]
        if keys_in_order != sorted(set(keys_in_order)):
            raise ValueError("visual primitives must be unique and in canonical order (sorted by their osc1 text)")
        return self

    def basis_of(self, parameter: str) -> PublicBasisV1 | None:
        value = self.basis.get(parameter)
        return None if value is None else PublicBasisV1(value)

    def is_fact(self, parameter: str) -> bool:
        return self.basis_of(parameter) in FACT_BASES

    def payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


class PostIdentityV1(MechanicalIdentityBaseV1):
    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.POST

    kind: Literal["POST"]
    diameter_mm: Positive
    length_mm: Positive
    top_thread: Thread
    bottom_relief_mm: Positive | None = None
    top_relief_mm: Positive | None = None


    top_stud_removable: StrictBool | None = None
    upper_tapped_thread: Thread | None = None
    upper_thread_marked_depth_mm: Positive | None = None
    upper_effective_thread_depth_mm: Positive | None = None

    @model_validator(mode="after")
    def _upper_thread_depths(self) -> PostIdentityV1:
        for name in ("upper_thread_marked_depth_mm", "upper_effective_thread_depth_mm"):
            depth = getattr(self, name)
            if depth is not None and depth > self.length_mm:
                raise ValueError(f"{name} must fit within the post length")
        return self


class RoundBaseV1(StrictContractModel):
    kind: Literal["STEPPED_ROUND"]
    diameter_mm: Positive
    thickness_mm: Positive


class ForkClampIdentityV1(MechanicalIdentityBaseV1):
    """A separate fork, centred on the post axis with the slot along local +x."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.FORK_CLAMP
    kind: Literal["FORK_CLAMP"]
    compatible_tube_diameter_mm: Positive
    opening_diameter_mm: Positive
    shoulder_diameter_mm: Positive
    shoulder_height_mm: Positive
    slot_start_mm: Positive
    slot_end_mm: Positive
    slot_width_mm: Positive
    thread: Thread
    included: Literal[True]
    body: BoxV1
    arm_solid_mm: BoxV1 | None = None
    contact_thickness_mm: Positive | None = None
    screw_seat_height_mm: Positive | None = None
    screw_head_diameter_mm: Positive | None = None
    screw_head_height_mm: Positive | None = None

    @model_validator(mode="after")
    def _fork(self) -> ForkClampIdentityV1:
        thickness, seat = self.contact_thickness_mm, self.screw_seat_height_mm
        if thickness is not None and thickness < self.shoulder_height_mm:
            raise ValueError("fork contact sits above the body")
        if seat is not None and (thickness is None or seat >= thickness):
            raise ValueError("invalid fork screw seat height")
        if ((self.screw_head_height_mm is None) != (self.screw_head_diameter_mm is None)
                or (self.screw_head_height_mm is not None and seat is None)):
            raise ValueError("fork screw head needs both dimensions and a seat")
        if (arm := self.arm_solid_mm) is not None:
            if (thickness is None or arm.min_mm[2] < 0 or arm.max_mm[2] > thickness
                    or any(arm.min_mm[i] < self.body.min_mm[i] or arm.max_mm[i] > self.body.max_mm[i]
                           for i in range(2))):
                raise ValueError("fork arm volume lies outside the contact body")
        if not (re.fullmatch(r"M[1-9][0-9]*", self.thread) and self.slot_width_mm > float(self.thread[1:])
                and self.compatible_tube_diameter_mm < self.opening_diameter_mm < self.shoulder_diameter_mm
                and self.shoulder_diameter_mm / 2 < self.slot_start_mm < self.slot_end_mm
                and self.slot_end_mm + self.slot_width_mm / 2 <= self.body.max_mm[0]):
            raise ValueError("incompatible fork opening, screw or slot")
        return self


class PostHolderIdentityV1(MechanicalIdentityBaseV1):
    """``insertion_min_mm <= insertion_max_mm <= height_mm`` (mm below the bore opening a post may be inserted)."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.POST_HOLDER

    kind: Literal["POST_HOLDER"]
    post_diameter_mm: Positive
    height_mm: Positive
    tube_diameter_mm: Positive
    insertion_min_mm: Positive | None = None
    insertion_max_mm: Positive | None = None
    contact_coverage_mm: Positive | None = None
    through_depth_mm: Positive | None = None
    base: ForkBaseV1 | RoundBaseV1 = Field(discriminator="kind")
    knob_solid_mm: BoxV1 | None = None
    tool_space_mm: BoxV1 | None = None

    @model_validator(mode="after")
    def _insertion(self) -> PostHolderIdentityV1:
        if not isinstance(self.base, RoundBaseV1) and (self.knob_solid_mm or self.tool_space_mm):
            raise ValueError("holder contact volumes require a stepped base")
        if isinstance(self.base, RoundBaseV1):
            if (self.insertion_min_mm is not None or self.insertion_max_mm is not None or self.contact_coverage_mm is None
                    or self.through_depth_mm is None or not self.contact_coverage_mm <= self.through_depth_mm <= self.height_mm
                    or self.base.diameter_mm <= self.tube_diameter_mm or self.base.thickness_mm >= self.height_mm):
                raise ValueError("a stepped base requires contact coverage and through depth")
        elif (self.contact_coverage_mm is not None or self.through_depth_mm is not None or self.insertion_min_mm is None
              or self.insertion_max_mm is None or not self.insertion_min_mm <= self.insertion_max_mm <= self.height_mm):
            raise ValueError("the insertion interval must lie within the holder height")
        return self


class CubeSeatV1(StrictContractModel):
    """Nominal centred, upright cube seating. Zero intrusion records no detected overlap."""

    support_height_mm: Positive
    groove_width_mm: Positive | None = None
    intrusion_mm: NonNegative
    model_version_conflict: StrictBool


class LensSeatV1(StrictContractModel):
    """Nominal unpadded round seat, entering from −X and supported at the +X shoulder."""

    trial_diameter_mm: Positive
    span_mm: Positive
    ring_thickness_mm: Positive
    shoulder_bore_mm: Positive
    ring_bore_mm: Positive
    shoulder_x_mm: Finite
    flat_only: StrictBool
    unshimmed_only: StrictBool = False

    @model_validator(mode="after")
    def _stack(self) -> LensSeatV1:
        if self.flat_only and not self.unshimmed_only:
            raise ValueError("flat_only lens_seat requires unshimmed_only")
        if self.ring_thickness_mm >= self.span_mm:
            raise ValueError("lens_seat must leave positive axial space")
        if max(self.shoulder_bore_mm, self.ring_bore_mm) >= self.trial_diameter_mm:
            raise ValueError("lens_seat requires positive radial overlap at both contact faces")
        return self


class GimbalV1(StrictContractModel):
    """Spherical support in the installation frame, with a clearance slot and STEP reference pose."""

    slot_fastener: Literal["M4", "M6"]
    slot_width_mm: Positive | None = None
    retainer_thread: Thread | None = None
    retainer_count: Annotated[int, Field(strict=True, gt=0)] | None = None
    pivot_mm: Vector3 | None = None
    seat_mm: Vector3 | None = None
    # Risk from a scoped flat-back trial. The actual trial geometry is recorded alongside the evidence.
    flat_back_interference: StrictBool | None = None

    def has_slot_clearance(self) -> bool:
        width = self.slot_width_mm
        return width is not None and math.isfinite(width) and width > int(self.slot_fastener[1:])

    @model_validator(mode="after")
    def _clearance(self) -> GimbalV1:
        if self.slot_width_mm is not None and not self.has_slot_clearance():
            raise ValueError("open slot must clear the nominal fastener shank")
        return self


class ClearEdgeFaceV1(StrictContractModel):
    """A face frame expressed in the primary installation frame."""

    origin_mm: Vector3
    axes: tuple[Vector3, Vector3, Vector3]
    opening_direction_y: Annotated[int, Field(strict=True, ge=-1, le=1)]

    @model_validator(mode="after")
    def _signed_opening(self) -> ClearEdgeFaceV1:
        if self.opening_direction_y == 0:
            raise ValueError("clear_edge opening_direction_y must be -1 or +1")
        return self


class ClearEdgeFacesV1(StrictContractModel):
    z_low: ClearEdgeFaceV1 = Field(alias="Z_LOW")
    y_low: ClearEdgeFaceV1 = Field(alias="Y_LOW")

    @model_validator(mode="after")
    def _frames(self) -> ClearEdgeFacesV1:
        if self.z_low.origin_mm != (0, 0, 0) or self.z_low.axes != ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            raise ValueError("clear_edge Z_LOW must be the primary installation frame")
        if self.y_low.axes != ((1, 0, 0), (0, 0, 1), (0, -1, 0)):
            raise ValueError("clear_edge Y_LOW axes must preserve the optical axis and use the side face normal")
        return self


class ClearEdgeV1(StrictContractModel):
    """Reference CAD geometry for a clear-edge mount with no verified support or clamp range."""

    handedness: Literal["LEFT", "RIGHT"]
    bore_diameter_mm: Positive
    placeholder_thickness_mm: Positive
    installation_faces: ClearEdgeFacesV1


ThreePointCoordinate = Annotated[float, Field(strict=True, allow_inf_nan=False)]
ThreePointVector = tuple[ThreePointCoordinate, ThreePointCoordinate, ThreePointCoordinate]
ThreePointLength = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
ThreePointAxis = tuple[Literal[-1, 0, 1], Literal[-1, 0, 1], Literal[-1, 0, 1]]


class ThreePointFaceV1(StrictContractModel):
    """A slotted support face expressed in the primary installation frame."""

    origin_mm: ThreePointVector
    axes: tuple[ThreePointAxis, ThreePointAxis, ThreePointAxis]
    slot_width_mm: ThreePointLength
    slot_center_distance_mm: ThreePointLength

    @model_validator(mode="before")
    @classmethod
    def _integer_axes(cls, raw):
        if isinstance(raw, Mapping):
            axes = raw.get("axes")
            if not isinstance(axes, (tuple, list)) or any(
                not isinstance(axis, (tuple, list)) or any(type(value) is not int for value in axis)
                for axis in axes
            ):
                raise ValueError("three_point directions require integer components")
        return raw


class ThreePointFacesV1(StrictContractModel):
    y_low: ThreePointFaceV1 = Field(alias="Y_LOW")
    x_low: ThreePointFaceV1 = Field(alias="X_LOW")

    @model_validator(mode="after")
    def _frames(self) -> ThreePointFacesV1:
        if self.y_low.origin_mm != (0, 0, 0) or self.y_low.axes != ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            raise ValueError("three_point Y_LOW must be the primary installation frame")
        if self.x_low.axes != ((1, 0, 0), (0, 0, -1), (0, 1, 0)):
            raise ValueError("three_point X_LOW axes must preserve the optical axis and use the side face normal")
        return self


class ThreePointV1(StrictContractModel):
    """Two support datums and three parallel adjuster references for a virtual trial."""

    installation_faces: ThreePointFacesV1
    adjuster_centres_mm: tuple[ThreePointVector, ThreePointVector, ThreePointVector]
    seat_centre_mm: ThreePointVector
    seat_diameter_mm: ThreePointLength
    seat_depth_mm: ThreePointLength
    bare_bore_diameter_mm: ThreePointLength

    @model_validator(mode="after")
    def _reference_geometry(self) -> ThreePointV1:
        (x, y, z), (x1, y1, z1), (x2, y2, z2) = self.adjuster_centres_mm
        if x != x1 or x != x2 or y1 != y or z2 != z or z1 == z or y2 == y:
            raise ValueError("three_point adjusters require the ordered L pattern in a common YZ plane")
        if self.bare_bore_diameter_mm >= self.seat_diameter_mm:
            raise ValueError("three_point bare bore must be smaller than the seat")
        return self


class SelfCenteringTapV1(StrictContractModel):
    thread: Literal["M4"]
    nominal_depth_mm: ThreePointLength | None = None
    effective_depth_mm: None = None


class SelfCenteringJawV1(StrictContractModel):
    """A +X pivot line represented by its unique intersection with X=0."""

    body_key: Literal["jaw_1", "jaw_2", "jaw_3"]
    pivot_mm: ThreePointVector

    @field_validator("pivot_mm")
    @classmethod
    def _pivot_on_reference_plane(cls, pivot: ThreePointVector) -> ThreePointVector:
        if pivot[0] != 0:
            raise ValueError("self-centering jaw pivot_mm must lie on X=0")
        return pivot


class SelfCenteringV1(StrictContractModel):
    """Primary frame: optical +X, upright +Z, origin at the bottom tap mouth."""

    optic_axis_origin_mm: ThreePointVector
    diameter_min_mm: ThreePointLength
    diameter_max_mm: ThreePointLength
    bottom_tap: SelfCenteringTapV1
    jaws: tuple[SelfCenteringJawV1, SelfCenteringJawV1, SelfCenteringJawV1]

    @model_validator(mode="after")
    def _reference_geometry(self) -> SelfCenteringV1:
        if self.diameter_min_mm >= self.diameter_max_mm:
            raise ValueError("self_centering requires an increasing nominal diameter interval")
        if tuple(jaw.body_key for jaw in self.jaws) != ("jaw_1", "jaw_2", "jaw_3"):
            raise ValueError("self_centering requires ordered jaw_1, jaw_2, jaw_3")
        if self.optic_axis_origin_mm[0] != 0:
            raise ValueError("self_centering axis datum must lie on X=0")
        if len({jaw.pivot_mm[1:] for jaw in self.jaws}) != 3:
            raise ValueError("self_centering requires three distinct +X pivot lines")
        return self


class RectangularFilterBottomHoleV1(StrictContractModel):
    """Counterbored mounting clearance, measured from the seat side."""

    clearance_diameter_mm: ThreePointLength
    counterbore_diameter_mm: ThreePointLength
    counterbore_depth_mm: ThreePointLength

    @model_validator(mode="after")
    def _diameters(self) -> RectangularFilterBottomHoleV1:
        if self.clearance_diameter_mm <= 4:
            raise ValueError("M4 clearance diameter must exceed 4 mm")
        if self.counterbore_diameter_mm <= self.clearance_diameter_mm:
            raise ValueError("counterbore diameter must exceed clearance diameter")
        return self


class RectangularFilterV1(StrictContractModel):
    """Static reference geometry with optical +X, lateral +Y and upward +Z."""

    base_width_mm: ThreePointLength
    seat_height_mm: ThreePointLength
    clamp_spacing_mm: ThreePointLength
    reference_gap_mm: ThreePointLength
    reference_centre_x_mm: Annotated[float, Field(strict=True, allow_inf_nan=False)]
    nominal_max_thickness_mm: ThreePointLength
    contact_kind: Literal["PAD_PAIR", "NYLON_RIM"]
    bottom_hole: RectangularFilterBottomHoleV1

    @model_validator(mode="after")
    def _static_geometry(self) -> RectangularFilterV1:
        if self.clamp_spacing_mm > self.base_width_mm:
            raise ValueError("clamp spacing must fit the base width")
        if self.bottom_hole.counterbore_depth_mm >= self.seat_height_mm:
            raise ValueError("counterbore depth must leave a clearance bore below the seat")
        return self

    def validate_envelope(self, envelope: BoxV1) -> None:
        lo, hi = envelope.min_mm, envelope.max_mm
        tolerance = FACT_AGREEMENT_MM
        if not lo[2] - tolerance <= self.seat_height_mm <= hi[2] + tolerance:
            raise ValueError("rectangular_filter seat height must lie inside the envelope")
        half_gap = self.reference_gap_mm / 2
        if (self.reference_centre_x_mm - half_gap < lo[0] - tolerance
                or self.reference_centre_x_mm + half_gap > hi[0] + tolerance):
            raise ValueError("rectangular_filter reference gap faces must lie inside the envelope")
        # The centred clamp points lie within the centred seat width by _static_geometry.
        half_width = self.base_width_mm / 2
        if -half_width < lo[1] - tolerance or half_width > hi[1] + tolerance:
            raise ValueError("rectangular_filter seat width must lie inside the envelope")


class RotationReferenceV1(StrictContractModel):
    """Reviewed dimensions and controls for a reference-only rotation mount."""

    adjustment: Literal["MANUAL_UNVERIFIED", "INDEPENDENT_DIAL", "COARSE_FINE"]
    optic_diameter_mm: FinitePositive
    scale_division_deg: Annotated[FinitePositive, Field(le=_FULL_TURN_DEG)]
    clear_aperture_mm: FinitePositive | None = None
    post_thread: Literal["M4"] | None = None
    rotation_range_deg: Annotated[FinitePositive, Field(le=_FULL_TURN_DEG)] | None = None
    fine_rotation_range_deg: tuple[Finite, Finite] | None = None
    vernier_resolution_arcmin: FinitePositive | None = None
    optic_port_thread: Literal["SM1.5"] | None = None

    @model_validator(mode="after")
    def _adjustment_fields(self) -> RotationReferenceV1:
        optional = self.model_fields_set - {"adjustment", "optic_diameter_mm", "scale_division_deg"}
        if any(getattr(self, name) is None for name in optional):
            raise ValueError("omit unknown rotation_reference fields")
        aperture = {"clear_aperture_mm"}
        hardware = {"post_thread", "rotation_range_deg", "optic_port_thread"}
        fine = {"fine_rotation_range_deg", "vernier_resolution_arcmin"}
        expected = {
            "MANUAL_UNVERIFIED": (aperture, aperture),
            "INDEPENDENT_DIAL": (hardware | aperture, hardware | aperture),
            "COARSE_FINE": (hardware | fine, hardware | fine | aperture),
        }
        required, allowed = expected[self.adjustment]
        if not required <= optional <= allowed:
            raise ValueError(f"invalid rotation_reference fields for {self.adjustment}")
        if self.clear_aperture_mm is not None and self.clear_aperture_mm > self.optic_diameter_mm:
            raise ValueError("clear_aperture_mm exceeds optic_diameter_mm")
        if self.fine_rotation_range_deg is not None:
            lo, hi = self.fine_rotation_range_deg
            if not -HALF_TURN_DEG < lo < 0 < hi < HALF_TURN_DEG:
                raise ValueError("fine_rotation_range_deg must straddle zero within (-180, 180)")
        return self


class MountIdentityV1(MechanicalIdentityBaseV1):
    """Conventional mounts declare their post fastening and the mechanism required by their mount kind.

    A slotted spherical KINEMATIC mount uses ``gimbal`` for its reference geometry. Its axis height equals the
    pivot's installation-frame Z when the pivot is recorded.
    """

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.MOUNT
    _omit_when_none = (*MechanicalIdentityBaseV1._omit_when_none, "compatible_post_skus")

    model_config = ConfigDict(json_schema_extra={
        "if": {
            "required": ["mount_kind"],
            "properties": {"mount_kind": {"const": MountKindV1.RECTANGULAR_FILTER.value}},
        },
        "then": {"not": {"required": ["centre_height_mm"]}},
        "else": {
            "required": ["centre_height_mm"],
            "properties": {"centre_height_mm": {"type": "number"}},
        },
    })

    kind: Literal["MOUNT"]
    mount_kind: MountKindV1
    holds: MountHoldsV1 | None = None
    post_thread: Thread | None = None
    compatible_post_skus: CompatiblePostSkus | SkipJsonSchema[None] = Field(
        default_factory=lambda: None,
        description="Schema 1.3 only. Sorted post identities permitted for this mount. Does not certify thread depth.")
    post_fastening: tuple[PostFasteningV1, ...] = ()
    centre_height_mm: Positive | None = None
    seat_stop_x_mm: Finite | None = None
    cube_seat: CubeSeatV1 | None = None
    lens_seat: LensSeatV1 | None = None
    envelope: BoxV1
    mechanisms: tuple[MountMechanismV1, ...] = ()
    gimbal: GimbalV1 | None = None
    clear_edge: ClearEdgeV1 | None = None
    three_point: ThreePointV1 | None = None
    self_centering: SelfCenteringV1 | None = None
    rectangular_filter: RectangularFilterV1 | None = None
    rotation_reference: RotationReferenceV1 | None = None

    def _validate_rotation_reference(self) -> None:
        forbidden = {"holds", "post_thread", "seat_stop_x_mm", "cube_seat", "lens_seat",
                     "gimbal", "clear_edge", "three_point", "self_centering", "rectangular_filter"}
        if (self.mount_kind is not MountKindV1.ROTATION or self.centre_height_mm is None
                or not math.isfinite(self.centre_height_mm) or self.mechanisms or self.post_fastening
                or forbidden & self.model_fields_set):
            raise ValueError("rotation_reference requires a ROTATION mount with a finite centre height and no fit or travel claims")
        keys = {"centre_height_mm", "envelope", "rotation_reference"}
        if (set(self.basis) != keys or self.profile.conservative_parameters
                or any(self.basis_of(key) is not PublicBasisV1.REVIEWED_REFERENCE for key in keys)):
            raise ValueError("rotation_reference requires exactly three REVIEWED_REFERENCE basis keys and no conservative parameters")
        lo, hi = self.envelope.min_mm, self.envelope.max_mm
        if not (lo[0] <= 0 <= hi[0] and lo[1] <= 0 <= hi[1] and lo[2] <= 0 <= self.centre_height_mm <= hi[2]):
            raise ValueError("rotation_reference envelope must contain the origin and axis centre")
        if len(self.visual) != 1:
            raise ValueError("rotation_reference requires one BODY BOX matching the envelope")
        box = self.visual[0]
        if (box.kind, box.finish, box.min_mm, box.max_mm) != ("BOX", "BODY", lo, hi):
            raise ValueError("rotation_reference requires one BODY BOX matching the envelope")

    @model_validator(mode="after")
    def _mount_rules(self) -> MountIdentityV1:
        if "compatible_post_skus" in self.model_fields_set:
            allowed = self.compatible_post_skus
            if not allowed or tuple(sorted(set(allowed))) != allowed:
                raise ValueError("compatible_post_skus must be non-empty, sorted and unique")
            if self.profile.kind != "SINGLE" or self.post_thread is None:
                raise ValueError("compatible_post_skus requires a SINGLE mount with a post_thread")
        if self.rotation_reference is not None:
            self._validate_rotation_reference()
            return self
        if ("rotation_reference" in self.model_fields_set or "rotation_reference" in self.basis
                or "rotation_reference" in self.profile.conservative_parameters):
            raise ValueError("rotation_reference requires a non-null reference profile")
        if self.mount_kind is MountKindV1.RECTANGULAR_FILTER:
            if (self.rectangular_filter is None or "centre_height_mm" in self.model_fields_set or self.holds is not None
                    or self.post_thread is not None or self.post_fastening or self.mechanisms
                    or self.lens_seat is not None or self.cube_seat is not None or self.seat_stop_x_mm is not None
                    or self.gimbal is not None or self.clear_edge is not None or self.three_point is not None
                    or self.self_centering is not None or any(
                        key.split(".")[0] in {"centre_height_mm", "holds", "post_thread", "seat_stop_x_mm", "self_centering"}
                        for key in self.basis
                    )):
                raise ValueError("RECTANGULAR_FILTER requires static preview geometry with a case-specific centre height")
            self.rectangular_filter.validate_envelope(self.envelope)
            return self
        if self.rectangular_filter is not None or any(key.split(".")[0] == "rectangular_filter" for key in self.basis):
            raise ValueError("rectangular_filter geometry requires the RECTANGULAR_FILTER mount kind")
        if self.centre_height_mm is None:
            raise ValueError("mount requires centre_height_mm")
        if self.mount_kind is MountKindV1.SELF_CENTERING:
            config = self.self_centering
            if (config is None or self.holds is not None or self.post_thread is not None
                    or self.post_fastening or self.mechanisms or self.lens_seat is not None
                    or self.cube_seat is not None or self.seat_stop_x_mm is not None
                    or self.gimbal is not None or self.clear_edge is not None or self.three_point is not None
                    or any(key.startswith("holds.") for key in self.basis)):
                raise ValueError("SELF_CENTERING requires discrete preview geometry without asserted fit or support")
            if self.basis_of("self_centering.jaws") is not PublicBasisV1.PREVIEW_ASSUMPTION:
                raise ValueError("self_centering jaw pivot lines require PREVIEW_ASSUMPTION basis")
            if self.centre_height_mm != config.optic_axis_origin_mm[2]:
                raise ValueError("self_centering centre height must match the +Z axis datum")
            return self
        if self.self_centering is not None or any(key.split(".")[0] == "self_centering" for key in self.basis):
            raise ValueError("self_centering geometry requires the SELF_CENTERING mount kind")
        if self.holds is None:
            raise ValueError("ordinary mount requires holds")
        if self.three_point is not None:
            if (self.mount_kind is not MountKindV1.KINEMATIC or self.holds.shape is not OpticShapeV1.ROUND
                    or self.holds.transmissive or self.post_thread is not None or self.post_fastening or self.mechanisms
                    or self.lens_seat is not None or self.cube_seat is not None or self.seat_stop_x_mm is not None
                    or self.gimbal is not None or self.clear_edge is not None or self.holds.thickness_min_mm is not None
                    or self.holds.thickness_max_mm is not None or self.holds.clear_aperture_mm is not None
                    or self.holds.retainer_depth_mm is not None or self.holds.rear_depth_mm is not None):
                raise ValueError("three_point requires a round KINEMATIC reference mount without asserted fit or travel")
            if (self.centre_height_mm != self.three_point.seat_centre_mm[2]
                    or not self.three_point.bare_bore_diameter_mm < self.holds.size_mm < self.three_point.seat_diameter_mm
                    or self.holds.size_tolerance_mm != 0):
                raise ValueError("three_point requires a nominal disc between the bore and seat diameters and a matching centre height")
            return self
        if "three_point" in self.basis:
            raise ValueError("three_point basis requires three_point geometry")
        if self.clear_edge is not None:
            if (self.mount_kind is not MountKindV1.KINEMATIC or self.holds.shape is not OpticShapeV1.ROUND
                    or self.holds.transmissive or self.post_thread is not None or self.post_fastening or self.mechanisms
                    or self.lens_seat is not None or self.cube_seat is not None or self.seat_stop_x_mm is not None
                    or self.gimbal is not None or self.holds.thickness_min_mm is not None
                    or self.holds.thickness_max_mm is not None or self.holds.clear_aperture_mm is not None
                    or self.holds.retainer_depth_mm is not None or self.holds.rear_depth_mm is not None):
                raise ValueError("clear_edge requires a round KINEMATIC reference mount without asserted fit or travel")
            return self
        if "clear_edge" in self.basis:
            raise ValueError("clear_edge basis requires clear_edge geometry")
        if self.gimbal is not None:
            if (self.mount_kind is not MountKindV1.KINEMATIC or self.holds.shape is not OpticShapeV1.ROUND
                    or self.holds.transmissive or self.post_thread is not None or self.post_fastening
                    or self.mechanisms or self.lens_seat is not None or self.cube_seat is not None
                    or self.seat_stop_x_mm is not None):
                raise ValueError("gimbal requires a round reflective KINEMATIC mount with a clearance slot")
            if self.holds.thickness_min_mm is not None or self.holds.thickness_max_mm is not None:
                raise ValueError("gimbal must omit legacy optic thickness limits")
            if self.gimbal.pivot_mm is not None and self.centre_height_mm != self.gimbal.pivot_mm[2]:
                raise ValueError("gimbal centre_height_mm must equal pivot Z in the installation frame")
            return self
        if self.post_thread is None:
            raise ValueError("ordinary mount requires post_thread")
        if not self.post_fastening:
            raise ValueError("ordinary mount requires non-empty post_fastening")
        if "gimbal" in self.basis:
            raise ValueError("gimbal basis requires gimbal geometry")
        if list(self.post_fastening) != sorted(set(self.post_fastening)):
            raise ValueError("post_fastening must be sorted and unique")
        kinds = [m.kind for m in self.mechanisms]
        expected = MOUNT_KIND_MECHANISMS[self.mount_kind]
        if len(kinds) != len(set(kinds)):
            raise ValueError("duplicate mount mechanism")
        if set(kinds) != expected:
            raise ValueError(f"a {self.mount_kind.value} mount provides exactly {sorted(k.value for k in expected)}")
        seat = self.lens_seat
        if seat is not None:
            holds = self.holds
            if (self.mount_kind is not MountKindV1.FIXED or holds.shape is not OpticShapeV1.ROUND
                    or not holds.transmissive or holds.size_tolerance_mm != 0
                    or holds.thickness_min_mm is not None or holds.thickness_max_mm is not None
                    or self.seat_stop_x_mm is not None or self.cube_seat is not None
                    or holds.clear_aperture_mm != min(seat.shoulder_bore_mm, seat.ring_bore_mm)
                    or (seat.trial_diameter_mm != holds.size_mm and
                        not (seat.flat_only and seat.trial_diameter_mm < holds.size_mm))
                    or self.basis_of("lens_seat") is not PublicBasisV1.PREVIEW_ASSUMPTION):
                raise ValueError("lens_seat requires a preview-assumption FIXED ROUND mount with consistent holds")
            lo, hi = self.envelope.min_mm, self.envelope.max_mm
            if (abs(lo[0] + hi[0]) > FACT_AGREEMENT_MM
                    or abs(seat.shoulder_x_mm - seat.span_mm - lo[0]) > FACT_AGREEMENT_MM
                    or seat.shoulder_x_mm >= hi[0]):
                raise ValueError("lens_seat requires a centred envelope and a shoulder span measured from its entrance")
            if min(-lo[1], hi[1], hi[2] - self.centre_height_mm, self.centre_height_mm - lo[2]) <= seat.trial_diameter_mm / 2:
                raise ValueError("lens_seat must leave material around the trial bore")
        elif "lens_seat" in self.basis:
            raise ValueError("lens_seat basis requires lens_seat geometry")
        if self.cube_seat is not None:
            if (self.mount_kind is not MountKindV1.CUBE_PLATFORM or self.holds.shape is not OpticShapeV1.CUBE
                    or self.seat_stop_x_mm is not None):
                raise ValueError("cube_seat requires a CUBE_PLATFORM holding a CUBE without an axial stop")
            height = self.cube_seat.support_height_mm + self.holds.size_mm / 2
            if abs(self.centre_height_mm - height) > FACT_AGREEMENT_MM:
                raise ValueError("cube_seat centre_height_mm must equal support_height_mm plus half the nominal edge")
        return self

    def mechanism(self, kind: MechanismKindV1 | str) -> MountMechanismV1 | None:
        return next((m for m in self.mechanisms if m.kind == kind), None)


#: SM1 has 40 threads per inch. Catalog and solver check the same metric pitch.
SM1_PITCH_MM = 25.4 / 40
SM1_PITCH_TOLERANCE_MM = 1e-9
_TUBE_AXIAL_TOLERANCE_MM = 1e-8


class LensTubeBoreV1(StrictContractModel):
    """One through bore shared by both ends. Front enters at the negative end."""

    thread: Literal["SM1"]
    gender: Literal["INTERNAL"]
    pitch_mm: Positive
    nominal_length_mm: Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
    front_depth_mm: Positive | None = None
    rear_depth_mm: Positive | None = None

    @model_validator(mode="after")
    def _end_depths(self) -> LensTubeBoreV1:
        if abs(self.pitch_mm - SM1_PITCH_MM) > SM1_PITCH_TOLERANCE_MM:
            raise ValueError("SM1 requires 40 threads per inch")
        if any(depth is not None and depth > self.nominal_length_mm
               for depth in (self.front_depth_mm, self.rear_depth_mm)):
            raise ValueError("effective thread depth exceeds nominal bore length")
        return self


class LensTubeIdentityV1(MechanicalIdentityBaseV1):
    """An SM1 lens tube. CAD bore and ring dimensions describe trial geometry only.

    Ring starts are measured along +X from the negative end. Their count describes CAD occupancy.
    """

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.LENS_TUBE

    kind: Literal["LENS_TUBE"]
    length_mm: Positive
    outer_diameter_mm: Positive
    bore: LensTubeBoreV1
    ring_thread: Literal["SM1"]
    bore_diameter_mm: Positive
    ring_opening_mm: Positive
    ring_thickness_mm: Positive
    ring_starts_mm: tuple[NonNegative, ...] = Field(min_length=1, max_length=2)

    @property
    def cad_bore_mm(self) -> float:
        """The smooth CAD bore used by the local trial solver."""
        return self.bore_diameter_mm

    @model_validator(mode="after")
    def _tube_geometry(self) -> LensTubeIdentityV1:
        if abs(self.length_mm - self.bore.nominal_length_mm) > _TUBE_AXIAL_TOLERANCE_MM:
            raise ValueError("nominal bore length must equal tube length")
        if not self.ring_opening_mm < self.bore_diameter_mm < self.outer_diameter_mm < math.inf:
            raise ValueError("ring opening, CAD bore and outer diameter must be finite and strictly increasing")
        if self.ring_thickness_mm > self.length_mm:
            raise ValueError("ring thickness must not exceed the tube length")
        end = 0.0
        for start in self.ring_starts_mm:
            if (start < end - _TUBE_AXIAL_TOLERANCE_MM
                    or start + self.ring_thickness_mm > self.length_mm + _TUBE_AXIAL_TOLERANCE_MM):
                raise ValueError("CAD ring starts must be ordered with non-overlapping rings inside the tube")
            end = start + self.ring_thickness_mm
        return self


class TubeClampHoleV1(StrictContractModel):
    """One feature of the coaxial bottom mounting location."""

    kind: Literal["counterbore", "tapped"]
    spec: Literal["M4", "M6-6H"]

    @model_validator(mode="after")
    def _kind_matches_spec(self) -> TubeClampHoleV1:
        if (self.kind, self.spec) not in (("counterbore", "M4"), ("tapped", "M6-6H")):
            raise ValueError("invalid tube clamp mounting hole")
        return self


class TubeClampIdentityV1(MechanicalIdentityBaseV1):
    """A tube clamp with its bore along local +x, above the bottom mounting face."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.TUBE_CLAMP

    kind: Literal["TUBE_CLAMP"]
    clamp_inner_diameter_mm: Positive
    centre_height_mm: Positive
    body_thickness_mm: Positive | None = None
    overall_width_mm: Positive | None = None
    overall_height_mm: Positive | None = None
    outer_diameter_mm: Positive | None = None
    mounting_holes: tuple[TubeClampHoleV1, ...] | None = None
    mounting_lower_cylinder_span_cad_mm: Positive | None = None
    mounting_clearance_diameter_cad_mm: Positive | None = None
    mounting_counterbore_diameter_cad_mm: Positive | None = None

    @model_validator(mode="after")
    def _clamp_geometry(self) -> TubeClampIdentityV1:
        radius = self.clamp_inner_diameter_mm / 2
        if (
            self.centre_height_mm <= radius
            or self.outer_diameter_mm is not None and self.outer_diameter_mm <= 2 * radius
            or self.overall_width_mm is not None and self.overall_width_mm <= 2 * radius
            or self.overall_height_mm is not None and self.overall_height_mm <= self.centre_height_mm + radius
        ):
            raise ValueError("tube clamp bore must fit within the body")
        holes = self.mounting_holes or ()
        if len({hole.kind for hole in holes}) != len(holes):
            raise ValueError("duplicate tube clamp mounting hole kind")
        for parameter in (
            "mounting_lower_cylinder_span_cad_mm", "mounting_clearance_diameter_cad_mm",
            "mounting_counterbore_diameter_cad_mm",
        ):
            if getattr(self, parameter) is not None and self.basis_of(parameter) is not PublicBasisV1.CAD_DERIVED:
                raise ValueError(f"{parameter} requires CAD_DERIVED basis")
        clearance = self.mounting_clearance_diameter_cad_mm
        counterbore = self.mounting_counterbore_diameter_cad_mm
        if clearance is not None and counterbore is not None and clearance >= counterbore:
            raise ValueError("tube clamp clearance diameter must be smaller than the counterbore")
        return self


class IrisDiaphragmIdentityV1(MechanicalIdentityBaseV1):
    """A manually adjusted iris with its optical axis above the housing centre."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.IRIS_DIAPHRAGM
    kind: Literal["IRIS_DIAPHRAGM"]
    aperture_range_mm: tuple[Positive, Positive]
    centre_height_mm: Positive
    body_diameter_mm: Positive
    body_thickness_mm: Positive
    axis_offset_mm: Positive
    core_radius_mm: Positive
    bottom_thread: Literal["M4-6H"]
    adjustment_method: Literal["MANUAL_LEVER"]
    visual: tuple[()]

    @property
    def first_contact_mm(self) -> float:
        """Axial distance from the mounting face to the iris core along the bottom hole axis."""
        return self.centre_height_mm - self.core_radius_mm

    @model_validator(mode="after")
    def _iris_geometry_and_basis(self) -> IrisDiaphragmIdentityV1:
        minimum, maximum = self.aperture_range_mm
        if not minimum < maximum < 2 * self.core_radius_mm:
            raise ValueError("aperture_range_mm must be strictly increasing and smaller than the core diameter")
        if self.core_radius_mm >= self.centre_height_mm:
            raise ValueError("core_radius_mm must be smaller than centre_height_mm")
        if self.core_radius_mm + self.axis_offset_mm >= self.body_diameter_mm / 2:
            raise ValueError("the offset core must fit inside the body diameter")
        if self.centre_height_mm >= self.body_diameter_mm / 2 + self.axis_offset_mm:
            raise ValueError("iris body must intersect its flat mounting plane")
        for parameter in sorted(PARAM_KEYS[self.KIND]):
            expected = (PublicBasisV1.DATASHEET if parameter in {
                "aperture_range_mm", "bottom_thread", "adjustment_method",
            } else PublicBasisV1.CAD_DERIVED)
            if self.basis_of(parameter) is not expected:
                raise ValueError(f"{parameter} requires {expected.value} basis")
        return self


class LaserClampIdentityV1(MechanicalIdentityBaseV1):
    """A dual-ring clamp in the measured STEP pose.

    Local +x follows the ring axis toward the knob, +z is up from the lower
    mounting plane, and the origin lies below the midpoint of the rings.
    """

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.LASER_CLAMP
    kind: Literal["LASER_CLAMP"]
    clamp_diameter_range_mm: tuple[Positive, Positive]
    base_tilt_range_deg: tuple[Finite, Finite]
    contact_points_per_ring: Annotated[int, Field(strict=True, ge=3, le=3)]
    screw_tip_material: Literal["NYLON"]
    adjuster_thread: Literal["M6x0.25"]
    support_thread: Literal["M6"]
    ring_fastener_thread: Literal["M4"]
    ring_centres_x_mm: tuple[Finite, Finite]
    ring_axis_height_mm: Positive
    ring_width_mm: Positive
    ring_bore_diameter_mm: Positive
    tip_plane_radius_mm: Positive
    base_length_mm: Positive
    base_width_mm: Positive
    base_thickness_mm: Positive
    base_stack_height_mm: Positive
    end_plate_thickness_mm: Positive
    support_hole_x_mm: tuple[Finite, Finite]
    support_pilot_diameter_mm: Positive
    centre_hole_x_mm: Finite
    lower_centre_bore_mm: Positive
    upper_centre_bore_mm: Positive
    ring_station_x_mm: tuple[Finite, Finite, Finite, Finite]
    ring_hole_offset_y_mm: Positive
    lower_passage_diameter_mm: Positive
    lower_entry_diameter_mm: Positive
    upper_recess_diameter_mm: Positive
    upper_recess_depth_mm: Positive
    upper_passage_diameter_mm: Positive
    foot_pilot_diameter_mm: Positive
    knob_x_mm: Finite
    knob_radius_mm: Positive
    knob_drop_mm: Positive
    pose_min_mm: Vector3
    pose_max_mm: Vector3
    visual: tuple[()]

    @property
    def ring_count(self) -> int:
        return len(self.ring_centres_x_mm)

    @property
    def ring_spacing_mm(self) -> float:
        left, right = self.ring_centres_x_mm
        return right - left

    @property
    def contact_directions_yz(self) -> tuple[tuple[float, float], ...]:
        """Radial directions in either ring cross-section."""
        side = 3.0 ** 0.5 / 2
        return ((0.0, 1.0), (side, -0.5), (-side, -0.5))

    @model_validator(mode="after")
    def _laser_clamp_basis(self) -> LaserClampIdentityV1:
        for parameter in sorted(PARAM_KEYS[self.KIND]):
            expected = (PublicBasisV1.DATASHEET if parameter in _LASER_CLAMP_DATASHEET_KEYS
                        else PublicBasisV1.CAD_DERIVED)
            if self.basis_of(parameter) is not expected:
                raise ValueError(f"{parameter} requires {expected.value} basis")
        return self

    @model_validator(mode="after")
    def _laser_clamp_geometry(self) -> LaserClampIdentityV1:
        minimum, maximum = self.clamp_diameter_range_mm
        if not minimum < maximum <= self.ring_bore_diameter_mm:
            raise ValueError("clamp diameter range must increase and fit within the ring bore")
        tilt_min, tilt_max = self.base_tilt_range_deg
        if not -QUARTER_TURN_DEG < tilt_min < 0 < tilt_max < QUARTER_TURN_DEG:
            raise ValueError("base tilt range must straddle zero within ±90 degrees")
        if 2 * self.tip_plane_radius_mm >= self.ring_bore_diameter_mm:
            raise ValueError("tip planes must lie inside the ring bore")
        if not 2 * self.base_thickness_mm < self.base_stack_height_mm < (
            self.ring_axis_height_mm - self.ring_bore_diameter_mm / 2
        ):
            raise ValueError("the plate stack must clear the ring bore and contain both plates")
        if not self.upper_recess_depth_mm < self.base_thickness_mm:
            raise ValueError("the upper recess must leave room for its passage")
        if not (
            self.support_pilot_diameter_mm < 6 < self.lower_centre_bore_mm < self.upper_centre_bore_mm
            and self.foot_pilot_diameter_mm < 4 < self.upper_passage_diameter_mm < self.upper_recess_diameter_mm
            and self.lower_passage_diameter_mm < self.lower_entry_diameter_mm
        ):
            raise ValueError("invalid pilot, centre bore or stepped hole diameters")

        left, right = self.ring_centres_x_mm
        half_width = self.ring_width_mm / 2
        half_base = self.base_length_mm / 2
        tolerance = FACT_AGREEMENT_MM
        if not (
            abs(left + right) <= tolerance and self.ring_spacing_mm > self.ring_width_mm
            and max(abs(left), abs(right)) + half_width <= half_base + tolerance
        ):
            raise ValueError("rings must be centred, separated and fit on the base")
        stations = self.ring_station_x_mm
        if stations != tuple(sorted(set(stations))) or any(
            all(abs(centre - station) > tolerance for station in stations) for centre in (left, right)
        ):
            raise ValueError("ring stations must be ordered, distinct and include the installed centres")

        station_radius = max(self.lower_entry_diameter_mm, self.upper_recess_diameter_mm) / 2
        support_left, support_right = self.support_hole_x_mm
        if not (
            support_left < self.centre_hole_x_mm < support_right < self.knob_x_mm
            and max(abs(support_left), abs(support_right)) + self.support_pilot_diameter_mm / 2 < half_base
            and abs(self.centre_hole_x_mm) + self.upper_centre_bore_mm / 2 < half_base
            and max(abs(stations[0]), abs(stations[-1])) + station_radius < half_base
            and self.ring_hole_offset_y_mm + station_radius < self.base_width_mm / 2
            and self.ring_hole_offset_y_mm > station_radius
            and self.upper_centre_bore_mm < self.base_width_mm
        ):
            raise ValueError("hole positions and diameters must fit the plate layout")

        required_min = (-half_base - self.end_plate_thickness_mm,
                        -max(self.base_width_mm, self.ring_bore_diameter_mm) / 2, -self.knob_drop_mm)
        required_max = (half_base, -required_min[1], self.ring_axis_height_mm + self.ring_bore_diameter_mm / 2)
        if (
            abs(self.knob_x_mm) + self.knob_radius_mm > half_base
            or abs(self.pose_min_mm[2] + self.knob_drop_mm) > tolerance
            or any(actual > required + tolerance for actual, required in zip(self.pose_min_mm, required_min, strict=True))
            or any(actual < required - tolerance for actual, required in zip(self.pose_max_mm, required_max, strict=True))
        ):
            raise ValueError("STEP pose bounds must contain the plates, ring bore and projecting knob")
        return self


class StageAuxiliaryThreadV1(StrictContractModel):
    kind: Literal["THREAD"]
    thread: Literal["M3-6H"]


class StageAuxiliaryBoreV1(StrictContractModel):
    kind: Literal["BORE"]
    diameter_mm: Finite


StageAuxiliarySpecV1 = Annotated[StageAuxiliaryThreadV1 | StageAuxiliaryBoreV1, Field(discriminator="kind")]


class StageOutputTapV1(StrictContractModel):
    thread: Literal["M4-6H", "M6-6H"]
    uv_mm: tuple[Finite, Finite]


#: Lift through-holes and T25 counterbores share this square, centred on the base.
STAGE_BASE_PITCH_MM = 50
_BASE_OFFSETS_MM = (-STAGE_BASE_PITCH_MM / 2, STAGE_BASE_PITCH_MM / 2)
_STAGE_BASE_HOLES_MM = tuple((u, v) for u in _BASE_OFFSETS_MM for v in _BASE_OFFSETS_MM)

# Guide axes map to SKU token, ordered axis keys, first output span (mm) and auxiliary thread or bore (mm).
_T25_CONFIGURATIONS = {
    ("X",): ("S", ("single",), 65.0, "M3-6H"),
    ("X", "Y"): ("XY", ("lower", "upper"), 64.9986, "M3-6H"),
    ("X", "Z"): ("XZ", ("X", "Z"), 64.8222, 2.413),
    ("Y", "Z"): ("YZ", ("Y", "Z"), 64.8222, 2.518),
    ("X", "Y", "Z"): ("XYZ", ("X", "Y", "Z"), 64.8222, 2.413),
}
_T25_TRAVEL_MM = 25.0
_T25_OUTPUT_V_MM = 65.0
_T25_AUXILIARY_CROSS_MM = ((-19.05, 0), (0, -19.05), (0, 19.05), (19.05, 0))
_T25_TAP_SQUARE_MM = tuple((u, v) for u in (-12.5, 12.5) for v in (-12.5, 12.5))
_T25_U_TAPS_MM = ((-25, 0), (0, 0), (25, 0))
_T25_V_TAPS_MM = ((0, -25), (0, 0), (0, 25))


class TranslationStageIdentityV1(MechanicalIdentityBaseV1):
    """Reference pose in B, with the base hole-pattern centre as origin and +Z up.

    Axis keys run from the fixed base to the output body. Each moving body is
    the next axis's parent. Guide labels give unsigned B axes. Total travel
    is per axis and provides neither a zero nor signed limits.
    """

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.TRANSLATION_STAGE
    kind: Literal["TRANSLATION_STAGE"]
    control: Literal["MANUAL"]
    drive: Literal["METRIC_MICROMETER"]
    guide: Literal["CROSSED_ROLLER"]
    locking: Literal["SIDE_PLATE"] | None = None
    total_travel_mm: Positive
    base_fastener: Literal["M6"]
    output_thread: Literal["M6", "M6-6H"] | None = None
    thread_scope: Literal["DRAWING", "SERIES"] | None = None
    axis_keys: tuple[str, ...] = Field(min_length=1, max_length=3)
    guide_axes: tuple[Literal["X", "Y", "Z"], ...] = Field(min_length=1, max_length=3)
    output_origin_mm: Vector3
    output_normal: Literal["+Z", "+Y"]
    output_size_mm: tuple[Positive, Positive]
    base_counterbores_uv_mm: tuple[tuple[Finite, Finite], ...] | None = None
    output_taps_uv_mm: tuple[tuple[Finite, Finite], ...] | None = None
    auxiliary_uv_mm: tuple[tuple[Finite, Finite], ...] | None = None
    auxiliary_spec: StageAuxiliarySpecV1 | None = None
    base_through_uv_mm: tuple[tuple[Finite, Finite], ...] | None = None
    base_bore_diameter_mm: Positive | None = None
    output_taps: tuple[StageOutputTapV1, ...] | None = None
    visual: tuple[()]

    @property
    def base_holes_uv_mm(self) -> tuple[tuple[float, float], ...]:
        return self.base_through_uv_mm or self.base_counterbores_uv_mm or ()

    @property
    def output_holes_uv_mm(self) -> tuple[tuple[float, float], ...]:
        if self.output_taps is not None:
            return tuple(tap.uv_mm for tap in self.output_taps)
        return self.output_taps_uv_mm or ()

    @model_validator(mode="after")
    def _stage_geometry(self) -> TranslationStageIdentityV1:
        through_fields = {"base_through_uv_mm", "base_bore_diameter_mm", "output_taps"}
        legacy_fields = {
            "locking", "output_thread", "thread_scope", "base_counterbores_uv_mm",
            "output_taps_uv_mm", "auxiliary_uv_mm", "auxiliary_spec",
        }
        if self.guide_axes == ("Z",):
            self._validate_lift()
            required_fields = PARAM_KEYS[self.KIND] - legacy_fields
            datasheet = _TRANSLATION_STAGE_DATASHEET_KEYS - legacy_fields
        else:
            if any(getattr(self, field) is not None for field in through_fields):
                raise ValueError("legacy translation stages require counterbore and auxiliary geometry")
            self._validate_t25()
            required_fields = PARAM_KEYS[self.KIND] - through_fields
            datasheet = _TRANSLATION_STAGE_DATASHEET_KEYS
            if self.auxiliary_spec.kind == "THREAD":
                datasheet = datasheet | {"auxiliary_spec"}

        if (set(self.basis) | set(self.profile.conservative_parameters)) - required_fields:
            raise ValueError("engineering basis must match the stage configuration")
        for parameter in sorted(required_fields):
            expected = PublicBasisV1.DATASHEET if parameter in datasheet else PublicBasisV1.CAD_DERIVED
            if self.basis_of(parameter) is not expected:
                raise ValueError(f"{parameter} requires {expected.value} basis")
        return self

    def _validate_lift(self) -> None:
        if self.opensci_sku != "OS-MECH-LIFT-Z" or self.axis_keys != ("Z",):
            raise ValueError("a Z-only stage needs the lift SKU and Z body key")
        if any(value is not None for value in (
            self.locking, self.output_thread, self.thread_scope, self.base_counterbores_uv_mm,
            self.output_taps_uv_mm, self.auxiliary_uv_mm, self.auxiliary_spec,
        )):
            raise ValueError("lift stages use through holes and per-hole output threads")
        if self.output_normal != "+Z" or self.output_origin_mm[2] <= 0:
            raise ValueError("a lift needs an upward output face above its base")
        if self.base_through_uv_mm != _STAGE_BASE_HOLES_MM or self.base_bore_diameter_mm is None:
            raise ValueError("a lift needs the sorted 50 mm square through-hole pattern and bore diameter")
        if self.base_bore_diameter_mm <= 6:
            raise ValueError("lift bores must clear the M6 fastener")
        taps = [(tap.thread, tap.uv_mm) for tap in self.output_taps or ()]
        half_u, half_v = (span / 2 for span in self.output_size_mm)
        if (not taps or taps != sorted(taps) or len(set(self.output_holes_uv_mm)) != len(taps)
                or any(abs(u) >= half_u or abs(v) >= half_v for _, (u, v) in taps)):
            raise ValueError("lift taps must be sorted, unique and inside the output face")

    def _validate_t25(self) -> None:
        if self.locking != "SIDE_PLATE" or self.auxiliary_spec is None:
            raise ValueError("legacy translation stages require locking and auxiliary_spec")
        configuration = _T25_CONFIGURATIONS.get(self.guide_axes)
        if configuration is None:
            raise ValueError("unsupported translation stage guide_axes")
        token, axis_keys, output_span, auxiliary_spec = configuration
        if self.axis_keys != axis_keys or self.opensci_sku != f"OS-MECH-STAGE-{token}-T25":
            raise ValueError("translation stage SKU and axis_keys must agree with guide_axes")
        if self.total_travel_mm != _T25_TRAVEL_MM:
            raise ValueError("total_travel_mm must be 25 mm per axis")
        vertical = "Z" in self.guide_axes
        expected_normal = "+Y" if vertical else "+Z"
        _, y, z = self.output_origin_mm
        if self.output_normal != expected_normal or z <= 0 or (vertical and y <= 0):
            raise ValueError("output_origin_mm and output_normal must agree with the reference configuration")
        if self.output_size_mm != (output_span, _T25_OUTPUT_V_MM):
            raise ValueError("output_size_mm must agree with the reference configuration")
        aux = self.auxiliary_spec
        if (aux.thread if aux.kind == "THREAD" else aux.diameter_mm) != auxiliary_spec:
            raise ValueError("auxiliary_spec must agree with the reference configuration")
        expected_thread = ("M6", "SERIES") if token in ("XZ", "YZ") else ("M6-6H", "DRAWING")
        if (self.output_thread, self.thread_scope) != expected_thread:
            raise ValueError("output_thread and thread_scope must agree with the reference configuration")

        if self.base_counterbores_uv_mm != _STAGE_BASE_HOLES_MM:
            raise ValueError("base_counterbores_uv_mm must be the sorted 50 mm square")
        if self.auxiliary_uv_mm != _T25_AUXILIARY_CROSS_MM:
            raise ValueError("auxiliary_uv_mm must be the sorted 38.10 mm cross")
        taps = _T25_TAP_SQUARE_MM + (_T25_U_TAPS_MM if token == "S" else _T25_V_TAPS_MM)
        if self.output_taps_uv_mm != tuple(sorted(taps)):
            raise ValueError("output_taps_uv_mm must be the sorted 25 mm square and three axial taps")


class BreadboardIdentityV1(MechanicalIdentityBaseV1):
    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.BREADBOARD

    kind: Literal["BREADBOARD"]
    size_x_mm: Positive
    size_y_mm: Positive
    thickness_mm: Positive
    pitch_mm: Positive
    edge_offset_mm: Positive
    thread: Thread

    @property
    def hole_count(self) -> tuple[int, int]:
        """Holes per axis: ``round((size - 2 * edge_offset) / pitch) + 1``."""

        def count(size: float) -> int:
            return int(round((size - 2 * self.edge_offset_mm) / self.pitch_mm)) + 1

        return count(self.size_x_mm), count(self.size_y_mm)


_SM2_NOMINAL_DIAMETER_MM = 51.689


class ThreadAdapterIdentityV1(MechanicalIdentityBaseV1):
    """Nominal adapter facts. The STEP preview frame is centred axially, along +X."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.THREAD_ADAPTER
    kind: Literal["THREAD_ADAPTER"]
    optic_diameter_mm: Positive
    internal_thread: Literal["M20.5×0.5", "M30.5×0.5", "M40.5×0.5"]
    external_thread: Literal["SM2"]
    body_thickness_mm: Annotated[Positive, Field(allow_inf_nan=False)] | None = None
    spanner_hole_pitch_mm: Positive | None = None
    retaining_ring_count: Annotated[int, Field(strict=True, ge=2, le=2)] | None = None
    visual: tuple[()]

    @model_validator(mode="after")
    def _thread_adapter_facts(self) -> ThreadAdapterIdentityV1:
        thread_diameter = float(self.internal_thread[1:].split("×", 1)[0])
        if self.optic_diameter_mm != thread_diameter - 0.5:
            raise ValueError("optic_diameter_mm must match the nominal internal_thread size")
        if (self.spanner_hole_pitch_mm is not None
                and not thread_diameter < self.spanner_hole_pitch_mm < _SM2_NOMINAL_DIAMETER_MM):
            raise ValueError("spanner_hole_pitch_mm must lie between the internal and external nominal thread diameters")
        parameters = {name for name in PARAM_KEYS[self.KIND] if getattr(self, name) is not None}
        if set(self.basis) != parameters:
            raise ValueError("basis must cover exactly the non-null thread adapter parameters")
        for name in sorted(parameters):
            if self.basis_of(name) not in (PublicBasisV1.DATASHEET, PublicBasisV1.REVIEWED_REFERENCE):
                raise ValueError(f"{name} requires DATASHEET or REVIEWED_REFERENCE basis")
        return self


class ObservationScreenIdentityV1(MechanicalIdentityBaseV1):
    """Nominal screen dimensions and supplied hardware."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.OBSERVATION_SCREEN
    kind: Literal["OBSERVATION_SCREEN"]
    screen_size_mm: tuple[FinitePositive, FinitePositive]
    screen_thickness_mm: FinitePositive
    screen_material: Literal["POLYSTYRENE"]
    clamp_included: StrictBool
    post_included: StrictBool
    post_holder_included: StrictBool
    included_post_diameter_mm: FinitePositive | None = None
    included_post_length_mm: FinitePositive | None = None
    visual: tuple[()]

    @model_validator(mode="after")
    def _screen_facts(self) -> ObservationScreenIdentityV1:
        if (self.clamp_included, self.post_included, self.post_holder_included) != (True, True, False):
            raise ValueError("observation screen requires clamp_included and post_included, with post_holder_included false")
        parameters = {name for name in PARAM_KEYS[self.KIND] if getattr(self, name) is not None}
        if set(self.basis) != parameters:
            raise ValueError("basis must cover exactly the non-null observation screen parameters")
        for name in sorted(parameters):
            if self.basis_of(name) not in (PublicBasisV1.DATASHEET, PublicBasisV1.REVIEWED_REFERENCE):
                raise ValueError(f"{name} requires DATASHEET or REVIEWED_REFERENCE basis")
        return self


class DetectorAdapterIdentityV1(MechanicalIdentityBaseV1):
    """Plate facts in the STEP XY frame, origin at the centre of the stage-facing face, +Z outward."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.DETECTOR_ADAPTER
    kind: Literal["DETECTOR_ADAPTER"]
    overall_size_mm: tuple[FinitePositive, FinitePositive, FinitePositive]
    mounting_pitch_mm: tuple[FinitePositive, FinitePositive]
    stage_clearance_diameter_mm: FinitePositive
    stage_counterbore_diameter_mm: FinitePositive
    stage_counterbore_depth_mm: FinitePositive
    visual: tuple[()]

    @model_validator(mode="after")
    def _detector_adapter_facts(self) -> DetectorAdapterIdentityV1:
        size_x, size_y, thickness = self.overall_size_mm
        pitch_x, pitch_y = self.mounting_pitch_mm
        bore = self.stage_counterbore_diameter_mm
        if self.stage_counterbore_depth_mm >= thickness:
            raise ValueError("stage_counterbore_depth_mm must be less than plate thickness")
        if not self.stage_clearance_diameter_mm < bore < min(pitch_x, pitch_y):
            raise ValueError(
                "stage_clearance_diameter_mm < stage_counterbore_diameter_mm < each mounting_pitch_mm required"
            )
        if pitch_x + bore >= size_x or pitch_y + bore >= size_y:
            raise ValueError("mounting_pitch_mm plus counterbore diameter must fit strictly within each overall_size_mm plate side")
        parameters = PARAM_KEYS[self.KIND]
        if set(self.basis) != parameters:
            raise ValueError("basis must cover exactly the detector adapter parameters")
        for name in sorted(parameters):
            if self.basis_of(name) not in (PublicBasisV1.DATASHEET, PublicBasisV1.REVIEWED_REFERENCE):
                raise ValueError(f"{name} requires DATASHEET or REVIEWED_REFERENCE basis")
        return self


class AdapterIdentityV1(MechanicalIdentityBaseV1):
    """Customer adapter without a modeled thread or detector interface."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.ADAPTER
    kind: Literal["ADAPTER"]


class OtherIdentityV1(MechanicalIdentityBaseV1):
    """Customer hardware with no modeled interface."""

    KIND: ClassVar[MechanicalKindV1] = MechanicalKindV1.OTHER
    kind: Literal["OTHER"]


MechanicalIdentityV1 = Annotated[
    Union[PostIdentityV1, PostHolderIdentityV1, ForkClampIdentityV1, MountIdentityV1, BreadboardIdentityV1,
          LensTubeIdentityV1, TubeClampIdentityV1, IrisDiaphragmIdentityV1, LaserClampIdentityV1,
          TranslationStageIdentityV1, ThreadAdapterIdentityV1, ObservationScreenIdentityV1, DetectorAdapterIdentityV1,
          AdapterIdentityV1, OtherIdentityV1],
    Field(discriminator="kind"),
]
IDENTITY_MODELS = {MechanicalKindV1.ADAPTER: AdapterIdentityV1,
                   MechanicalKindV1.OTHER: OtherIdentityV1,
                   MechanicalKindV1.FORK_CLAMP: ForkClampIdentityV1,
                   MechanicalKindV1.POST: PostIdentityV1, MechanicalKindV1.POST_HOLDER: PostHolderIdentityV1,
                   MechanicalKindV1.MOUNT: MountIdentityV1, MechanicalKindV1.BREADBOARD: BreadboardIdentityV1,
                   MechanicalKindV1.LENS_TUBE: LensTubeIdentityV1, MechanicalKindV1.TUBE_CLAMP: TubeClampIdentityV1,
                   MechanicalKindV1.IRIS_DIAPHRAGM: IrisDiaphragmIdentityV1,
                   MechanicalKindV1.LASER_CLAMP: LaserClampIdentityV1,
                   MechanicalKindV1.TRANSLATION_STAGE: TranslationStageIdentityV1,
                   MechanicalKindV1.THREAD_ADAPTER: ThreadAdapterIdentityV1,
                   MechanicalKindV1.OBSERVATION_SCREEN: ObservationScreenIdentityV1,
                   MechanicalKindV1.DETECTOR_ADAPTER: DetectorAdapterIdentityV1}


# ------------------------------------------------------------------------------------------------------------ policy


class PublicResolverPolicyV1(StrictContractModel):
    """The deterministic preferences and work budgets of the assembly resolver (choices, not facts); no price field.

    Beam heights and margins in mm; ``max_*`` counts bound the search (a refusal at one names it);
    ``fallback_clear_aperture_ratio`` is the free fraction assumed for a mount without a recorded clear aperture;
    ``oblique_glass_index`` the conservative glass index of the oblique-clearance check; ``max_plate_tilt_deg`` /
    ``max_lens_tilt_deg`` the largest intentional tilt at which a plate / lens is still on the beam path."""

    preferred_beam_height_mm: Positive = DEFAULT_PREFERRED_BEAM_HEIGHT_MM
    beam_height_step_mm: Positive = DEFAULT_BEAM_HEIGHT_STEP_MM
    min_beam_height_mm: Positive = DEFAULT_MIN_BEAM_HEIGHT_MM
    max_beam_height_mm: Positive = DEFAULT_MAX_BEAM_HEIGHT_MM
    board_edge_margin_mm: NonNegative = DEFAULT_BOARD_EDGE_MARGIN_MM
    inter_chain_clearance_mm: NonNegative = DEFAULT_INTER_CHAIN_CLEARANCE_MM
    beam_clearance_mm: NonNegative = DEFAULT_BEAM_CLEARANCE_MM
    parallel_tolerance: Positive = DEFAULT_PARALLEL_TOLERANCE
    horizontal_tolerance: Positive = DEFAULT_HORIZONTAL_TOLERANCE
    max_chain_placements: Annotated[int, Field(ge=1, strict=True)] = DEFAULT_MAX_CHAIN_PLACEMENTS
    max_geometry_checks: Annotated[int, Field(ge=1, strict=True)] = DEFAULT_MAX_GEOMETRY_CHECKS
    max_mount_attempts: Annotated[int, Field(ge=1, strict=True)] = DEFAULT_MAX_MOUNT_ATTEMPTS
    max_translations: Annotated[int, Field(ge=1, strict=True)] = DEFAULT_MAX_TRANSLATIONS
    max_layout_backtracks: Annotated[int, Field(ge=0, strict=True)] = DEFAULT_MAX_LAYOUT_BACKTRACKS
    diagnosis_max_geometry_checks: Annotated[int, Field(ge=1, strict=True)] = DEFAULT_DIAGNOSIS_MAX_GEOMETRY_CHECKS
    max_beam_branches: Annotated[int, Field(ge=1, strict=True)] = DEFAULT_MAX_BEAM_BRANCHES
    max_beam_points: Annotated[int, Field(ge=MIN_BEAM_POINTS, strict=True)] = DEFAULT_MAX_BEAM_POINTS
    oblique_beam_footprint_mm: NonNegative = DEFAULT_OBLIQUE_BEAM_FOOTPRINT_MM
    fallback_clear_aperture_ratio: Annotated[float, Field(gt=0, le=1, strict=True)] = DEFAULT_FALLBACK_CLEAR_APERTURE_RATIO
    oblique_glass_index: Annotated[float, Field(ge=1.0, strict=True)] = DEFAULT_OBLIQUE_GLASS_INDEX
    max_plate_tilt_deg: Annotated[float, Field(ge=0, le=MAX_TILT_BOUND_DEG, strict=True)] = DEFAULT_MAX_TILT_DEG
    max_lens_tilt_deg: Annotated[float, Field(ge=0, le=MAX_TILT_BOUND_DEG, strict=True)] = DEFAULT_MAX_TILT_DEG

    @model_validator(mode="after")
    def _heights(self) -> PublicResolverPolicyV1:
        if not self.min_beam_height_mm <= self.preferred_beam_height_mm <= self.max_beam_height_mm:
            raise ValueError("min_beam_height_mm <= preferred_beam_height_mm <= max_beam_height_mm is required")
        return self


# ------------------------------------------------------------------------------------------------------------ document


class PublicMechanicalCatalogV1(StrictContractModel):
    """One mechanical catalog document (module docstring). Validators: identities sorted and unique by
    ``opensci_sku``; OPENSCI: ``OS-MECH-*`` identities, ``m<rev>.<12 hex>`` version, a policy, at least one breadboard;
    USER: ``USER-MECH-*`` identities, a short lower-case version, no policy. ``content_digest`` is checked against the
    parsed JSON by ``load_mechanical_catalog`` (a model dump may add defaults a USER document left out)."""

    model_config = ConfigDict(json_schema_extra={
        "allOf": [{
            "if": {"properties": {"schema_version": {"const": "1.4"}}},
            "then": {"properties": {"publisher": {"const": "USER"}}},
            "else": {"properties": {"identities": {"items": {"properties": {
                "kind": {"not": {"enum": ["ADAPTER", "OTHER"]}},
            }}}}},
        }],
        "if": {"properties": {"schema_version": {"const": "1.3"}}},
        "then": {"properties": {
            "publisher": {"const": "OPENSCI"},
            "identities": {"items": {"required": ["collision"], "properties": {"collision": {"type": "object"}}}},
        }},
        "else": {"properties": {"identities": {"items": {"not": {"anyOf": [
            {"required": ["collision"]}, {"required": ["compatible_post_skus"]},
        ]}}}}},
    })

    schema_id: Literal["opensci.public_mechanical_catalog"] = Field(alias="schema")
    schema_version: Literal["1.0", "1.1", "1.2", "1.3", "1.4"]
    publisher: Publisher
    mechanical_version: MechanicalVersion
    frames: Literal["opensci.mechanical_part_frames.v1"]
    policy: PublicResolverPolicyV1 | None = None
    identities: tuple[MechanicalIdentityV1, ...] = Field(min_length=1, max_length=MAX_IDENTITIES)
    content_digest: Sha256Digest

    @model_validator(mode="after")
    def _document_rules(self) -> PublicMechanicalCatalogV1:
        if self.schema_version == "1.4":
            if self.publisher != PUBLISHER_USER:
                raise ValueError("mechanical schema 1.4 requires a USER document")
        elif any(isinstance(i, (AdapterIdentityV1, OtherIdentityV1)) for i in self.identities):
            raise ValueError("ADAPTER and OTHER require mechanical schema 1.4")
        if self.schema_version == "1.3":
            self._validate_collision()
            self._validate_compatible_posts()
        elif any("compatible_post_skus" in i.model_fields_set for i in self.identities):
            raise ValueError("compatible_post_skus requires mechanical schema 1.3")
        elif any("collision" in i.model_fields_set for i in self.identities):
            raise ValueError("collision requires mechanical schema 1.3")
        if self.schema_version == "1.0" and any(
            isinstance(i, ForkClampIdentityV1) or (isinstance(i, PostHolderIdentityV1) and isinstance(i.base, RoundBaseV1))
            or (isinstance(i, PostIdentityV1) and (i.bottom_relief_mm is not None or i.top_relief_mm is not None))
            for i in self.identities
        ):
            raise ValueError("separate fixation requires mechanical schema 1.1")
        if self.schema_version == "1.0" and any(isinstance(i, MountIdentityV1) and i.cube_seat is not None
                                               for i in self.identities):
            raise ValueError("cube_seat requires mechanical schema 1.1")
        if self.schema_version == "1.0" and any(isinstance(i, MountIdentityV1) and i.lens_seat is not None
                                              for i in self.identities):
            raise ValueError("lens_seat requires mechanical schema 1.1")
        if self.schema_version in ("1.0", "1.1") and any(isinstance(i, LensTubeIdentityV1) for i in self.identities):
            raise ValueError("LENS_TUBE requires mechanical schema 1.2")
        if self.schema_version in ("1.0", "1.1"):
            if any(isinstance(i, MountIdentityV1) and i.rotation_reference is not None for i in self.identities):
                raise ValueError("rotation_reference requires mechanical schema 1.2")
            if any(isinstance(i, DetectorAdapterIdentityV1) for i in self.identities):
                raise ValueError("DETECTOR_ADAPTER requires mechanical schema 1.2")
            if any(isinstance(i, ObservationScreenIdentityV1) for i in self.identities):
                raise ValueError("OBSERVATION_SCREEN requires mechanical schema 1.2")
            if any(isinstance(i, ThreadAdapterIdentityV1) for i in self.identities):
                raise ValueError("THREAD_ADAPTER requires mechanical schema 1.2")
            if any(isinstance(i, MountIdentityV1) and i.rectangular_filter is not None for i in self.identities):
                raise ValueError("rectangular_filter requires mechanical schema 1.2")
            if any(isinstance(i, MountIdentityV1) and i.self_centering is not None for i in self.identities):
                raise ValueError("self_centering requires mechanical schema 1.2")
            if any(isinstance(i, MountIdentityV1) and i.three_point is not None for i in self.identities):
                raise ValueError("three_point requires mechanical schema 1.2")
            if any(isinstance(i, MountIdentityV1) and i.clear_edge is not None for i in self.identities):
                raise ValueError("clear_edge requires mechanical schema 1.2")
            if any(isinstance(i, MountIdentityV1) and i.gimbal is not None for i in self.identities):
                raise ValueError("gimbal requires mechanical schema 1.2")
            if any(isinstance(i, TubeClampIdentityV1) for i in self.identities):
                raise ValueError("TUBE_CLAMP requires mechanical schema 1.2")
            if any(isinstance(i, IrisDiaphragmIdentityV1) for i in self.identities):
                raise ValueError("IRIS_DIAPHRAGM requires mechanical schema 1.2")
            if any(isinstance(i, LaserClampIdentityV1) for i in self.identities):
                raise ValueError("LASER_CLAMP requires mechanical schema 1.2")
            if any(isinstance(i, TranslationStageIdentityV1) for i in self.identities):
                raise ValueError("TRANSLATION_STAGE requires mechanical schema 1.2")
            if any(
                (isinstance(i, PostHolderIdentityV1) and (i.knob_solid_mm or i.tool_space_mm))
                or (isinstance(i, ForkClampIdentityV1) and i.contact_thickness_mm is not None)
                for i in self.identities
            ):
                raise ValueError("fork contact geometry requires mechanical schema 1.2")
            upper_post_fields = (
                "top_stud_removable", "upper_tapped_thread",
                "upper_thread_marked_depth_mm", "upper_effective_thread_depth_mm",
            )
            if any(isinstance(i, PostIdentityV1) and any(
                getattr(i, field) is not None or field in i.basis or field in i.profile.conservative_parameters
                for field in upper_post_fields
            ) for i in self.identities):
                raise ValueError("post upper mounting fields require mechanical schema 1.2")
        skus = [i.opensci_sku for i in self.identities]
        if skus != sorted(set(skus)):
            raise ValueError("identities must be sorted by opensci_sku and unique")
        opensci = self.publisher == PUBLISHER_OPENSCI
        version_pattern, sku_pattern = ((OPENSCI_VERSION_PATTERN, OPENSCI_SKU_PATTERN) if opensci
                                        else (USER_VERSION_PATTERN, USER_SKU_PATTERN))
        if not re.fullmatch(version_pattern, self.mechanical_version):
            raise ValueError(f"a {self.publisher} mechanical_version must match {version_pattern}")
        foreign = [s for s in skus if not re.fullmatch(sku_pattern, s)]
        if foreign:
            raise ValueError(f"a {self.publisher} document lists identities matching {sku_pattern} only: {foreign[:3]}")
        if opensci:
            if self.policy is None:
                raise ValueError("an OPENSCI document carries the derivation policy")
            if not any(i.kind == MechanicalKindV1.BREADBOARD for i in self.identities):
                raise ValueError("an OPENSCI document lists at least one BREADBOARD")
        elif self.policy is not None:
            raise ValueError("a USER document carries no policy (the OpenSci policy applies)")
        return self

    def _validate_compatible_posts(self) -> None:
        posts = {p.opensci_sku: p for p in self.identities if isinstance(p, PostIdentityV1)}
        for mount in self.identities:
            if not isinstance(mount, MountIdentityV1) or mount.compatible_post_skus is None:
                continue
            for sku in mount.compatible_post_skus:
                post = posts.get(sku)
                if (post is None or post.profile.kind != "SINGLE" or post.top_thread != mount.post_thread
                        or post.collision is None or post.collision.mode != "solid"):
                    raise ValueError(f"{mount.opensci_sku} compatible_post_skus requires solid SINGLE POST identities "
                                     f"with matching top_thread in this document, got {sku}")

    def _validate_collision(self) -> None:
        """Only ordinary static supports can participate in placement. All other rows stay visible for inspection."""

        if self.publisher != PUBLISHER_OPENSCI:
            raise ValueError("mechanical schema 1.3 requires an OPENSCI release")
        for item in self.identities:
            geometry = item.collision
            if geometry is None:
                raise ValueError(f"{item.opensci_sku} needs collision geometry or an explicit unverified record")
            minimum = geometry.min_thickness_mm
            if isinstance(item, BreadboardIdentityV1) and "thickness_mm" in item.profile.conservative_parameters:
                if minimum is None or minimum >= item.thickness_mm:
                    raise ValueError("a multi-thickness board requires a distinct lower thickness")
            elif minimum is not None:
                raise ValueError("only a multi-thickness board requires a distinct lower thickness")
            if any(body.id != f"b{index}" for index, body in enumerate(geometry.bodies)):
                raise ValueError("public collision bodies must use consecutive identifiers starting at b0")
            if (isinstance(item, MountIdentityV1) and item.cube_seat and item.cube_seat.model_version_conflict
                    and geometry.mode != "unverified"):
                raise ValueError("a conflicting cube seat must be marked unverified")
            if geometry.mode == "solid":
                specialized = item.model_fields_set.intersection({
                    "gimbal", "clear_edge", "three_point", "self_centering", "rectangular_filter", "rotation_reference",
                })
                if specialized or item.kind not in ("MOUNT", "POST", "POST_HOLDER", "FORK_CLAMP", "BREADBOARD"):
                    raise ValueError(f"{item.opensci_sku} is outside the static collision solver")
        if not any(i.kind == "BREADBOARD" and i.collision and i.collision.mode == "solid" for i in self.identities):
            raise ValueError("at least one BREADBOARD must have solid collision geometry")

    def payload(self) -> dict[str, Any]:
        """Keep the original field set so a default on a legacy BOX cannot invalidate its digest."""

        preserve_field_set = self.schema_version in ("1.2", "1.3", "1.4")
        payload = self.model_dump(mode="json", by_alias=True, exclude_none=True,
                                  exclude_unset=preserve_field_set)
        if preserve_field_set:
            for identity, row in zip(self.identities, payload["identities"], strict=True):
                if isinstance(identity, MountIdentityV1) and identity.self_centering is not None:
                    tap = identity.self_centering.bottom_tap
                    # The source can explicitly record an unknown tap depth.
                    for field in ("nominal_depth_mm", "effective_depth_mm"):
                        if field in tap.model_fields_set and getattr(tap, field) is None:
                            row["self_centering"]["bottom_tap"][field] = None
        return payload

    def identity(self, opensci_sku: str) -> MechanicalIdentityBaseV1 | None:
        return next((i for i in self.identities if i.opensci_sku == opensci_sku), None)

    def of_kind(self, kind: MechanicalKindV1 | str) -> tuple[MechanicalIdentityBaseV1, ...]:
        return tuple(i for i in self.identities if i.kind == kind)


def mechanical_content_digest(document: Mapping[str, Any]) -> str:
    """The osc1 digest of a parsed mechanical document without its ``content_digest`` field."""

    return osc1_digest({k: v for k, v in document.items() if k != "content_digest"})


def seal_mechanical_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``document`` with ``content_digest`` set to its digest (for writers of a document)."""

    body = {k: v for k, v in document.items() if k != "content_digest"}
    return {**body, "content_digest": osc1_digest(body)}


def canonical_mechanical_bytes(document: Mapping[str, Any] | PublicMechanicalCatalogV1) -> bytes:
    """The osc1 canonical bytes of a document (the distribution form of an OPENSCI release)."""

    payload = document.payload() if isinstance(document, PublicMechanicalCatalogV1) else dict(document)
    return canonicalize_osc1_bytes(payload)


def mechanical_catalog_json_schema() -> dict[str, Any]:
    """The JSON Schema of ``opensci.public_mechanical_catalog`` 1.0 through 1.4 (``os-optics schema public-mechanical-catalog``)."""

    return PublicMechanicalCatalogV1.model_json_schema(by_alias=True)


def _problems(exc: ValidationError) -> list[dict[str, Any]]:
    return [{"loc": ".".join(str(p) for p in e["loc"]) or "document", "msg": e["msg"], "type": e["type"]}
            for e in exc.errors()[:MAX_REPORTED_PROBLEMS]]


def _parse(data: bytes | str) -> tuple[bytes, dict[str, Any]]:
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                     f"a mechanical document is at most {MAX_DOCUMENT_BYTES} bytes ({len(raw)} given)",
                                     {"size_bytes": len(raw), "max_bytes": MAX_DOCUMENT_BYTES})
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                     f"the mechanical document is not valid UTF-8 JSON: {exc}") from None
    if not isinstance(document, dict) or document.get("schema") != MECHANICAL_CATALOG_SCHEMA_ID:
        raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                     f"not a mechanical catalog document (schema {MECHANICAL_CATALOG_SCHEMA_ID} expected)")
    return raw, document


def load_mechanical_catalog(data: bytes | str, *, publisher: Publisher | None = None) -> PublicMechanicalCatalogV1:
    """Read and verify one mechanical document from its bytes.

    Checks, in order: size, UTF-8 JSON object of this schema id, a schema version this Engine reads
    (``MECHANICAL_SCHEMA_UNSUPPORTED``), the expected ``publisher`` when one is given, the canonical form of an OPENSCI
    document (``MECHANICAL_CATALOG_NOT_CANONICAL``), the model (``MECHANICAL_CATALOG_INVALID`` with ``problems``) and
    the content digest over the parsed JSON (``MECHANICAL_CATALOG_DIGEST_MISMATCH``)."""

    return _load(data, publisher)[0]


def _load(data: bytes | str, publisher: Publisher | None) -> tuple[PublicMechanicalCatalogV1, bytes]:
    raw, document = _parse(data)
    version = document.get("schema_version")
    if version not in SUPPORTED_MECHANICAL_SCHEMA_VERSIONS:
        raise MechanicalCatalogError(
            MechanicalErrorCode.MECHANICAL_SCHEMA_UNSUPPORTED,
            f"mechanical catalog schema version {version!r} is not read by this os-optics version; upgrade os-optics",
            {"schema_version": version, "supported": list(SUPPORTED_MECHANICAL_SCHEMA_VERSIONS),
             "newest_supported": SUPPORTED_MECHANICAL_SCHEMA_VERSIONS[-1]})
    if publisher is not None and document.get("publisher") != publisher:
        raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                     f"a {publisher} mechanical document was expected (publisher {document.get('publisher')!r})",
                                     {"expected_publisher": publisher, "publisher": document.get("publisher")})
    if document.get("publisher") == PUBLISHER_OPENSCI:
        try:
            canonical = canonicalize_osc1_bytes(document)
        except Osc1Error as exc:
            raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                         f"the mechanical document is outside the osc1 JSON domain: {exc}") from None
        if canonical != raw:
            raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_NOT_CANONICAL,
                                         "an OPENSCI mechanical document is distributed as its osc1 canonical bytes")
    try:
        model = PublicMechanicalCatalogV1.model_validate(document)
    except ValidationError as exc:
        raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                     f"not a valid mechanical catalog document ({exc.error_count()} problem(s))",
                                     problems=_problems(exc)) from None
    try:
        expected = mechanical_content_digest(document)
    except Osc1Error as exc:
        raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                     f"the mechanical document is outside the osc1 JSON domain: {exc}") from None
    if expected != model.content_digest:
        raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_DIGEST_MISMATCH,
                                     "content_digest differs from the digest of the document",
                                     {"content_digest": model.content_digest, "computed": expected})
    return model, raw


# ------------------------------------------------------------------------------------------------------------ manifest


class MechanicalReleaseEntryV1(StrictContractModel):
    mechanical_version: OpenSciMechanicalVersion
    schema_version: Literal["1.0", "1.1", "1.2", "1.3"]
    sha256: Sha256Digest
    size_bytes: Annotated[int, Field(gt=0, le=MAX_DOCUMENT_BYTES, strict=True)]
    published_at: UtcTimestamp
    status: Literal["CURRENT", "RETAINED"]


class AssemblyCatalogEntryV1(StrictContractModel):
    """Optional, content-addressed assembly inputs bound to an exact pair of public releases."""

    schema_version: Literal["1.0"]
    mechanical_version: OpenSciMechanicalVersion
    mechanical_sha256: Sha256Digest
    optical_sha256: Sha256Digest
    sha256: Sha256Digest
    size_bytes: Annotated[int, Field(gt=0, le=MAX_DOCUMENT_BYTES, strict=True)]


class MechanicalCatalogManifestV1(OmitAbsentFields, StrictContractModel):
    """``GET /api/v1/catalog/mechanical``: the current release and the retained ones (newest first, ``current`` its only
    CURRENT entry), and where a release is fetched (``release_path_template`` names ``{mechanical_version}`` once)."""

    schema_id: Literal["opensci.public_mechanical_catalog.manifest"] = Field(alias="schema")
    manifest_version: Literal["1.0"]
    current: MechanicalReleaseEntryV1
    retained: tuple[MechanicalReleaseEntryV1, ...] = Field(min_length=1)
    release_path_template: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_NAME_CHARS)]
    assembly_catalog: AssemblyCatalogEntryV1 | None = None
    _omit_when_none = ("assembly_catalog",)

    @field_validator("release_path_template")
    @classmethod
    def _template(cls, value: str) -> str:
        if value.count(RELEASE_PATH_FIELD) != 1 or not value.startswith("/"):
            raise ValueError(f"release_path_template is an absolute path naming {RELEASE_PATH_FIELD} exactly once")
        return value

    @model_validator(mode="after")
    def _entries(self) -> MechanicalCatalogManifestV1:
        if self.assembly_catalog is not None and (
            self.current.schema_version != "1.3"
            or self.assembly_catalog.mechanical_version != self.current.mechanical_version
            or self.assembly_catalog.mechanical_sha256 != self.current.sha256
        ):
            raise ValueError("the assembly catalog must bind the current embedded mechanical release")
        if self.current.status != "CURRENT":
            raise ValueError("the current release has status CURRENT")
        if [e for e in self.retained if e.status == "CURRENT"] != [self.current]:
            raise ValueError("retained lists the current release as its only CURRENT entry")
        versions = [e.mechanical_version for e in self.retained]
        if len(versions) != len(set(versions)):
            raise ValueError("retained lists each release once")
        published = [e.published_at for e in self.retained]
        if published != sorted(published, reverse=True):
            raise ValueError("retained is ordered newest first")
        return self

    def release_path(self, mechanical_version: str) -> str:
        return self.release_path_template.replace(RELEASE_PATH_FIELD, mechanical_version)


# ------------------------------------------------------------------------------------------------------------ sources


class MechanicalDocumentRefV1(StrictContractModel):
    """A document a plan binds: publisher, version and the SHA-256 of its exact bytes."""

    publisher: Publisher
    mechanical_version: MechanicalVersion
    sha256: Sha256Digest


class MechanicalSourceKind(StrEnum):
    """Where a document of ``MechanicalSources`` came from."""

    FILE = "FILE"  # --mechanical FILE
    ENVIRONMENT = "ENVIRONMENT"  # OS_OPTICS_MECHANICAL_CATALOG
    STORE = "STORE"  # the local catalog store (the release a plan binds, else the active one)
    PLAN = "PLAN"  # a USER document copied into the plan directory
    DIRECT = "DIRECT"  # bytes a Python caller passed in


@dataclass(frozen=True)
class LoadedMechanicalDocument:
    """A verified document with the identity of its bytes and where it came from."""

    document: PublicMechanicalCatalogV1
    sha256: str
    size_bytes: int
    source: MechanicalSourceKind
    location: str | None = None

    @property
    def publisher(self) -> str:
        return self.document.publisher

    def ref(self) -> MechanicalDocumentRefV1:
        return MechanicalDocumentRefV1(publisher=self.document.publisher, mechanical_version=self.document.mechanical_version,
                                       sha256=self.sha256)


def _local_preview(model: PublicMechanicalCatalogV1, source: MechanicalSourceKind) -> str | None:
    """Earlier previews lack 1.3's per-row solver restrictions. Keep their original local-only rules."""

    if model.schema_version == "1.3" or source not in (MechanicalSourceKind.STORE, MechanicalSourceKind.PLAN):
        return None
    for kind in ("TRANSLATION_STAGE", "LASER_CLAMP", "IRIS_DIAPHRAGM"):
        if model.of_kind(kind):
            return kind
    if source is MechanicalSourceKind.STORE:
        mounts = model.of_kind("MOUNT")
        for field in ("rectangular_filter", "self_centering", "three_point", "lens_seat"):
            if any(getattr(mount, field) is not None for mount in mounts):
                return field
        if model.of_kind("TUBE_CLAMP"):
            return "TUBE_CLAMP"
    return None


def load_mechanical_document(data: bytes | str, *, source: MechanicalSourceKind | str = MechanicalSourceKind.DIRECT,
                             location: str | Path | None = None,
                             publisher: Publisher | None = None) -> LoadedMechanicalDocument:
    """``load_mechanical_catalog`` plus the SHA-256 and size of the exact bytes; a failure names ``location``."""

    try:
        model, raw = _load(data, publisher)
        source = MechanicalSourceKind(source)
        if (preview := _local_preview(model, source)) is not None:
            raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                         f"{preview} requires an explicit local mechanical preview document")
    except MechanicalCatalogError as exc:
        if location is not None:
            exc.details.setdefault("location", str(location))
        raise
    return LoadedMechanicalDocument(document=model, sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw),
                                    source=source, location=None if location is None else str(location))


@dataclass(frozen=True)
class MechanicalPlanBinding:
    """What a plan command passes to source resolution: the documents the plan binds and the directory holding the
    plan's copies of its USER documents (``<sha256>.json``), so a plan reopens offline."""

    refs: tuple[MechanicalDocumentRefV1, ...]
    user_copies_dir: Path | None = None

    @property
    def opensci(self) -> MechanicalDocumentRefV1 | None:
        return next((r for r in self.refs if r.publisher == PUBLISHER_OPENSCI), None)

    @property
    def users(self) -> tuple[MechanicalDocumentRefV1, ...]:
        return tuple(r for r in self.refs if r.publisher == PUBLISHER_USER)


def _ordered(documents: Iterable[LoadedMechanicalDocument]) -> tuple[LoadedMechanicalDocument, ...]:
    unique = {d.sha256: d for d in documents}
    return tuple(sorted(unique.values(), key=lambda d: (d.publisher != PUBLISHER_OPENSCI, d.sha256)))


@dataclass(frozen=True)
class MechanicalSources:
    """The mechanical documents one command uses: at most one OPENSCI document and up to ``MAX_USER_DOCUMENTS`` USER
    documents with disjoint identities, OPENSCI first, then by SHA-256 (the plan binding order). Identical bytes given
    twice count once. ``policy`` is the OPENSCI document's, else the ``PublicResolverPolicyV1`` defaults."""

    documents: tuple[LoadedMechanicalDocument, ...] = ()
    collision: CollisionCatalog | None = None

    def __post_init__(self) -> None:
        documents = _ordered(self.documents)
        object.__setattr__(self, "documents", documents)
        opensci = [d for d in documents if d.publisher == PUBLISHER_OPENSCI]
        users = [d for d in documents if d.publisher == PUBLISHER_USER]
        if len(opensci) > 1:
            raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                         "at most one OPENSCI mechanical document is used at a time",
                                         {"opensci_documents": [d.location or d.sha256 for d in opensci]})
        if len(users) > MAX_USER_DOCUMENTS:
            raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                         f"at most {MAX_USER_DOCUMENTS} USER mechanical documents are used at a time",
                                         {"user_documents": len(users)})
        if self.embedded_collision:
            release = opensci[0]
            profiles = {i.opensci_sku: i.collision for i in release.document.identities if i.collision is not None}
            embedded = CollisionCatalog(release.sha256, release.sha256, MappingProxyType(profiles))
            if self.collision is not None and self.collision != embedded:
                raise MechanicalCatalogError(MechanicalErrorCode.MECHANICAL_CATALOG_INVALID,
                                             "cannot override embedded collision geometry")
            object.__setattr__(self, "collision", embedded)
        seen: dict[str, LoadedMechanicalDocument] = {}
        for doc in documents:
            for identity in doc.document.identities:
                first = seen.setdefault(identity.opensci_sku, doc)
                if first is not doc:
                    raise MechanicalCatalogError(
                        MechanicalErrorCode.MECHANICAL_IDENTITY_DUPLICATE,
                        f"{identity.opensci_sku} is described by two mechanical documents",
                        {"opensci_sku": identity.opensci_sku,
                         "documents": [first.location or first.sha256, doc.location or doc.sha256]})

    @classmethod
    def of(cls, *documents: LoadedMechanicalDocument | bytes | str) -> MechanicalSources:
        """Sources from loaded documents or raw bytes (a Python caller's direct input)."""

        return cls(tuple(d if isinstance(d, LoadedMechanicalDocument) else load_mechanical_document(d) for d in documents))

    @property
    def opensci(self) -> LoadedMechanicalDocument | None:
        return next((d for d in self.documents if d.publisher == PUBLISHER_OPENSCI), None)

    @property
    def embedded_collision(self) -> bool:
        return (release := self.opensci) is not None and release.document.schema_version == "1.3"

    @property
    def users(self) -> tuple[LoadedMechanicalDocument, ...]:
        return tuple(d for d in self.documents if d.publisher == PUBLISHER_USER)

    @property
    def policy(self) -> PublicResolverPolicyV1:
        opensci = self.opensci
        policy = None if opensci is None else opensci.document.policy
        return PublicResolverPolicyV1() if policy is None else policy

    @property
    def empty(self) -> bool:
        return not self.documents

    def binding(self) -> tuple[MechanicalDocumentRefV1, ...]:
        """The refs a plan records (``PlanBindingsV1.mechanical``), in the binding order."""

        return tuple(d.ref() for d in self.documents)

    def identities(self) -> tuple[MechanicalIdentityBaseV1, ...]:
        """Every identity of every document, sorted by ``opensci_sku``."""

        return tuple(sorted((i for d in self.documents for i in d.document.identities), key=lambda i: i.opensci_sku))

    def identity(self, opensci_sku: str) -> MechanicalIdentityBaseV1 | None:
        for doc in self.documents:
            found = doc.document.identity(opensci_sku)
            if found is not None:
                return found
        return None

    def publisher_of(self, opensci_sku: str) -> str | None:
        return next((d.publisher for d in self.documents if d.document.identity(opensci_sku) is not None), None)

    def require(self) -> MechanicalSources:
        """``self`` when it holds a document, else ``MECHANICAL_CATALOG_NOT_AVAILABLE`` with the recovery."""

        if self.empty:
            raise MechanicalCatalogError(
                MechanicalErrorCode.MECHANICAL_CATALOG_NOT_AVAILABLE,
                "no mechanical catalog is available on this device: run 'os-optics catalog sync' or pass --mechanical FILE",
                {"recovery": ["os-optics catalog sync", "--mechanical FILE"]})
        return self
