# Rectangular filter mount preview

Mechanical schema 1.2 records `MOUNT / RECTANGULAR_FILTER` with a
`rectangular_filter` profile. The profile carries the base width, seat
height, paired contact spacing, reference gap and signed X centre, contact
kind, marked maximum thickness and the measured bottom clearance hole.
The engineering axes are (+CAD Z, +CAD X, +CAD Y). The origin is the
central mounting-hole axis at the installation plane. The wide bore opens
on the seat side. The profile has no fixed optical centre height.

The planner centres the plate laterally and puts its lower edge on the
seat. The Project reference is a free observation on local X=0 with
normal +X and height `seat_height_mm + height_mm / 2`. The planner moves
the observation to the virtual midplane at `reference_centre_x_mm` and
reports the two virtual refracting face centres. Only the static base has
a body pose.

Use `RectangularFilterPlanner(mechanical, project, evidence,
trusted_evidence_sha256=pin)` from
`os_optics.assembly_plan.rectangular_filter`. The evidence envelope
contains `mechanical_digest` and `cases`. Each row contains `sku`,
`case_id`, `width_mm`, `height_mm`, `thickness_mm`, `lift_mm`,
`status` and `evidence_sha256`. The caller is the trusted entry point.
Before pinning an envelope, verify every referenced fit report's SHA-256
against a trusted digest and match the envelope row to the report's SKU,
case ID, fit status and exact width, height, thickness and lift. The
planner receives the envelope and its independent pin. It checks the
envelope digest and catalog binding without reading report files.
For bytes the pin is the SHA-256 of those bytes. For dictionaries it is
the SHA-256 of sorted, compact JSON with default ASCII escapes and finite
numbers. Trial dimensions and base poses use normalized floats with
positive zero in the snapshot.

`plan` takes the exact case dimensions, SKU, case ID, free observation ID
and optional base pose. Only the pinned `CONTACT_VERIFIED` square and
rectangle tuples can produce a preview. Their thickness matches the
reference gap and their lift is zero. `reopen` verifies and rebuilds the
snapshot. `edit` first reopens the original snapshot and then builds the
new case against the same Project. Changing the plate height also
requires a corresponding base translation or an observation at the new
reference height.

Automatic selection skips these mounts. Explicit generic support requests
return `RECTANGULAR_FILTER_SUPPORT_CHAIN_UNSUPPORTED`. Fit contact covers
the tested geometry. Support, retention force, full-aperture clearance
and full-body interference remain unverified, and the preview has no
purchase BOM.
