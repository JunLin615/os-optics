# Three-point mirror mount preview

`ThreePointPlanner(mechanical, project)` accepts a local 1.2 mechanical document
and a Project with a free observation at the reference optic front. Use
`plan(sku=..., instance_id=..., trial_thickness_mm=..., virtual_reference=True,
preview_assumption=True)` with angles `tip_deg` and `tilt_deg` in degrees. The
nominal flat disc front is its catalog shoulder centre plus the requested
thickness along primary +X. With zero angles, the observation remains at its
original pose. With nonzero angles, the observation follows the carrier.

The preview domain is `[-0.25°, +0.25°]` independently for each axis. Both
endpoints are included, and both axes may be at an endpoint simultaneously.
Plans, edits, and reopens enforce this domain. An angle outside it raises
`THREE_POINT_ANGLE_OUTSIDE_PREVIEW_DOMAIN`. The domain describes where the
preview model is used. Actual mechanical angle limits remain unverified,
so the snapshot keeps `mechanical_limits_deg` as `None`.

Both faces specify frames in primary engineering coordinates. `Y_LOW` is the
primary face. `X_LOW` preserves X and uses (−Z, +Y) as its local Y and Z. The
request's position and quaternion place the selected face in lab coordinates.
The engine applies the inverse face transform before applying that lab pose.
The fixed assembly and the moving carrier both use primary coordinates as
their input geometry.

The ordered adjuster centres are intersections of three parallel +X axes with
a common virtual reference plane. Index 0 is the right-angle vertex. Index 1
shares its Y and index 2 shares its Z. For a small trial, let `p` be index 0
and `R` be the active rotation about primary +Y followed by primary +Z. Every
carrier point `v` moves to `p + R(v - p)`. This fixes `p` while translating
the carrier origin by `p - Rp`. If `n = R(1,0,0)`, each requested axial offset
`a` follows from `n · (c + a(1,0,0) - p) = 0`, where `c` is the
corresponding reference centre. The sign is along primary +X. The plane
describes a preview assumption about contact and provides no verified
mechanical travel or preload. The adjuster and spring CAD geometry stays in
its source reference position.

`edit(snapshot, request, tip_deg=..., tilt_deg=...)` applies absolute angles
after verifying the old snapshot. To change the installation face, supply
its lab placement and ensure the same Project still matches the unactuated
front reference. `reopen(snapshot, **request)` hashes the stored body and
rebuilds the preview from the external request, catalog and reference Project.
Only matching digests reopen. Virtual plans have an empty purchasing BOM.
Real receiver trials and general plan hardware swaps refuse the three-point
mount with `THREE_POINT_SUPPORT_CHAIN_UNSUPPORTED` pending verified fastening
and bearing geometry.
