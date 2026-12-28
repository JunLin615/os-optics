# Clear-edge mount preview

Mechanical catalog 1.2 accepts `clear_edge` on a round `MOUNT/KINEMATIC`
reference identity. The record holds the handedness, the observed
`bore_diameter_mm`, the CAD placeholder thickness, and both installation
faces. Each face carries its origin and axes in the primary installation
frame, plus its own sign along the face-local +Y opening direction. Handedness
is a product designation. The primary frame is `Z_LOW`. In primary
coordinates the `Y_LOW` axes are +X, +Z, −Y respectively. The two frames
preserve +X as the optical axis.

`ClearEdgePlanner(mechanical, project)` takes a mechanical catalog and a
Project with a free observation. Call `plan` with the mount SKU, observation
ID, selected installation face, and its lab pose. The trial seat point is in
the primary installation frame. Set `virtual_reference=True`,
`preview_assumption=True`, and supply a nonempty `trial_seat_source`.
The observation position and its local +Z must agree with the placed trial
seat and +X optical axis. The preview computes lab poses for `base` and
`carrier`, plus the lab optical axis and opening. Both bodies retain their
CAD reference alignment. The Project is bound by its content hash. Both faces report
`SUPPORT_PLANE_CLEARANCE_UNVERIFIED`. The installation plane is a placement
datum. Parts of the mount may extend across that plane, so physical mounting
requires a receiver with verified clearance or a suitable adapter.

Use `reopen(snapshot, **request)` to verify a persisted preview or
`edit(snapshot, request, **changes)` to validate a new placement against
the same Project. Reopen checks the digest of the supplied snapshot against
both its declared digest and the rebuilt digest. Regenerate previews created
before the support-plane warning was added. A replacement requires an explicit new trial seat and
source. Nonzero motion, asserted optic retention, and automatic support
chains are refused. An observed bore diameter provides no thread or
engagement evidence. The preview has an empty purchase BOM. Beam clearance
and physical fit require their own evidence.
