# Self-centering lens mount preview

The local mechanical 1.2 catalog describes a `SELF_CENTERING` mount with no fixed
`holds` size or thickness interval. The nominal diameter range describes the
catalog rating. The bottom tap records M4 and the nominal depth when marked. An unknown
depth remains null even when CAD shows a blind bore. Effective engagement,
automatic support and procurement remain outside the preview.

The engineering frame has +X along the optical axis and +Z up, with the origin
at the mouth of the bottom tapped hole. The reference Project contains a free
observation centred on the optical axis at local X=0, with its normal directed
along +X. The planner moves it to the discrete case's virtual disc midplane
and reports both face centres. Optical transmission tracing and finite-segment
surface clearance belong to the associated fit replay.

Use `SelfCenteringPlanner(mechanical, project, evidence,
trusted_evidence_sha256=pin)` from
`os_optics.assembly_plan.self_centering`. The caller independently verifies the
fit report and its bound inputs, then pins the evidence envelope for future
replay. For bytes, the pin is the SHA-256 of those bytes. For a Python dictionary,
it is the SHA-256 of sorted, compact UTF-8 JSON with the default ASCII escape
rules and finite numbers. The envelope contains `mechanical_digest` and
`cases`. Each case binds a SKU, case ID, diameter, thickness, axial offset,
pose, scoped geometry status and fit report SHA-256. Accepted cases also contain
the disc's local axial centre and signed jaw angles in body-key order.

Each angle rotates one rigid jaw about its geometric +X line, recorded with
`PREVIEW_ASSUMPTION` basis. The base,
ring and elastic parts retain their reference geometry. A contact case reports
results scoped to the associated geometric evaluation. A CAD reference can
display its original posture outside the nominal range. The preview leaves
physical linkage, clamping, engagement, full interference and travel unverified.
A case with a rejected combination cannot generate a plan. Other input tuples
need their own evidence. `reopen` rebuilds the original case and `edit` rebuilds
a new discrete case after checking the original snapshot.
