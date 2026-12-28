# Through-focus imaging

[`through_focus_imaging`](../../src/os_optics/results/through_focus.py) repeats the
[imaging analysis](RESULTS_AND_EXPORT.md#imaging-analysis) of a run at several positions of its image plane. Where nothing lies
between a position and the plane, both use one dense trace of the lens. Otherwise the Engine evaluates and traces the run
again with the plane there. The report states which happened and why. `results imaging` itself is unchanged.
See the [user guide](../en/through-focus.md) for a first request.

## Entry points

| Caller | Call |
| --- | --- |
| Results of a run or evaluation | `RunResults.through_focus_imaging(monitor, request, *, catalog=None)` |
| JSON API | `json_api.run_results(files, {"kind": "through_focus_imaging", "monitor": ID, "request": ...})` |
| Command line | `os-optics results through-focus-imaging RUN --monitor ID --request FILE` |

The request is [`ThroughFocusImagingRequestV1`](../../src/os_optics/contracts/through_focus.py)
(`os-optics schema through-focus-imaging-request`):

- `focus_offsets_mm`: 1 to 101 different offsets by default (`work_limits.focus_offsets_mm`) of up to 1 km, each negative, zero or positive, in any order.
- `reuse_rays`: `true` by default. `false` evaluates and traces every offset other than 0 on its own, for example to check the shared rays.
- `imaging`: an ordinary imaging request, applied unchanged at every position. `convergence: false` in it measures at the stated `launch_grid` alone.

An offset moves the observation plane along its own normal, positive the way the normal points. This holds whichever way
the light travels, and for a tilted plane it is not the lens axis. Nothing else moves. `plane.normal` states the direction and
`plane_origin_mm` the resulting origin.

`catalog` is read where the run's Project is needed: to check that light does not enter an element from its side, and to evaluate a
position again. Omitted, the runtime uses its own. A run made with a catalog file whose release is not on this device needs that file
here too (`--catalog` on the command line). JSON hosts install the release with `install_catalog` first. Without it, every offset other than 0
is `REFUSED`.

## Report

The report is JSON with the schema `os-optics.through-focus-imaging`, version 1.0. `positions` follows the order of the request:

| Key | Meaning |
| --- | --- |
| `status` | `AVAILABLE` with an `analysis`, or `REFUSED` with a `problem` (`code`, `message`) |
| `execution.path` | `NOMINAL` (offset 0), `SHARED` (the nominal rays continued to the position) or `RETRACED` |
| `execution.reasons` | for `RETRACED`, what kept the position from sharing: `code`, `message` and the surface or medium in `at` |
| `analysis` | the [analysis document](RESULTS_AND_EXPORT.md#imaging-analysis) of the position. Except at offset 0, `settings` also holds the offset, so each position has its own `settings_hash` |

`traces.nominal` counts the dense traces and launched rays that all `NOMINAL` and `SHARED` positions used together.
`traces.retraced` counts those of the others. A request that does not suit the sources arriving at one position, such as a spectrum that one
of them does not have, is `REFUSED` there. When that holds at every position, the request itself is refused. A quantity that is unavailable at one position says so in that position's
analysis and does not affect the rest.

The command exits with 0 when every position is `AVAILABLE`, 2 when one is `REFUSED`, 1 for a refused request and 64 for a
file or usage error.

## Model

A ray that crosses the plane at `p` with direction `d` crosses the displaced plane at `p + t d`, with `t = δ / (d · n)`, and its
optical path grows by `index · t`. Direction, polarization components, throughput and the set of arriving rays carry over. The
image point, image frame, reference sphere, focus geometry, phase and combined spectrum are then computed afresh from the
displaced rays, by the same code as for any other plane. Lateral colour therefore stays in the combined transfer function.

The continuation is exact only if nothing happens to any ray between the two planes. The Engine proves this for the slab between
them, not for a chief ray. A position is traced again when any condition fails:

| Reason code | Condition that failed |
| --- | --- |
| `SURFACE_BETWEEN_POSITIONS` | no face, mount, rim, side wall, stop or mesh facet reaches into the slab, no ray meets an event there, and no chief ray runs through the solid body of an element |
| `ELEMENT_BODIES_NOT_ESTABLISHED` | the run's Project states the elements' solid bodies and still lowers to the run's Engine input |
| `PLANE_BETWEEN_POSITIONS` | no absorbing plane reaches into it, and no chief ray crosses another observation plane there |
| `SOURCE_BETWEEN_POSITIONS` | no ray starts in it |
| `GRADIENT_MEDIUM_BETWEEN_POSITIONS`, `MEDIUM_NOT_HOMOGENEOUS`, `MEDIUM_NOT_ISOTROPIC` | the light arrives in a homogeneous medium that is not birefringent |
| `MEDIUM_LOSS_NOT_ESTABLISHED`, `MEDIUM_ABSORBS` | the bulk loss of that medium is stated and zero |
| `RAY_NEARLY_PARALLEL`, `RAYS_CROSS_BOTH_WAYS` | every ray crosses the same way, with a cosine of at least 0.001 to the normal |
| `ACTIVE_AREA_NOT_ESTABLISHED` | on a plane with an active area, every chief ray falls inside the area at both positions, each line arrives on one route, and nothing stands behind an absorbing area |

`REUSE_NOT_REQUESTED` marks positions traced again because the request has `reuse_rays: false`.

The test is conservative. A mount beside the beam that reaches into the slab forces a trace although no ray meets it. Without
`fields`, beam sources that miss the plane or have no requested line are checked too (an extended emitter, a sample's emission among them, is not traced), because what arrives decides which fields are analysed or listed as
omitted. If one field lies
beside the area on purpose, name the others in `fields`.

A `RETRACED` position is evaluated from the run's Project with the plane moved, so its model-scope findings are those of its own place.
It is `REFUSED` when the Project is missing or no longer lowers to the run's Engine input, for example with another catalog release or
for a run made with a `model_kind` of its own. A bare Engine run has no findings and is evaluated from its Engine request.

## Many fields or a dense pupil

Two analyses give an MTF through focus. Choose by the lens and the sampling.

| | `through_focus_imaging` | [`sensor_imaging`](SENSOR_IMAGING.md) |
| --- | --- | --- |
| Fields | beam sources of the run. `fields` names up to `imaging.work_limits.fields` (default 32) per request. Without it every source that reaches the plane is analysed | up to `work_limits.fields` (default 512) directions per request |
| Pupil samples | `launch_grid` from 16 to 256 by default, and its double unless `convergence` is `false` | one to six exact densities, each from 16 to 1025 by default |
| One exact density above 256, such as 300 or 1025 | raise `imaging.work_limits.launch_grid`, set `launch_grid` and turn off convergence | yes, as stated |
| Positions | 101 by default, along the plane's normal | 101 by default, along `optical_axis` |
| Result | spot, wavefront, PSF, Strehl ratio, MTF, encircled energy | MTF, relative illumination, distortion |
| Optics | whatever the run traces | light from infinity through refracting faces |

One `sensor_imaging` request holds any such choice, for example 17 directions at 64 samples, or 90 directions at 100, 300 and 700. With tolerances,
a field stops at the first density that meets them.

**The same MTF from both.** For an absolute MTF of a lens that `sensor_imaging` takes, use `sensor_imaging`. Its density can go
higher. Both sum pairs of pupil points, so [no map of the point image enters](PHYSICS_SCOPE.md#p10h-imaging-analysis-point-spread-function-and-mtf-from-the-trace). On the
[example](../../examples/through_focus/project.json) at +0.03 mm the axial polychromatic MTF at 25 cycles/mm is 0.9218 from `through_focus_imaging` at a
`launch_grid` of 96, whatever the map, and 0.9228 from `sensor_imaging` at 129 and 257 samples.
What is left between them has three sources:

- What the ray grid misses of the pupil. More rays find its rim within the grid's cells, and from a `launch_grid` of 96 to 160 this MTF changes by 0.0001.
- The weight of a ray. The point spread function is `|E|²` on the plane, and `sensor_imaging` counts the flux through the sensor, which is smaller by the cosine of the ray's
  angle. The difference is 0.0003 to 0.0006 at this lens's image-space sine of 0.17 and grows with the square of that sine.
- The plane. The imaging MTF lies on the plane normal to the light's mean direction, and `sensor_imaging` measures on the sensor. Where the light
  meets the sensor at an angle, a tangential frequency on one is the other's times about the cosine of that angle.

The last two disappear with `"image_plane": "OBSERVATION"` in `imaging`, which [measures on the sensor](RESULTS_AND_EXPORT.md#imaging-analysis) and counts the flux through it.

For more than 32 named fields in `through_focus_imaging`, send several requests that differ only in `fields`:

1. State `wavelengths_nm`, `spectral_weights`, `spectral_normalization` and `frequencies_cyc_per_mm`. The default frequencies depend
   on the field's cut-off.
2. Keep the offsets, `launch_grid`, `reference` and convergence settings the same.
3. Take the worst field from all batches together. Each field is analysed alone, so its numbers do not depend on its batch.

The limits bound the memory and time of one request, not the number of fields a caller can evaluate.

## Not covered

- Refocusing by moving a lens element. That is another prescription and needs its own run.
- Tilting the plane between positions.
- A field with mirror symmetry can have two equal peaks in its point spread function. Rounding then decides which one
  `peak_um` names, so its sign can differ between a shared and a separate run.

## Checks

- [The comparison tests](../../tests/test_through_focus_imaging.py) move the plane by hand, run again and compare every quantity, array,
  state and convergence record within 1e-6. Points and optical paths agree within 1e-9 mm. The lens is tilted and decentred, and
  the sensors face along the light, against it and at an angle. Another compares the MTF of the example with `sensor_imaging`.
- [The guard tests](../../tests/test_through_focus_guards.py) place baffles, mounts, cover glass, other planes, media, element bodies and sources in the way.
- [The limit tests](../../tests/test_through_focus_limits.py) run more directions than one request names in batches, and a set of exact densities.

[The benchmark](../../benchmarks/bench_through_focus.py) times one analysis, shared positions and separate runs of the same request.
Sharing saves tracing only. The point spread function and MTF are computed at every position.
