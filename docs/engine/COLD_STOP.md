# Exit pupil and cold stop

[`cold_stop`](../../src/os_optics/results/cold_stop.py) compares the exit pupil of an infrared lens with the cold stop of a
cooled detector. It returns an `AnalysisResultV1` with the analysis `COLD_STOP`. See the [user guide](../en/cold-stop.md) for a
first request.

| Caller | Call |
| --- | --- |
| Project | `os_optics.local.cold_stop(project, request, *, configuration_ids, catalog, session)` |
| JSON or browser | `json_api.cold_stop(document, request)`, which returns the document as `analysis` |
| Engine requests | `os_optics.results.cold_stop(request, cold_stop_request)`, or a list of `ColdStopCase` |
| Command line | `os-optics project cold-stop PROJECT --request FILE` |

The request is [`ColdStopRequestV1`](../../src/os_optics/contracts/cold_stop.py) (`os-optics schema cold-stop-request`). It is not
part of the Project, so it changes no Project or Engine input hash. Pixels are stated with the existing `DetectorModelV1`.

## Exit pupil

- The lens's aperture stop is the stated one, else the only `aperture_stop` surface besides the cold stop, else the face that
  ends the axial beam at the smallest angle. Two faces within 0.1 % of each other leave it undecided
  (`APERTURE_STOP_NOT_UNIQUE`), and the candidates are listed. The two shares below do not need it.
- With `h = A x + B t` at the stop for a ray leaving the detector at height `x` and angle `t`, the pupil lies at `B / A` and has the
  diameter `S / |A|`, with `S` the diameter of the stop. `A` and `B` are finite differences of real rays about the axial chief ray, so tilted trains are covered. Their
  mean over the two sections is reported.
- `A = 0` is a lens telecentric towards the detector. Its distance is `NOT_APPLICABLE`, and its focal ratio `B / S` is still given.
- Distances run from the detector plane along the optical axis, positive towards the lens. `exit_pupil_beyond_cold_stop` compares two
  positions *as seen from the detector*, because a filter between the cold stop and the detector shifts both.
- Each detector point also lists its real chief ray, where that ray comes closest to the axis, and the pupil its marginal rays
  outline in that plane. The difference from first order is the pupil aberration.

## Efficiency and fill

A direction from a detector point is *open* when it leads through the cold stop and the lens to the scene, *warm* when it passes the
cold stop and then ends on a rim, a mount or a stop, and *blocked* when it ends at the cold stop or behind it. A miss of a face with
the role `COLD_FILTER` is blocked too.

- `cold_stop_efficiency = open / (open + warm)`. Blocked directions are left out. Counting them as good would hide a leak.
- `cold_stop_fill_ratio = open / beam`. The beam is traced without the cold stop and without absorbers that lie wholly between it and the
  detector.
- `beam_over_opening_area` is the first-order counterpart on the axis, `(L / (N D))^2` for a cold stop of diameter `D` at the distance
  `L` and the focal ratio `N`. It is above 1 where the cold stop cuts and below 1 where it leaks.

Directions are weighed by projected solid angle. They form a square grid of direction cosines around everything the point sees.
Cells beside a cell of another kind are divided by two, up to `refinements` times, so the cost grows with the length of the edges. An
isolated feature smaller than a coarse cell can be missed. Raise `direction_samples` for one. A point has converged when both shares
change by at most `convergence_absolute` in two successive steps. The larger of these changes is reported as the resolution.

Opening and position tolerances are evaluated at all their extremes with the same refinement. The nominal case is included in the
worst value.

## Not covered

- Mirrors, gratings, freeform and gradient-index parts, because the trace is the
  [direct refracting train](SENSOR_IMAGING.md#not-covered). The detector must be in the ambient medium.
- Emission of the lenses, coatings and windows, narcissus and other reflections, scatter, and light in the untraced orders of a
  [diffractive face](PHYSICS_SCOPE.md#p10o-diffractive-phases-on-refracting-faces-refractinteractiondiffractive-project-diffractive).
  The document lists them under `completeness.not_followed`. The efficiency is a geometric share, not a background flux.
- Temperature. Everything in front of the cold stop except the scene counts as warm.
- Noise figures such as NETD.

[The tests](../../tests/test_cold_stop.py) compare with closed forms and with a direct sum over the two planes.
