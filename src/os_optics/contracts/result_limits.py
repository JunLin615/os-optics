"""Per-call budgets for result queries that take keyword arguments."""

from .._vendor.shared_contracts.common.work_limits import WorkLimits, limit


class GeometricPSFLimits(WorkLimits):
    launch_grid: int = limit(512, "Grid points across the launch disc.", "N² candidates per direction and wavelength.")


class IrradianceLimits(WorkLimits):
    samples: int = limit(1001, "Map samples or bins per axis, including automatic refinement.", "N² values per map per wavelength.")


class ReverseRadiometryLimits(WorkLimits):
    rows: int = limit(4096, "Scan rows off axis.", "R × (segments + 1) initial pupil tests per radius and line.")
    chord_segments: int = limit(2048, "Intervals per scanned chord.", "Segments + 1 scan points per row before rescans.")
    quadrature_order: int = limit(64, "Gauss nodes per open interval.", "One reverse ray per node per open interval.")
    boundary_iterations: int = limit(48, "Boundary bisections.", "One pupil test per boundary per iteration.")


class ForwardRadiometryLimits(WorkLimits):
    samples_per_stratum: int = limit(2**24, "Fine Sobol proposals per angular stratum.", "N fine and N/2 coarse launches per stratum and line.")
    pilot_samples_per_stratum: int = limit(4096, "Pilot proposals per angular stratum.", "One independent pilot of N launches per stratum per pass and line.")


class CavityWorkLimits(WorkLimits):
    mode_order_max: int = limit(60, "Largest transverse order m + n requested for injection.",
                                "Order N has at most (N + 1)(N + 2)/2 modes including lower orders. Coaxial unclipped beams use only even indices.")
    scan_points: int = limit(4001, "Requested frequency samples in a detuning scan.",
                             "P points and M modes take P × M channel evaluations and P reported values per channel.")
    sweep_levels: int = limit(48, "Detuning interval halvings per bound.",
                              "At most levels + 1 passes per bound, each testing both endpoints and the midpoint.")
    sweep_intervals: int = limit(256, "Concurrent intervals per detuning bound.",
                                 "I intervals and M modes take 8IM bytes per float64 matrix.")
    tail_terms: int = limit(1_000_000, "Direct terms per unresolved mode tail before bounding the rest geometrically.",
                            "At most floor(N/2) + 2 tails at order N. Each term takes one scalar recurrence.")
    screen_nodes: int = limit(4096, "Quadrature nodes along one axis per screen integral.",
                              "Up to N² sites per integration panel region, reusing section factors across modes.")


RESULT_LIMIT_SCHEMAS = {
    "cavity-work-limits": CavityWorkLimits,
    "geometric-psf-work-limits": GeometricPSFLimits,
    "irradiance-work-limits": IrradianceLimits,
    "reverse-radiometry-work-limits": ReverseRadiometryLimits,
    "forward-radiometry-work-limits": ForwardRadiometryLimits,
}
