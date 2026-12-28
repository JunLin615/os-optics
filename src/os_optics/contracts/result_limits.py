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


RESULT_LIMIT_SCHEMAS = {
    "geometric-psf-work-limits": GeometricPSFLimits,
    "irradiance-work-limits": IrradianceLimits,
    "reverse-radiometry-work-limits": ReverseRadiometryLimits,
    "forward-radiometry-work-limits": ForwardRadiometryLimits,
}
