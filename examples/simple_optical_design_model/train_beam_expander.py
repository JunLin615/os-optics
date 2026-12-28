"""Smallest end-to-end optical design model using the local OS Optics engine.

Task
----
Design a two-lens Keplerian laser-beam expander.

    design variables  x = [f1_mm, f2_mm, spacing_mm]
    conditions        c = [input_waist_mm, wavelength_nm]
    performance       y = [beam_magnification, divergence_ratio]

The forward surrogate learns ``y = F_phi(x, c)`` from data labelled by the real
OS Optics engine.  An inverse optimizer searches the surrogate for a compact
design matching a requested magnification.  The winner is then evaluated by
the real engine and locally refined with exact physics.

This is deliberately small and transparent: the logical structure is the same
as a larger system (condition encoder + forward model + generated candidates
+ exact verifier). Use --quick for a smaller run.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

from os_optics import EngineConfiguration, NumericalConfig, ValidationRequest, validate
from os_optics import builders as B
from os_optics.contracts import ProjectSnapshot


# Bounds describe the design catalogue represented by the training data.
F1_BOUNDS_MM = (20.0, 90.0)
F2_BOUNDS_MM = (20.0, 180.0)
GAP_BOUNDS_MM = (5.0, 260.0)
WAIST_BOUNDS_MM = (0.4, 1.5)
WAVELENGTH_BOUNDS_NM = (450.0, 700.0)

CONFIG = EngineConfiguration(numerical=NumericalConfig())


@dataclass(frozen=True)
class Performance:
    beam_ratio: float
    divergence_ratio: float
    valid: bool


def evaluate_engine(design: np.ndarray, conditions: np.ndarray) -> Performance:
    """Evaluate a lens pair with OS Optics' real Gaussian/ray engine.

    The observation plane sits 500 mm after the second lens.  ``beam_ratio`` is
    the Gaussian beam radius there divided by the input waist.  ``divergence_ratio``
    is the output far-field half angle divided by the input one.  For an ideal
    afocal expander of power magnification M these are M and 1/M.
    """

    f1, f2, gap = (float(v) for v in design)
    waist, wavelength = (float(v) for v in conditions)
    project = ProjectSnapshot(
        components=(
            B.laser(
                "SRC",
                wavelength_nm=wavelength,
                waist_radius_mm=waist,
                power_W=1e-3,
                position=(0.0, 0.0, 0.0),
                direction=(1.0, 0.0, 0.0),
            ),
            B.thin_lens(
                "L1",
                focal_length_mm=f1,
                clear_radius_mm=1000.0,
                position=(100.0, 0.0, 0.0),
                axis=(1.0, 0.0, 0.0),
            ),
            B.thin_lens(
                "L2",
                focal_length_mm=f2,
                clear_radius_mm=1000.0,
                position=(100.0 + gap, 0.0, 0.0),
                axis=(1.0, 0.0, 0.0),
            ),
        ),
        observations=(
            B.observation_plane(
                "output",
                position=(100.0 + gap + 500.0, 0.0, 0.0),
                normal=(1.0, 0.0, 0.0),
                radius_mm=100.0,
            ),
        ),
    )
    result = validate(ValidationRequest(project=project, configuration=CONFIG))
    if not result.observations or not result.observations[0].arrivals:
        return Performance(math.nan, math.nan, False)
    gaussian = result.observations[0].arrivals[0].beam.gaussian
    if (
        gaussian is None
        or not gaussian.valid
        or gaussian.beam_radius_x_mm is None
        or gaussian.far_field_half_angle_x_rad is None
    ):
        return Performance(math.nan, math.nan, False)
    theta0 = wavelength * 1e-6 / (math.pi * waist)
    return Performance(
        beam_ratio=float(gaussian.beam_radius_x_mm / waist),
        divergence_ratio=float(gaussian.far_field_half_angle_x_rad / theta0),
        valid=True,
    )


def make_dataset(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample designs/conditions and label them with actual engine evaluations."""

    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    cs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    rejected = 0
    while len(xs) < n_samples:
        design = np.array(
            [
                rng.uniform(*F1_BOUNDS_MM),
                rng.uniform(*F2_BOUNDS_MM),
                rng.uniform(*GAP_BOUNDS_MM),
            ],
            dtype=np.float64,
        )
        conditions = np.array(
            [
                rng.uniform(*WAIST_BOUNDS_MM),
                rng.uniform(*WAVELENGTH_BOUNDS_NM),
            ],
            dtype=np.float64,
        )
        perf = evaluate_engine(design, conditions)
        if not perf.valid:
            rejected += 1
            continue
        xs.append(design)
        cs.append(conditions)
        ys.append(np.array([perf.beam_ratio, perf.divergence_ratio]))
    print(f"dataset: {n_samples} valid samples, {rejected} rejected by model scope")
    return np.asarray(xs), np.asarray(cs), np.asarray(ys)


class Standardizer:
    def __init__(self, values: np.ndarray):
        self.mean = values.mean(axis=0)
        self.std = values.std(axis=0)
        self.std[self.std < 1e-12] = 1.0

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


class ForwardMLP:
    """A small NumPy MLP: 8 -> 96 -> 96 -> 64 -> 2 with tanh activations."""

    def __init__(self, input_dim: int = 8, hidden: tuple[int, ...] = (96, 96, 64), output_dim: int = 2, seed: int = 7):
        rng = np.random.default_rng(seed)
        widths = (input_dim, *hidden, output_dim)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(widths[:-1], widths[1:]):
            # Glorot/Xavier is appropriate for the tanh hidden layers.
            weight = rng.normal(0.0, math.sqrt(2.0 / (fan_in + fan_out)), size=(fan_in, fan_out))
            self.weights.append(weight)
            self.biases.append(np.zeros(fan_out, dtype=np.float64))

    def forward(self, x: np.ndarray, *, cache: bool = False):
        activations = [x]
        pre_activations: list[np.ndarray] = []
        current = x
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            z = current @ weight + bias
            current = np.tanh(z)
            pre_activations.append(z)
            activations.append(current)
        output = current @ self.weights[-1] + self.biases[-1]
        if cache:
            return output, activations, pre_activations
        return output

    def parameters(self) -> list[np.ndarray]:
        return [*self.weights, *self.biases]

    @property
    def parameter_count(self) -> int:
        return sum(p.size for p in self.parameters())


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int,
    seed: int,
    batch_size: int = 128,
    learning_rate: float = 2e-3,
) -> tuple[ForwardMLP, dict[str, list[float]]]:
    model = ForwardMLP(seed=seed)
    rng = np.random.default_rng(seed + 100)
    # Adam state for every weight and bias tensor.
    m = [np.zeros_like(p) for p in model.parameters()]
    v = [np.zeros_like(p) for p in model.parameters()]
    history: dict[str, list[float]] = {"epoch": [], "train_loss": [], "val_loss": []}
    step = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(x_train), batch_size):
            batch = order[start : start + batch_size]
            xb = x_train[batch]
            yb = y_train[batch]
            prediction, activations, pre_activations = model.forward(xb, cache=True)
            residual = prediction - yb
            epoch_loss += float(np.mean(residual * residual))
            batches += 1

            delta = (2.0 / residual.size) * residual
            grads_w: list[np.ndarray] = [np.empty(0)] * len(model.weights)
            grads_b: list[np.ndarray] = [np.empty(0)] * len(model.biases)
            for layer in range(len(model.weights) - 1, -1, -1):
                grads_w[layer] = activations[layer].T @ delta
                grads_b[layer] = delta.sum(axis=0)
                if layer > 0:
                    delta = (delta @ model.weights[layer].T) * (1.0 - activations[layer] ** 2)

            grads = [*grads_w, *grads_b]
            step += 1
            for index, (param, grad) in enumerate(zip(model.parameters(), grads)):
                m[index] = beta1 * m[index] + (1.0 - beta1) * grad
                v[index] = beta2 * v[index] + (1.0 - beta2) * (grad * grad)
                m_hat = m[index] / (1.0 - beta1**step)
                v_hat = v[index] / (1.0 - beta2**step)
                param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            val_residual = model.forward(x_val) - y_val
            history["epoch"].append(epoch)
            history["train_loss"].append(epoch_loss / batches)
            history["val_loss"].append(float(np.mean(val_residual * val_residual)))
    return model, history


class Surrogate:
    def __init__(self, model: ForwardMLP, x_scaler: Standardizer, y_scaler: Standardizer):
        self.model = model
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler

    @staticmethod
    def raw_features(designs: np.ndarray, conditions: np.ndarray) -> np.ndarray:
        designs = np.atleast_2d(designs)
        conditions = np.atleast_2d(conditions)
        if len(conditions) == 1 and len(designs) > 1:
            conditions = np.repeat(conditions, len(designs), axis=0)
        elif len(designs) == 1 and len(conditions) > 1:
            designs = np.repeat(designs, len(conditions), axis=0)
        f1, f2, gap = designs[:, 0], designs[:, 1], designs[:, 2]
        waist, wavelength = conditions[:, 0], conditions[:, 1]
        focal_sum = f1 + f2
        # These features retain all raw inputs while exposing the ratios that
        # control an afocal telescope and its defocus.  This greatly reduces
        # the curvature the small MLP has to learn.
        return np.column_stack(
            [
                np.log(f1),
                np.log(f2),
                np.log(gap),
                np.log(focal_sum),
                np.log(f2 / f1),
                (gap - focal_sum) / focal_sum,
                np.log(waist),
                np.log(wavelength),
            ]
        )

    def predict_log(self, designs: np.ndarray, conditions: np.ndarray) -> np.ndarray:
        features = self.x_scaler.transform(self.raw_features(designs, conditions))
        return self.y_scaler.inverse(self.model.forward(features))

    def predict(self, designs: np.ndarray, conditions: np.ndarray) -> np.ndarray:
        """Predicted physical ratios (beam magnification, divergence ratio)."""

        return np.exp(self.predict_log(designs, conditions))


def inverse_search(
    surrogate: Surrogate, target_m: float, conditions: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Globally screen the surrogate, then polish the best regions locally."""

    rng = np.random.default_rng(seed)
    bounds = [F1_BOUNDS_MM, F2_BOUNDS_MM, GAP_BOUNDS_MM]
    target_divergence = 1.0 / target_m

    def score_designs(designs: np.ndarray) -> np.ndarray:
        pred = surrogate.predict(designs, conditions)
        beam_error = np.log(np.maximum(pred[:, 0], 1e-9) / target_m) ** 2
        divergence_error = np.log(np.maximum(pred[:, 1], 1e-9) / target_divergence) ** 2
        compactness = 1e-4 * (designs[:, 2] / GAP_BOUNDS_MM[1]) ** 2
        return 20.0 * (beam_error + divergence_error) + compactness

    # A neural surrogate can have small non-physical ripples.  Screening a
    # dense global sample prevents a local optimizer from exploiting one.
    sample_count = 80000
    sampled = np.column_stack([rng.uniform(low, high, size=sample_count) for low, high in bounds])
    sampled_scores = np.empty(sample_count)
    for start in range(0, sample_count, 8000):
        stop = min(start + 8000, sample_count)
        sampled_scores[start:stop] = score_designs(sampled[start:stop])
    best_indices = np.argpartition(sampled_scores, 24)[:24]
    best_indices = best_indices[np.argsort(sampled_scores[best_indices])]

    def normalized_objective(z: np.ndarray) -> float:
        design = np.array(
            [
                F1_BOUNDS_MM[0] + z[0] * (F1_BOUNDS_MM[1] - F1_BOUNDS_MM[0]),
                F2_BOUNDS_MM[0] + z[1] * (F2_BOUNDS_MM[1] - F2_BOUNDS_MM[0]),
                GAP_BOUNDS_MM[0] + z[2] * (GAP_BOUNDS_MM[1] - GAP_BOUNDS_MM[0]),
            ]
        )
        pred = surrogate.predict(design, conditions)[0]
        beam_error = (math.log(max(pred[0], 1e-9) / target_m)) ** 2
        divergence_error = (math.log(max(pred[1], 1e-9) / target_divergence)) ** 2
        compactness = 1e-4 * (design[2] / GAP_BOUNDS_MM[1]) ** 2
        return 20.0 * (beam_error + divergence_error) + compactness

    candidates: list[tuple[float, np.ndarray]] = []
    for index in best_indices[:12]:
        design = sampled[index]
        z0 = np.array(
            [
                (design[0] - F1_BOUNDS_MM[0]) / (F1_BOUNDS_MM[1] - F1_BOUNDS_MM[0]),
                (design[1] - F2_BOUNDS_MM[0]) / (F2_BOUNDS_MM[1] - F2_BOUNDS_MM[0]),
                (design[2] - GAP_BOUNDS_MM[0]) / (GAP_BOUNDS_MM[1] - GAP_BOUNDS_MM[0]),
            ]
        )
        result = minimize(
            normalized_objective,
            z0,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * 3,
            options={"maxiter": 160, "ftol": 1e-13},
        )
        z = np.clip(result.x, 0.0, 1.0)
        polished = np.array(
            [
                F1_BOUNDS_MM[0] + z[0] * (F1_BOUNDS_MM[1] - F1_BOUNDS_MM[0]),
                F2_BOUNDS_MM[0] + z[1] * (F2_BOUNDS_MM[1] - F2_BOUNDS_MM[0]),
                GAP_BOUNDS_MM[0] + z[2] * (GAP_BOUNDS_MM[1] - GAP_BOUNDS_MM[0]),
            ]
        )
        candidates.append((float(result.fun), polished))
    candidates.sort(key=lambda item: item[0])

    # De-duplicate near-identical local optima and keep the five best proposals.
    unique: list[dict] = []
    for value, design in candidates:
        if any(np.linalg.norm((design - item["design"]) / np.array([70.0, 160.0, 255.0])) < 2e-3 for item in unique):
            continue
        prediction = surrogate.predict(design, conditions)[0]
        unique.append({"objective": value, "design": design, "prediction": prediction})
        if len(unique) == 5:
            break
    best = unique[0]
    return best["design"], best["prediction"], unique


def refine_with_engine(start: np.ndarray, target_m: float, conditions: np.ndarray) -> tuple[np.ndarray, dict]:
    """Use exact physics for a final local correction after neural screening."""

    calls = 0

    def unpack(z: np.ndarray) -> np.ndarray:
        f1 = F1_BOUNDS_MM[0] + z[0] * (F1_BOUNDS_MM[1] - F1_BOUNDS_MM[0])
        f2 = F2_BOUNDS_MM[0] + z[1] * (F2_BOUNDS_MM[1] - F2_BOUNDS_MM[0])
        # Optimize around the afocal family gap = f1 + f2 instead of the raw
        # gap.  Magnification and collimation then change on better-conditioned
        # coordinates and local search converges in far fewer traces.
        relative_defocus = -0.45 + z[2] * 0.9
        gap = (f1 + f2) * (1.0 + relative_defocus)
        return np.array([f1, f2, np.clip(gap, *GAP_BOUNDS_MM)], dtype=float)

    def objective(z: np.ndarray) -> float:
        nonlocal calls
        calls += 1
        design = unpack(z)
        perf = evaluate_engine(design, conditions)
        return (
            20.0 * (math.log(perf.beam_ratio / target_m) ** 2 + math.log(perf.divergence_ratio * target_m) ** 2)
            + 2e-4 * (design[2] / GAP_BOUNDS_MM[1]) ** 2
        )

    relative_start = (start[2] / (start[0] + start[1])) - 1.0
    z0 = np.array(
        [
            (start[0] - F1_BOUNDS_MM[0]) / (F1_BOUNDS_MM[1] - F1_BOUNDS_MM[0]),
            (start[1] - F2_BOUNDS_MM[0]) / (F2_BOUNDS_MM[1] - F2_BOUNDS_MM[0]),
            np.clip((relative_start + 0.45) / 0.9, 0.0, 1.0),
        ]
    )
    result = minimize(
        objective,
        z0,
        method="Nelder-Mead",
        bounds=[(0.0, 1.0)] * 3,
        options={"maxiter": 260, "xatol": 2e-3, "fatol": 1e-7, "adaptive": True},
    )
    return unpack(np.clip(result.x, 0.0, 1.0)), {
        "engine_calls": calls + 1,
        "success": bool(result.success),
        "message": result.message,
    }


def metrics_dict(perf: Performance, target_m: float, gap_mm: float) -> dict[str, float | bool]:
    return {
        "beam_magnification": perf.beam_ratio,
        "divergence_ratio": perf.divergence_ratio,
        "beam_target_relative_error": abs(perf.beam_ratio - target_m) / target_m,
        "divergence_target_relative_error": abs(perf.divergence_ratio - 1.0 / target_m) / (1.0 / target_m),
        "spacing_mm": gap_mm,
        "valid": perf.valid,
    }


def _svg_document(width: int, height: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        '<rect width="100%" height="100%" fill="white"/>\n'
        "<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#263238}"
        ".title{font-size:16px;font-weight:600}.label{font-size:12px}.small{font-size:10px}</style>\n"
        + "\n".join(body)
        + "\n</svg>\n"
    )


def _panel_axes(x0: float, y0: float, width: float, height: float, title: str, xlabel: str, ylabel: str) -> list[str]:
    return [
        f'<text class="title" x="{x0 + width / 2:.1f}" y="{y0 - 12}" text-anchor="middle">{html.escape(title)}</text>',
        f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + height}" stroke="#455a64" stroke-width="1.2"/>',
        f'<line x1="{x0}" y1="{y0 + height}" x2="{x0 + width}" y2="{y0 + height}" stroke="#455a64" stroke-width="1.2"/>',
        f'<text class="label" x="{x0 + width / 2:.1f}" y="{y0 + height + 34}" text-anchor="middle">{html.escape(xlabel)}</text>',
        f'<text class="label" x="{x0 - 40}" y="{y0 + height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {x0 - 40} {y0 + height / 2:.1f})">{html.escape(ylabel)}</text>',
    ]


def save_plots(
    output_dir: Path,
    history: dict[str, list[float]],
    surrogate: Surrogate,
    designs_val: np.ndarray,
    conditions_val: np.ndarray,
    targets_log_val: np.ndarray,
    target_m: float,
    search_best: dict,
    before_metrics: dict,
    after_metrics: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_log = surrogate.predict_log(designs_val, conditions_val)

    width, height = 1200, 440
    body: list[str] = []

    # Panel 1: training curve.
    px, py, pw, ph = 70, 65, 300, 300
    body.extend(_panel_axes(px, py, pw, ph, "Training curve", "epoch", "normalized MSE"))
    epochs = np.asarray(history["epoch"], dtype=float)
    all_loss = np.asarray(history["train_loss"] + history["val_loss"], dtype=float)
    log_low = math.log10(max(all_loss.min(), 1e-12)) - 0.2
    log_high = math.log10(max(all_loss.max(), 1e-12)) + 0.1

    def train_xy(xs: np.ndarray, ys: np.ndarray) -> list[tuple[float, float]]:
        sx = px + (xs - epochs.min()) / max(epochs.max() - epochs.min(), 1.0) * pw
        sy = py + ph - (np.log10(np.maximum(ys, 1e-12)) - log_low) / (log_high - log_low) * ph
        return list(zip(sx.tolist(), sy.tolist()))

    for values, color in ((history["train_loss"], "#1565c0"), (history["val_loss"], "#ef6c00")):
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in train_xy(epochs, np.asarray(values)))
        body.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
    body.append(f'<text class="small" x="{px + 8}" y="{py + 16}" fill="#1565c0">train</text>')
    body.append(f'<text class="small" x="{px + 45}" y="{py + 16}" fill="#ef6c00">validation</text>')

    # Panels 2 and 3: parity plots on log-log axes.
    names = ["Beam ratio", "Divergence ratio"]
    for index, (panel_x, title) in enumerate(zip((450, 825), names)):
        body.extend(_panel_axes(panel_x, py, pw, ph, title + " (log axes)", "engine truth", "surrogate prediction"))
        truth = np.exp(targets_log_val[:, index])
        pred = np.exp(prediction_log[:, index])
        low = max(1e-3, min(truth.min(), pred.min()) * 0.8)
        high = max(truth.max(), pred.max()) * 1.2

        def pos(values: np.ndarray) -> np.ndarray:
            return panel_x + (np.log10(values) - math.log10(low)) / (math.log10(high) - math.log10(low)) * pw

        left, right = pos(np.array([low])), pos(np.array([high]))
        y_low = py + ph - (math.log10(low) - math.log10(low)) / (math.log10(high) - math.log10(low)) * ph
        y_high = py + ph - (math.log10(high) - math.log10(low)) / (math.log10(high) - math.log10(low)) * ph
        body.append(
            f'<line x1="{left[0]:.1f}" y1="{y_low:.1f}" x2="{right[0]:.1f}" y2="{y_high:.1f}" '
            'stroke="#263238" stroke-width="1" stroke-dasharray="5 4"/>'
        )
        sx, sy = pos(truth), py + ph - (np.log10(pred) - math.log10(low)) / (math.log10(high) - math.log10(low)) * ph
        for xx, yy in zip(sx, sy):
            body.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2" fill="#00897b" fill-opacity="0.45"/>')

    (output_dir / "surrogate_training.svg").write_text(_svg_document(width, height, body), encoding="utf-8")

    # Design comparison bar chart.
    body = []
    width, height = 1000, 440
    short_labels = ["target", "surrogate", "engine check", "engine refined"]
    datasets = (
        (
            70,
            [
                target_m,
                search_best["prediction"][0],
                before_metrics["beam_magnification"],
                after_metrics["beam_magnification"],
            ],
            f"Beam magnification (target {target_m:.3f}x)",
            "beam ratio",
        ),
        (
            535,
            [
                1.0 / target_m,
                search_best["prediction"][1],
                before_metrics["divergence_ratio"],
                after_metrics["divergence_ratio"],
            ],
            f"Divergence ratio (target {1.0 / target_m:.4f})",
            "divergence ratio",
        ),
    )
    colors = ["#4c78a8", "#f58518", "#e45756", "#54a24b"]
    for panel_x, values, title, ylabel in datasets:
        px, py, pw, ph = panel_x, 65, 395, 300
        body.extend(_panel_axes(px, py, pw, ph, title, "", ylabel))
        low = min(values) * 0.92
        high = max(values) * 1.06
        bar_gap = 18
        bar_width = (pw - bar_gap * 5) / 4
        for index, (label, value, color) in enumerate(zip(short_labels, values, colors)):
            bar_height = (value - low) / max(high - low, 1e-12) * ph
            x = px + bar_gap + index * (bar_width + bar_gap)
            y = py + ph - bar_height
            body.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="{color}"/>'
            )
            body.append(
                f'<text class="small" x="{x + bar_width / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle">{value:.4f}</text>'
            )
            body.append(
                f'<text class="small" x="{x + bar_width / 2:.1f}" y="{py + ph + 17}" text-anchor="middle">{html.escape(label)}</text>'
            )
    (output_dir / "design_comparison.svg").write_text(_svg_document(width, height, body), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--target-magnification", type=float, default=2.0)
    parser.add_argument("--waist-mm", type=float, default=0.8)
    parser.add_argument("--wavelength-nm", type=float, default=632.8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--quick", action="store_true", help="smaller smoke-test run")
    args = parser.parse_args()
    if args.quick:
        args.samples = 400
        args.epochs = 250
    if args.output_dir is None:
        args.output_dir = Path(__file__).resolve().parent / ("output_quick" if args.quick else "output")

    designs, conditions, performance = make_dataset(args.samples, args.seed)
    rng = np.random.default_rng(args.seed + 1)
    order = rng.permutation(args.samples)
    train_count = int(round(0.84 * args.samples))
    train_index, val_index = order[:train_count], order[train_count:]

    raw_x = Surrogate.raw_features(designs, conditions)
    raw_log_y = np.log(performance)
    x_scaler = Standardizer(raw_x[train_index])
    y_scaler = Standardizer(raw_log_y[train_index])
    x_train = x_scaler.transform(raw_x[train_index])
    y_train = y_scaler.transform(raw_log_y[train_index])
    x_val = x_scaler.transform(raw_x[val_index])
    y_val = y_scaler.transform(raw_log_y[val_index])

    model, history = train_mlp(x_train, y_train, x_val, y_val, epochs=args.epochs, seed=args.seed)
    surrogate = Surrogate(model, x_scaler, y_scaler)
    prediction_log = surrogate.predict_log(designs[val_index], conditions[val_index])
    rel_err = np.abs(np.exp(prediction_log) - performance[val_index]) / performance[val_index]
    final_val_mse = history["val_loss"][-1]
    val_summary = {
        "normalized_mse_log_space": final_val_mse,
        "beam_ratio_median_relative_error": float(np.median(rel_err[:, 0])),
        "beam_ratio_p95_relative_error": float(np.percentile(rel_err[:, 0], 95)),
        "divergence_ratio_median_relative_error": float(np.median(rel_err[:, 1])),
        "divergence_ratio_p95_relative_error": float(np.percentile(rel_err[:, 1], 95)),
        "prediction_log_for_first_val_output": prediction_log[0].tolist(),
    }

    target_conditions = np.array([args.waist_mm, args.wavelength_nm], dtype=float)
    proposal, prediction, top_candidates = inverse_search(
        surrogate, args.target_magnification, target_conditions, args.seed + 2
    )
    engine_before_perf = evaluate_engine(proposal, target_conditions)
    refined_design, refinement_info = refine_with_engine(proposal, args.target_magnification, target_conditions)
    engine_after_perf = evaluate_engine(refined_design, target_conditions)
    if not (engine_before_perf.valid and engine_after_perf.valid):
        raise RuntimeError("the selected design left the engine's valid Gaussian model scope")

    before_metrics = metrics_dict(engine_before_perf, args.target_magnification, float(proposal[2]))
    after_metrics = metrics_dict(engine_after_perf, args.target_magnification, float(refined_design[2]))
    best_candidate = {"design": proposal, "prediction": prediction}
    save_plots(
        args.output_dir,
        history,
        surrogate,
        designs[val_index],
        conditions[val_index],
        raw_log_y[val_index],
        args.target_magnification,
        best_candidate,
        before_metrics,
        after_metrics,
    )

    report = {
        "task": "two-lens ideal thin-lens laser beam expander",
        "requirements": {
            "target_beam_magnification": args.target_magnification,
            "target_divergence_ratio": 1.0 / args.target_magnification,
            "input_waist_mm": args.waist_mm,
            "wavelength_nm": args.wavelength_nm,
            "observation_distance_after_L2_mm": 500.0,
        },
        "model": {
            "type": "conditional forward MLP + surrogate-driven inverse search + exact local refinement",
            "inputs": ["f1_mm", "f2_mm", "spacing_mm", "input_waist_mm", "wavelength_nm"],
            "expanded_feature_count": 8,
            "outputs_log_space": ["beam_magnification", "divergence_ratio"],
            "hidden_layers": [96, 96, 64],
            "activations": "tanh",
            "parameter_count": model.parameter_count,
            "epochs": args.epochs,
            "train_samples": len(train_index),
            "validation_samples": len(val_index),
        },
        "surrogate_validation": val_summary,
        "inverse_search": {
            "surrogate_proposal_design": [float(v) for v in proposal],
            "surrogate_prediction": [float(v) for v in prediction],
            "top_candidate_count": len(top_candidates),
            "engine_check_before_refinement": before_metrics,
        },
        "final_design": {
            "f1_mm": float(refined_design[0]),
            "f2_mm": float(refined_design[1]),
            "spacing_mm": float(refined_design[2]),
            "engine_metrics": after_metrics,
            "refinement": refinement_info,
        },
        "seed": args.seed,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
