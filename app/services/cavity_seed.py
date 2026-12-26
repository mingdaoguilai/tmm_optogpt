"""One-layer resonance alignment for a confirmed narrow transmission target."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks, peak_widths

from app.schemas.models import DesignRequirements, Layer, ManufacturingConstraints, TargetSpectrum
from app.services.design_service import objective_arrays
from app.services.material_service import material_service
from app.services.refinement_service import thickness_bounds


SpectrumEvaluator = Callable[[List[Layer], np.ndarray], Mapping[str, np.ndarray]]


@dataclass
class CavitySeedResult:
    layers: list[Layer]
    status: str
    evaluations: int = 0
    cavity_index: int | None = None
    target_peak_nm: float | None = None
    prior_peak_nm: float | None = None
    aligned_peak_nm: float | None = None


def _peak_position(wavelengths: np.ndarray, values: np.ndarray, index: int) -> float:
    """Interpolate a sampled maximum with three points, including nonuniform knots."""
    x = wavelengths[index - 1:index + 2] - wavelengths[index]
    y = values[index - 1:index + 2] - values[index]
    left_slope, right_slope = y[0] / x[0], y[2] / x[2]
    curvature = (right_slope - left_slope) / (x[2] - x[0])
    if curvature >= 0:
        return float(wavelengths[index])
    offset = -(left_slope - curvature * x[0]) / (2 * curvature)
    return float(wavelengths[index] + np.clip(offset, x[0], x[2]))


def _target_peak(target: TargetSpectrum, requirements: DesignRequirements) -> tuple[float, float] | None:
    wavelengths = np.asarray(target.wavelengths_nm)
    transmit = np.asarray(target.transmittance)
    objective = objective_arrays(target, requirements, wavelengths)
    active = ((objective['weights'][1] > 0) & (objective['kinds'][1] == 0)
              & (400 <= wavelengths) & (wavelengths <= 1100))
    peaks, properties = find_peaks(transmit, prominence=.10)
    _, _, left, right = peak_widths(transmit, peaks, prominence_data=(
        properties['prominences'], properties['left_bases'], properties['right_bases']))
    locations = np.arange(wavelengths.size)
    widths = np.interp(right, locations, wavelengths) - np.interp(left, locations, wavelengths)
    narrow = [(int(peak), float(width)) for peak, width, start, end in zip(peaks, widths, left, right)
              if 0 < width <= 20
              and active[int(np.floor(start)):int(np.ceil(end)) + 1].all()]
    if len(narrow) != 1:
        return None
    peak, width = narrow[0]
    return _peak_position(wavelengths, transmit, peak), width


def _symmetric_cavity(layers: Sequence[Layer]) -> int | None:
    """Infer only an evident central defect between two alternating mirrors."""
    middle = len(layers) // 2
    if len(layers) < 9 or len(layers) % 2 == 0:
        return None
    left = [layer.material for layer in layers[:middle]]
    right = [layer.material for layer in layers[middle + 1:]]
    if (left != right[::-1] or left[0] == left[1]
            or any(material != left[index % 2] for index, material in enumerate(left))):
        return None
    same_material = [layer.thickness_nm for index, layer in enumerate(layers)
                     if index != middle and layer.material == layers[middle].material]
    if same_material and layers[middle].thickness_nm >= 1.4 * np.median(same_material):
        return middle
    return None


def _nearest_peak(wavelengths: np.ndarray, transmit: np.ndarray, target_nm: float) -> float | None:
    peaks, _ = find_peaks(transmit, prominence=.002)
    if peaks.size == 0:
        return None
    nearest = peaks[np.argmin(np.abs(wavelengths[peaks] - target_nm))]
    return _peak_position(wavelengths, transmit, int(nearest))


def align_cavity_seed(
    layers: Sequence[Layer],
    target: TargetSpectrum,
    requirements: DesignRequirements,
    constraints: ManufacturingConstraints,
    thickness_limit_nm: float,
    evaluate: SpectrumEvaluator,
    *,
    cavity_index: int | None = None,
    max_evaluations: int = 64,
) -> CavitySeedResult:
    """Try a phase-aligned thickness without changing the materials or layer order.

    The evaluator uses the long-stack geometry (normal incidence) and counts one
    TMM solve per call, for either a scalar target wavelength or a local spectrum.
    The caller controls the shared budget, deadline, and cancellation in it.
    """
    result = CavitySeedResult(list(layers), 'target_unconfirmed')
    peak = _target_peak(target, requirements)
    if peak is None:
        return result
    target_nm, width = peak
    result.target_peak_nm = target_nm
    if cavity_index is None:
        cavity_index = _symmetric_cavity(layers)
    result.cavity_index = cavity_index
    if cavity_index is None or not 0 <= cavity_index < len(layers) or not all(layer.coherent for layer in layers):
        result.status = 'cavity_unconfirmed'
        return result

    result.status = 'outside_constraints'
    try:
        lower, upper = thickness_bounds(layers, constraints)
    except ValueError:
        return result
    total = sum(layer.thickness_nm for layer in layers)
    if total > thickness_limit_nm:
        return result
    cavity = layers[cavity_index]
    original_nm = cavity.thickness_nm
    if lower[cavity_index] == upper[cavity_index]:
        result.status = 'cavity_locked'
        return result
    if max_evaluations < 12:
        result.status = 'insufficient_budget'
        return result

    target_grid = np.array([target_nm])
    refractive_index = material_service.refractive_index(cavity.material, target_grid)[0]
    if not np.isfinite(refractive_index) or refractive_index.real <= 0:
        result.status = 'cavity_unconfirmed'
        return result
    # At fixed wavelength, advancing the round-trip phase by 2π repeats
    # a resonance. Search the single period nearest the input cavity.
    half_period_nm = target_nm / (4 * refractive_index.real)
    lo = max(float(lower[cavity_index]), original_nm - half_period_nm)
    hi = min(float(upper[cavity_index]), original_nm + half_period_nm,
             thickness_limit_nm - (total - original_nm))
    if hi - lo <= 1e-6:
        return result

    def trial(thickness_nm: float, wavelengths: np.ndarray) -> np.ndarray:
        candidate_layers = list(layers)
        candidate_layers[cavity_index] = cavity.model_copy(update={'thickness_nm': float(thickness_nm)})
        result.evaluations += 1
        transmit = np.asarray(evaluate(candidate_layers, wavelengths)['T'], dtype=float)
        if transmit.shape != wavelengths.shape or not np.isfinite(transmit).all():
            raise ValueError('Cavity evaluator returned an invalid transmittance array')
        return transmit

    probe_count = min(17, max_evaluations - 8)
    probes = np.unique(np.r_[np.linspace(lo, hi, probe_count), original_nm])
    scores = np.array([trial(probe, target_grid)[0] for probe in probes])
    best = int(np.argmax(scores))
    selected = float(probes[best])
    neighbor_range = (probes[max(0, best - 1)], probes[min(len(probes) - 1, best + 1)])
    optimized = minimize_scalar(lambda d: -float(trial(d, target_grid)[0]),
                                bounds=neighbor_range, method='bounded',
                                options={'xatol': 1e-5, 'maxiter': max_evaluations - result.evaluations - 2})
    if -optimized.fun > scores[best]:
        selected = float(optimized.x)

    span = max(16., 3 * width)
    start = max(400., target.wavelengths_nm[0], target_nm - span)
    end = min(1100., target.wavelengths_nm[-1], target_nm + span)
    step = max(.02, min(.25, width / 8))
    audit_grid = np.unique(np.r_[np.linspace(start, end, int(np.ceil((end - start) / step)) + 1), target_nm])
    prior = trial(original_nm, audit_grid)
    aligned = trial(selected, audit_grid)
    result.prior_peak_nm = _nearest_peak(audit_grid, prior, target_nm)
    result.aligned_peak_nm = _nearest_peak(audit_grid, aligned, target_nm)
    result.status = 'no_alignment'
    if result.aligned_peak_nm is None:
        return result
    initial_offset = abs(result.prior_peak_nm - target_nm) if result.prior_peak_nm is not None else np.inf
    offset = abs(result.aligned_peak_nm - target_nm)
    target_index = np.searchsorted(audit_grid, target_nm)
    if (offset <= max(.20, width / 2) and offset + .01 < initial_offset
            and aligned[target_index] > prior[target_index] + 1e-7):
        result.layers[cavity_index] = cavity.model_copy(update={'thickness_nm': selected})
        result.status = 'aligned'
    return result
