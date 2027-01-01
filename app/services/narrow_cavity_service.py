"""Budgeted dispersive Bragg-mirror and defect-cavity seed search."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from app.schemas.models import Layer, ManufacturingConstraints
from app.services.cavity_seed import SpectrumEvaluator
from app.services.material_service import material_service
from app.services.narrow_peak_service import NarrowPeak, PeakFit


@dataclass
class NarrowCavityResult:
    layers: list[Layer] = field(default_factory=list)
    status: str = 'no_feasible_design'
    evaluations: int = 0
    cavity_index: int | None = None
    peak_score: float | None = None


@dataclass(frozen=True)
class MirrorPlan:
    cavity_material: str
    spacer_material: str
    left_pairs: int
    right_pairs: int

    @property
    def cavity_index(self) -> int:
        return 2 * self.left_pairs


def _mirror_plans(peak: NarrowPeak, indices: dict[str, float], max_layers: int) -> list[MirrorPlan]:
    total_pairs = (max_layers - 1) // 2
    plans = []
    for first, second in combinations(indices, 2):
        high, low = sorted((first, second), key=indices.get, reverse=True)
        contrast = indices[high] / indices[low]
        if contrast <= 1.05:
            continue
        # The ideal mirror transmission scales as (nL/nH)^(2N). Use
        # the target width to order the trials, then measure their actual shape.
        estimate = np.log(2 * peak.wavelength_nm / (np.pi * peak.width_nm)) / (2 * np.log(contrast))
        estimate = np.clip(estimate, 1, total_pairs / 2)
        for count in range(2, total_pairs + 1):
            for left in {count // 2, (count + 1) // 2}:
                for orientation, (cavity, spacer) in enumerate(((high, low), (low, high))):
                    right = count - left
                    priority = (abs(count - 2 * estimate), abs(left - right), orientation, -contrast, left)
                    plans.append((priority, MirrorPlan(cavity, spacer, left, right)))
    return [plan for _, plan in sorted(plans, key=lambda entry: entry[0])]


def _build_stack(plan, indices_at_center, peak_nm, shift, constraints, thickness_limit_nm):
    cavity, spacer = plan.cavity_material, plan.spacer_material
    left_nm, right_nm = peak_nm + shift[0], peak_nm + shift[1]
    left_index, right_index, target_index = indices_at_center(left_nm), indices_at_center(right_nm), indices_at_center(peak_nm)
    quarter_left = [(name, left_nm / (4 * left_index[name])) for name in (cavity, spacer)]
    quarter_right = [(name, right_nm / (4 * right_index[name])) for name in (spacer, cavity)]
    half_wave = peak_nm / (2 * target_index[cavity])
    layout = quarter_left * plan.left_pairs + [(cavity, half_wave)] + quarter_right * plan.right_pairs
    by_index = {rule.index - 1: rule for rule in constraints.layers}
    if any(index >= len(layout) for index in by_index):
        return None
    bounds, thicknesses = [], []
    for index, (material, nominal) in enumerate(layout):
        lo, hi = constraints.min_thickness_nm, constraints.max_thickness_nm
        rule = by_index.get(index)
        if rule is not None:
            if rule.material is not None and rule.material != material:
                return None
            lo = max(lo, rule.min_nm or lo)
            hi = min(hi, rule.max_nm or hi)
            if rule.thickness_nm is not None:
                lo = hi = rule.thickness_nm
        bounds.append((lo, hi))
        thicknesses.append(float(np.clip(nominal, lo, hi)))

    # A smaller allowed cavity may still fit; do not trim either mirror to
    # squeeze an otherwise infeasible plan under the total-thickness cap.
    middle = plan.cavity_index
    other_thickness = sum(thicknesses[:middle] + thicknesses[middle + 1:])
    lo, hi = bounds[middle]
    hi = min(hi, thickness_limit_nm - other_thickness)
    if sum(thicknesses[:middle] + [hi] + thicknesses[middle + 1:]) > thickness_limit_nm:
        hi -= len(thicknesses) * np.spacing(thickness_limit_nm)
    if hi < lo:
        return None
    thicknesses[middle] = min(thicknesses[middle], hi)
    layers = [Layer(material=definition[0], thickness_nm=thickness)
              for definition, thickness in zip(layout, thicknesses)]
    return layers, (lo, hi), half_wave


def search_narrow_cavity(
    peak: NarrowPeak,
    materials: Sequence[str],
    constraints: ManufacturingConstraints,
    max_layers: int,
    thickness_limit_nm: float,
    evaluate: SpectrumEvaluator,
    *,
    max_evaluations: int = 96,
) -> NarrowCavityResult:
    """Screen a finite family of dispersive cavity stacks on the scored peak grid.

    The evaluator is called once per spectrum and owns cancellation, time limits,
    and global TMM accounting. Every trial contributes to ``evaluations``.
    """
    result = NarrowCavityResult()
    if max_evaluations <= 0:
        result.status = 'insufficient_budget'
        return result
    if max_layers < 5 or not np.isfinite(thickness_limit_nm) or thickness_limit_nm <= 0:
        return result
    peak_nm = peak.wavelength_nm
    indices = {}
    for name in dict.fromkeys(materials):
        try:
            samples = material_service.refractive_index(name, [400., peak_nm, 1100.])
        except ValueError:
            continue
        if np.isfinite(samples).all() and (samples.real > 0).all():
            indices[name] = float(samples[1].real)
    plans = _mirror_plans(peak, indices, min(max_layers, 50))
    if not plans:
        return result

    dispersion = {peak_nm: indices}

    def indices_at(wavelength):
        if wavelength not in dispersion:
            dispersion[wavelength] = {name: float(material_service.refractive_index(name, [wavelength])[0].real)
                                      for name in indices}
        return dispersion[wavelength]

    def trial(layers, grid):
        result.evaluations += 1
        spectrum = evaluate(layers, grid)
        transmit = np.asarray(spectrum['T'], dtype=float)
        if transmit.shape != grid.shape or not np.isfinite(transmit).all():
            raise ValueError('Cavity evaluator returned an invalid transmittance array')
        if np.min(transmit) < -1e-7 or np.max(transmit) > 1 + 1e-7:
            raise ValueError('Cavity evaluator returned nonphysical transmittance')
        return transmit

    best_fit = None
    target_grid = np.array([peak_nm])
    peak_grid = peak.grid(np.array([peak.left_nm, peak.right_nm]))

    def measure(plan: MirrorPlan, layers: list[Layer]) -> PeakFit:
        nonlocal best_fit
        fit = peak.measure(peak_grid, trial(layers, peak_grid))
        if (fit.usable or fit.repairable) and (best_fit is None
                or (not fit.usable, fit.score) < (not best_fit.usable, best_fit.score)):
            best_fit = fit
            result.layers = layers
            result.status = 'candidate' if fit.usable else 'repairable'
            result.cavity_index = plan.cavity_index
            result.peak_score = fit.score
        return fit

    primary = []
    primary_budget = max(1, max_evaluations - min(40, max_evaluations // 2))
    for plan in plans:
        candidate = _build_stack(plan, indices_at, peak_nm, (0., 0.), constraints, thickness_limit_nm)
        if candidate is None:
            continue
        fit = measure(plan, candidate[0])
        primary.append((fit, plan))
        if result.evaluations == primary_budget:
            break

    # Move the mirror centers slightly together or apart while retaining
    # a single defect layer. Restore its resonance on the target wavelength
    # using bounded one-dimensional TMM probes before checking peak shape.
    shift_nm = min(.023 * peak_nm, peak_nm - 400., 1100. - peak_nm)
    offsets = [(-shift_nm, -shift_nm), (shift_nm, shift_nm), (-shift_nm, shift_nm), (shift_nm, -shift_nm)]
    primary.sort(key=lambda entry: (not entry[0].usable, not entry[0].repairable, entry[0].score))
    refine_plans = [plan for _, plan in primary[:3]] or plans
    for left_shift, right_shift in offsets:
        for plan in refine_plans:
            remaining = max_evaluations - result.evaluations
            if remaining <= 0:
                break
            candidate = _build_stack(plan, indices_at, peak_nm, (left_shift, right_shift), constraints, thickness_limit_nm)
            if candidate is None:
                continue
            layers, (lo, hi), half_wave = candidate
            middle = plan.cavity_index
            cavity = layers[middle]
            nominal = cavity.thickness_nm
            lo, hi = max(lo, nominal - .20 * half_wave), min(hi, nominal + .20 * half_wave)
            if hi - lo > 1e-4 and remaining >= 7:
                def with_thickness(thickness):
                    return [*layers[:middle], cavity.model_copy(update={'thickness_nm': float(thickness)}),
                            *layers[middle + 1:]]

                def merit(thickness):
                    return -float(trial(with_thickness(thickness), target_grid)[0])

                initial = merit(nominal)
                optimized = minimize_scalar(merit, bounds=(lo, hi), method='bounded',
                                            options={'maxiter': min(10, remaining - 2), 'xatol': .002})
                if optimized.fun < initial:
                    layers = with_thickness(optimized.x)
            measure(plan, layers)
    if not result.layers and result.evaluations:
        result.status = 'no_usable_peak'
    return result
