"""Budgeted numerical needle insertion using the same mixed-coherence TMM as OptoGPT."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from app.schemas.models import Layer
from app.services.design_service import objective_arrays, residual_arrays
from app.services.evaluation_service import evaluate_candidate
from app.services.refinement_service import (
    CachedStack, ranking, refine_one, refinement_grid, refinement_report, thickness_bounds,
)


PROBE_NM = 0.01
MAX_BRANCHES = 3
SCORE_EPSILON = 1e-8


@dataclass(frozen=True)
class InsertionSite:
    index: int  # Zero-based layer for a split, number of preceding layers for a boundary.
    left_nm: float | None = None

    def insert(self, layers, material, thickness):
        needle = Layer(material=material, thickness_nm=thickness)
        if self.left_nm is None:
            return [*layers[:self.index], needle, *layers[self.index:]]
        host = layers[self.index]
        left = host.model_copy(update={"thickness_nm": self.left_nm})
        right = host.model_copy(update={"thickness_nm": host.thickness_nm - self.left_nm})
        return [*layers[:self.index], left, needle, right, *layers[self.index + 1:]]

    def materials(self, layers, allowed):
        if self.left_nm is None:
            neighbors = layers[max(0, self.index - 1):self.index + 1]
        else:
            neighbors = [layers[self.index]]
        return [name for name in allowed if all(name != layer.material for layer in neighbors)]


def insertion_sites(layers, constraints, layer_cap):
    # Preserve the old absolute indices. Splits and insertions can occur only
    # after the last position with a user rule.
    protected = max((rule.index for rule in constraints.layers), default=0)
    low = constraints.min_thickness_nm
    if len(layers) + 1 <= layer_cap:
        yield from (InsertionSite(i) for i in range(protected, len(layers) + 1))
    if len(layers) + 2 <= layer_cap:
        for i in range(protected, len(layers)):
            layer = layers[i]
            if layer.coherent and layer.thickness_nm >= 2 * low:
                # Include the midpoint even for a host exactly twice the floor.
                for fraction in (.5, .25, .75):
                    left = layer.thickness_nm * fraction
                    if left >= low and layer.thickness_nm - left >= low:
                        yield InsertionSite(i, left)


def squared_violation(physical, objective, loss):
    _, violation = residual_arrays([physical['R'], physical['T']], objective)
    square = np.square(violation * np.sqrt(objective['weights']))
    if loss == 'huber':
        scale = .02
        square = np.where(square <= scale**2, square, 2 * scale * np.sqrt(square) - scale**2)
    return float(square.sum() / objective['weights'].sum())


def significant_improvement(proposal, reference):
    new_violation, new_mae, _ = ranking(proposal)
    old_violation, old_mae, _ = ranking(reference)
    return (new_violation < old_violation - SCORE_EPSILON or
            (new_violation <= old_violation and new_mae < old_mae - SCORE_EPSILON))


class StopNeedleSearch(Exception):
    pass


def refine_with_needles(candidate, target, requirements, constraints, settings, deadline,
                        cancelled=lambda: False, progress=lambda *_: None, *,
                        simulate_stack=None, max_total_thickness_nm=None, optimization_grid=None):
    """Expand a seed on the coarse grid, accepting only dense-grid improvements."""
    started = time.monotonic()
    coarse_grid = (refinement_grid(target, requirements, settings.optimization_step_nm)
                   if optimization_grid is None else optimization_grid)
    fine_grid = np.asarray(candidate.simulation.wavelengths_nm)
    objective = objective_arrays(target, requirements, coarse_grid)
    budget = settings.needle_max_evaluations
    evaluations = 0
    events = []
    best = candidate
    caches = {id(coarse_grid): {}, id(fine_grid): {}}
    stop = 'round_limit'

    def checkpoint():
        if cancelled():
            raise StopNeedleSearch('cancelled')
        if time.monotonic() >= deadline:
            raise StopNeedleSearch('time_limit')
        if evaluations >= budget:
            raise StopNeedleSearch('evaluation_limit')

    def simulate(stack, thicknesses):
        nonlocal evaluations
        checkpoint()
        evaluations += 1
        progress(evaluations / budget, f"TMM 求值 {evaluations}/{budget}")
        return (simulate_stack or CachedStack.simulate)(stack, thicknesses)

    def physical(layers, grid):
        checkpoint()
        stack = CachedStack(layers, grid, caches[id(grid)])
        return simulate(stack, [layer.thickness_nm for layer in layers])

    def measure(layers):
        result = evaluate_candidate(candidate.tokens, target, requirements=requirements,
            layers=layers, grid=fine_grid, physical=physical(layers, fine_grid))
        result.sources = candidate.sources
        return result

    try:
        for round_index in range(settings.needle_rounds):
            checkpoint()
            if best.pass_rate == 1 and best.max_violation <= SCORE_EPSILON:
                stop = 'target_met'
                break
            if (max_total_thickness_nm is not None and
                    best.total_thickness_nm + constraints.min_thickness_nm > max_total_thickness_nm):
                stop = 'no_feasible_sites'
                break
            sites = [(site, site.materials(best.layers, settings.needle_materials))
                     for site in insertion_sites(best.layers, constraints, settings.needle_max_layers)]
            sites = [(site, names) for site, names in sites if names]
            if not sites:
                stop = 'no_feasible_sites'
                break
            # Keep at least two thirds of the remaining evaluations for finite
            # trials, local optimization, and dense-grid checks.
            round_end = budget * (round_index + 1) // settings.needle_rounds
            probe_limit = max(1, (round_end - evaluations - 2) // 3)
            site_limit = min(len(sites), probe_limit)
            sampled = np.linspace(0, len(sites) - 1, site_limit, dtype=int)
            base = squared_violation(physical(best.layers, coarse_grid), objective, settings.loss)
            proposals = []
            probes = [(site, material) for site, names in (sites[i] for i in sampled)
                      for material in names]
            # Subsample uniformly if there are more material/site pairs than
            # the probe budget can afford.
            if len(probes) > probe_limit:
                probes = [probes[i] for i in np.linspace(0, len(probes) - 1, probe_limit, dtype=int)]
            for site, material in probes:
                probe = site.insert(best.layers, material, PROBE_NM)
                merit = squared_violation(physical(probe, coarse_grid), objective, settings.loss)
                slope = (merit - base) / PROBE_NM
                if slope < 0:
                    proposals.append((slope, site, material))
            proposals.sort(key=lambda trial: trial[0])
            # Try one material per site before spending the budget on alternatives.
            choices = {}
            for slope, site, material in proposals:
                choices.setdefault(site, (slope, material))
            branches = list(choices.items())[:MAX_BRANCHES]
            if not branches:
                stop = 'no_descent'
                break
            parent = best
            winning_event = None
            try:
                for index, (site, (slope, material)) in enumerate(branches):
                    # Leave room for a finite trial, numerical Jacobian, and dense check.
                    remaining = round_end - evaluations
                    if remaining < 2:
                        break
                    thickness = constraints.min_thickness_nm
                    trial = measure(site.insert(parent.layers, material, thickness))
                    event = {"material": material, "index": site.index, "split_nm": site.left_nm,
                             "probe_slope": slope, "trial_thickness_nm": thickness,
                             "before_layers": parent.layer_count, "after_layers": trial.layer_count}
                    if significant_improvement(trial, best):
                        best, winning_event = trial, event
                    share = (round_end - evaluations) // (len(branches) - index)
                    low, high = thickness_bounds(trial.layers, constraints)
                    if share < np.count_nonzero(high > low) + 2:
                        continue
                    local = settings.model_copy(update={"starts": 1, "max_evaluations": min(
                        settings.max_evaluations, share - 1)})
                    refined = refine_one(trial, target, requirements, constraints, local, 0,
                        deadline, cancelled, lambda *_: None, simulate=simulate,
                        max_total_thickness_nm=max_total_thickness_nm, optimization_grid=optimization_grid)
                    if significant_improvement(refined, best):
                        best, winning_event = refined, event
            finally:
                if winning_event is not None:
                    events.append({**winning_event, "requirement_score": best.requirement_score})
            if evaluations >= budget:
                stop = 'evaluation_limit'
                break
            if best is parent:
                stop = 'no_verified_improvement'
                break
    except StopNeedleSearch as error:
        stop = str(error)
    except (ValueError, ArithmeticError) as error:
        stop = 'numerical_error'
        events_error = str(error)
    if cancelled():
        stop = 'cancelled'

    report = dict(candidate.refinement or refinement_report(candidate, settings))
    reports = {
        'target_met': '已满足复核网格上的要求',
        'no_feasible_sites': '层数、逐层约束或材料限制下无可行插入位置',
        'no_descent': '采样位置未找到下降方向',
        'no_verified_improvement': '插层试算后未在复核网格上改善',
        'round_limit': '达到插层轮数上限',
        'evaluation_limit': '达到针式 TMM 求值预算',
        'time_limit': '达到精修总时限',
        'cancelled': '针式精修已取消',
        'numerical_error': '插层试算数值异常',
    }
    needle = {"accepted": bool(events), "status": stop, "message": reports[stop],
              "evaluations": evaluations, "elapsed_s": time.monotonic() - started,
              "rounds": events, "baseline_layers": candidate.layer_count,
              "baseline_structure": [layer.model_dump() for layer in candidate.layers],
              "baseline_requirement_score": candidate.requirement_score,
              "baseline_weighted_mae": candidate.weighted_mae,
              "baseline_max_violation": candidate.max_violation}
    if stop == 'numerical_error':
        needle['error'] = events_error
    report['needle'] = needle
    if events:
        report.update(accepted=True, status="needle_improved",
                      message="针式插层已通过同网格复核")
    return best.model_copy(update={"refinement": report})
