"""One bounded thickness-growth step followed by the existing needle search."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from app.schemas.models import Layer
from app.services import refinement_service
from app.services.design_service import objective_arrays
from app.services.evaluation_service import evaluate_candidate
from app.services.material_service import material_service
from app.services.needle_service import (
    insertion_sites, refine_with_needles, significant_improvement, squared_violation,
)


MAX_BRANCHES = 3
MAX_TEMPORARY_MEAN_INCREASE = .05


@dataclass
class GrowthTrial:
    kind: str
    index: int
    material: str
    added_nm: float
    layers: list[Layer]
    split_nm: float | None = None

    @property
    def location(self):
        return self.kind, self.index


def growth_trials(layers, constraints, settings, wavelength_nm):
    low, high = refinement_service.thickness_bounds(layers, constraints)
    increments = {}
    for name in set(settings.needle_materials) | {layer.material for layer in layers}:
        index = material_service.refractive_index(name, [wavelength_nm])[0]
        if index.real > 0 and abs(index.imag) < 1e-3:
            quarter = wavelength_nm / (4 * index.real)
            increments[name] = (quarter, 2 * quarter)
        else:
            increments[name] = (2 * constraints.min_thickness_nm, 4 * constraints.min_thickness_nm)

    for site in insertion_sites(layers, constraints, settings.needle_max_layers):
        for name in site.materials(layers, settings.needle_materials):
            thicknesses = {float(np.clip(value, constraints.min_thickness_nm, constraints.max_thickness_nm))
                           for value in increments[name]}
            for thickness in sorted(thicknesses):
                yield GrowthTrial('insert', site.index, name, thickness,
                                  site.insert(layers, name, thickness), site.left_nm)

    for index, layer in enumerate(layers):
        available = high[index] - layer.thickness_nm
        if not layer.coherent or low[index] == high[index] or available < .5 * constraints.min_thickness_nm:
            continue
        for thickness in sorted({min(value, float(available)) for value in increments[layer.material]}):
            grown = list(layers)
            grown[index] = layer.model_copy(update={'thickness_nm': min(
                layer.thickness_nm + thickness, float(high[index]))})
            yield GrowthTrial('thicken', index, layer.material, thickness, grown)


def select_branches(scored):
    """Keep distinct locations and represent both growth moves when available."""
    unique = {}
    for _, trial in sorted(scored, key=lambda item: item[0]):
        unique.setdefault(trial.location, trial)
    trials = list(unique.values())
    per_move = {}
    for trial in trials:
        per_move.setdefault(trial.kind, trial)
    selected = {trial.location: trial for trial in per_move.values()}
    for trial in trials:
        if len(selected) == MAX_BRANCHES:
            break
        selected.setdefault(trial.location, trial)
    return list(selected.values())


class EvolutionStopped(Exception):
    pass


def refine_with_gradual_evolution(candidate, target, requirements, constraints, settings, deadline,
                                 cancelled=lambda: False, *, select_final=None, simulate_stack=None,
                                 max_total_thickness_nm=None, optimization_grid=None):
    """Resume a stall, optionally selecting from the completed branch endpoints."""
    budget = settings.needle_max_evaluations
    evaluations = 0
    best = candidate
    winner = None
    branches = []
    finalists = {}
    screened = 0
    trial_count = 0
    status = 'no_feasible_growth'
    coarse = (refinement_service.refinement_grid(target, requirements, settings.optimization_step_nm)
              if optimization_grid is None else optimization_grid)
    fine = np.asarray(candidate.simulation.wavelengths_nm)
    objective = objective_arrays(target, requirements, coarse)
    active = coarse[np.any(objective['weights'] > 0, axis=0)]
    if not len(active):
        raise ValueError('Gradual evolution needs at least one active wavelength')
    wavelength = float(np.median(active))
    if candidate.layer_count > settings.needle_max_layers or not settings.needle_rounds:
        raise ValueError('Invalid layer cap or needle round count for gradual evolution')
    caches = {id(coarse): {}, id(fine): {}}

    def checkpoint():
        if cancelled():
            raise EvolutionStopped('cancelled')
        if time.monotonic() >= deadline:
            raise EvolutionStopped('time_limit')
        if evaluations >= budget:
            raise EvolutionStopped('evaluation_limit')

    def simulate(stack, thicknesses):
        nonlocal evaluations
        checkpoint()
        evaluations += 1
        return (simulate_stack or refinement_service.CachedStack.simulate)(stack, thicknesses)

    def measure(layers, grid):
        stack = refinement_service.CachedStack(layers, grid, caches[id(grid)])
        return simulate(stack, [layer.thickness_nm for layer in layers])

    def store_if_improved(proposal, branch, stage):
        nonlocal best, winner
        if significant_improvement(proposal, best):
            best = proposal
            winner = {'branch': branch, 'stage': stage}

    try:
        checkpoint()
        if candidate.max_violation == 0:
            status = 'target_met'
        else:
            trials = [trial for trial in growth_trials(candidate.layers, constraints, settings, wavelength)
                      if max_total_thickness_nm is None or
                      candidate.total_thickness_nm + trial.added_nm <= max_total_thickness_nm]
            trial_count = len(trials)
            if trial_count > budget // 5:
                sample = np.linspace(0, trial_count - 1, budget // 5, dtype=int)
                trials = [trials[index] for index in sample]
            scored = []
            for trial in trials:
                value = squared_violation(measure(trial.layers, coarse), objective, settings.loss)
                scored.append((value, trial))
                screened += 1
            selected = select_branches(scored)
            for branch, trial in enumerate(selected):
                checkpoint()
                branch_end = evaluations + (budget - evaluations) // (len(selected) - branch)
                start = evaluations
                grown = evaluate_candidate(candidate.tokens, target, requirements=requirements,
                    layers=trial.layers, grid=fine, physical=measure(trial.layers, fine))
                grown.sources = candidate.sources
                trace = {'move': trial.kind, 'index': trial.index, 'material': trial.material,
                         'added_nm': trial.added_nm, 'split_nm': trial.split_nm,
                         'layers': grown.layer_count, 'grown_mean': grown.requirement_score,
                         'grown_peak': grown.max_violation}
                branches.append(trace)
                try:
                    if grown.requirement_score > candidate.requirement_score + MAX_TEMPORARY_MEAN_INCREASE:
                        trace['stop'] = 'temporary_loss_limit'
                        continue
                    store_if_improved(grown, branch, 'growth')
                    share = branch_end - evaluations
                    fit_budget = min(settings.max_evaluations, share // 3)
                    fitted = grown
                    if fit_budget >= grown.layer_count + 1:
                        fit_settings = settings.model_copy(update={'starts': 1, 'max_evaluations': fit_budget})
                        fitted = refinement_service.refine_one(grown, target, requirements, constraints,
                            fit_settings, 0, deadline, cancelled, lambda *_: None, simulate=simulate,
                            max_total_thickness_nm=max_total_thickness_nm, optimization_grid=optimization_grid)
                        trace['fit_status'] = fitted.refinement['status']
                        trace['fit_solver_runs'] = fitted.refinement['solver_runs']
                    store_if_improved(fitted, branch, 'thickness_refinement')
                    trace['refined_mean'] = fitted.requirement_score
                    trace['refined_peak'] = fitted.max_violation
                    needle_budget = branch_end - evaluations
                    resumed = fitted
                    if needle_budget > 0:
                        resume_settings = settings.model_copy(update={'needle_max_evaluations': needle_budget})
                        bounded = {} if all(value is None for value in (
                            max_total_thickness_nm, simulate_stack, optimization_grid)) else {
                            'simulate_stack': simulate_stack, 'max_total_thickness_nm': max_total_thickness_nm,
                            'optimization_grid': optimization_grid}
                        resumed = refine_with_needles(fitted, target, requirements, constraints,
                                                      resume_settings, deadline, cancelled, **bounded)
                        needle = resumed.refinement['needle']
                        evaluations += needle['evaluations']
                        trace.update(stop=needle['status'], needle_evaluations=needle['evaluations'],
                                     needle_insertions=needle['rounds'], final_mean=resumed.requirement_score,
                                     final_peak=resumed.max_violation, final_layers=resumed.layer_count)
                        if needle['status'] == 'numerical_error':
                            raise ValueError(needle['error'])
                        store_if_improved(resumed, branch, 'needle_restart')
                    trace['final_structure'] = [layer.model_dump() for layer in resumed.layers]
                    if select_final is not None:
                        finalists[branch] = resumed
                finally:
                    trace['evaluations'] = evaluations - start
            if selected:
                status = 'improved' if winner is not None else 'rolled_back'
            if cancelled() or time.monotonic() >= deadline:
                status = 'cancelled' if cancelled() else 'time_limit'
    except EvolutionStopped as stopped:
        status = str(stopped)

    search_winner = winner
    if select_final is not None and status in ('improved', 'rolled_back'):
        branch = select_final(candidate, finalists)
        if branch is None:
            best, winner, status = candidate, None, 'rolled_back'
        else:
            best, winner, status = finalists[branch], {'branch': branch, 'stage': 'audited_endpoint'}, 'improved'

    return best, {'status': status, 'evaluations': evaluations, 'wave_nm': wavelength,
                  'eligible_trials': trial_count, 'screened_trials': screened,
                  'branches': branches, 'winner': winner, 'search_winner': search_winner}
