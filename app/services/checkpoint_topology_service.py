"""Explore distinct discrete insertions from one independently audited checkpoint."""
from __future__ import annotations

import time

import numpy as np

from app.services.design_service import objective_arrays
from app.services.evaluation_service import evaluate_candidate
from app.services.gradual_evolution_service import growth_trials
from app.services.needle_service import SCORE_EPSILON, squared_violation
from app.services.refinement_service import CachedStack, refine_one, refinement_grid, thickness_bounds


MAX_BRANCHES = 4
MAX_SCREENING = 64
MAX_SOLVER_EVALUATIONS = 240


class CheckpointSearchStopped(Exception):
    pass


def refine_with_checkpoint_topology(candidate, target, requirements, constraints, settings, deadline,
                                    cancelled=lambda: False, *, select_final, simulate_stack=None,
                                    max_total_thickness_nm=None, optimization_grid=None,
                                    selection_grid=None, objective_weighting=None):
    """Compare equally funded thickness fits without advancing from the checkpoint.

    The caller's ``select_final`` independently audits the completed endpoints
    and returns the admitted branch index, or ``None`` to preserve the checkpoint.
    """
    budget = settings.needle_max_evaluations
    trace = {'status': 'no_feasible_topology', 'evaluations': 0, 'eligible_trials': 0,
             'screened_trials': 0, 'solver_evaluations_per_branch': 0, 'branches': [], 'winner': None}
    coarse = (refinement_grid(target, requirements, settings.optimization_step_nm)
              if optimization_grid is None else optimization_grid)
    fine = (np.asarray(candidate.simulation.wavelengths_nm) if selection_grid is None else selection_grid)
    objective = objective_arrays(target, requirements, coarse)
    if objective_weighting is not None:
        objective['weights'][1] *= objective_weighting(coarse)
    active = coarse[np.any(objective['weights'] > 0, axis=0)]
    if not len(active):
        raise ValueError('Checkpoint topology search needs at least one active wavelength')
    caches = {id(coarse): {}, id(fine): {}}

    def checkpoint():
        if cancelled():
            raise CheckpointSearchStopped('cancelled')
        if time.monotonic() >= deadline:
            raise CheckpointSearchStopped('time_limit')

    def simulate(stack, thicknesses):
        checkpoint()
        if trace['evaluations'] >= budget:
            raise CheckpointSearchStopped('evaluation_limit')
        trace['evaluations'] += 1
        return (simulate_stack or CachedStack.simulate)(stack, thicknesses)

    def measure(layers, grid):
        checkpoint()
        stack = CachedStack(layers, grid, caches[id(grid)])
        return simulate(stack, [layer.thickness_nm for layer in layers])

    try:
        checkpoint()
        if candidate.pass_rate == 1 and candidate.max_violation <= SCORE_EPSILON:
            trace['status'] = 'target_met'
            return candidate, trace
        if len(candidate.layers) >= settings.needle_max_layers:
            return candidate, trace

        wavelength = float(np.median(active))
        trials = [trial for trial in growth_trials(candidate.layers, constraints, settings, wavelength)
                  if trial.kind == 'insert' and (max_total_thickness_nm is None or
                     candidate.total_thickness_nm + trial.added_nm <= max_total_thickness_nm)]
        trace['eligible_trials'] = len(trials)
        if not trials:
            return candidate, trace
        screening = min(len(trials), MAX_SCREENING, budget // 5)
        if screening <= 0:
            trace['status'] = 'insufficient_budget'
            return candidate, trace

        scored = []
        for index in np.linspace(0, len(trials) - 1, screening, dtype=int):
            trial = trials[index]
            score = squared_violation(measure(trial.layers, coarse), objective, settings.loss)
            topology = tuple((layer.material, layer.coherent) for layer in trial.layers)
            scored.append((score, topology, trial))
            trace['screened_trials'] += 1
        selected = {}
        for score, topology, trial in sorted(scored, key=lambda entry: entry[0]):
            if topology in selected:
                continue
            low, high = thickness_bounds(trial.layers, constraints)
            selected[topology] = (score, trial, int(np.count_nonzero(high > low)))
            if len(selected) == MAX_BRANCHES:
                break

        # Each branch pays for landing on its search grid and one final comparison
        # in refine_one, in addition to the same allowance for solver residuals.
        available = budget - trace['evaluations']
        while selected:
            solver_budget = min(settings.max_evaluations, MAX_SOLVER_EVALUATIONS, available // len(selected) - 2)
            if solver_budget >= max(free for _, _, free in selected.values()) + 1:
                break
            del selected[next(reversed(selected))]
        if not selected:
            trace['status'] = 'insufficient_budget'
            return candidate, trace
        trace['solver_evaluations_per_branch'] = solver_budget
        fit_settings = settings.model_copy(update={'starts': 1, 'max_evaluations': solver_budget})

        finalists = {}
        for branch, (topology, (score, trial, _)) in enumerate(selected.items()):
            checkpoint()
            start = trace['evaluations']
            record = {'branch': branch, 'index': trial.index, 'material': trial.material,
                      'split_nm': trial.split_nm, 'added_nm': trial.added_nm,
                      'topology': [material for material, _ in topology], 'screening_loss': score,
                      'allocated': solver_budget + 2, 'used': 0, 'status': 'running'}
            trace['branches'].append(record)
            try:
                raw = evaluate_candidate(candidate.tokens, target, requirements=requirements,
                    layers=trial.layers, grid=fine, physical=measure(trial.layers, fine))
                raw.sources = list(candidate.sources)
                fitted = refine_one(raw, target, requirements, constraints, fit_settings, 0, deadline,
                    cancelled, lambda *_: None, simulate=simulate, max_total_thickness_nm=max_total_thickness_nm,
                    optimization_grid=coarse, objective_weighting=objective_weighting)
                checkpoint()
                record.update(status=fitted.refinement['status'], mean_violation_pp=100 * fitted.requirement_score,
                              peak_violation_pp=100 * fitted.max_violation)
                if record['status'] != 'solver_error':
                    finalists[branch] = fitted
                else:
                    record['error'] = fitted.refinement['message']
            except CheckpointSearchStopped as stopped:
                record['status'] = str(stopped)
                raise
            finally:
                record['used'] = trace['evaluations'] - start

        checkpoint()
        admitted = select_final(candidate, finalists) if finalists else None
        checkpoint()
        if admitted is None:
            trace['status'] = 'rolled_back'
            return candidate, trace
        if admitted not in finalists:
            raise ValueError('Native admission selected an unknown topology branch')
        trace.update(status='improved', winner={'branch': admitted, 'stage': 'audited_endpoint'})
        return finalists[admitted], trace
    except CheckpointSearchStopped as stopped:
        trace['status'] = str(stopped)
        return candidate, trace
