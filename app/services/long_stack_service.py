"""Experimental long-stack jobs with a shared search budget and native audits."""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from app.schemas.models import DesignRequirements, LongStackVersion, TargetSpectrum
from app.services.design_service import prepare_design
from app.services.evaluation_service import evaluate_candidate, parse_candidate, target_vector
from app.services.evolution_admission import compare_audits, select_audited_branch
from app.services.gradual_evolution_service import refine_with_gradual_evolution
from app.services.long_stack_tmm import search_spectrum
from app.services.material_service import material_service
from app.services.needle_service import refine_with_needles
from app.services.optogpt_service import optogpt_service
from app.services.refinement_service import (
    CachedStack, long_stack_search_grid, ranking, refine_one, refinement_grid, thickness_bounds,
)


class SearchStopped(Exception):
    pass


NEEDLE_STALLS = {'no_descent', 'no_verified_improvement', 'no_feasible_sites'}
NEEDLE_LOCAL_LIMITS = {'evaluation_limit', 'round_limit'}


def validate_long_stack(request):
    design, options = request.design, request.options
    dielectric = {item['id'] for item in material_service.list_materials()
                  if item['category'] == 'dielectric' and item['wavelength_min_nm'] <= 400
                  and item['wavelength_max_nm'] >= 1100}
    if not set(options.needle_materials) <= dielectric:
        raise ValueError('插层材料必须是覆盖 400–1100 nm 的介质材料')
    if options.seed_source == 'current_stack':
        thickness_bounds(request.initial_layers, design.constraints)
        for name in {layer.material for layer in request.initial_layers}:
            material_service.refractive_index(name, [400., 1100.])


def audit_metrics(candidate):
    return {'mean_violation_pp': 100 * candidate.requirement_score,
            'max_violation_pp': 100 * candidate.max_violation,
            'bands': candidate.band_metrics, 'pass_rate': candidate.pass_rate,
            'layers': candidate.layer_count}


def run_long_stack(request, job_id, update, cancelled, *, budget_strategy='handoff'):
    """Run the shared-budget search. The legacy policy is available for paired benchmarks."""
    if budget_strategy not in ('handoff', 'legacy'):
        raise ValueError(f'Unknown long-stack budget strategy: {budget_strategy}')
    design, options = request.design, request.options
    target, constraints = design.target, design.constraints
    rules = design.requirements or DesignRequirements(weight_r=design.reflectance_weight,
                                                      weight_t=design.transmittance_weight)
    deadline = time.monotonic() + options.time_budget_s
    count = 0
    audits = {}
    versions = []
    search_summary = None
    needle_status = evolution_status = None
    stage = 'seed'
    phases = []

    def budget():
        return {'used': count, 'limit': options.max_evaluations, 'audits': len(audits)}

    @contextmanager
    def search_phase(name, allocation):
        nonlocal stage
        stage = name
        start, audit_start = count, len(audits)
        phase = {'stage': name, 'allocated': allocation, 'used': 0, 'audits': 0, 'stop': None}
        phases.append(phase)
        try:
            yield phase
        except SearchStopped as stopped:
            phase['stop'] = str(stopped)
            raise
        except Exception:
            phase['stop'] = phase['stop'] or 'failed'
            raise
        finally:
            phase.update(used=count - start, audits=len(audits) - audit_start)

    def budget_trace(status):
        reason, scope = None, None
        if status != 'running':
            if status != 'completed' or count >= options.max_evaluations:
                reason, scope = (status if status != 'completed' else 'evaluation_limit'), 'job'
            elif phases:
                reason, scope = phases[-1]['stop'], phases[-1]['stage']
        return {'strategy': budget_strategy, 'phases': [phase.copy() for phase in phases],
                'stop_reason': reason, 'stop_scope': scope,
                'unused': options.max_evaluations - count}

    def checkpoint():
        if cancelled():
            raise SearchStopped('cancelled')
        if time.monotonic() >= deadline:
            raise SearchStopped('time_limit')

    def interrupted():
        return cancelled() or time.monotonic() >= deadline

    def simulate(stack, thicknesses):
        nonlocal count
        checkpoint()
        if count >= options.max_evaluations:
            raise SearchStopped('evaluation_limit')
        count += 1
        if count == 1 or count % 10 == 0:
            update(stage=stage, progress=min(.98, .15 + .82 * count / options.max_evaluations), budget=budget())
        return search_spectrum(stack, thicknesses)

    def evaluate(layers, tokens, grid):
        optical = simulate(CachedStack(layers, grid), [layer.thickness_nm for layer in layers])
        return evaluate_candidate(tokens, target, requirements=rules, layers=layers, grid=grid, physical=optical)

    def audit(candidate):
        nonlocal stage
        checkpoint()
        key = tuple((layer.material, layer.thickness_nm, layer.coherent) for layer in candidate.layers)
        if key not in audits:
            thickness_bounds(candidate.layers, constraints)
            if candidate.layer_count > options.max_layers or candidate.total_thickness_nm > options.max_total_thickness_nm:
                raise ValueError('候选膜系超过层数或总厚度上限')
            previous_stage = stage
            stage = 'audit'
            update(stage=stage, message=f'原版 TMM 复核 {candidate.layer_count} 层候选', budget=budget())
            verified = evaluate_candidate(candidate.tokens, target, requirements=rules,
                                          layers=candidate.layers, grid=audit_grid)
            checkpoint()
            if not np.isfinite([verified.simulation.reflectance, verified.simulation.transmittance]).all():
                raise ValueError('原版 TMM 复核得到非有限光谱')
            verified.sources = list(candidate.sources)
            audits[key] = verified
            stage = previous_stage
        return audits[key]

    def publish(status='running'):
        visible = [*versions, version(best, 'best', 3, parent, status)] if best is not None else versions
        trace = budget_trace(status)
        update(budget=budget(), budget_trace=trace, result={
            'candidates': [entry.model_dump() for entry in visible],
            'target': target.model_dump(), 'model_target': design_snapshot['model_target'],
            'requirements': rules.model_dump(), 'constraints': constraints.model_dump(),
            'reference_layers': [layer.model_dump() for layer in reference_layers],
            'search_settings': request.model_dump(exclude={'design': {'target'}}),
            'search_summary': search_summary, 'budget_trace': trace})

    def version(candidate, origin, rank, parent=None, status=None):
        lineage = LongStackVersion(candidate_id=f'{job_id}:{origin}', seed_id=f'{job_id}:seed',
            parent_id=f'{job_id}:{parent}' if parent else None, source=options.seed_source,
            origin=origin, status=status, evaluations=count, evaluation_limit=options.max_evaluations, audits=len(audits),
            needle_status=needle_status, evolution_status=evolution_status)
        return candidate.model_copy(update={'rank': rank, 'refinement': None, 'long_stack': lineage})

    def protect(reference, proposed):
        return compare_audits(audit_metrics(reference), audit_metrics(proposed))['gains_quality']

    # The dense grid retains off-grid target knots and the exact requirements boundaries.
    audit_grid = refinement_grid(target, rules, .25)
    selection_grid = long_stack_search_grid(target, rules, 1)
    reference_layers = (request.initial_layers if options.seed_source == 'current_stack'
                        else design.reference_layers)
    design_snapshot = prepare_design(target, rules, reference_layers)
    settings = design.refinement.model_copy(update={'starts': 1, 'needle_rounds': 2,
        'needle_max_layers': options.max_layers, 'needle_materials': options.needle_materials,
        'optimization_step_nm': 2, 'verification_step_nm': 1})
    search_limits = {'max_total_thickness_nm': options.max_total_thickness_nm,
                     'optimization_grid': long_stack_search_grid(target, rules, 2)}
    status = 'completed'
    best = None
    parent = 'seed'

    def select_seed():
        nonlocal search_summary
        if options.seed_source == 'current_stack':
            update(stage=stage, message='复核正向膜系初值', budget=budget())
            seed = evaluate(request.initial_layers, [], selection_grid)
            seed.sources = ['正向膜系']
        else:
            update(stage='generation', message='生成 OptoGPT 种子', progress=.02, budget=budget())
            search = optogpt_service.generate_many(
                target_vector(TargetSpectrum(**design_snapshot['model_target'])),
                candidate_count=design.candidate_count, top_k=design.top_k, temperature=design.temperature,
                max_layers=design.max_layers, seed=design.seed, sample_count=design.sample_count,
                seed_count=design.seed_count, temperatures=design.temperatures, top_p=design.top_p,
                include_greedy=design.include_greedy, beam_width=design.beam_width,
                length_penalty=design.length_penalty, constraints=constraints, cancelled=interrupted,
                progress=lambda value, message: update(stage='generation', message=message, progress=.02 + .12 * value))
            proposals = []
            for tokens in search['structures']:
                checkpoint()
                layers = parse_candidate(tokens)
                if sum(layer.thickness_nm for layer in layers) <= options.max_total_thickness_nm:
                    proposals.append(evaluate(layers, tokens, selection_grid))
                if len(proposals) == options.max_evaluations // 5:
                    break
            checkpoint()
            if not proposals:
                raise ValueError('OptoGPT 未生成满足总厚度上限的种子')
            seed = min(proposals, key=ranking)
            seed.sources = search['provenance'].get(tuple(seed.tokens), [])
            search_summary = {**search['summary'], 'verified_count': len(proposals), 'retained_count': 1}
        return seed

    def run_needle(start, allocation, name, message):
        nonlocal best, needle_status
        with search_phase(name, allocation) as phase:
            update(stage=stage, message=message, budget=budget())
            needle = refine_with_needles(start, target, rules, constraints,
                settings.model_copy(update={'needle_max_evaluations': allocation, 'max_evaluations': allocation}),
                deadline, interrupted, simulate_stack=simulate, **search_limits)
            report = needle.refinement['needle']
            needle_status = phase['stop'] = report['status']
            checkpoint()
            if needle_status == 'numerical_error':
                raise ValueError(report['error'])
            verified = audit(needle)
            if protect(baseline, verified) and protect(best, verified):
                best = verified
        publish()
        return needle

    try:
        seed_budget = 1 if options.seed_source == 'current_stack' else options.max_evaluations // 5
        with search_phase('seed', seed_budget) as phase:
            checkpoint()
            seed = select_seed()
            best = baseline = audit(seed)
            phase['stop'] = 'seed_selected'
        versions.append(version(baseline, 'seed', 1))
        publish()
        checkpoint()
        fixed_budget = (options.max_evaluations - count) // 4
        with search_phase('fixed', fixed_budget) as phase:
            update(stage=stage, message='固定拓扑精修', budget=budget())
            fit_budget = fixed_budget - 1  # reserve the solver's final evaluation
            fit = seed
            phase['stop'] = 'insufficient_budget'
            if fit_budget > seed.layer_count:
                fit = refine_one(seed, target, rules, constraints,
                    settings.model_copy(update={'max_evaluations': fit_budget}), design.seed,
                    deadline, interrupted, lambda *_: None, simulate=simulate, **search_limits)
                report = fit.refinement
                solver_runs = report.get('solver_runs', [])
                solver_stop = solver_runs[-1]['message'] if solver_runs else None
                phase['stop'] = 'evaluation_limit' if solver_stop == 'evaluation_limit' else report['status']
            fixed = audit(fit)
        versions.append(version(fixed, 'fixed', 2, 'seed'))
        if protect(baseline, fixed):
            best, parent = fixed, 'fixed'
            needle_start = fit
        else:
            needle_start = seed
        publish()
        checkpoint()

        room = options.max_evaluations - count
        needle_budget = room // 2 if options.gradual_evolution else room
        needle = run_needle(needle_start, needle_budget, 'needle', '针式插层搜索')
        handoff = options.gradual_evolution and budget_strategy == 'handoff'
        while handoff and needle_status in NEEDLE_LOCAL_LIMITS and count < options.max_evaluations:
            checkpoint()
            previous_count = count
            needle = run_needle(needle, options.max_evaluations - count,
                                'needle_continuation', '使用剩余预算继续针式插层')
            if count == previous_count:
                break

        if (options.gradual_evolution and needle_status in NEEDLE_STALLS and
                (not handoff or count < options.max_evaluations)):
            def admit(reference, finalists):
                audited = {index: audit(finalist) for index, finalist in finalists.items()}
                eligible = {index: audit_metrics(finalist) for index, finalist in audited.items()
                            if protect(baseline, finalist) and protect(best, finalist)}
                winner, _ = select_audited_branch(audit_metrics(audit(reference)), eligible)
                return winner

            room = options.max_evaluations - count
            with search_phase('evolution', room) as phase:
                update(stage=stage, message='针式停滞，尝试渐进演化', budget=budget())
                checkpoint()
                evolved, trace = refine_with_gradual_evolution(needle, target, rules, constraints,
                    settings.model_copy(update={'needle_max_evaluations': room, 'max_evaluations': room}),
                    deadline, interrupted, select_final=admit, simulate_stack=simulate, **search_limits)
                evolution_status = phase['stop'] = trace['status']
                checkpoint()
                if trace['winner'] is not None:
                    best = audit(evolved)
        if handoff and count == options.max_evaluations:
            status = 'evaluation_limit'
    except SearchStopped as stopped:
        status = str(stopped)
    except Exception:
        if best is not None:
            publish('failed')
        else:
            update(budget=budget(), budget_trace=budget_trace('failed'))
        raise

    if best is not None:
        publish(status)
    else:
        update(budget=budget(), budget_trace=budget_trace(status))
    return status
