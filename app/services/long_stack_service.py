"""Experimental long-stack jobs with a shared search budget and native audits."""
from __future__ import annotations

import time
from contextlib import contextmanager
from copy import deepcopy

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
PHYSICAL_CAVITY_SOURCE = '窄带物理腔种子'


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


def requested_narrow_peak(request, rules=None):
    if request.options.seed_source != 'optogpt':
        return None
    from app.services.narrow_peak_service import identify_narrow_peak

    design = request.design
    rules = rules or design.requirements or DesignRequirements(weight_r=design.reflectance_weight,
                                                                weight_t=design.transmittance_weight)
    return identify_narrow_peak(design.target, rules)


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
    narrow_details = None
    topology_trace = None
    model_proposals = []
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
        summary = search_summary
        if narrow_details is not None:
            diagnostics = deepcopy(narrow_details)
            diagnostics['best_peak'] = peak_fit(best).as_dict() if best is not None else None
            summary = {**(summary or {}), 'narrow_peak': diagnostics}
        if topology_trace is not None:
            summary = {**(summary or {}), 'checkpoint_multistart': topology_trace}
        update(budget=budget(), budget_trace=trace, result={
            'candidates': [entry.model_dump() for entry in visible],
            'target': target.model_dump(), 'model_target': design_snapshot['model_target'],
            'requirements': rules.model_dump(), 'constraints': constraints.model_dump(),
            'reference_layers': [layer.model_dump() for layer in reference_layers],
            'search_settings': request.model_dump(exclude={'design': {'target'}}),
            'search_summary': summary, 'budget_trace': trace})

    def version(candidate, origin, rank, parent=None, status=None):
        source = 'physical_cavity' if PHYSICAL_CAVITY_SOURCE in candidate.sources else options.seed_source
        lineage = LongStackVersion(candidate_id=f'{job_id}:{origin}', seed_id=f'{job_id}:seed',
            parent_id=f'{job_id}:{parent}' if parent else None, source=source,
            origin=origin, status=status, evaluations=count, evaluation_limit=options.max_evaluations, audits=len(audits),
            needle_status=needle_status, evolution_status=evolution_status)
        return candidate.model_copy(update={'rank': rank, 'refinement': None, 'long_stack': lineage})

    def protect(reference, proposed):
        return (compare_audits(audit_metrics(reference), audit_metrics(proposed))['gains_quality']
                and (peak is None or peak.protects(peak_fit(reference), peak_fit(proposed))))

    def admit(reference, finalists, *, checkpoint_audits=None):
        eligible = {}
        fully_compliant = {}
        for index, finalist in finalists.items():
            verified = audit(finalist)
            metrics = audit_metrics(verified)
            if checkpoint_audits is not None:
                checkpoint_audits[index] = metrics
            if (checkpoint_audits is not None and verified.max_violation == 0 and verified.pass_rate == 1
                    and (peak is None or peak.protects(peak_fit(reference), peak_fit(verified)))):
                fully_compliant[index] = verified.layer_count
            if protect(baseline, verified) and protect(best, verified):
                eligible[index] = metrics
        if fully_compliant:
            return min(fully_compliant, key=fully_compliant.get)
        winner, _ = select_audited_branch(audit_metrics(audit(reference)), eligible)
        return winner

    def peak_fit(candidate):
        simulation = candidate.simulation
        return peak.measure(np.asarray(simulation.wavelengths_nm), np.asarray(simulation.transmittance))

    def peak_ranking(candidate):
        fit = peak_fit(candidate)
        return not fit.usable, not fit.repairable, fit.score, ranking(candidate)

    # The dense grid retains off-grid target knots and the exact requirements boundaries.
    audit_grid = refinement_grid(target, rules, .25)
    selection_grid = long_stack_search_grid(target, rules, 1)
    optimization_grid = long_stack_search_grid(target, rules, 2)
    peak = requested_narrow_peak(request, rules)
    if peak is not None:
        audit_grid = peak.grid(audit_grid)
        selection_grid = peak.grid(selection_grid)
        optimization_grid = peak.grid(optimization_grid)
        narrow_details = {'target': {name: getattr(peak, name) for name in
                                     ('wavelength_nm', 'height', 'width_nm', 'left_nm', 'right_nm')},
                          'status': 'selecting', 'selected_source': None, 'selected_type': None,
                          'model_shortlist': [], 'model_fixed_trials': []}
    reference_layers = (request.initial_layers if options.seed_source == 'current_stack'
                        else design.reference_layers)
    design_snapshot = prepare_design(target, rules, reference_layers)
    settings = design.refinement.model_copy(update={'starts': 1, 'needle_rounds': 2,
        'needle_max_layers': options.max_layers, 'needle_materials': options.needle_materials,
        'optimization_step_nm': 2, 'verification_step_nm': 1})
    search_limits = {'max_total_thickness_nm': options.max_total_thickness_nm,
                     'optimization_grid': optimization_grid}
    fit_limits = search_limits if peak is None else {**search_limits, 'objective_weighting': peak.weighting}
    status = 'completed'
    best = None
    baseline = None
    raw_audit = None
    parent = 'seed'

    def select_seed():
        nonlocal search_summary
        if options.seed_source == 'current_stack':
            update(stage=stage, message='复核正向膜系初值', budget=budget())
            seed = evaluate(request.initial_layers, [], selection_grid)
            seed.sources = ['正向膜系']
        else:
            update(stage='generation', message='生成 OptoGPT 种子', progress=.02, budget=budget())
            try:
                search = optogpt_service.generate_many(
                    target_vector(TargetSpectrum(**design_snapshot['model_target'])),
                    candidate_count=design.candidate_count, top_k=design.top_k, temperature=design.temperature,
                    max_layers=design.max_layers, seed=design.seed, sample_count=design.sample_count,
                    seed_count=design.seed_count, temperatures=design.temperatures, top_p=design.top_p,
                    include_greedy=design.include_greedy, beam_width=design.beam_width,
                    length_penalty=design.length_penalty, constraints=constraints, cancelled=interrupted,
                    progress=lambda value, message: update(stage='generation', message=message, progress=.02 + .12 * value))
            except FileNotFoundError:
                if narrow_details is None:
                    raise
                checkpoint()
                narrow_details['model_status'] = 'checkpoint_unavailable'
                return None
            proposals = []
            for tokens in search['structures']:
                checkpoint()
                layers = parse_candidate(tokens)
                if sum(layer.thickness_nm for layer in layers) > options.max_total_thickness_nm:
                    continue
                if peak is not None:
                    try:
                        thickness_bounds(layers, constraints)
                    except ValueError:
                        continue
                candidate = evaluate(layers, tokens, selection_grid)
                if peak is not None:
                    candidate.sources = search['provenance'].get(tuple(tokens), [])
                proposals.append(candidate)
                if len(proposals) == options.max_evaluations // 5:
                    break
            checkpoint()
            search_summary = {**search['summary'], 'verified_count': len(proposals), 'retained_count': int(bool(proposals))}
            if not proposals and narrow_details is not None:
                narrow_details['model_status'] = 'no_eligible_candidates'
                return None
            if not proposals:
                raise ValueError('OptoGPT 未生成满足总厚度上限的种子')
            seed = min(proposals, key=ranking)
            seed.sources = search['provenance'].get(tuple(seed.tokens), [])
            if peak is not None:
                model_proposals.extend(proposals)
                narrow_details['model_status'] = 'screened'
        return seed

    def peak_diagnostic(candidate, measured, grid_name):
        return {'tokens': list(candidate.tokens), 'layers': [layer.model_dump() for layer in candidate.layers],
                'sources': list(candidate.sources), 'peak': measured.as_dict(), 'grid': grid_name,
                'metrics': audit_metrics(candidate)}

    def choose_narrow_model():
        measured = [(peak_fit(candidate), candidate) for candidate in model_proposals]
        narrow_details['model_peak_counts'] = {
            'usable': sum(fit.usable for fit, _ in measured),
            'repairable': sum(fit.repairable for fit, _ in measured),
        }
        shortlist = {}
        for fit, candidate in sorted(measured, key=lambda entry: (
                not entry[0].usable, entry[0].score, ranking(entry[1]))):
            if fit.usable or fit.repairable:
                topology = tuple(layer.material for layer in candidate.layers)
                shortlist.setdefault(topology, (fit, candidate))
                if len(shortlist) == 3:
                    break
        if not shortlist:
            return None, None

        allocation = (options.max_evaluations - count) // 6
        per_candidate = allocation // len(shortlist)
        endpoints = []
        with search_phase('narrow_seed_fit', allocation) as phase:
            update(stage=stage, message='筛选窄带峰并等额精修不同模型拓扑', budget=budget())
            for fit, candidate in shortlist.values():
                checkpoint()
                narrow_details['model_shortlist'].append(peak_diagnostic(candidate, fit, 'selection'))
                if fit.usable:
                    endpoints.append((fit, candidate, 'model_raw'))
                trial = {'tokens': list(candidate.tokens), 'allocated': per_candidate,
                         'used': 0, 'status': 'insufficient_budget'}
                narrow_details['model_fixed_trials'].append(trial)
                if per_candidate <= candidate.layer_count + 1:
                    continue
                start = count
                trial['status'] = 'running'
                try:
                    fitted = refine_one(candidate, target, rules, constraints,
                        settings.model_copy(update={'max_evaluations': per_candidate - 1}), design.seed,
                        deadline, interrupted, lambda *_: None, simulate=simulate,
                        candidate_ranking=peak_ranking, **fit_limits)
                    checkpoint()
                    trial['status'] = fitted.refinement['status']
                    if trial['status'] == 'solver_error':
                        raise ValueError(fitted.refinement['message'])
                    fitted_peak = peak_fit(fitted)
                    trial['peak'] = fitted_peak.as_dict()
                    if fitted_peak.usable and fitted.layers != candidate.layers:
                        fitted.sources = [*candidate.sources, '窄带峰短精修']
                        endpoints.append((fitted_peak, fitted, 'model_fixed'))
                except SearchStopped as stopped:
                    trial['status'] = str(stopped)
                    raise
                except Exception:
                    if trial['status'] == 'running':
                        trial['status'] = 'failed'
                    raise
                finally:
                    trial['used'] = count - start

            for _, candidate, source in sorted(endpoints, key=lambda entry: (entry[0].score, ranking(entry[1]))):
                verified = audit(candidate)
                native_peak = peak_fit(verified)
                if native_peak.usable:
                    phase['stop'] = 'peak_found'
                    return candidate, source
            phase['stop'] = 'no_model_peak'
        return None, None

    def choose_cavity():
        from app.services.narrow_cavity_service import search_narrow_cavity

        # Reserve a selection-grid calculation and at least half of what remains for the main search.
        allocation = min(97, (options.max_evaluations - count) // 2)
        if allocation <= 1:
            narrow_details['cavity'] = {'status': 'insufficient_budget', 'evaluations': 0}
            return None

        def evaluate_cavity(layers, grid):
            return simulate(CachedStack(layers, grid), [layer.thickness_nm for layer in layers])

        with search_phase('narrow_cavity', allocation) as phase:
            update(stage=stage, message='模型未找到可靠峰形，尝试物理腔种子', budget=budget())
            cavity = search_narrow_cavity(peak, options.needle_materials, constraints, options.max_layers,
                options.max_total_thickness_nm, evaluate_cavity, max_evaluations=allocation - 1)
            narrow_details['cavity'] = {'status': cavity.status, 'evaluations': cavity.evaluations,
                'cavity_index': cavity.cavity_index, 'peak_score': cavity.peak_score}
            phase['stop'] = cavity.status
            checkpoint()
            if not cavity.layers:
                return None
            candidate = evaluate(cavity.layers, [], selection_grid)
            candidate.sources = [PHYSICAL_CAVITY_SOURCE]
            verified = audit(candidate)
            native_peak = peak_fit(verified)
            narrow_details['cavity']['native_peak'] = native_peak.as_dict()
            if not native_peak.usable:
                phase['stop'] = narrow_details['cavity']['status'] = 'native_peak_rejected'
                return None
            phase['stop'] = 'peak_found'
            return candidate

    def initialize_narrow_seed(raw, raw_audit):
        if raw_audit is not None:
            narrow_details['raw_model_reference'] = peak_diagnostic(raw_audit, peak_fit(raw_audit), 'native')
        candidate, source = choose_narrow_model()
        if candidate is None:
            candidate = choose_cavity()
            source = 'physical_cavity' if candidate is not None else None
        if candidate is None:
            narrow_details['status'] = 'peak_unmet'
            narrow_details['selected_source'] = 'optogpt' if raw is not None else None
            narrow_details['selected_type'] = 'raw_model_reference' if raw is not None else None
            if raw is None:
                raise ValueError('未找到可用的窄带峰形，OptoGPT 和物理腔均无可采用初值')
            candidate = raw
        else:
            narrow_details.update(status='peak_ready', selected_type=source,
                                  selected_source='physical_cavity' if source == 'physical_cavity' else 'optogpt')
        verified = audit(candidate)
        narrow_details['selected'] = peak_diagnostic(verified, peak_fit(verified), 'native')
        return candidate

    def preserve_interrupted_seed(reason):
        nonlocal best
        if narrow_details is not None and narrow_details['status'] == 'selecting':
            narrow_details['status'] = reason
        if best is None and raw_audit is not None:
            best = raw_audit
            versions.append(version(raw_audit, 'seed', 1))
            if narrow_details is not None:
                narrow_details.update(selected_source='optogpt', selected_type='raw_model_reference',
                                      selected=narrow_details.get('raw_model_reference'))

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
            raw_audit = audit(seed) if seed is not None else None
            phase['stop'] = 'seed_selected' if raw_audit is not None else narrow_details['model_status']
        if peak is not None:
            seed = initialize_narrow_seed(seed, raw_audit)
            best = baseline = audit(seed)
        else:
            best = baseline = raw_audit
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
                    deadline, interrupted, lambda *_: None, simulate=simulate, **fit_limits)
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
        resume_on_stall = options.gradual_evolution or options.checkpoint_multistart
        needle_budget = room // 2 if resume_on_stall else room
        needle = run_needle(needle_start, needle_budget, 'needle', '针式插层搜索')
        handoff = resume_on_stall and budget_strategy == 'handoff'
        while handoff and needle_status in NEEDLE_LOCAL_LIMITS and count < options.max_evaluations:
            checkpoint()
            previous_count = count
            needle = run_needle(needle, options.max_evaluations - count,
                                'needle_continuation', '使用剩余预算继续针式插层')
            if count == previous_count:
                break

        stalled = needle_status in NEEDLE_STALLS
        if (options.gradual_evolution and stalled and
                (not handoff or count < options.max_evaluations)):
            room = options.max_evaluations - count
            if options.checkpoint_multistart and room >= 384:
                room -= room // 2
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
            publish()
        room = options.max_evaluations - count
        if options.checkpoint_multistart and stalled and room and best.max_violation > 0:
            from app.services.checkpoint_topology_service import refine_with_checkpoint_topology

            with search_phase('checkpoint_multistart', room) as phase:
                update(stage=stage, message='从已复核检查点分叉，等额精修不同拓扑', budget=budget())
                checkpoint_audits = {}
                branched, topology_trace = refine_with_checkpoint_topology(best, target, rules, constraints,
                    settings.model_copy(update={'needle_max_evaluations': room, 'max_evaluations': room}),
                    deadline, interrupted,
                    select_final=lambda reference, finalists: admit(reference, finalists, checkpoint_audits=checkpoint_audits),
                    simulate_stack=simulate, selection_grid=selection_grid,
                    objective_weighting=peak.weighting if peak is not None else None, **search_limits)
                topology_trace['checkpoint'] = {'layers': [layer.model_dump() for layer in best.layers],
                                                'audit': audit_metrics(best)}
                for branch in topology_trace['branches']:
                    branch['audit'] = checkpoint_audits.get(branch['branch'])
                phase['stop'] = topology_trace['status']
                checkpoint()
                if topology_trace['winner'] is not None:
                    best = audit(branched)
            publish()
            room = options.max_evaluations - count
            if topology_trace['winner'] is not None and room and best.max_violation > 0:
                run_needle(branched, room, 'checkpoint_needle', '从复核通过的拓扑继续针式插层')
        if handoff and count == options.max_evaluations:
            status = 'evaluation_limit'
    except SearchStopped as stopped:
        status = str(stopped)
        preserve_interrupted_seed(status)
    except Exception:
        preserve_interrupted_seed('failed')
        if best is not None or narrow_details is not None:
            publish('failed')
        else:
            update(budget=budget(), budget_trace=budget_trace('failed'))
        raise

    if best is not None or narrow_details is not None:
        publish(status)
    else:
        update(budget=budget(), budget_trace=budget_trace(status))
    return status
