"""Compare needle continuation and one gradual evolution step at saved stalls."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.schemas.models import DesignRequirements, Layer, ManufacturingConstraints, TargetSpectrum
from app.services import needle_service, refinement_service
from app.services.evaluation_service import evaluate_candidate
from app.services.evolution_admission import (
    ACCEPTABLE_REGRESSION_PP, MEANINGFUL_GAIN_PP, compare_audits, select_audited_branch,
)
from app.services.gradual_evolution_service import (
    MAX_BRANCHES, MAX_TEMPORARY_MEAN_INCREASE, refine_with_gradual_evolution,
)
from scripts.benchmark_needle_long import (
    ForwardCalls, OfflineSettings, REFERENCE_LIMIT, batch_tmm, benchmark_grid,
    candidate_for, metrics, put_json, reference_tmm, request, structure,
)


BENCHMARK_DIR = Path('projects/needle_50_validation')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def hash_text(path):
    return hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def replay_admission(path):
    pairs = []
    for pair in read_json(path)['pairs']:
        baseline = pair['baseline']
        evolved = pair['arms']['evolution']
        audits = {index: branch['audit'] for index, branch in enumerate(evolved['trace']['branches'])
                  if 'audit' in branch}
        winner, comparisons = select_audited_branch(baseline, audits)
        selected = baseline if winner is None else audits[winner]
        pairs.append({'case_file': pair['case_file'], 'start': pair['start'], 'baseline': baseline,
            'previous_audit': evolved['audit'], 'selected_branch': winner, 'selected_audit': selected,
            'branches': [{'index': index, 'audit': audits[index], 'comparison': comparison}
                         for index, comparison in comparisons.items()]})
        print(f'{pair["case_file"]}/{baseline["layers"]}: '
              f'{"rollback" if winner is None else f"select branch {winner + 1}"}, '
              f'{selected["layers"]} layers, {selected["mean_violation_pp"]:.4f} pp mean, '
              f'{selected["max_violation_pp"]:.4f} pp peak', flush=True)
    policy_path = Path('app/services/evolution_admission.py')
    return {'source': path.name, 'source_sha256_lf': hash_text(path),
        'admission_sha256_lf': hash_text(policy_path), 'meaningful_gain_pp': MEANINGFUL_GAIN_PP,
        'acceptable_regression_pp': ACCEPTABLE_REGRESSION_PP, 'pairs': pairs}


def run_pair(checkpoint, case, settings, seconds):
    target = TargetSpectrum.model_validate(case['target'])
    requirements = DesignRequirements.model_validate(case['requirements'])
    constraints = ManufacturingConstraints.model_validate(case['limits'])
    layers = [Layer.model_validate(layer) for layer in checkpoint['structure']]
    replay = case['starts'][checkpoint['start']]['arms']['needle-50']['recheck']
    if structure(layers) != replay['structure'] or not replay['confirmed_local_stall']:
        raise ValueError('Checkpoint does not match the confirmed structure')
    saved_grid = np.asarray(case['selection_grid_nm'])
    start = candidate_for(layers, target, requirements, saved_grid, tokens=replay['tokens'])
    audit_grid = np.asarray(case['audit_grid_nm'])
    audits = {}
    audit_seconds = 0.

    def audit(candidate):
        nonlocal audit_seconds
        key = tuple((layer.material, layer.thickness_nm, layer.coherent) for layer in candidate.layers)
        if key not in audits:
            started = time.monotonic()
            simulation = request(candidate.layers)
            reference = reference_tmm(simulation, audit_grid, 's')
            fast = batch_tmm(simulation, audit_grid, 's')
            difference = max(float(np.max(np.abs(reference[c] - fast[c]))) for c in ('R', 'T'))
            if difference > REFERENCE_LIMIT:
                raise ValueError(f'Batch TMM differs from inc_tmm by {difference:.3g}')
            verified = evaluate_candidate(candidate.tokens, target, requirements=requirements,
                layers=candidate.layers, grid=audit_grid, physical=reference)
            audits[key] = {**metrics(verified), 'reference_difference': difference}
            audit_seconds += time.monotonic() - started
        return audits[key]

    baseline = audit(start)
    for key in ('mean_violation_pp', 'max_violation_pp', 'pass_rate'):
        if abs(baseline[key] - checkpoint['audit'][key]) > 1e-9:
            raise ValueError(f'Mismatch when replaying saved checkpoint metric {key}')

    endpoint_audits = {}
    admission = {}

    def admit(checkpoint, finalists):
        endpoint_audits.update({index: audit(finalist) for index, finalist in finalists.items()})
        winner, comparisons = select_audited_branch(audit(checkpoint), endpoint_audits)
        admission.update(comparisons)
        return winner

    arms = {}
    for policy in ('needle', 'evolution'):
        meter = ForwardCalls()
        audits_before = len(audits)
        audit_seconds_before = audit_seconds
        started = time.monotonic()
        deadline = started + seconds
        with patch.object(refinement_service, '_simulate_polarization', meter), \
                patch.object(refinement_service, 'refinement_grid', benchmark_grid), \
                patch.object(needle_service, 'refinement_grid', benchmark_grid):
            if policy == 'needle':
                result = needle_service.refine_with_needles(start.model_copy(deep=True), target,
                    requirements, constraints, settings, deadline)
                trace = result.refinement['needle']
            else:
                result, trace = refine_with_gradual_evolution(start.model_copy(deep=True), target,
                    requirements, constraints, settings, deadline, select_final=admit)
        search_elapsed = time.monotonic() - started - (audit_seconds - audit_seconds_before)
        if meter.calls != trace['evaluations'] or meter.calls > settings.needle_max_evaluations:
            raise RuntimeError(f'Invalid physical evaluation count for {policy}')
        if trace['status'] in ('numerical_error', 'time_limit', 'cancelled'):
            raise RuntimeError(f'Incomplete benchmark arm {policy}: {trace["status"]}')
        if result.layer_count > settings.needle_max_layers:
            raise RuntimeError(f'Invalid layer count for {policy}')
        refinement_service.thickness_bounds(result.layers, constraints)
        checked = audit(result)
        if policy == 'evolution':
            for index, endpoint in endpoint_audits.items():
                branch = trace['branches'][index]
                branch['audit'] = endpoint
                branch['admission'] = admission[index]
                branch['comparison_to_needle'] = compare_audits(arms['needle']['audit'], branch['audit'])
        arms[policy] = {'structure': structure(result.layers), 'tokens': result.tokens,
                        'selection': metrics(result), 'audit': checked, 'trace': trace,
                        'seconds': search_elapsed, 'audit_seconds': audit_seconds - audit_seconds_before,
                        'independent_audits': len(audits) - audits_before, 'forward_calls': meter.calls,
                        'layer_wavelength_points': meter.layer_points}
        print(f'{case["case"]}/{start.layer_count}/{policy}: {result.layer_count} layers, '
              f'{checked["mean_violation_pp"]:.4f} pp mean, {checked["max_violation_pp"]:.4f} pp peak, '
              f'{meter.calls} calls, {trace["status"]}', flush=True)
    return {'case_file': checkpoint['case_file'], 'start': checkpoint['start'],
            'saved_stall_reason': checkpoint['recheck_stop'], 'checkpoint': structure(layers),
            'baseline': baseline, 'arms': arms,
            'comparison': compare_audits(arms['needle']['audit'], arms['evolution']['audit'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--replay', type=Path, help='Apply the admission rule to previously audited branch endpoints')
    parser.add_argument('--seconds', type=float, default=120.)
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600:
        parser.error('Invalid per-arm time limit')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.replay:
        if args.replay.resolve() == args.out.resolve():
            parser.error('Replay input and output must be different files')
        put_json(args.out, replay_admission(args.replay))
        return
    index_file = BENCHMARK_DIR / 'checkpoints.json'
    index = read_json(index_file)
    checkpoint_budget = index['recommended_equal_continuation_call_limit']
    settings = OfflineSettings(enabled=True, starts=1, max_evaluations=checkpoint_budget,
        needle_rounds=2, needle_max_layers=50, needle_max_evaluations=checkpoint_budget)
    checkpoints = sorted(index['confirmed'], key=lambda entry: entry['audit']['layers'])
    if [entry['audit']['layers'] for entry in checkpoints] != [9, 18, 49]:
        raise ValueError('Expected the saved 9-, 18-, and 49-layer checkpoints')
    source_files = [Path(__file__), Path('app/services/gradual_evolution_service.py'),
                    Path('app/services/evolution_admission.py'),
                    Path('app/services/needle_service.py'), Path('app/services/refinement_service.py'),
                    Path('scripts/benchmark_needle_long.py'), Path('scripts/needle_benchmark_tmm.py'), index_file]
    files = {entry['case_file'] for entry in checkpoints}
    source_files.extend(BENCHMARK_DIR / name for name in sorted(files))
    config = {'settings': settings.model_dump(), 'seconds_per_arm': args.seconds,
              'branch_limit': MAX_BRANCHES, 'temporary_mean_loss_limit_pp': 100 * MAX_TEMPORARY_MEAN_INCREASE,
              'meaningful_gain_pp': MEANINGFUL_GAIN_PP, 'acceptable_regression_pp': ACCEPTABLE_REGRESSION_PP,
              'minimum_gain_pairs': 2, 'reference_difference_limit': REFERENCE_LIMIT,
              'admission_reference': 'independently audited checkpoint',
              'input_and_source_sha256_lf': {path.name: hash_text(path) for path in source_files}}
    results = [run_pair(entry, read_json(BENCHMARK_DIR / entry['case_file']), settings, args.seconds)
               for entry in checkpoints]
    gains = sum(pair['comparison']['gains_quality'] for pair in results)
    protects = sum(pair['comparison']['protects_quality'] for pair in results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    put_json(args.out, {'config': config, 'pairs': results,
                        'integration_gate': {'gain_pairs': gains, 'no_regression_pairs': protects,
                            'passed': gains >= config['minimum_gain_pairs'] and protects == len(results)}})


if __name__ == '__main__':
    main()
