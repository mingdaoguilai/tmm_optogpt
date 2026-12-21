"""Offline 20/30/50-layer needle benchmark with replayable checkpoints.

Run from the repository root with the OptoGPT environment, for example:
python -m scripts.benchmark_needle_long --out projects/needle_50_validation
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from pydantic import Field

from app.schemas.models import (DesignRequirements, Layer, ManufacturingConstraints,
                                RefinementSettings, SimulationRequest, SpectralBand, TargetSpectrum)
from app.services import needle_service, refinement_service
from app.services.design_service import complete_model_target
from app.services.evaluation_service import evaluate_candidate, parse_candidate, target_vector
from app.services.material_service import material_service
from app.services.refinement_service import ranking, refine_one
from app.services.tmm_service import _simulate_polarization as reference_tmm
from scripts.needle_benchmark_tmm import simulate as batch_tmm


MATERIALS = ('TiO2', 'SiO2')
RNG_SEED = 42
PEAK_LIMIT = .01
REFERENCE_LIMIT = 1e-8
LOCAL_STOPS = {'no_descent', 'no_verified_improvement'}
CASES = ('chirped-mirror', 'cavity-bandpass', 'dual-band')


class OfflineSettings(RefinementSettings):
    """Benchmark-only limits. The API continues to use RefinementSettings."""
    max_evaluations: int = Field(default=600, ge=20, le=40000)
    optimization_step_nm: int = 2
    verification_step_nm: int = 1
    needle_rounds: int = Field(default=0, ge=0, le=32)
    needle_max_layers: int = Field(default=50, ge=2, le=50)
    needle_max_evaluations: int = Field(default=600, ge=40, le=40000)


def put_json(path, data):
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                       encoding='utf-8')
    partial.replace(path)


def request(layers):
    return SimulationRequest(layers=layers, polarization='s')


def stack(centers, cavity=False):
    layers = [Layer(material=name, thickness_nm=center / (4 * material_service.refractive_index(
        name, [center])[0].real)) for center in centers for name in MATERIALS]
    if cavity:
        index = 2 * (len(centers) // 2) + 1
        layer = layers[index]
        layers[index] = layer.model_copy(update={'thickness_nm': 2 * layer.thickness_nm})
    return layers


def experiment(name):
    """Use a known 50-layer design to define each physically feasible target."""
    if name == 'chirped-mirror':
        centers = np.linspace(560., 920., 25)
        short_centers = np.linspace(560., 920., 10)
        channel = 'R'
        bands = ((430., 550.), (560., 900.), (920., 1050.))
        merge_at = 22
    elif name == 'cavity-bandpass':
        centers = np.r_[np.linspace(510., 590., 7), np.full(12, 650.), np.linspace(590., 510., 6)]
        short_centers = np.r_[530., 570., np.full(6, 650.), 570., 530.]
        channel = 'T'
        merge_at = 18
    else:
        centers = np.r_[np.linspace(523., 557., 12), np.linspace(803., 857., 13)]
        short_centers = np.r_[np.linspace(523., 557., 5), np.linspace(803., 857., 5)]
        channel = 'R'
        bands = ((450., 610.), (625., 710.), (730., 990.))
        merge_at = 20
    cavity = name == 'cavity-bandpass'
    truth = stack(centers, cavity)
    left, _, right = truth[merge_at:merge_at + 3]
    warm = [*truth[:merge_at], left.model_copy(update={'thickness_nm':
            left.thickness_nm + right.thickness_nm}), *truth[merge_at + 3:]]
    target_grid = np.arange(400., 1100.1, .25)
    if cavity:
        middle = np.arange(620., 681., .25)
        peak = middle[int(np.argmax(batch_tmm(request(truth), middle, 's')['T']))]
        bands = ((510., 605.), (peak - 9, peak + 9), (695., 760.))
        target_grid = np.union1d(target_grid, np.round(np.arange(peak - 1, peak + 1.001, .05), 2))
    target_physical = reference_tmm(request(truth), target_grid, 's')
    target = TargetSpectrum(wavelengths_nm=target_grid.tolist(),
        reflectance=np.clip(target_physical['R'], 0, 1).tolist(),
        transmittance=np.clip(target_physical['T'], 0, 1).tolist())
    requirements = DesignRequirements(scope='bands', enabled_r=channel == 'R', enabled_t=channel == 'T',
        bands=[SpectralBand(channel=channel, start_nm=lo, end_nm=hi, tolerance=.01)
               for lo, hi in bands])
    return truth, warm, stack(short_centers, cavity), target, requirements


def benchmark_grid(target, requirements, step):
    # The dense raw target remains available to the scorer via interpolation.
    # Only the cavity region needs all of its native samples during a search.
    grid = np.arange(400., 1100.1, step)
    for band in requirements.bands:
        grid = np.union1d(grid, [band.start_nm, band.end_nm])
        if band.channel == 'T' and band.end_nm - band.start_nm <= 20:
            knots = np.asarray(target.wavelengths_nm)
            grid = np.union1d(grid, knots[(band.start_nm <= knots) & (knots <= band.end_nm)])
    return grid


def model_seed(target, requirements, limits, grid, samples):
    service_module = importlib.import_module('app.services.optogpt_service')
    service = service_module.optogpt_service
    compile_masks = service_module.compile_token_masks

    def two_material_masks(word_to_id, constraints, max_layers, device):
        masks = compile_masks(word_to_id, constraints, max_layers, device)
        excluded = [index for word, index in word_to_id.items()
                    if word != 'EOS' and word.rsplit('_', 1)[0] not in MATERIALS]
        for mask in masks:
            mask[excluded] = False
        return masks

    with patch.object(service_module, 'compile_token_masks', two_material_masks):
        generated = service.generate_many(target_vector(complete_model_target(target, requirements)),
            candidate_count=1, top_k=10, temperature=.85, max_layers=20, seed=RNG_SEED,
            sample_count=samples, seed_count=1, beam_width=3, constraints=limits)
    candidates = [candidate_for(parse_candidate(tokens), target, requirements, grid, tokens=tokens)
                  for tokens in generated['structures']]
    if not candidates:
        raise RuntimeError('OptoGPT did not return an eligible seed')
    best = min(candidates, key=ranking)
    return best, {**generated['summary'], 'device': str(service.device),
                  'model': service.model_path.name, 'provenance': generated['provenance'][tuple(best.tokens)]}


def candidate_for(layers, target, requirements, grid, tokens=None, simulator=batch_tmm):
    return evaluate_candidate(tokens or [f'{layer.material}_{layer.thickness_nm:.12g}' for layer in layers],
        target, requirements=requirements, layers=layers, grid=grid,
        physical=simulator(request(layers), grid, 's'))


def structure(layers):
    return [layer.model_dump() for layer in layers]


def metrics(candidate):
    return {'layers': candidate.layer_count, 'total_thickness_nm': candidate.total_thickness_nm,
            'mean_violation_pp': 100 * candidate.requirement_score,
            'max_violation_pp': 100 * candidate.max_violation,
            'pass_rate': candidate.pass_rate, 'peak_guard_met': candidate.max_violation <= PEAK_LIMIT,
            'bands': candidate.band_metrics}


class ForwardCalls:
    def __init__(self):
        self.calls = 0
        self.layer_points = 0

    def __call__(self, simulation, grid, polarization, nk_cache=None):
        self.calls += 1
        self.layer_points += len(simulation.layers) * len(grid)
        return batch_tmm(simulation, grid, polarization, nk_cache)


def optimize(initial, target, rules, limits, settings, seconds):
    """Reuse production refinement and insertion logic with offline physics calls."""
    meter = ForwardCalls()
    started = time.monotonic()
    trace = []
    screen = needle_service.insertion_sites
    score = needle_service.squared_violation

    def capture_sites(layers, constraints, cap):
        sites = list(screen(layers, constraints, cap))
        feasible = sum(len(site.materials(layers, settings.needle_materials)) for site in sites)
        trace.append({'start_layers': len(layers), 'site_material_pairs': feasible, 'score_calls': 0,
                      'descending_probes': 0, 'branch_fits': []})
        return sites

    def capture_score(*args, **kwargs):
        value = score(*args, **kwargs)
        step = trace[-1]
        if step['score_calls'] == 0:
            step['base_score'] = value
        elif value < step['base_score']:
            step['descending_probes'] += 1
        step['score_calls'] += 1
        return value

    def capture_fit(*args, **kwargs):
        calls_before = meter.calls
        fitted = refine_one(*args, **kwargs)
        trace[-1]['branch_fits'].append({'tmm_calls': meter.calls - calls_before,
            'solver_runs': fitted.refinement['solver_runs']})
        return fitted

    with patch.object(refinement_service, '_simulate_polarization', meter), \
            patch.object(refinement_service, 'refinement_grid', benchmark_grid), \
            patch.object(needle_service, 'refinement_grid', benchmark_grid):
        deadline = started + seconds
        if settings.needle_rounds:
            with patch.object(needle_service, 'insertion_sites', capture_sites), \
                    patch.object(needle_service, 'squared_violation', capture_score), \
                    patch.object(needle_service, 'refine_one', capture_fit):
                result = needle_service.refine_with_needles(initial, target, rules, limits, settings, deadline)
        else:
            result = refine_one(initial, target, rules, limits, settings, RNG_SEED,
                                deadline, lambda: False, lambda *_: None)
    report = result.refinement
    needle = report.get('needle', {}) if settings.needle_rounds else {}
    for step in trace:
        step['probes'] = max(0, step.pop('score_calls') - 1)
    return result, {'seconds': time.monotonic() - started, 'tmm_calls': meter.calls,
        'layer_wavelength_points': meter.layer_points, 'settings': settings.model_dump(),
        'stop': needle.get('status', report['status']), 'insertions': needle.get('rounds', []),
        'solver_runs': report.get('solver_runs', []), 'numerical_error': needle.get('error'),
        'round_trace': trace}


def replayable(result, audit_result):
    return {'tokens': result.tokens, 'structure': structure(result.layers),
            'selection': metrics(result), 'audit': metrics(audit_result)}


def local_stall(work):
    """Only label stalls with full probe coverage and sufficient branch fits."""
    if work['stop'] not in LOCAL_STOPS or not work['round_trace']:
        return False
    last = work['round_trace'][-1]
    if last['probes'] != last['site_material_pairs'] or last['probes'] == 0:
        return False
    fully_fitted = len(last['branch_fits']) == min(needle_service.MAX_BRANCHES, last['descending_probes'])
    return work['stop'] == 'no_descent' or (fully_fitted and bool(last['branch_fits']) and all(
        run['success'] for branch in last['branch_fits'] for run in branch['solver_runs'])
        and all(branch['solver_runs'] for branch in last['branch_fits']))


def run_case(name, args):
    truth, warm, short, target, rules = experiment(name)
    limits = ManufacturingConstraints(min_thickness_nm=10, max_thickness_nm=500)
    grid = benchmark_grid(target, rules, 1)
    audit_grid = np.union1d(grid, target.wavelengths_nm)
    cache = {}
    worst = 0.

    def audit(result):
        nonlocal worst
        key = tuple((layer.material, layer.thickness_nm) for layer in result.layers)
        if key not in cache:
            physical = reference_tmm(request(result.layers), audit_grid, 's')
            swift = batch_tmm(request(result.layers), audit_grid, 's')
            disagreement = max(float(np.max(np.abs(physical[c] - swift[c]))) for c in ('R', 'T'))
            if disagreement > REFERENCE_LIMIT:
                raise RuntimeError(f'{name}: offline/reference TMM mismatch {disagreement:.3g}')
            worst = max(worst, disagreement)
            cache[key] = evaluate_candidate(result.tokens, target, requirements=rules,
                layers=result.layers, grid=audit_grid, physical=physical)
        return cache[key]

    reference = candidate_for(truth, target, rules, grid)
    verified_truth = audit(reference)
    if verified_truth.max_violation > 1e-8:
        raise RuntimeError(f'{name}: known feasible design failed audit: {verified_truth.max_violation:.4g}')
    print(f'{name}: 50-layer reference passed, generating OptoGPT seed', flush=True)
    model, generation = model_seed(target, rules, limits, grid, args.samples)
    initial_settings = OfflineSettings(enabled=True, starts=1, max_evaluations=600)
    cases = {}
    for label, start in [('warm-48', candidate_for(warm, target, rules, grid)),
                         ('template-20', candidate_for(short, target, rules, grid)), ('optogpt', model)]:
        common, shared = optimize(start, target, rules, limits, initial_settings, args.seconds)
        remaining = args.budget - shared['tmm_calls']
        arms = {}
        caps = (50,) if label == 'warm-48' else (20, 30, 50)
        for cap in (0, *caps):
            if cap:
                rounds = {20: 8, 30: 12, 50: 22}[cap] if label != 'warm-48' else 4
                settings = OfflineSettings(enabled=True, starts=1, max_evaluations=remaining,
                    needle_rounds=rounds, needle_max_layers=cap, needle_max_evaluations=remaining)
            else:
                settings = OfflineSettings(enabled=True, starts=3, max_evaluations=remaining - 3)
            result, work = optimize(common, target, rules, limits, settings, args.seconds)
            if work['tmm_calls'] > remaining or work['stop'] in ('numerical_error', 'solver_error'):
                raise RuntimeError(f'{name}/{label}/{cap}: invalid optimization result {work}')
            if cap and result.layer_count > cap:
                raise RuntimeError(f'{name}/{label}/{cap}: layer cap exceeded')
            if any(layer.material not in MATERIALS or not layer.coherent or not (
                    limits.min_thickness_nm <= layer.thickness_nm <= limits.max_thickness_nm)
                    for layer in result.layers):
                raise RuntimeError(f'{name}/{label}/{cap}: invalid final layer')
            key = f'needle-{cap}' if cap else 'fixed'
            checked = audit(result)
            record = {'work': work, 'total_calls_including_shared': shared['tmm_calls'] + work['tmm_calls'],
                      **replayable(result, checked)}
            print(f'{name}/{label}/{key}: {result.layer_count} layers, {100 * checked.requirement_score:.3f} pp mean, '
                  f'{100 * checked.max_violation:.3f} pp peak, {work["tmm_calls"]} calls, {work["stop"]}', flush=True)
            if cap == 50 and work['stop'] in LOCAL_STOPS and checked.max_violation > PEAK_LIMIT:
                confirm_settings = OfflineSettings(enabled=True, starts=1, max_evaluations=args.recheck_budget,
                    needle_rounds=2, needle_max_evaluations=args.recheck_budget)
                continuation, continued = optimize(result, target, rules, limits, confirm_settings, args.seconds)
                repeated = audit(continuation)
                record['recheck'] = {'work': continued, **replayable(continuation, repeated),
                    'confirmed_local_stall': (not continued['insertions'] and local_stall(continued)
                        and repeated.max_violation > PEAK_LIMIT)}
                print(f'{name}/{label}/recheck: {continuation.layer_count} layers, {continued["stop"]}, '
                      f'confirmed={record["recheck"]["confirmed_local_stall"]}', flush=True)
            arms[key] = record
        cases[label] = {'seed': replayable(start, audit(start)), 'shared_work': shared,
                        'shared': replayable(common, audit(common)), 'arms': arms}
    return {'case': name, 'target': target.model_dump(), 'requirements': rules.model_dump(),
        'limits': limits.model_dump(), 'selection_grid_nm': grid.tolist(), 'audit_grid_nm': audit_grid.tolist(),
        'reference': replayable(reference, verified_truth), 'opto_gpt': generation, 'starts': cases,
        'max_reference_rt_abs_difference': worst, 'reference_audits': len(cache)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--budget', type=int, default=7200)
    parser.add_argument('--recheck-budget', type=int, default=6000)
    parser.add_argument('--seconds', type=float, default=120., help='Safety deadline per optimization arm')
    parser.add_argument('--samples', type=int, default=24)
    args = parser.parse_args()
    if not 1000 <= args.budget <= 40000 or not 40 <= args.recheck_budget <= 40000 or args.samples < 1 or args.seconds <= 0:
        parser.error('Invalid calls, samples, or seconds')
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {'case': list(args.case), 'budget': args.budget, 'recheck_budget': args.recheck_budget,
        'seconds_per_arm': args.seconds, 'model_samples': args.samples, 'seed': RNG_SEED,
        'materials': MATERIALS, 'peak_audit_limit_pp': 100 * PEAK_LIMIT, 'reference_limit': REFERENCE_LIMIT,
        'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
        'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in map(Path, (
            'scripts/benchmark_needle_long.py', 'scripts/needle_benchmark_tmm.py',
            'app/services/needle_service.py', 'app/services/refinement_service.py',
            'app/services/tmm_service.py', 'app/services/design_service.py',
            'third_party/optogpt/optogpt/nk/TiO2.csv', 'third_party/optogpt/optogpt/nk/SiO2.csv',
            'third_party/optogpt/optogpt/nk/Glass_Substrate.csv'))}}
    manifest_file = args.out / 'manifest.json'
    if manifest_file.exists() and json.loads(manifest_file.read_text(encoding='utf-8')) != json.loads(json.dumps(manifest)):
        parser.error('Output directory contains a different experiment; choose a new one')
    put_json(manifest_file, manifest)
    for name in args.case:
        path = args.out / f'{name}.json'
        if not path.exists():
            put_json(path, run_case(name, args))


if __name__ == '__main__':
    main()
