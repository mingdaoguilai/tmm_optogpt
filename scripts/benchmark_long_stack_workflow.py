"""Exercise the Stage E service with paired seeds and a finer, native TMM audit."""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from app.schemas.models import DesignRequirements, Layer, LongStackJobRequest, TargetSpectrum
from app.services.evaluation_service import evaluate_candidate
from app.services.evolution_admission import compare_audits
from app.services.long_stack_service import audit_metrics, run_long_stack, validate_long_stack
from app.services.long_stack_tmm import search_spectrum
from app.services.refinement_service import CachedStack, refinement_grid


CASES = ('broadband-mirror', 'dual-band', 'narrow-bandpass', 'infeasible')
SEEDS = (17, 43, 149)
NATIVE_RT_TOLERANCE = 1e-7
MAX_LAYERS = 50
MAX_THICKNESS_NM = 10000


def doublets(centers):
    return [Layer(material=material, thickness_nm=float(center / (4 * index)))
            for center in centers for material, index in (('TiO2', 2.30), ('SiO2', 1.46))]


def band(channel, start, end, **settings):
    return dict(channel=channel, start_nm=start, end_nm=end, tolerance=.01, **settings)


def fixture(case):
    if case == 'broadband-mirror':
        centers = np.linspace(480, 790, 25)
        truth, template = doublets(centers), doublets(centers[::3])
        bands = [band('R', 480.17, 790.33)]
    elif case == 'dual-band':
        centers = [*np.linspace(492, 567, 13), *np.linspace(820, 930, 12)]
        truth, template = doublets(centers), doublets(centers[:12] + centers[13:])
        bands = [band('R', 493, 563), band('R', 833, 915), band('R', 680, 698)]
    elif case == 'narrow-bandpass':
        left = doublets([695.] * 6)
        cavity = Layer(material='TiO2', thickness_nm=695 / (2 * 2.30))
        truth, template = [*left, cavity, *left[::-1]], [*left[:6], cavity, *left[:6][::-1]]
        bands = [band('T', 600, 780)]
    else:
        truth, template = None, doublets([600.] * 3)
        # A physically valid requirement that this locked seed cannot reach.
        bands = [band('R', 580, 620, kind='minimum', value=.99)]
    grid = np.linspace(400, 1100, 2801) if truth else np.asarray([400., 1100.])
    if truth:
        reflectance, transmittance = native_rt(truth, grid)
        if case == 'narrow-bandpass':
            window = np.flatnonzero((grid >= 683) & (grid <= 707))
            peak = grid[window[np.argmax(transmittance[window])]]
            bands = [band('T', float(peak - 4.17), float(peak + 4.33))]
            # Resolve the reference peak in the target itself. The shifted knots
            # still leave additional points for the independent 0.125 nm audit.
            knots = np.linspace(peak - 4.17, peak + 4.33, 171)
            fine_r, fine_t = native_rt(truth, knots)
            order = np.argsort(np.concatenate((grid, knots)))
            grid = np.concatenate((grid, knots))[order]
            reflectance = np.concatenate((reflectance, fine_r))[order]
            transmittance = np.concatenate((transmittance, fine_t))[order]
    else:
        reflectance = transmittance = np.full_like(grid, .5)
    target = TargetSpectrum(wavelengths_nm=grid.tolist(), reflectance=np.clip(reflectance, 0, 1).tolist(),
                            transmittance=np.clip(transmittance, 0, 1).tolist())
    rules = DesignRequirements(scope='bands', enabled_r=any(b['channel'] == 'R' for b in bands),
                               enabled_t=any(b['channel'] == 'T' for b in bands), bands=bands)
    return target, rules, truth, template


def native_rt(layers, grid):
    physical = CachedStack(layers, grid).simulate([layer.thickness_nm for layer in layers])
    return physical['R'], physical['T']


def independent_audit(layers, target, rules, grid, *, capture=None):
    cached = CachedStack(layers, grid)
    thicknesses = [layer.thickness_nm for layer in layers]
    native = cached.simulate(thicknesses)
    fast = search_spectrum(cached, thicknesses)
    difference = max(float(np.max(np.abs(native[key] - fast[key]))) for key in ('R', 'T'))
    r, t = native['R'], native['T']
    passivity = max(0., float(np.max(r + t - 1)), -float(r.min()), -float(t.min()))
    candidate = evaluate_candidate([], target, requirements=rules, layers=layers, grid=grid, physical=native)
    if capture is not None:
        capture(native)
    return {**audit_metrics(candidate), 'total_thickness_nm': candidate.total_thickness_nm,
            'weighted_mae_pp': 100 * candidate.weighted_mae, 'search_native_rt_error': difference,
            'passivity_error': passivity}


def run_arm(request, label, grid, *, runner=run_long_stack, auditor=independent_audit):
    snapshot = {}

    def update(**changes):
        snapshot.update(changes)

    validate_long_stack(request)
    started, cpu_started = time.perf_counter(), time.process_time()
    status = runner(request, label, update, lambda: False)
    record = {'arm': label, 'status': status, 'budget': snapshot.get('budget'),
              'workflow_wall_s': time.perf_counter() - started, 'workflow_cpu_s': time.process_time() - cpu_started}
    result = snapshot.get('result', {})
    if 'budget_trace' in result:
        record['budget_trace'] = result['budget_trace']
    versions = {entry['long_stack']['origin']: entry for entry in result.get('candidates', [])}
    if 'best' not in versions:
        return {**record, 'error': 'No audited best version returned'}
    audited = {}
    started, cpu_started = time.perf_counter(), time.process_time()
    for name, entry in versions.items():
        layers = [Layer.model_validate(value) for value in entry['layers']]
        key = tuple((layer.material, layer.thickness_nm, layer.coherent) for layer in layers)
        if key not in audited:
            audited[key] = auditor(layers, request.design.target, request.design.requirements, grid)
        entry['fine'] = audited[key]
    best = versions['best']
    record.update(independent_audit_wall_s=time.perf_counter() - started,
                  independent_audit_cpu_s=time.process_time() - cpu_started, independent_audits=len(audited),
                  versions={name: {'layers': entry['layers'], 'stage': entry['long_stack'],
                                   'app_audit': {'mean_violation_pp': 100 * entry['requirement_score'],
                                                 'max_violation_pp': 100 * entry['max_violation'],
                                                 'pass_rate': entry['pass_rate'], 'bands': entry['band_metrics']},
                                   'fine_audit': entry['fine']} for name, entry in versions.items()},
                  fine_protection=compare_audits(versions['seed']['fine'], best['fine']))
    return record


def run_pair(case, target, rules, template, seed, budget, seconds, grid):
    rng = np.random.default_rng(seed)
    layers = [layer.model_copy(update={'thickness_nm': float(layer.thickness_nm * scale)})
              for layer, scale in zip(template, rng.uniform(.93, 1.07, len(template)))]
    locked = case == 'infeasible'
    constraints = {'layers': [{'index': i, 'material': layer.material, 'thickness_nm': layer.thickness_nm}
                              for i, layer in enumerate(layers, 1)]} if locked else {}
    max_layers = len(layers) if locked else MAX_LAYERS
    record = {'seed': seed, 'seed_layers': [layer.model_dump() for layer in layers], 'constraints': constraints,
              'max_layers': max_layers, 'arms': {}}
    arms = [('needle', False), ('needle_evolution', True)]
    if SEEDS.index(seed) % 2:
        arms.reverse()
    for label, evolution in arms:
        try:
            request = LongStackJobRequest(design={'target': target, 'requirements': rules,
                                                  'seed': seed, 'constraints': constraints},
                options={'max_layers': max_layers, 'max_total_thickness_nm': MAX_THICKNESS_NM,
                         'max_evaluations': budget, 'time_budget_s': seconds, 'gradual_evolution': evolution},
                initial_layers=layers)
            record['arms'][label] = run_arm(request, label, grid)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            record['arms'][label] = {'error': f'{type(exc).__name__}: {exc}'}
    left, right = (record['arms'][name] for name in ('needle', 'needle_evolution'))
    if 'versions' in left and 'versions' in right:
        reference, proposal = left['versions']['best'], right['versions']['best']
        record['comparison_app_grid'] = compare_audits(reference['app_audit'], proposal['app_audit'])
        record['comparison_fine_grid'] = compare_audits(reference['fine_audit'], proposal['fine_audit'])
    return record


def process_peak_rss_bytes():
    if platform.system() == 'Windows':
        try:
            import psutil
        except ImportError:
            return None
        return getattr(psutil.Process().memory_info(), 'peak_wset', None)
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage if platform.system() == 'Darwin' else usage * 1024


def numerical_flags(pair, budget, case):
    flags = []
    for name, arm in pair['arms'].items():
        if 'error' in arm:
            flags.append(f'{name}: {arm["error"]}')
            continue
        if arm['budget']['used'] > budget:
            flags.append(f'{name}: search budget exceeded')
        if not arm['fine_protection']['protects_quality']:
            flags.append(f'{name}: finer-grid seed protection failed')
        for version, detail in arm['versions'].items():
            quality = detail['fine_audit']
            if max(quality['search_native_rt_error'], quality['passivity_error']) > NATIVE_RT_TOLERANCE:
                flags.append(f'{name}/{version}: physics tolerance exceeded')
            if quality['layers'] > pair['max_layers'] or quality['total_thickness_nm'] > MAX_THICKNESS_NM:
                flags.append(f'{name}/{version}: physical limits exceeded')
            if case == 'infeasible':
                if detail['layers'] != pair['seed_layers']:
                    flags.append(f'{name}/{version}: locked stack changed')
                if quality['pass_rate'] >= 1:
                    flags.append(f'{name}/{version}: infeasible target scored as feasible')
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--seed', choices=SEEDS, type=int, nargs='+', default=SEEDS)
    parser.add_argument('--budget', type=int, default=6000)
    parser.add_argument('--seconds', type=float, default=180.)
    args = parser.parse_args()
    if not 100 <= args.budget <= 12000 or not 1 <= args.seconds <= 3600:
        parser.error('budget must be 100–12000 and seconds must be 1–3600')
    report = {'environment': {'platform': platform.platform(), 'machine': platform.machine(),
        'cpu_count': os.cpu_count(), 'python': platform.python_version(), 'numpy': np.__version__,
        'scipy': scipy.__version__, 'threads': {key: os.getenv(key) for key in
            ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}},
        'design': {'cases': args.case, 'seeds': args.seed, 'budget': args.budget, 'seconds': args.seconds,
                   'app_audit_step_nm': .25, 'independent_step_nm': .125, 'max_thickness_nm': MAX_THICKNESS_NM,
                   'native_rt_tolerance': NATIVE_RT_TOLERANCE}, 'results': [], 'complete': False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8'):
        pass
    started = time.perf_counter()
    for case in args.case:
        target, rules, truth, template = fixture(case)
        grid = refinement_grid(target, rules, .125)
        known = None if truth is None else independent_audit(truth, target, rules, grid)
        case_record = {'case': case, 'independent_audit_points': len(grid), 'pairs': [],
                       'requirements': rules.model_dump(), 'known_structure': known, 'fixture_flags': []}
        if known and (known['pass_rate'] < 1 or
                      max(known['search_native_rt_error'], known['passivity_error']) > NATIVE_RT_TOLERANCE):
            case_record['fixture_flags'].append('Known structure failed independent verification')
        report['results'].append(case_record)
        for seed in args.seed:
            print(f'{case}/{seed}', flush=True)
            pair = run_pair(case, target, rules, template, seed, args.budget, args.seconds, grid)
            pair['numerical_flags'] = numerical_flags(pair, args.budget, case)
            case_record['pairs'].append(pair)
            report.update(wall_s=time.perf_counter() - started, process_peak_rss_bytes=process_peak_rss_bytes())
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report['complete'] = True
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return int(any(case['fixture_flags'] or any(pair['numerical_flags'] for pair in case['pairs'])
                   for case in report['results']))


if __name__ == '__main__':
    raise SystemExit(main())
