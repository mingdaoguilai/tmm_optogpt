"""Paired factorial experiment for cavity initialization and budget handoff."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from functools import partial
from pathlib import Path

import numpy as np

from app.schemas.models import DesignRequirements, Layer, LongStackJobRequest, TargetSpectrum
from app.services.evolution_admission import compare_audits
from app.services.long_stack_service import run_long_stack
from app.services.long_stack_tmm import search_spectrum
from app.services.refinement_service import CachedStack, refinement_grid
from scripts.benchmark_long_stack_workflow import (
    NATIVE_RT_TOLERANCE, SEEDS, band, fixture, independent_audit, native_rt,
    process_peak_rss_bytes, run_arm,
)

CASES = ('narrow-bandpass', 'asymmetric-hafnia-holdout')
ARMS = ('raw_legacy', 'cavity_legacy', 'raw_handoff', 'cavity_handoff')


def holdout():
    center = 810.

    def mirror(centers):
        return [Layer(material=name, thickness_nm=wave / (4 * n))
                for wave in centers for name, n in (('HfO2', 2.0), ('SiO2', 1.46))]

    left = mirror(np.linspace(786., 811., 5))
    right = mirror(np.linspace(810., 844., 6))
    cavity = Layer(material='HfO2', thickness_nm=center / 4)
    truth = [*left, cavity, *right[::-1]]
    template = [*left[-6:], cavity, *right[::-1][:8]]
    preview = np.arange(765., 855.01, .05)
    _, transmission = native_rt(truth, preview)
    peak = float(preview[np.argmax(transmission)])
    start, end = peak - 5.13, peak + 5.37
    grid = np.union1d(np.linspace(400., 1100., 2801), np.linspace(start, end, 211))
    r, t = native_rt(truth, grid)
    target = TargetSpectrum(wavelengths_nm=grid.tolist(), reflectance=np.clip(r, 0, 1).tolist(),
                            transmittance=np.clip(t, 0, 1).tolist())
    return target, DesignRequirements(scope='bands', enabled_r=False, bands=[band('T', start, end)]), truth, template


def evaluate_seed(layers, grid):
    return search_spectrum(CachedStack(layers, grid), [layer.thickness_nm for layer in layers])


def run_pair(case, target, rules, template, seed, budget, seconds, grid, raw_audit, labels):
    rng = np.random.default_rng(seed)
    raw = [layer.model_copy(update={'thickness_nm': float(layer.thickness_nm * scale)})
           for layer, scale in zip(template, rng.uniform(.93, 1.07, len(template)))]
    materials = ['SiO2', 'TiO2' if case == 'narrow-bandpass' else 'HfO2']
    request = LongStackJobRequest(design={'target': target, 'requirements': rules, 'seed': seed},
        options={'max_layers': 50, 'max_total_thickness_nm': 10000, 'max_evaluations': budget,
                 'time_budget_s': seconds, 'gradual_evolution': True, 'needle_materials': materials}, initial_layers=raw)
    result = {'seed': seed, 'raw_audit': raw_audit(raw), 'arms': {}}
    if any(label.startswith('cavity') for label in labels):
        from app.services.cavity_seed import align_cavity_seed

        started = time.perf_counter()
        aligned = align_cavity_seed(raw, target, rules, request.design.constraints, 10000., evaluate_seed, cavity_index=6)
        alignment_wall_s = time.perf_counter() - started
        result['alignment'] = {name: getattr(aligned, name) for name in
                               ('status', 'evaluations', 'cavity_index', 'target_peak_nm', 'prior_peak_nm', 'aligned_peak_nm')}
    for label in labels:
        cavity = label.startswith('cavity')
        calls = aligned.evaluations if cavity else 0
        search_seconds = max(1., seconds - alignment_wall_s) if cavity else seconds
        options = request.options.model_copy(update={'max_evaluations': budget - calls, 'time_budget_s': search_seconds})
        arm_request = request.model_copy(update={'options': options, 'initial_layers': aligned.layers if cavity else raw})
        strategy = 'handoff' if label.endswith('handoff') else 'legacy'
        runner = partial(run_long_stack, budget_strategy=strategy)
        arm = run_arm(arm_request, label, grid, runner=runner)
        arm.update(alignment_evaluations=calls, alignment_wall_s=alignment_wall_s if cavity else 0.,
                   total_search_evaluations=(arm.get('budget') or {}).get('used', 0) + calls)
        if 'versions' in arm:
            best = arm['versions']['best']['fine_audit']
            arm['vs_raw_seed'] = compare_audits(result['raw_audit'], best)
            for candidate in arm['versions'].values():
                audit = candidate['fine_audit']
                if max(audit['search_native_rt_error'], audit['passivity_error']) > NATIVE_RT_TOLERANCE:
                    arm['error'] = 'Physics verification failed'
                if audit['layers'] > 50 or audit['total_thickness_nm'] > 10000:
                    arm['error'] = 'Structure limits exceeded'
        if arm['total_search_evaluations'] > budget:
            arm['error'] = 'Shared budget exceeded'
        result['arms'][label] = arm
    return result


def export_comparisons(report, path):
    rows = []
    for case in report['results']:
        for pair in case['pairs']:
            baseline = pair['arms'].get('raw_legacy', {}).get('versions', {}).get('best', {}).get('fine_audit')
            for label, arm in pair['arms'].items():
                best = arm.get('versions', {}).get('best', {})
                fine = best.get('fine_audit')
                stage = best.get('stage', {})
                comparison = compare_audits(baseline, fine) if baseline and fine else {}
                rows.append({'case': case['case'], 'seed': pair['seed'], 'arm': label, 'status': arm.get('status'),
                             'error':arm.get('error'), 'needle_status':stage.get('needle_status'),
                             'evolution_status':stage.get('evolution_status'), 'evaluations':arm['total_search_evaluations'],
                             'alignment_evaluations':arm['alignment_evaluations'],
                             'wall_s':arm['workflow_wall_s'] + arm['alignment_wall_s'],
                             **{key:(fine or {}).get(key) for key in ('layers','mean_violation_pp','max_violation_pp','pass_rate')},
                             **{key: comparison.get(key) for key in ('mean_change_pp','peak_change_pp','protects_quality','gains_quality')}})
    if rows:
        with path.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--seed', choices=SEEDS, type=int, nargs='+', default=SEEDS)
    parser.add_argument('--arm', choices=ARMS, nargs='+', default=ARMS)
    parser.add_argument('--budget', type=int, default=6000)
    parser.add_argument('--seconds', type=float, default=180.)
    args = parser.parse_args()
    if not 600 <= args.budget <= 12000 or not 1 <= args.seconds <= 3600:
        parser.error('budget must be 600–12000 and seconds must be 1–3600')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {'complete': False, 'environment': {'platform':platform.platform(), 'python':platform.python_version(),
        'threads':{key:os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}},
        'max_evaluations': args.budget, 'seconds': args.seconds, 'seed_set': list(args.seed), 'audit_step_nm': .125, 'results': []}
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    started = time.perf_counter()
    for case in args.case:
        target, rules, truth, template = fixture(case) if case == 'narrow-bandpass' else holdout()
        grid = refinement_grid(target, rules, .125)
        known = independent_audit(truth, target, rules, grid)
        if known['pass_rate'] != 1. or known['search_native_rt_error'] > NATIVE_RT_TOLERANCE:
            raise ValueError(f'{case}: reference did not pass independent audit')
        record = {'case': case, 'target':target.model_dump(), 'requirements':rules.model_dump(), 'audit_points': len(grid),
                  'known': known, 'truth_layers': [layer.model_dump() for layer in truth], 'pairs': []}
        report['results'].append(record)
        for seed in args.seed:
            print(case, seed, flush=True)
            labels = list(args.arm)
            if SEEDS.index(seed) % 2:
                labels.reverse()
            raw_audit = lambda layers: independent_audit(layers, target, rules, grid)
            record['pairs'].append(run_pair(case, target, rules, template, seed, args.budget, args.seconds, grid, raw_audit, labels))
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report.update(complete=True, wall_s=time.perf_counter()-started, peak_rss_bytes=process_peak_rss_bytes())
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    export_comparisons(report, args.out.with_suffix('.csv'))
    return int(any('error' in arm for case in report['results'] for pair in case['pairs'] for arm in pair['arms'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
