"""Replay saved OptoGPT and physical-template seeds through two long-stack strategies."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from app.schemas.models import Layer, LongStackJobRequest
from app.services.evolution_admission import compare_audits
from app.services.refinement_service import refinement_grid
from app.services.tmm_service import interpolate_spectrum
from scripts.benchmark_long_stack_workflow import NATIVE_RT_TOLERANCE, SEEDS, fixture, independent_audit, run_arm
from scripts.benchmark_narrow_bandpass import holdout


CASES = ('broadband-mirror', 'dual-band', 'narrow-bandpass', 'asymmetric-hafnia-holdout')
SOURCES = ('template', 'optogpt')
STRATEGIES = ('needle', 'evolution')
EVALUATION_BUDGET = 6000
SEARCH_SECONDS = 180.
MAX_SEED_LAYERS = 20
MAX_LAYERS = 50
MAX_TOTAL_THICKNESS = 10_000.
BOUNDS = {'min_thickness_nm': 10., 'max_thickness_nm': 500.}


def materials_for(case):
    return ['SiO2', 'HfO2' if case == CASES[-1] else 'TiO2']


def make_fixture(case):
    return holdout() if case == CASES[-1] else fixture(case)


def layers_key(layers):
    return tuple((layer.material, layer.thickness_nm, layer.coherent) for layer in layers)


def validate_layers(layers, materials, limit):
    if not 1 <= len(layers) <= limit or sum(layer.thickness_nm for layer in layers) > MAX_TOTAL_THICKNESS:
        raise ValueError('Stack exceeds the shared layer-count or total-thickness constraints')
    if any(layer.material not in materials or not layer.coherent or
           not BOUNDS['min_thickness_nm'] <= layer.thickness_nm <= BOUNDS['max_thickness_nm'] for layer in layers):
        raise ValueError('Stack contains a material, thickness, or coherency outside the shared constraints')


class SpectralAudit:
    def __init__(self, target, rules, grid):
        self.target, self.rules, self.grid = target, rules, grid
        self.entries = {}
        self.arrays = {'wavelength_nm': grid,
                       'target_R': interpolate_spectrum(target.wavelengths_nm, target.reflectance, grid),
                       'target_T': interpolate_spectrum(target.wavelengths_nm, target.transmittance, grid)}

    def audit(self, layers, target, rules, grid):
        key = layers_key(layers)
        if key not in self.entries:
            saved = {}
            metrics = independent_audit(layers, self.target, self.rules, self.grid, capture=saved.update)
            self.entries[key] = (metrics, saved)
        return self.entries[key][0]

    def save_version(self, key, layer_data):
        layers = [Layer.model_validate(item) for item in layer_data]
        _, physical = self.entries[layers_key(layers)]
        for channel in ('R', 'T'):
            self.arrays[f'{key}_{channel}'] = physical[channel]


def model_seeds(path, case, target, rules):
    data = json.loads(path.read_text(encoding='utf-8'))
    selected = data['cases'][case]
    if selected['target'] != target.model_dump() or selected['requirements'] != rules.model_dump():
        raise ValueError('Saved OptoGPT seeds have different target conditions')
    if selected['materials'] != materials_for(case):
        raise ValueError('Saved OptoGPT seeds have different material restrictions')
    environment = {**data.get('environment', {}), 'model_load_wall_s': data.get('model_load_wall_s')}
    return {int(seed): entry for seed, entry in selected['seeds'].items()}, environment


def template_seed(case, seed):
    from scripts.long_stack_physical_seeds import physical_seed

    started = time.perf_counter()
    layers = physical_seed(case, seed, max_layers=MAX_SEED_LAYERS)
    return {'seed': seed, 'layers': [layer.model_dump() for layer in layers], 'screening_evaluations': 0,
            'generation_wall_s': time.perf_counter() - started, 'screening_wall_s': 0.}


def run_seed(case, source, entry, target, rules, audit):
    materials = materials_for(case)
    seed = entry['seed']
    layers = [Layer.model_validate(item) for item in entry['layers']]
    validate_layers(layers, materials, MAX_SEED_LAYERS)
    screening = entry['screening_evaluations']
    if not 0 <= screening <= EVALUATION_BUDGET - 100:
        raise ValueError('Unusable proposal-screening evaluation count')
    proposal_s = entry['generation_wall_s'] + entry['screening_wall_s']
    settings = {'max_layers': MAX_LAYERS, 'max_total_thickness_nm': MAX_TOTAL_THICKNESS,
                'max_evaluations': EVALUATION_BUDGET - screening, 'time_budget_s': SEARCH_SECONDS,
                'needle_materials': materials}
    record = {'seed': seed, 'source': source, 'proposal': entry, 'arms': {}}
    order = STRATEGIES if (SEEDS.index(seed) + SOURCES.index(source)) % 2 == 0 else STRATEGIES[::-1]
    for strategy in order:
        label = f'{case}-{source}-{seed}-{strategy}'
        print(label, flush=True)
        request = LongStackJobRequest(design={'target': target, 'requirements': rules, 'constraints': BOUNDS, 'seed': seed},
            options={**settings, 'gradual_evolution': strategy == 'evolution'}, initial_layers=layers)
        arm = run_arm(request, label, audit.grid, auditor=audit.audit)
        versions = arm.get('versions', {})
        if not versions or versions['seed']['layers'] != entry['layers']:
            raise ValueError(f'{label} did not preserve the archived seed')
        arm['total_search_evaluations'] = screening + arm['budget']['used']
        if arm['total_search_evaluations'] > EVALUATION_BUDGET:
            raise ValueError(f'{label} exceeded the shared search budget')
        arm['end_to_end_wall_s'] = proposal_s + arm['workflow_wall_s']
        for version in versions.values():
            validate_layers([Layer.model_validate(item) for item in version['layers']], materials, MAX_LAYERS)
            physics = version['fine_audit']
            if max(physics['search_native_rt_error'], physics['passivity_error']) > NATIVE_RT_TOLERANCE:
                raise ValueError(f'{label} did not pass the independent physics audit')
        arm['fine_seed_protection'] = compare_audits(versions['seed']['fine_audit'], versions['best']['fine_audit'])
        audit.save_version(f's{seed}_initial', versions['seed']['layers'])
        audit.save_version(f's{seed}_{strategy}', versions['best']['layers'])
        record['arms'][strategy] = arm
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--source', choices=SOURCES, required=True)
    parser.add_argument('--model-seeds', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, nargs='+', default=SEEDS)
    args = parser.parse_args()
    if args.source == 'optogpt' and not args.model_seeds:
        parser.error('--model-seeds is required for OptoGPT replay')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{args.case}-{args.source}'
    json_path = args.out_dir / f'{stem}.json'
    spectra_path = args.out_dir / f'{stem}.npz'
    target, rules, truth, _ = make_fixture(args.case)
    grid = refinement_grid(target, rules, .125)
    audit = SpectralAudit(target, rules, grid)
    known = audit.audit(truth, target, rules, grid)
    if known['pass_rate'] != 1 or known['search_native_rt_error'] > NATIVE_RT_TOLERANCE:
        raise ValueError('Known reference did not meet the independent grid requirements')
    model, model_environment = model_seeds(args.model_seeds, args.case, target, rules) if args.source == 'optogpt' else ({}, {})
    target_json = target.model_dump_json()
    report = {'case': args.case, 'source': args.source, 'spectra_file': spectra_path.name, 'complete': False,
              'materials': materials_for(args.case), 'constraints': BOUNDS, 'audit_step_nm': .125, 'audit_points': len(grid),
              'requirements': rules.model_dump(), 'target': target.model_dump(), 'reference': known,
              'target_sha256': hashlib.sha256(target_json.encode('utf-8')).hexdigest(),
              'evaluation_budget': EVALUATION_BUDGET, 'search_time_limit_s': SEARCH_SECONDS,
              'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                              'threads': {key: os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                              'model': model_environment}, 'trials': []}
    with json_path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for seed in args.seed:
        entry = model[seed] if args.source == 'optogpt' else template_seed(args.case, seed)
        report['trials'].append(run_seed(args.case, args.source, entry, target, rules, audit))
        np.savez_compressed(spectra_path, **audit.arrays)
        json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    report['complete'] = True
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
