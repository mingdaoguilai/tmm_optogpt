"""Archive OptoGPT seeds for paired long-stack benchmarks before any optimization."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from unittest.mock import patch

import torch

from app.schemas.models import ManufacturingConstraints, TargetSpectrum
from app.services import optogpt_service as model_module
from app.services.constraint_service import check_structure
from app.services.design_service import prepare_design
from app.services.evaluation_service import evaluate_candidate, parse_candidate, target_vector
from app.services.long_stack_service import audit_metrics
from app.services.long_stack_tmm import search_spectrum
from app.services.refinement_service import CachedStack, long_stack_search_grid, ranking
from scripts.benchmark_long_stack_workflow import MAX_THICKNESS_NM, SEEDS, fixture
from scripts.benchmark_narrow_bandpass import holdout


MATERIALS = {
    'broadband-mirror': ('SiO2', 'TiO2'),
    'dual-band': ('SiO2', 'TiO2'),
    'narrow-bandpass': ('SiO2', 'TiO2'),
    'asymmetric-hafnia-holdout': ('SiO2', 'HfO2'),
}
MAX_MODEL_LAYERS = 20
GENERATION = {'candidate_count': 1, 'top_k': 10, 'top_p': .85, 'temperature': .85,
              'seed_count': 1, 'include_greedy': False, 'beam_width': 0,
              'max_layers': MAX_MODEL_LAYERS}


def save_report(path, report):
    partial = path.with_name(f'{path.name}.partial')
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                       encoding='utf-8')
    partial.replace(path)


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'filename': path.name, 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def generate_batch(service, vector, materials, limits, seed, samples):
    compile_masks = model_module.compile_token_masks

    def material_masks(word_to_id, constraints, max_layers, device):
        masks = compile_masks(word_to_id, constraints, max_layers, device)
        permitted = torch.zeros_like(masks[0])
        material_ids = {name: [] for name in materials}
        for token, token_id in word_to_id.items():
            if '_' in token and token.rsplit('_', 1)[0] in material_ids:
                material_ids[token.rsplit('_', 1)[0]].append(token_id)
        for name, ids in material_ids.items():
            if not ids or not bool(masks[0][ids].any()):
                raise ValueError(f'No eligible OptoGPT token for material {name}')
            permitted[ids] = True
        permitted[word_to_id['EOS']] = True
        return [mask & permitted for mask in masks]

    synchronize(service.device)
    started = time.perf_counter()
    with patch.object(model_module, 'compile_token_masks', material_masks):
        generated = service.generate_many(vector, constraints=limits, seed=seed,
                                          sample_count=samples, **GENERATION)
    synchronize(service.device)
    return generated, time.perf_counter() - started


def screen_batch(generated, target, rules, grid, materials, limits, selected):
    started = time.perf_counter()
    results, eligible = [], []
    evaluations = 0
    # Every unique eligible model structure is scored before selecting a seed.
    # The fixed order and rank key use only pre-optimization information.
    for tokens in generated['structures']:
        check_structure(tokens, limits)
        layers = parse_candidate(tokens)
        thicknesses = [layer.thickness_nm for layer in layers]
        if len(layers) > MAX_MODEL_LAYERS or any(layer.material not in materials for layer in layers):
            raise ValueError('OptoGPT returned a structure outside the permitted model vocabulary')
        if sum(thicknesses) > MAX_THICKNESS_NM:
            continue
        evaluations += 1
        stack = CachedStack(layers, grid)
        physical = search_spectrum(stack, thicknesses)
        candidate = evaluate_candidate(tokens, target, requirements=rules,
            layers=layers, grid=grid, physical=physical)
        structure = tuple((layer.material, layer.thickness_nm, layer.coherent) for layer in layers)
        duplicate = structure in selected
        results.append({'tokens': tokens, 'rank_key': list(ranking(candidate)),
                        'previously_selected': duplicate, **audit_metrics(candidate)})
        eligible.append((duplicate, ranking(candidate), tuple(tokens), candidate, structure))
    if not eligible:
        return None, evaluations, time.perf_counter() - started, results
    choice = min(eligible, key=lambda entry: entry[:3])
    selected.add(choice[-1])
    return choice, evaluations, time.perf_counter() - started, results


def record_case(report, case, path, service, args, limits):
    started = time.perf_counter()
    target, rules, _, _ = holdout() if case == 'asymmetric-hafnia-holdout' else fixture(case)
    if rules.completion == 'reference':
        raise ValueError('The benchmark seed budget does not include reference-stack target completion')
    grid = long_stack_search_grid(target, rules, 1)
    prepared = prepare_design(target, rules)
    vector = target_vector(TargetSpectrum.model_validate(prepared['model_target']))
    materials = MATERIALS[case]
    item = {'target': target.model_dump(), 'requirements': rules.model_dump(), 'materials': list(materials),
            'model_target': prepared['model_target'], 'model_target_warnings': prepared['warnings'],
            'screening_grid_nm': grid.tolist(), 'fixture_wall_s': time.perf_counter() - started, 'seeds': {}}
    report['cases'][case] = item
    selected = set()
    save_report(path, report)
    for seed in args.seed:
        print(f'{case}/{seed}: drawing {args.samples} OptoGPT samples', flush=True)
        record = {'seed': seed, 'status': 'running'}
        item['seeds'][str(seed)] = record
        try:
            generated, gen_wall = generate_batch(service, vector, materials, limits, seed, args.samples)
            record.update(generation_wall_s=gen_wall, generation_counts=generated['summary'])
            choice, calls, screen_wall, screened = screen_batch(generated, target, rules, grid,
                                                               materials, limits, selected)
            record.update(screening_wall_s=screen_wall, screening_evaluations=calls, screened=screened)
            if choice is None:
                record.update(status='error', error='No eligible OptoGPT structure')
            else:
                duplicate, _, _, candidate, _ = choice
                record.update(status='selected', layers=[layer.model_dump() for layer in candidate.layers],
                              tokens=candidate.tokens, cross_seed_duplicate=duplicate,
                              selected_screening_metrics=audit_metrics(candidate))
            print(f'{case}/{seed}: {record["status"]}, {calls} TMM evaluations, '
                  f'{gen_wall:.2f}s generation, {screen_wall:.3f}s screening', flush=True)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            record.update(status='error', error=f'{type(error).__name__}: {error}')
            print(f'{case}/{seed}: {record["error"]}', flush=True)
        finally:
            save_report(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=MATERIALS, nargs='+', default=list(MATERIALS))
    parser.add_argument('--seed', choices=SEEDS, type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--samples', type=int, default=24)
    args = parser.parse_args()
    if args.samples < 1 or len(set(args.case)) != len(args.case) or len(set(args.seed)) != len(args.seed):
        parser.error('A positive sample count and unique cases and seeds are required')
    if args.out.exists():
        parser.error(f'Refusing to overwrite {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    service = model_module.optogpt_service
    limits = ManufacturingConstraints(min_thickness_nm=10, max_thickness_nm=500)
    report = {'schema_version': 1, 'complete': False, 'requested_cases': list(args.case),
              'requested_seeds': list(args.seed), 'generation': {**GENERATION, 'sample_count': args.samples},
              'constraints': {**limits.model_dump(), 'max_total_thickness_nm': MAX_THICKNESS_NM},
              'selection': 'new exact structure first; then production ranking; then lexical tokens',
              'screening': 'production search TMM on the 1 nm long-stack selection grid, one call per eligible unique token sequence',
              'environment': {'os': platform.platform(), 'python': platform.python_version(),
                              'torch': torch.__version__, 'device': str(service.device), 'cuda': torch.version.cuda},
              'cases': {}}
    save_report(args.out, report)
    started = time.perf_counter()
    service.load()
    synchronize(service.device)
    report['model_load_wall_s'] = time.perf_counter() - started
    if service.device.type == 'cuda':
        report['environment']['gpu'] = torch.cuda.get_device_name(service.device)
    report['checkpoint'] = checkpoint_digest(service.model_path)
    save_report(args.out, report)
    print(f'OptoGPT checkpoint loaded in {report["model_load_wall_s"]:.2f}s on {service.device}', flush=True)
    for case in args.case:
        record_case(report, case, args.out, service, args, limits)
    report['complete'] = True
    report['failures'] = [{ 'case': case, 'seed': value['seed'], 'error': value['error']}
                          for case, item in report['cases'].items() for value in item['seeds'].values()
                          if value['status'] == 'error']
    save_report(args.out, report)
    return bool(report['failures'])


if __name__ == '__main__':
    raise SystemExit(main())
