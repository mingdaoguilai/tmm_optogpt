"""Report the complete paired seed-source benchmark from saved JSON and NPZ files."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np

from app.services.evolution_admission import compare_audits

matplotlib.use('Agg')
from matplotlib import pyplot as plt

CASES = {
    'broadband-mirror': 'Broadband mirror',
    'dual-band': 'Dual reflection band',
    'narrow-bandpass': 'Narrow bandpass',
    'asymmetric-hafnia-holdout': 'Asymmetric HfO₂ cavity',
}
SOURCES = ('template', 'optogpt')
STRATEGIES = ('needle', 'evolution')
SEEDS = (17, 43, 149)
VERSIONS = ('seed', 'fixed', 'best')
GRIDS = {'app': 'app_audit', 'fine': 'fine_audit'}
QUALITY_FIELDS = ('mean_violation_pp', 'max_violation_pp', 'weighted_mae_pp', 'total_thickness_nm', 'layers')
RESOURCE_FIELDS = ('generation_wall_s', 'screening_wall_s', 'workflow_wall_s', 'end_to_end_wall_s',
                   'workflow_cpu_s', 'independent_audit_wall_s', 'independent_audit_cpu_s',
                   'screening_evaluations', 'workflow_evaluations', 'total_search_evaluations',
                   'workflow_audits', 'independent_audits')
STYLES = {
    ('template', 'needle'): ('#176095', 'o', '-', 'Template + needle'),
    ('template', 'evolution'): ('#176095', 's', '--', 'Template + evolution'),
    ('optogpt', 'needle'): ('#a24423', 'o', '-', 'OptoGPT + needle'),
    ('optogpt', 'evolution'): ('#a24423', 's', '--', 'OptoGPT + evolution'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_group(root, case, source):
    stem = f'{case}-{source}'
    run = json.loads((root / f'{stem}.json').read_text(encoding='utf-8'))
    require(run['complete'] and (run['case'], run['source']) == (case, source),
            f'{stem}: incomplete or mislabeled benchmark group')
    trials = {trial['seed']: trial for trial in run['trials']}
    require(len(run['trials']) == len(SEEDS) and set(trials) == set(SEEDS),
            f'{stem}: expected exactly seeds {SEEDS}')
    spectra_file = f'{stem}.npz'
    require(run['spectra_file'] == spectra_file, f'{stem}: unexpected spectrum archive')
    with np.load(root / spectra_file, allow_pickle=False) as data:
        spectra = {name: data[name] for name in data.files}
    wavelength = spectra['wavelength_nm']
    require(wavelength.shape == (run['audit_points'],) and np.all(np.diff(wavelength) > 0),
            f'{stem}: invalid wavelength grid')
    expected = {'wavelength_nm', 'target_R', 'target_T'}
    expected.update(f's{seed}_{version}_{channel}' for seed in SEEDS
                    for version in ('initial', *STRATEGIES) for channel in 'RT')
    require(expected <= spectra.keys(), f'{stem}: missing spectrum arrays {sorted(expected - spectra.keys())}')
    for name in expected:
        waveform = spectra[name]
        require(waveform.shape == wavelength.shape and np.all(np.isfinite(waveform)),
                f'{stem}: invalid {name} array')

    for seed, trial in trials.items():
        label = f'{stem}-{seed}'
        proposal = trial['proposal']
        require(trial['source'] == source and proposal['seed'] == seed, f'{label}: mismatched seed')
        require(set(trial['arms']) == set(STRATEGIES), f'{label}: missing strategy')
        for strategy, arm in trial['arms'].items():
            arm_label = f'{label}-{strategy}'
            require(set(arm['versions']) == set(VERSIONS), f'{arm_label}: missing audited version')
            require(arm['versions']['seed']['layers'] == proposal['layers'],
                    f'{arm_label}: did not replay the archived seed layers')
            screening = proposal['screening_evaluations']
            require(screening + arm['budget']['used'] == arm['total_search_evaluations'] <= run['evaluation_budget'],
                    f'{arm_label}: bad combined evaluation count')
            require(arm['budget']['limit'] == run['evaluation_budget'] - screening,
                    f'{arm_label}: postprocessing budget does not match the saved screening count')
            for version in arm['versions'].values():
                for audit in GRIDS.values():
                    quality = version[audit]
                    fields = ('mean_violation_pp', 'max_violation_pp', 'pass_rate')
                    require(all(np.isfinite(quality[field]) for field in fields),
                            f'{arm_label}: non-finite audit metric')
    return run, trials, spectra


def load_matrix(root):
    runs = {}
    spectra = {}
    arms = {}
    for case in CASES:
        for source in SOURCES:
            run, trials, waveform = read_group(root, case, source)
            runs[case, source] = run
            spectra[case, source] = waveform
            for seed, trial in trials.items():
                for strategy, arm in trial['arms'].items():
                    arms[case, source, seed, strategy] = (arm, trial['proposal'])
        first, second = (runs[case, source] for source in SOURCES)
        fields = ('target_sha256', 'target', 'requirements', 'materials', 'constraints',
                  'audit_points', 'audit_step_nm', 'evaluation_budget', 'search_time_limit_s')
        require(all(first[field] == second[field] for field in fields),
                f'{case}: sources have different targets, grids, constraints, or nominal budgets')
        for name in ('wavelength_nm', 'target_R', 'target_T'):
            require(np.array_equal(spectra[case, SOURCES[0]][name], spectra[case, SOURCES[1]][name]),
                    f'{case}: source archives disagree on {name}')
    return runs, spectra, arms


def quality_columns(audit):
    return {**{name: audit[name] for name in QUALITY_FIELDS if name in audit},
            'max_deviation_pp': 100 * max(band['max_deviation'] for band in audit['bands']),
            'pass_rate_pct': 100 * audit['pass_rate'],
            'all_sampled_points_pass': audit['pass_rate'] == 1}


def band_rows(arms):
    for (case, source, seed, strategy), (arm, _) in arms.items():
        for version, detail in arm['versions'].items():
            for grid, name in GRIDS.items():
                for band in detail[name]['bands']:
                    yield {'case': case, 'source': source, 'seed': seed, 'strategy': strategy,
                           'version': version, 'grid': grid, 'channel': band['channel'],
                           'start_nm': band['start_nm'], 'end_nm': band['end_nm'], 'kind': band['kind'],
                           'mae_pp': 100 * band['mae'], 'max_deviation_pp': 100 * band['max_deviation'],
                           'max_violation_pp': 100 * band['max_violation'], 'pass_rate_pct': 100 * band['pass_rate']}


def arm_row(key, arm, proposal):
    case, source, seed, strategy = key
    stage = arm['versions']['best']['stage']
    row = {'case': case, 'source': source, 'seed': seed, 'strategy': strategy,
           'status': arm['status'], 'needle_status': stage['needle_status'],
           'evolution_status': stage['evolution_status'],
           'total_budget_reached': arm['budget']['used'] == arm['budget']['limit'],
           'postprocessing_evaluation_limit': arm['budget']['limit'],
           'workflow_evaluations': arm['budget']['used'], 'workflow_audits': arm['budget']['audits']}
    for name in RESOURCE_FIELDS:
        if name in proposal or name in arm:
            row[name] = proposal[name] if name in proposal else arm[name]
    row['proposal_wall_s'] = row['generation_wall_s'] + row['screening_wall_s']
    row['cross_seed_duplicate'] = proposal.get('cross_seed_duplicate')
    for version, detail in arm['versions'].items():
        for grid, audit_name in GRIDS.items():
            for name, value in quality_columns(detail[audit_name]).items():
                row[f'{version}_{grid}_{name}'] = value
    seed = arm['versions']['seed']['fine_audit']
    best = arm['versions']['best']['fine_audit']
    row['fine_best_protects_seed'] = compare_audits(seed, best)['protects_quality']
    row['fine_best_beats_seed'] = compare_audits(seed, best)['gains_quality']
    return row


def compare_pair(key, left, right):
    case, source, seed, strategy = left
    compare_source = left[1] != right[1]
    row = {'case': case, 'seed': seed, 'held_constant': strategy if compare_source else source}
    old, new = (key[coordinate] for coordinate in (left, right))
    row['reference'], row['proposal'] = (left[1], right[1]) if compare_source else (left[3], right[3])
    for field in ('end_to_end_wall_s', 'total_search_evaluations', 'status', 'needle_status', 'evolution_status'):
        row[f'reference_{field}'] = old[field]
        row[f'proposal_{field}'] = new[field]
    for name in ('end_to_end_wall_s', 'total_search_evaluations'):
        row[f'{name}_delta'] = new[name] - old[name]
    return row


def pair_rows(arms, rows, *, compare_sources):
    pairs = []
    for case in CASES:
        for seed in SEEDS:
            for value in STRATEGIES if compare_sources else SOURCES:
                if compare_sources:
                    left, right = [(case, source, seed, value) for source in SOURCES]
                else:
                    left, right = [(case, value, seed, strategy) for strategy in STRATEGIES]
                row = compare_pair(rows, left, right)
                old, new = [arms[key][0]['versions']['best'] for key in (left, right)]
                row['identical_best_layers'] = old['layers'] == new['layers']
                for grid, name in GRIDS.items():
                    reference, proposal = old[name], new[name]
                    forward = compare_audits(reference, proposal)
                    reverse = compare_audits(proposal, reference)
                    if forward['gains_quality']:
                        outcome = f"{row['proposal']}_gain"
                    elif reverse['gains_quality']:
                        outcome = f"{row['reference']}_gain"
                    elif forward['protects_quality'] and reverse['protects_quality']:
                        outcome = 'similar'
                    else:
                        outcome = 'tradeoff_or_subthreshold_difference'
                    row[f'{grid}_outcome'] = outcome
                    for kind, result in (('proposal_vs_reference', forward), ('reference_vs_proposal', reverse)):
                        for field in ('protects_quality', 'gains_quality'):
                            row[f'{grid}_{kind}_{field}'] = result[field]
                    for side, audit in (('reference', reference), ('proposal', proposal)):
                        for field, result in quality_columns(audit).items():
                            row[f'{grid}_{side}_{field}'] = result
                    row[f'{grid}_mean_delta_pp'] = forward['mean_change_pp']
                    row[f'{grid}_peak_delta_pp'] = forward['peak_change_pp']
                    row[f'{grid}_pass_rate_delta_pp'] = 100 * forward['pass_rate_change']
                    row[f'{grid}_per_band_peak_delta_pp'] = json.dumps(forward['band_peak_changes_pp'])
                row['grid_outcome_disagrees'] = row['app_outcome'] != row['fine_outcome']
                pairs.append(row)
    return pairs


def write_csv(path, rows):
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    return {'min': min(values), 'median': median(values), 'max': max(values)}


def summarize(runs, arms, source_pairs, strategy_pairs, representative):
    arm_summary = []
    quality = ('best_fine_mean_violation_pp', 'best_fine_max_violation_pp', 'best_fine_weighted_mae_pp',
               'best_fine_max_deviation_pp',
               'best_fine_pass_rate_pct', 'best_fine_layers', 'best_fine_total_thickness_nm')
    for case in ('all', *CASES):
        for source in SOURCES:
            for strategy in STRATEGIES:
                group = [item for item in arms if (case == 'all' or item['case'] == case)
                         and item['source'] == source and item['strategy'] == strategy]
                arm_summary.append({
                    'case': case, 'source': source, 'strategy': strategy, 'count': len(group),
                    'fully_passing': sum(item['best_fine_all_sampled_points_pass'] for item in group),
                    'seed_protection_failures': sum(not item['fine_best_protects_seed'] for item in group),
                    'seed_improvement_count': sum(item['fine_best_beats_seed'] for item in group),
                    'full_budget_count': sum(item['total_budget_reached'] for item in group),
                    'end_states': {field: Counter(item[field] or 'not_triggered' for item in group)
                                   for field in ('status', 'needle_status', 'evolution_status')},
                    'statistics': {field: stats([item[field] for item in group])
                                   for field in (*quality, *RESOURCE_FIELDS)},
                })

    comparisons = []
    for name, pairs in (('seed_source', source_pairs), ('strategy', strategy_pairs)):
        for case in ('all', *CASES):
            for held in ('all', *(STRATEGIES if name == 'seed_source' else SOURCES)):
                group = [row for row in pairs if (case == 'all' or row['case'] == case)
                         and (held == 'all' or row['held_constant'] == held)]
                comparisons.append({
                    'comparison': name, 'case': case, 'held_constant': held, 'count': len(group),
                    'fine_outcomes': Counter(row['fine_outcome'] for row in group),
                    'app_outcomes': Counter(row['app_outcome'] for row in group),
                    'grid_disagreements': [dict(case=row['case'], seed=row['seed'], held_constant=row['held_constant'])
                                           for row in group if row['grid_outcome_disagrees']],
                    'deltas': {field: stats([row[field] for row in group])
                               for field in ('fine_mean_delta_pp', 'fine_peak_delta_pp',
                                             'fine_pass_rate_delta_pp', 'end_to_end_wall_s_delta',
                                             'total_search_evaluations_delta')},
                })
    metadata = ('case', 'source', 'target_sha256', 'materials', 'constraints', 'reference',
                'evaluation_budget', 'search_time_limit_s', 'audit_step_nm', 'environment')
    seed_preparation = []
    for (case, source), run in runs.items():
        proposals = [trial['proposal'] for trial in run['trials']]
        stacks = {tuple((layer['material'], layer['thickness_nm'], layer['coherent']) for layer in seed['layers'])
                  for seed in proposals}
        seed_preparation.append({'case': case, 'source': source, 'count': len(proposals),
                                 'distinct_exact_stacks': len(stacks),
                                 'generation_wall_s': stats([seed['generation_wall_s'] for seed in proposals]),
                                 'screening_wall_s': stats([seed['screening_wall_s'] for seed in proposals]),
                                 'screening_evaluations': stats([seed['screening_evaluations'] for seed in proposals])})
    return {'arm_count': len(arms), 'arm_groups': arm_summary, 'comparisons': comparisons,
            'spectrum_examples': representative,
            'seed_preparation': seed_preparation,
            'time_accounting': {'end_to_end_wall_s': 'Seed generation + candidate screening + workflow wall time',
                                'excluded_from_end_to_end': ['one-time model load', 'independent fine-grid audit'],
                                'independent_audit': 'The benchmark reuses identical spectra within each source and target group'},
            'input_groups': [{key: run[key] for key in metadata} for run in runs.values()]}


def save_plot(figure, out, filename):
    figure.savefig(out / f'{filename}.png', dpi=170, bbox_inches='tight')
    figure.savefig(out / f'{filename}.pdf', bbox_inches='tight')
    plt.close(figure)


def overview_plot(rows, out, fields, title, filename):
    order = [(case, seed) for case in CASES for seed in SEEDS]
    y = np.arange(len(order))
    labels = [f'{CASES[case]} · {seed}' for case, seed in order]
    figure, axes = plt.subplots(1, len(fields), figsize=(4.0 * len(fields), 6.6), sharey=True,
                                layout='constrained')
    for ax, (field, label) in zip(axes, fields):
        for offset, ((source, strategy), (color, marker, _, legend)) in zip(np.linspace(-.29, .29, 4), STYLES.items()):
            x = [rows[case, source, seed, strategy][field] for case, seed in order]
            ax.scatter(x, y + offset, marker=marker, label=legend, color=color, s=27)
        for boundary in range(3, len(y), 3):
            ax.axhline(boundary - .5, color='#afb9c2', linewidth=.7)
        ax.set_xlabel(label)
        ax.grid(axis='x', alpha=.23)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[-1].legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, fontsize=8, frameon=False)
    figure.suptitle(title)
    save_plot(figure, out, filename)


def spectra_plot(runs, spectra, rows, out):
    representative = {}
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for case, ax in zip(CASES, axes.flat):
        def peak_range(seed):
            peaks = [rows[case, source, seed, strategy]['best_fine_max_violation_pp']
                     for source, strategy in STYLES]
            return max(peaks) - min(peaks)

        seed = max(SEEDS, key=peak_range)
        representative[case] = {'seed': seed, 'peak_range_pp': peak_range(seed)}
        requirements = runs[case, SOURCES[0]]['requirements']
        channel = 'T' if requirements['enabled_t'] else 'R'
        bands = [band for band in requirements['bands'] if band['channel'] == channel and band['kind'] != 'ignore']
        source_spectra = spectra[case, SOURCES[0]]
        x = source_spectra['wavelength_nm']
        for band_index, band in enumerate(bands):
            mask = (x >= band['start_nm']) & (x <= band['end_nm'])
            y_target = (source_spectra[f'target_{channel}'][mask] if band['kind'] == 'match'
                        else np.full(np.count_nonzero(mask), band['value']))
            x_band = x[mask]
            ax.axvspan(band['start_nm'], band['end_nm'], color='#73859a', alpha=.09)
            ax.plot(x_band, 100 * y_target, color='#171c24', linestyle=':', linewidth=2,
                    label='Target' if not band_index else None, zorder=5)
            for (source, strategy), (color, _, style, label) in STYLES.items():
                response = spectra[case, source][f's{seed}_{strategy}_{channel}']
                ax.plot(x_band, 100 * response[mask], color=color, linestyle=style, alpha=.91,
                        label=label if not band_index else None, linewidth=1.3)
        ax.set(title=f'{CASES[case]} · seed {seed}', xlabel='Wavelength (nm)', ylabel=f'{channel} (%)')
        ax.grid(alpha=.2)
    axes[0, 0].legend(loc='upper left', fontsize=7, framealpha=.92)
    figure.suptitle('Best saved spectra within scored bands · 0.125 nm base grid')
    save_plot(figure, out, 'scored-band-spectra')
    return representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark_dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        runs, spectra, arms = load_matrix(args.benchmark_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    rows = {key: arm_row(key, arm, proposal) for key, (arm, proposal) in arms.items()}
    source_pairs = pair_rows(arms, rows, compare_sources=True)
    strategy_pairs = pair_rows(arms, rows, compare_sources=False)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'arms.csv', list(rows.values()))
    write_csv(args.out / 'bands.csv', list(band_rows(arms)))
    write_csv(args.out / 'source-pairs.csv', source_pairs)
    write_csv(args.out / 'strategy-pairs.csv', strategy_pairs)
    overview_plot(rows, args.out,
                  [('best_fine_mean_violation_pp', 'Mean violation (pp)'),
                   ('best_fine_max_violation_pp', 'Peak violation (pp)'),
                   ('best_fine_pass_rate_pct', 'Passing audit points (%)')],
                  'Absolute quality · independent 0.125 nm audit', 'absolute-quality')
    overview_plot(rows, args.out,
                  [('end_to_end_wall_s', 'End-to-end wall time (s)'),
                   ('total_search_evaluations', 'TMM screening + search evaluations')],
                  'Cost from seed preparation to final audited version', 'end-to-end-cost')
    examples = spectra_plot(runs, spectra, rows, args.out)
    summary = summarize(runs, list(rows.values()), source_pairs, strategy_pairs, examples)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
