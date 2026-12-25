"""Export paired acceptance tables and reproducible figures from the long-stack benchmark."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from app.schemas.models import DesignRequirements, Layer
from app.services.design_service import objective_arrays
from app.services.evolution_admission import compare_audits
from app.services.refinement_service import refinement_grid
from scripts.benchmark_long_stack_workflow import fixture, native_rt


ARMS = {'needle': 'Needle', 'needle_evolution': 'Needle + evolution'}
COLORS = ('#155aa8', '#bd4829')
CASE_NAMES = {'broadband-mirror': 'Broadband mirror', 'dual-band': 'Dual reflection band',
              'narrow-bandpass': 'Narrow bandpass', 'infeasible': 'Locked infeasible control'}


def outcome(reference, proposal):
    forward = compare_audits(reference, proposal)
    if forward['gains_quality']:
        return 'evolution_gain'
    if compare_audits(proposal, reference)['gains_quality']:
        return 'needle_gain'
    return 'similar' if forward['protects_quality'] else 'tradeoff_or_regression'


def export_tables(report, destination):
    pairs, versions, bands = [], [], []
    for case in report['results']:
        for pair in case['pairs']:
            key = {'case': case['case'], 'seed': pair['seed']}
            row = {**key, 'flags': '; '.join(case['fixture_flags'] + pair['numerical_flags'])}
            for arm_name, arm in pair['arms'].items():
                row[f'{arm_name}_status'] = arm.get('status', 'error')
                row[f'{arm_name}_error'] = arm.get('error', '')
                row[f'{arm_name}_evaluations'] = (arm.get('budget') or {}).get('used')
                for name in ('workflow_wall_s', 'workflow_cpu_s', 'independent_audit_wall_s'):
                    row[f'{arm_name}_{name}'] = arm.get(name)
                for version, detail in arm.get('versions', {}).items():
                    for grid, audit in (('0.25', detail['app_audit']), ('0.125', detail['fine_audit'])):
                        identity = {**key, 'arm': arm_name, 'version': version, 'grid_nm': grid}
                        versions.append({**identity, **{name: value for name, value in audit.items() if name != 'bands'},
                                         'needle_status': detail['stage']['needle_status'],
                                         'evolution_status': detail['stage']['evolution_status']})
                        bands.extend({**identity, **band} for band in audit['bands'])
                    if version == 'best':
                        for name in ('layers', 'total_thickness_nm', 'mean_violation_pp', 'max_violation_pp', 'pass_rate'):
                            row[f'{arm_name}_{name}'] = detail['fine_audit'][name]
                        row[f'{arm_name}_evolution_status'] = detail['stage']['evolution_status']
            comparison = pair.get('comparison_fine_grid')
            if comparison:
                reference, proposal = (pair['arms'][name]['versions']['best'] for name in ARMS)
                row['app_outcome'] = outcome(reference['app_audit'], proposal['app_audit'])
                row['fine_outcome'] = outcome(reference['fine_audit'], proposal['fine_audit'])
                row['mean_delta_pp'] = comparison['mean_change_pp']
                row['peak_delta_pp'] = comparison['peak_change_pp']
            pairs.append(row)
    for filename, rows in (('pairs.csv', pairs), ('versions.csv', versions), ('bands.csv', bands)):
        fields = list(dict.fromkeys(name for row in rows for name in row))
        if fields:
            with (destination / filename).open('w', newline='', encoding='utf-8-sig') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    return pairs


def save_plot(figure, destination, stem):
    figure.savefig(destination / f'{stem}.png', dpi=170, bbox_inches='tight')
    figure.savefig(destination / f'{stem}.pdf', bbox_inches='tight')
    plt.close(figure)


def overview(rows, destination):
    if not rows:
        return
    labels = [f"{CASE_NAMES[row['case']]} · {row['seed']}" for row in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 1.9 + .34 * len(rows)), layout='constrained')
    for index, (ax, field, title) in enumerate(zip(axes, ('mean_delta_pp', 'peak_delta_pp'), ('Mean', 'Peak'))):
        values = np.asarray([row.get(field, np.nan) for row in rows])
        ax.barh(y, values, color=['#147b72' if x < 0 else '#b54b25' for x in values], height=.64)
        ax.axvline(0, color='#253648', linewidth=1)
        zero = values == 0
        ax.scatter(values[zero], y[zero], s=16, color='#657484', zorder=3)
        finite = values[np.isfinite(values)]
        left, right = min((0, *finite)), max((0, *finite))
        padding = max(right - left, .15) * .08
        ax.set_xlim(left - padding, right + padding)
        ax.set(title=title, xlabel='Violation change (percentage points)')
        ax.grid(axis='x', alpha=.2)
        if index == 0:
            ax.set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.suptitle('Independent 0.125 nm audit: evolution arm minus needle arm')
    save_plot(fig, destination, 'paired-quality')

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 1.9 + .34 * len(rows)), layout='constrained')
    for ax, field, title in zip(axes, ('workflow_wall_s', 'evaluations'), ('Workflow wall time (s)', 'Search TMM evaluations')):
        for index, (arm, label) in enumerate(ARMS.items()):
            values = [row.get(f'{arm}_{field}') for row in rows]
            ax.barh(y + (-.17, .17)[index], [np.nan if v is None else v for v in values], height=.32,
                    color=COLORS[index], label=label)
        ax.set_xlabel(title)
        ax.grid(axis='x', alpha=.2)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[1].legend(loc='lower right')
    fig.suptitle('Compute use by case and seed')
    save_plot(fig, destination, 'paired-resources')


def spectra(case, fine_step, destination):
    paired = [p for p in case['pairs'] if 'comparison_fine_grid' in p]
    if not paired:
        return
    pair = max(paired, key=lambda p: abs(p['comparison_fine_grid']['peak_change_pp']))
    name = case['case']
    target, _, _, _ = fixture(name)
    requirements = DesignRequirements.model_validate(case['requirements'])
    grid = refinement_grid(target, requirements, fine_step)
    objective = objective_arrays(target, requirements, grid)
    columns = {'wavelength_nm': grid}
    cache = {}

    def add_spectrum(label, layers):
        key = tuple((layer['material'], layer['thickness_nm'], layer['coherent']) for layer in layers)
        if key not in cache:
            cache[key] = native_rt([Layer.model_validate(layer) for layer in layers], grid)
        for channel, response in zip('RT', cache[key]):
            columns[f'{label}_{channel}'] = response

    add_spectrum('seed', pair['seed_layers'])
    for arm_name in ARMS:
        for version, detail in pair['arms'][arm_name]['versions'].items():
            if version != 'seed':
                add_spectrum(f'{arm_name}_{version}', detail['layers'])
    for i, channel in enumerate('RT'):
        used = objective['weights'][i] > 0
        columns[f'target_{channel}'] = objective['raw'][i]
        columns[f'requirement_{channel}'] = np.where(used, objective['values'][i], np.nan)
        columns[f'tolerance_{channel}'] = np.where(used, objective['tolerance'][i], np.nan)
    stem = f"spectra-{name}-{pair['seed']}"
    np.savetxt(destination / f'{stem}.csv', np.column_stack(list(columns.values())), delimiter=',',
               header=','.join(columns), comments='', fmt='%.12g')

    channel = 'T' if requirements.enabled_t else 'R'
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.2), layout='constrained')
    bands = [band for band in requirements.bands if band.channel == channel and band.kind != 'ignore']
    for ax in axes:
        ax.plot(grid, 100 * columns[f'requirement_{channel}'], '--', color='#14171c', label='Requirement')
        ax.plot(grid, 100 * columns[f'seed_{channel}'], color='#808a98', label='Seed', linewidth=1)
        for (arm, label), color, style in zip(ARMS.items(), COLORS, ('-', (0, (4, 2)))):
            ax.plot(grid, 100 * columns[f'{arm}_best_{channel}'], color=color, linestyle=style, label=label)
        for band in bands:
            ax.axvspan(band.start_nm, band.end_nm, color='#8899ab', alpha=.12)
        ax.set(xlabel='Wavelength (nm)', ylabel=f'{channel} (%)', ylim=(-2, 102))
        ax.grid(alpha=.19)
    start, end = min(b.start_nm for b in bands), max(b.end_nm for b in bands)
    padding = (end - start) * .05
    axes[1].set_xlim(start - padding, end + padding)
    axes[0].legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncols=4, frameon=False)
    fig.suptitle(f"{CASE_NAMES[name]} · seed {pair['seed']}")
    save_plot(fig, destination, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.benchmark.read_text(encoding='utf-8'))
    if not report.get('complete'):
        parser.error('benchmark must be complete')
    args.out.mkdir(parents=True, exist_ok=True)
    overview(export_tables(report, args.out), args.out)
    for case in report['results']:
        spectra(case, report['design']['independent_step_nm'], args.out)


if __name__ == '__main__':
    main()
