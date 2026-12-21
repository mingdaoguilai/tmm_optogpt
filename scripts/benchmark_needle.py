"""Pair fixed-topology and needle refinement on saved-in-memory OptoGPT seeds.

Run from the repository root: python -m scripts.benchmark_needle
Each stdout line is JSON. All spectra use the workbench's normal-incidence
mixed-coherence TMM and the same substrate and material data.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.schemas.models import (
    DesignRequirements, ManufacturingConstraints, RefinementSettings, SpectralBand, TargetSpectrum,
)
from app.services import refinement_service
from app.services.design_service import prepare_design
from app.services.evaluation_service import evaluate_candidate, target_vector
from app.services.optogpt_service import optogpt_service
from app.services.refinement_service import ranking, refine_candidates, refinement_grid


@dataclass(frozen=True)
class Case:
    channel: str
    bands: tuple[tuple[float, float, str, float, float], ...]

    def design(self):
        # Outline the specified bands for OptoGPT and interpolate through
        # the unscored transition regions. R+T=1 is only a model input hint.
        x = [400.]
        y = [self.bands[0][3]]
        for start, end, _, value, _ in self.bands:
            if start > x[-1]:
                x.append(start)
                y.append(value)
            x.append(end)
            y.append(value)
        if x[-1] < 1100:
            x.append(1100.)
            y.append(y[-1])
        complement = [1. - value for value in y]
        target = TargetSpectrum(wavelengths_nm=x,
            reflectance=y if self.channel == 'R' else complement,
            transmittance=y if self.channel == 'T' else complement)
        rules = DesignRequirements(scope='bands', enabled_r=self.channel == 'R',
            enabled_t=self.channel == 'T', bands=[
                SpectralBand(channel=self.channel, start_nm=lo, end_nm=hi,
                    kind=kind, value=value, tolerance=tolerance)
                for lo, hi, kind, value, tolerance in self.bands])
        return target, rules


CASES = {
    'high-reflector': Case('R', ((620, 850, 'minimum', .98, 0),)),
    'bandpass': Case('T', ((420, 500, 'maximum', .10, 0),
                           (570, 650, 'minimum', .85, 0),
                           (740, 1020, 'maximum', .10, 0))),
    'dual-band': Case('R', ((495, 565, 'minimum', .90, 0),
                            (620, 720, 'maximum', .15, 0),
                            (790, 935, 'minimum', .90, 0))),
    'beamsplitter': Case('T', ((400, 780, 'match', .50, .02),)),
}


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


def optimize(candidate, target, requirements, limits, settings, seed):
    # Count physical calls at the shared TMM boundary. This includes dense
    # baseline/proposal checks and numerical Jacobians, unlike SciPy nfev.
    physical = refinement_service._simulate_polarization
    calls = 0
    layer_points = 0

    def counted(request, grid, *args, **kwargs):
        nonlocal calls, layer_points
        calls += 1
        layer_points += len(request.layers) * len(grid)
        return physical(request, grid, *args, **kwargs)

    started = time.perf_counter()
    with patch.object(refinement_service, '_simulate_polarization', side_effect=counted):
        result, = refine_candidates([candidate], target, requirements, limits, settings, seed, 1)
    return result, {'seconds': time.perf_counter() - started, 'tmm_calls': calls,
                    'layer_wavelength_points': layer_points}


def audit(candidate, target, requirements, limit):
    # Add an independent shifted grid (400.25 ...), a finer uniform grid,
    # and original band endpoints. Keep both methods on exactly this union.
    original = candidate.simulation.wavelengths_nm
    grid = np.unique(np.r_[original, np.arange(400., 1100.1, .5),
                           np.arange(400.25, 1100., .5)])
    checked = evaluate_candidate(candidate.tokens, target, requirements=requirements,
        layers=candidate.layers, grid=grid)
    return {
        'average_violation': checked.requirement_score,
        'max_violation': checked.max_violation,
        'pass_rate': checked.pass_rate,
        'peak_limit_met': checked.max_violation <= limit + 1e-8,
        'selection_grid_max_violation': candidate.max_violation,
        'verification_points': len(grid),
        'bands': checked.band_metrics,
        'layers': [layer.model_dump() for layer in checked.layers],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', nargs='+', default=list(CASES), choices=list(CASES))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--samples', type=int, default=24)
    parser.add_argument('--seconds', type=float, default=12.,
                        help='Shared wall-clock cap per policy, in seconds')
    parser.add_argument('--peak-limit-pp', type=float, default=1.,
                        help='Audit-only maximum violation per key band, in percentage points')
    args = parser.parse_args()
    if args.samples < 1 or not 1 <= args.seconds <= 3600 or not 0 <= args.peak_limit_pp <= 100:
        parser.error('Require positive samples, seconds in [1,3600], and peak-limit-pp in [0,100]')

    limits = ManufacturingConstraints()
    # The fixed arm can use its time for more starts. Keep per-arm call caps
    # above the wall-clock budget whenever possible, while reporting actual use.
    fixed = RefinementSettings(enabled=True, candidate_count=1, starts=2,
                               max_evaluations=2000, time_budget_s=args.seconds)
    needle = fixed.model_copy(update={'needle_rounds': 2, 'needle_max_evaluations': 2000})
    optogpt_service.load()
    emit({'record': 'config', 'device': str(optogpt_service.device),
          'python': platform.python_version(), 'checkpoint': Path(optogpt_service.model_path).name,
          'args': vars(args), 'constraints': limits.model_dump(), 'fixed': fixed.model_dump(),
          'needle': needle.model_dump()})

    for name in args.targets:
        target, rules = CASES[name].design()
        model_target = TargetSpectrum.model_validate(prepare_design(target, rules)['model_target'])
        fine = refinement_grid(target, rules, fixed.verification_step_nm)
        pairs = []
        for i, seed in enumerate(args.seeds):
            search = optogpt_service.generate_many(target_vector(model_target), candidate_count=1, max_layers=20,
                sample_count=args.samples, seed_count=1, top_k=10, temperature=.85,
                beam_width=3, seed=seed, constraints=limits)
            candidates = [evaluate_candidate(tokens, target, requirements=rules, grid=fine)
                          for tokens in search['structures']]
            candidate = min(candidates, key=ranking)
            pair = {'record': 'pair', 'target': name, 'seed': seed, 'tokens': candidate.tokens,
                    'unique_seeds': len(candidates), 'seed_layers': candidate.layer_count}
            # Alternate run order to reduce systematic warmup/order bias.
            policies = [('fixed', fixed), ('needle', needle)]
            if i % 2:
                policies.reverse()
            for label, settings in policies:
                result, work = optimize(candidate, target, rules, limits, settings, seed)
                report = result.refinement or {}
                topology = report.get('needle', {})
                pair[label] = {**work, **audit(result, target, rules, args.peak_limit_pp / 100.),
                               'layers_count': result.layer_count, 'fixed_status': report.get('status'),
                               'needle_stop': topology.get('status'),
                               'accepted_insertions': len(topology.get('rounds', []))}
            emit(pair)
            pairs.append(pair)

        metrics = ('average_violation', 'max_violation', 'pass_rate', 'seconds',
                   'layers_count', 'tmm_calls', 'layer_wavelength_points')
        emit({'record': 'summary', 'target': name, 'pairs': len(pairs),
              'needle_average_wins': sum(p['needle']['average_violation'] <
                  p['fixed']['average_violation'] - 1e-8 for p in pairs),
              'needle_peak_regressions': sum(p['needle']['max_violation'] >
                  p['fixed']['max_violation'] + 1e-8 for p in pairs),
              **{label: {**{key: statistics.median(p[label][key] for p in pairs) for key in metrics},
                         'peak_limit_passes': sum(p[label]['peak_limit_met'] for p in pairs)}
                 for label in ('fixed', 'needle')}})


if __name__ == '__main__':
    main()
