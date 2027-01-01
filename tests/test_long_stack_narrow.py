import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from app.main import create_long_stack_job, inverse_job_manager
from app.schemas.models import Layer, LongStackJobRequest
from app.services import long_stack_service, narrow_cavity_service
from app.services.evaluation_service import evaluate_candidate


def transmission(grid):
    return .08 + .76 * np.exp(-.5 * ((np.asarray(grid) - 695.) / 2.) ** 2)


def make_request(seed_source='optogpt', narrow=True):
    grid = np.r_[400., np.arange(630., 761., .5), 1100.]
    transmit = transmission(grid) if narrow else np.full(len(grid), .4)
    return LongStackJobRequest.model_validate({
        'design': {'target': {'wavelengths_nm': grid.tolist(), 'reflectance': (1 - transmit).tolist(),
                             'transmittance': transmit.tolist()},
                   'requirements': {'scope': 'bands', 'enabled_r': False,
                                    'bands': [{'channel': 'T', 'start_nm': 630, 'end_nm': 760,
                                               'tolerance': .01}]}},
        'options': {'seed_source': seed_source, 'max_layers': 50, 'max_evaluations': 400,
                    'gradual_evolution': False},
        'initial_layers': [{'material': 'SiO2', 'thickness_nm': 100}] if seed_source == 'current_stack' else [],
    })


class LongStackNarrowTests(unittest.TestCase):
    def test_missing_checkpoint_job_admission_is_limited_to_narrowband(self):
        model = long_stack_service.optogpt_service
        with patch.object(model, 'model_path', Path('absent-optogpt-checkpoint.pth')), \
             patch.object(inverse_job_manager, 'create', return_value={'status': 'queued'}) as create:
            self.assertEqual(create_long_stack_job(make_request())['status'], 'queued')
            with self.assertRaises(HTTPException) as error:
                create_long_stack_job(make_request(narrow=False))
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(create.call_count, 1)

    def run_job(self, proposals, *, narrow=True, seed_source='optogpt', model_has_peak=False,
                missing=False, cancel_cavity=False, cavity_available=True, needle_flattens=False):
        snapshot = {}
        fit_calls = []
        cavity_calls = []
        cancelled = False
        request = make_request(seed_source, narrow)

        def fake_physical(layers, grid):
            if len(layers) > 20:
                t = transmission(grid) + .10
            else:
                t = transmission(grid) if model_has_peak else np.full(len(grid), .08)
            return {'R': 1 - t, 'T': t}

        def fake_evaluate(tokens, target, *, layers, requirements, grid, physical=None):
            return evaluate_candidate(tokens, target, layers=layers, requirements=requirements, grid=grid,
                physical=fake_physical(layers, grid) if physical is None else physical)

        def fake_fixed(candidate, _target, _rules, _constraints, settings, *_args, **kwargs):
            fit_calls.append((snapshot['stage'], settings.max_evaluations, kwargs.get('objective_weighting'),
                              kwargs.get('candidate_ranking')))
            return candidate.model_copy(update={'refinement': {'status': 'unchanged'}})

        def fake_needle(candidate, target, rules, *_args, **_kwargs):
            if needle_flattens:
                flat_layers = [Layer(material='SiO2', thickness_nm=90)]
                candidate = fake_evaluate([], target, requirements=rules, layers=flat_layers,
                                          grid=np.asarray(candidate.simulation.wavelengths_nm))
            return candidate.model_copy(update={'refinement': {'needle': {'status': 'no_feasible_sites'}}})

        def fake_cavity(peak, materials, _constraints, cap, thickness_limit, evaluate, *, max_evaluations):
            nonlocal cancelled
            cavity_calls.append((cap, tuple(materials), thickness_limit, max_evaluations))
            if not cavity_available:
                return narrow_cavity_service.NarrowCavityResult()
            layers = [Layer(material=materials[i % len(materials)], thickness_nm=83) for i in range(21)]
            cancelled = cancel_cavity
            evaluate(layers, peak.grid(np.arange(400., 1101.)))
            return narrow_cavity_service.NarrowCavityResult(layers=layers, status='candidate',
                                                            evaluations=1, cavity_index=10, peak_score=1.)

        generated = {'structures': proposals, 'provenance': {tuple(p): ['sampling'] for p in proposals}, 'summary': {}}
        f_gate = (lambda *_: {'gains_quality': True}) if needle_flattens else long_stack_service.compare_audits
        with patch.object(long_stack_service, 'evaluate_candidate', side_effect=fake_evaluate), \
             patch.object(long_stack_service, 'search_spectrum', side_effect=lambda stack, _: fake_physical(stack.layers, stack.grid)), \
             patch.object(long_stack_service, 'compare_audits', side_effect=f_gate), \
             patch.object(long_stack_service, 'refine_one', side_effect=fake_fixed), \
             patch.object(long_stack_service, 'refine_with_needles', side_effect=fake_needle), \
             patch.object(narrow_cavity_service, 'search_narrow_cavity', side_effect=fake_cavity), \
             patch.object(long_stack_service.optogpt_service, 'generate_many', return_value=generated,
                          side_effect=FileNotFoundError() if missing else None) as generate:
            status = long_stack_service.run_long_stack(request, 'narrow-test',
                                                       lambda **changes: snapshot.update(changes), lambda: cancelled)
        result = snapshot['result']
        return status, result, cavity_calls, fit_calls, generate.call_count

    def test_cavity_is_actual_seed_even_when_flat_model_has_lower_mean_error(self):
        status, result, calls, _, _ = self.run_job([['SiO2_100']])
        self.assertEqual(status, 'completed')
        self.assertEqual(calls, [(50, ('SiO2', 'TiO2'), 10000., 96)])
        seed = result['candidates'][0]
        self.assertEqual(seed['layer_count'], 21)
        self.assertEqual(seed['long_stack']['source'], 'physical_cavity')
        self.assertEqual(seed['tokens'], [])
        summary = result['search_summary']['narrow_peak']
        self.assertEqual(summary['selected_source'], 'physical_cavity')
        self.assertFalse(summary['raw_model_reference']['peak']['usable'])
        self.assertTrue(summary['best_peak']['usable'])
        self.assertLess(summary['raw_model_reference']['metrics']['mean_violation_pp'],
                        100 * seed['requirement_score'])
        cavity_phase = next(p for p in result['budget_trace']['phases'] if p['stage'] == 'narrow_cavity')
        self.assertEqual(cavity_phase['used'], 2)

    def test_distinct_model_topologies_share_equal_short_refinement_budgets(self):
        proposals = [['SiO2_100', 'TiO2_100'], ['SiO2_110', 'TiO2_100'],
                     ['TiO2_100', 'SiO2_100'], ['Ta2O5_100']]
        status, result, cavity_calls, fit_calls, _ = self.run_job(proposals, model_has_peak=True)
        self.assertEqual(status, 'completed')
        self.assertEqual(cavity_calls, [])
        summary = result['search_summary']['narrow_peak']
        self.assertEqual(summary['selected_source'], 'optogpt')
        self.assertEqual(summary['status'], 'peak_ready')
        self.assertTrue(summary['best_peak']['usable'])
        topologies = {tuple(layer['material'] for layer in entry['layers']) for entry in summary['model_shortlist']}
        self.assertEqual(len(summary['model_shortlist']), len(topologies))
        short = [(limit, weights, rank) for stage, limit, weights, rank in fit_calls if stage == 'narrow_seed_fit']
        self.assertEqual(len(short), 3)
        self.assertEqual(len({limit for limit, _, _ in short}), 1)
        self.assertTrue(all(callable(weights) and callable(rank) for _, weights, rank in short))

    def test_missing_weights_or_empty_model_candidates_use_cavity(self):
        for missing, expected in ((True, 'checkpoint_unavailable'), (False, 'no_eligible_candidates')):
            with self.subTest(missing=missing):
                status, result, _, _, _ = self.run_job([], missing=missing)
                self.assertEqual(status, 'completed')
                self.assertEqual(result['candidates'][0]['long_stack']['source'], 'physical_cavity')
                self.assertEqual(result['search_summary']['narrow_peak']['model_status'], expected)

    def test_cancellation_during_cavity_preserves_only_audited_raw_reference(self):
        status, result, _, _, _ = self.run_job([['SiO2_100']], cancel_cavity=True)
        self.assertEqual(status, 'cancelled')
        self.assertEqual([x['long_stack']['origin'] for x in result['candidates']], ['seed', 'best'])
        self.assertEqual(result['candidates'][-1]['tokens'], ['SiO2_100'])
        self.assertEqual(result['search_summary']['narrow_peak']['status'], 'cancelled')
        self.assertEqual(result['budget_trace']['phases'][-1]['stop'], 'cancelled')

    def test_unsuccessful_fallback_reports_unmet_peak_and_keeps_model_reference(self):
        status, result, _, _, _ = self.run_job([['SiO2_100']], cavity_available=False)
        self.assertEqual(status, 'completed')
        diagnostics = result['search_summary']['narrow_peak']
        self.assertEqual(diagnostics['status'], 'peak_unmet')
        self.assertEqual(diagnostics['selected_type'], 'raw_model_reference')
        self.assertEqual(diagnostics['cavity']['status'], 'no_feasible_design')
        self.assertFalse(diagnostics['best_peak']['usable'])

    def test_peak_guard_keeps_usable_seed_even_if_generic_comparison_admits_flat_candidate(self):
        status, result, _, _, _ = self.run_job([['SiO2_100']], needle_flattens=True)
        self.assertEqual(status, 'completed')
        self.assertEqual(result['candidates'][-1]['layer_count'], 21)
        self.assertTrue(result['search_summary']['narrow_peak']['best_peak']['usable'])

    def test_current_stack_and_non_narrow_model_flow_keep_original_paths(self):
        for narrow, source in ((True, 'current_stack'), (False, 'optogpt')):
            with self.subTest(source=source):
                status, result, cavity_calls, fit_calls, generation_calls = self.run_job(
                    [['TiO2_100']], narrow=narrow, seed_source=source)
                self.assertEqual(status, 'completed')
                self.assertEqual(cavity_calls, [])
                self.assertNotIn('narrow_peak', result['search_summary'] or {})
                self.assertTrue(all(weights is None and rank is None for _, _, weights, rank in fit_calls))
                self.assertEqual(generation_calls, int(source == 'optogpt'))
