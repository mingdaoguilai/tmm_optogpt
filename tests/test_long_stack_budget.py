import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.schemas.models import LongStackJobRequest
from app.services import checkpoint_topology_service, long_stack_service
from app.services.evaluation_service import evaluate_candidate


def request(gradual_evolution):
    return LongStackJobRequest.model_validate({
        'design': {'target': {'wavelengths_nm': [400, 1100], 'reflectance': [.75, .75],
                              'transmittance': [.25, .25]}},
        'options': {'max_layers': 20, 'max_evaluations': 100,
                    'max_total_thickness_nm': 5000, 'gradual_evolution': gradual_evolution},
        'initial_layers': [{'material': 'TiO2', 'thickness_nm': 64},
                           {'material': 'SiO2', 'thickness_nm': 83}],
    })


def constant_spectrum(grid):
    return {'R': np.full(len(grid), .5), 'T': np.full(len(grid), .5)}


class LongStackBudgetTests(unittest.TestCase):
    def run_case(self, needle_runs, *, strategy='handoff', gradual=True, multi=False, cancel_continuation=False):
        snapshot = {}
        runs = iter(needle_runs)
        allocations = []
        evolution_allocations = []
        cancelled = False

        def consume(simulate, count):
            for _ in range(count):
                simulate(SimpleNamespace(grid=[400, 1100]), [64, 83])

        def fake_evaluate(tokens, target, *, requirements, layers, grid, physical=None):
            return evaluate_candidate(tokens, target, requirements=requirements, layers=layers, grid=grid,
                                      physical=constant_spectrum(grid) if physical is None else physical)

        def fake_fixed(candidate, *_args, simulate, **_kwargs):
            consume(simulate, 1)
            return candidate.model_copy(update={'refinement': {'status': 'unchanged'}})

        def fake_needle(candidate, _target, _rules, _constraints, settings, *_args, simulate_stack, **_kwargs):
            nonlocal cancelled
            allocations.append(settings.needle_max_evaluations)
            if cancel_continuation and len(allocations) == 2:
                cancelled = True
            stop, used = next(runs)
            consume(simulate_stack, settings.needle_max_evaluations if used is None else used)
            return candidate.model_copy(update={'refinement': {'needle': {'status': stop}}})

        def fake_evolution(candidate, _target, _rules, _constraints, settings, *_args, simulate_stack, **_kwargs):
            evolution_allocations.append(settings.needle_max_evaluations)
            consume(simulate_stack, 4)
            return candidate, {'status': 'rolled_back', 'winner': None}

        def fake_topology(candidate, _target, _rules, _constraints, settings, *_args, simulate_stack, **_kwargs):
            self.assertEqual(len(candidate.simulation.wavelengths_nm), 2801)
            consume(simulate_stack, min(settings.needle_max_evaluations, 3))
            return candidate, {'status': 'rolled_back', 'winner': None, 'branches': []}

        job = request(gradual)
        job.options.checkpoint_multistart = multi
        with patch.object(long_stack_service, 'search_spectrum', side_effect=lambda stack, _: constant_spectrum(stack.grid)), \
             patch.object(long_stack_service, 'evaluate_candidate', side_effect=fake_evaluate), \
             patch.object(long_stack_service, 'refine_one', side_effect=fake_fixed), \
             patch.object(long_stack_service, 'refine_with_needles', side_effect=fake_needle), \
             patch.object(long_stack_service, 'refine_with_gradual_evolution', side_effect=fake_evolution), \
             patch.object(checkpoint_topology_service, 'refine_with_checkpoint_topology', side_effect=fake_topology):
            status = long_stack_service.run_long_stack(job, 'budget-case',
                lambda **changes: snapshot.update(changes), lambda: cancelled, budget_strategy=strategy)

        trace = snapshot['result']['budget_trace']
        self.assertEqual(trace, snapshot['budget_trace'])
        self.assertEqual(sum(phase['used'] for phase in trace['phases']), snapshot['budget']['used'])
        self.assertEqual(sum(phase['audits'] for phase in trace['phases']), snapshot['budget']['audits'])
        self.assertEqual(trace['unused'] + snapshot['budget']['used'], 100)
        self.assertEqual(snapshot['result']['candidates'][-1]['layers'],
                         snapshot['result']['candidates'][0]['layers'])
        return status, trace, allocations, evolution_allocations

    def test_local_limits_handoff_to_needle_then_evolve_only_on_stall(self):
        for stop, initial_used in (('evaluation_limit', 49), ('round_limit', 7)):
            with self.subTest(stop=stop):
                status, trace, needles, evolutions = self.run_case([(stop, initial_used), ('no_descent', 5)])
                self.assertEqual(status, 'completed')
                self.assertEqual(needles, [49, 98 - initial_used])
                self.assertEqual(evolutions, [98 - initial_used - 5])
                self.assertEqual([(p['stage'], p['stop']) for p in trace['phases'][2:]],
                                 [('needle', stop), ('needle_continuation', 'no_descent'),
                                  ('evolution', 'rolled_back')])
                self.assertEqual(trace['stop_reason'], 'rolled_back')

    def test_legacy_keeps_original_local_limit_termination(self):
        status, trace, needles, evolutions = self.run_case([('evaluation_limit', None)], strategy='legacy')
        self.assertEqual(status, 'completed')
        self.assertEqual(needles, [49])
        self.assertEqual(evolutions, [])
        self.assertEqual(trace['unused'], 49)
        self.assertEqual((trace['stop_reason'], trace['stop_scope']), ('evaluation_limit', 'needle'))

    def test_handoff_exhausts_shared_bound_and_reports_global_stop(self):
        status, trace, needles, evolutions = self.run_case([
            ('round_limit', 7), ('round_limit', 8), ('evaluation_limit', None)])
        self.assertEqual(status, 'evaluation_limit')
        self.assertEqual(needles, [49, 91, 83])
        self.assertEqual(evolutions, [])
        self.assertEqual(trace['unused'], 0)
        self.assertEqual((trace['stop_reason'], trace['stop_scope']), ('evaluation_limit', 'job'))

    def test_non_evolution_search_and_target_met_keep_original_flow(self):
        status, trace, needles, evolutions = self.run_case([('evaluation_limit', None)], gradual=False)
        self.assertEqual(status, 'completed')
        self.assertEqual(needles, [98])
        self.assertEqual(evolutions, [])
        status, trace, needles, evolutions = self.run_case([('target_met', 0)])
        self.assertEqual(status, 'completed')
        self.assertEqual(needles, [49])
        self.assertEqual(evolutions, [])
        self.assertEqual(trace['stop_reason'], 'target_met')

    def test_cancelled_during_handoff_does_not_enter_evolution(self):
        status, trace, needles, evolutions = self.run_case([
            ('round_limit', 7), ('no_descent', 1)], cancel_continuation=True)
        self.assertEqual(status, 'cancelled')
        self.assertEqual(needles, [49, 91])
        self.assertEqual(evolutions, [])
        self.assertEqual(trace['phases'][-1]['stop'], 'cancelled')
        self.assertEqual((trace['stop_reason'], trace['stop_scope']), ('cancelled', 'job'))

    def test_multistart_runs_from_an_audited_checkpoint_only_after_needle_stall(self):
        status, trace, needles, evolutions = self.run_case(
            [('no_descent', 5)], gradual=False, multi=True)
        self.assertEqual((status, needles, evolutions), ('completed', [49], []))
        self.assertEqual([(p['stage'], p['used'], p['stop']) for p in trace['phases'][2:]], [
            ('needle', 5, 'no_descent'), ('checkpoint_multistart', 3, 'rolled_back')])
        _, trace, _, _ = self.run_case([('target_met', 0)], gradual=False, multi=True)
        self.assertEqual(trace['phases'][-1]['stage'], 'needle')
