import time
import unittest
from unittest.mock import patch

import numpy as np

from app.schemas.models import DesignRequirements, Layer, ManufacturingConstraints, RefinementSettings, TargetSpectrum
from app.services import checkpoint_topology_service
from app.services.evaluation_service import evaluate_candidate
from app.services.gradual_evolution_service import GrowthTrial
from app.services.refinement_service import CachedStack


class CheckpointTopologyTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.asarray([400., 650., 1100.])
        self.target = TargetSpectrum(wavelengths_nm=self.grid.tolist(), reflectance=[.8] * 3,
                                     transmittance=[.2] * 3)
        self.requirements = DesignRequirements()
        self.constraints = ManufacturingConstraints()
        self.settings = RefinementSettings(needle_max_layers=10, max_evaluations=100,
                                           needle_max_evaluations=100)
        self.layers = [Layer(material='SiO2', thickness_nm=70.), Layer(material='TiO2', thickness_nm=80.)]
        self.checkpoint = evaluate_candidate([], self.target, requirements=self.requirements,
            layers=self.layers, grid=self.grid, physical=self.spectrum(self.grid))

    @staticmethod
    def spectrum(grid):
        return {'R': np.full(len(grid), .45), 'T': np.full(len(grid), .55)}

    def insert(self, name, index, thickness):
        layers = [*self.layers[:index], Layer(material=name, thickness_nm=thickness), *self.layers[index:]]
        return GrowthTrial('insert', index, name, thickness, layers)

    def run_search(self, select_final, *, cancelled=lambda: False, simulate_stack=None, **kwargs):
        return checkpoint_topology_service.refine_with_checkpoint_topology(
            self.checkpoint, self.target, self.requirements, self.constraints, self.settings,
            time.monotonic() + 30, cancelled, select_final=select_final,
            simulate_stack=simulate_stack or (lambda stack, _: self.spectrum(stack.grid)),
            optimization_grid=self.grid, selection_grid=self.grid, **kwargs)

    def test_distinct_topologies_get_the_same_allowance_from_one_checkpoint(self):
        trials = [self.insert('Ta2O5', 0, 90.), self.insert('Ta2O5', 0, 70.),
                  self.insert('Ta2O5', 1, 90.), self.insert('HfO2', 1, 90.),
                  self.insert('HfO2', 2, 90.), self.insert('Al2O3', 2, 90.)]
        trials.extend([GrowthTrial('thicken', 0, 'SiO2', 20., self.layers), self.insert('HfO2', 0, 150.)])
        allowances = []
        observed = {}

        def fake_fit(raw, _target, _requirements, _constraints, settings, *_args, simulate, **_kwargs):
            allowances.append((settings.starts, settings.max_evaluations))
            stack = CachedStack(raw.layers, self.grid)
            for _ in range(2):
                simulate(stack, [layer.thickness_nm for layer in raw.layers])
            return raw.model_copy(update={'refinement': {'status': 'unchanged'}})

        def choose(checkpoint, entries):
            self.assertIs(checkpoint, self.checkpoint)
            observed.update(entries)
            return 1

        with patch.object(checkpoint_topology_service, 'growth_trials', return_value=iter(trials)), \
             patch.object(checkpoint_topology_service, 'refine_one', side_effect=fake_fit):
            candidate, trace = self.run_search(choose, max_total_thickness_nm=250.)

        self.assertEqual(trace['eligible_trials'], 6)
        self.assertEqual(trace['screened_trials'], 6)
        self.assertEqual(trace['evaluations'], 6 + 4 * 3)
        self.assertEqual(allowances, [(1, 21)] * 4)
        self.assertEqual(len({tuple(branch['topology']) for branch in trace['branches']}), 4)
        self.assertEqual([branch['allocated'] for branch in trace['branches']], [23] * 4)
        self.assertEqual([branch['used'] for branch in trace['branches']], [3] * 4)
        self.assertEqual(list(observed), [0, 1, 2, 3])
        self.assertIs(candidate, observed[1])
        self.assertEqual(trace['winner'], {'branch': 1, 'stage': 'audited_endpoint'})
        self.assertEqual(self.checkpoint.layers, self.layers)

    def test_native_rejection_returns_checkpoint(self):
        trials = [self.insert('Ta2O5', 0, 70.), self.insert('HfO2', 1, 80.)]
        with patch.object(checkpoint_topology_service, 'growth_trials', return_value=iter(trials)):
            result, trace = self.run_search(lambda *_: None)
        self.assertIs(result, self.checkpoint)
        self.assertEqual(trace['status'], 'rolled_back')
        self.assertIsNone(trace['winner'])
        self.assertLessEqual(trace['evaluations'], self.settings.needle_max_evaluations)

    def test_cancelled_screening_preserves_checkpoint_without_admission(self):
        calls = []

        def simulate(stack, _):
            calls.append(1)
            return self.spectrum(stack.grid)

        def never_admit(*_):
            self.fail('Cancelled search attempted native admission')

        trials = [self.insert('Ta2O5', 0, 70.), self.insert('HfO2', 1, 80.)]
        with patch.object(checkpoint_topology_service, 'growth_trials', return_value=iter(trials)):
            result, trace = self.run_search(never_admit, cancelled=lambda: bool(calls), simulate_stack=simulate)
        self.assertIs(result, self.checkpoint)
        self.assertEqual(trace['status'], 'cancelled')
        self.assertEqual(trace['evaluations'], 1)

    def test_layer_cap_skips_search(self):
        self.settings.needle_max_layers = len(self.layers)
        with patch.object(checkpoint_topology_service, 'growth_trials') as growth:
            result, trace = self.run_search(lambda *_: self.fail('No safe topology can be admitted'))
        growth.assert_not_called()
        self.assertIs(result, self.checkpoint)
        self.assertEqual(trace['status'], 'no_feasible_topology')
        self.assertEqual(trace['evaluations'], 0)
