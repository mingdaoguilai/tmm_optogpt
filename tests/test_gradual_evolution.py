import time
import unittest
from unittest.mock import patch

import numpy as np

from app.schemas.models import (
    DesignRequirements, Layer, ManufacturingConstraints, RefinementSettings, TargetSpectrum,
)
from app.services import gradual_evolution_service as evolution
from app.services.evaluation_service import evaluate_candidate
from app.services.evolution_admission import select_audited_branch


class GradualEvolutionTest(unittest.TestCase):
    def setUp(self):
        self.layers = [Layer(material='TiO2', thickness_nm=70)]
        self.grid = np.array([400., 1100.])
        self.target = TargetSpectrum(wavelengths_nm=self.grid.tolist(), reflectance=[.8, .8],
                                     transmittance=[.2, .2])
        self.rules = DesignRequirements(enabled_t=False)
        self.constraints = ManufacturingConstraints()
        self.settings = RefinementSettings(enabled=True, starts=1, needle_rounds=2, needle_max_evaluations=80)

    def candidate(self, layers, reflectance):
        return evaluate_candidate(['TiO2_70'], self.target, requirements=self.rules, layers=layers,
            grid=self.grid, physical={'R': np.full(2, reflectance), 'T': np.full(2, 1 - reflectance)})

    def exercise_growth(self, needle_reflectance, select_final=None):
        checkpoint = self.candidate(self.layers, .4)
        grown = [*self.layers, Layer(material='SiO2', thickness_nm=125)]
        trial = evolution.GrowthTrial('insert', 1, 'SiO2', 125, grown)

        def simulate(stack, thicknesses):
            return {'R': np.full(len(stack.grid), .38), 'T': np.full(len(stack.grid), .62)}

        def fit(candidate, *args, **kwargs):
            return candidate.model_copy(update={'refinement': {'status': 'unchanged', 'solver_runs': []}})

        def resume(candidate, *args):
            self.assertGreater(candidate.requirement_score, checkpoint.requirement_score)
            result = self.candidate(candidate.layers, needle_reflectance)
            return result.model_copy(update={'refinement': {'needle': {
                'status': 'no_descent', 'evaluations': 1, 'rounds': []}}})

        with patch.object(evolution, 'growth_trials', return_value=[trial]), \
                patch.object(evolution.refinement_service.CachedStack, 'simulate', simulate), \
                patch.object(evolution.refinement_service, 'refine_one', fit), \
                patch.object(evolution, 'refine_with_needles', side_effect=resume):
            result, trace = evolution.refine_with_gradual_evolution(checkpoint, self.target,
                self.rules, self.constraints, self.settings, time.monotonic() + 5, select_final=select_final)
        self.assertEqual(trace['evaluations'], 3)
        return checkpoint, result, trace

    def test_temporary_regression_can_escape_through_needle_restart(self):
        checkpoint, result, trace = self.exercise_growth(.5)
        self.assertLess(result.requirement_score, checkpoint.requirement_score)
        self.assertEqual(trace['winner']['stage'], 'needle_restart')

    def test_rollback_keeps_checkpoint_if_restart_is_worse(self):
        checkpoint, result, trace = self.exercise_growth(.39)
        self.assertIs(result, checkpoint)
        self.assertEqual(trace['status'], 'rolled_back')
        self.assertIsNone(trace['winner'])

    def test_audited_admission_can_override_the_search_winner(self):
        def reject(checkpoint, finalists):
            self.assertEqual(list(finalists), [0])
            self.assertLess(finalists[0].requirement_score, checkpoint.requirement_score)
            return None

        checkpoint, result, trace = self.exercise_growth(.5, select_final=reject)
        self.assertIs(result, checkpoint)
        self.assertEqual(trace['search_winner']['stage'], 'needle_restart')
        self.assertEqual(trace['status'], 'rolled_back')
        self.assertIsNone(trace['winner'])

    def test_audited_admission_checks_every_band_before_ranking_mean(self):
        def audit(mean, peaks):
            return {'mean_violation_pp': mean, 'max_violation_pp': max(peaks), 'pass_rate': .1,
                    'layers': 9, 'bands': [{'channel': 'R', 'start_nm': start, 'end_nm': start + 30,
                        'kind': 'match', 'max_violation': peak / 100}
                        for start, peak in zip((400, 600), peaks)]}

        checkpoint = audit(5., [4., 12.])
        small_peak_regression = audit(2., [4.1, 8.])
        lower_band_peaks = audit(4., [3., 11.])
        winner, comparison = select_audited_branch(checkpoint,
            {0: small_peak_regression, 1: lower_band_peaks})
        self.assertEqual(winner, 1)
        self.assertFalse(comparison[0]['protects_quality'])
        self.assertTrue(comparison[1]['gains_quality'])

    def test_growth_respects_thickness_lock_and_layer_cap(self):
        layers = [*self.layers, Layer(material='SiO2', thickness_nm=80)]
        constraints = ManufacturingConstraints(layers=[{'index': 1, 'thickness_nm': 70}])
        settings = self.settings.model_copy(update={'needle_max_layers': 2})
        trials = list(evolution.growth_trials(layers, constraints, settings, 700))
        self.assertTrue(trials)
        for trial in trials:
            self.assertEqual(len(trial.layers), 2)
            self.assertEqual(trial.layers[0], layers[0])
            self.assertGreater(trial.layers[1].thickness_nm, layers[1].thickness_nm)
