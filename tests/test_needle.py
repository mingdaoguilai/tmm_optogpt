from __future__ import annotations

import time
import unittest
from unittest.mock import patch

import numpy as np

from app.schemas.models import (
    CandidateReviewRequest, DesignRequirements, InverseJobRequest, Layer,
    ManufacturingConstraints, ProjectDocument, RefinementSettings,
    SimulationRequest, TargetSpectrum,
)
from app.services.design_service import objective_arrays
from app.services.evaluation_service import evaluate_candidate
from app.services.job_service import InverseJobManager
from app.services.needle_service import (
    PROBE_NM, InsertionSite, insertion_sites, refine_with_needles, squared_violation,
)
from app.services.refinement_service import CachedStack, refinement_grid, refine_one
from app.services.workflow_service import review_candidate


class NeedleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = DesignRequirements()
        cls.constraints = ManufacturingConstraints()
        cls.settings = RefinementSettings(enabled=True, starts=1, max_evaluations=60,
            needle_rounds=1, needle_max_layers=3, needle_max_evaluations=180)
        grid = np.arange(400., 1101., 5.)
        layers = [Layer(material=m, thickness_nm=d) for m, d in
                  [('SiO2', 55.), ('TiO2', 55.), ('SiO2', 65.)]]
        result = CachedStack(layers, grid).simulate([l.thickness_nm for l in layers])
        cls.target = TargetSpectrum(wavelengths_nm=grid.tolist(),
            reflectance=result['R'].tolist(), transmittance=result['T'].tolist())

    def seed(self):
        return evaluate_candidate(['SiO2_120'], self.target, requirements=self.rules,
            grid=refinement_grid(self.target, self.rules, 2))

    def test_layer_split_and_legacy_absolute_constraints(self):
        layers = [Layer(material='SiO2', thickness_nm=90),
                  Layer(material='TiO2', thickness_nm=100)]
        constraints = ManufacturingConstraints(min_thickness_nm=30,
            layers=[{'index':1, 'thickness_nm':90}])
        sites = list(insertion_sites(layers, constraints, 4))
        self.assertEqual(sites, [InsertionSite(1), InsertionSite(2), InsertionSite(1, 50)])
        split = sites[-1].insert(layers, 'SiO2', 30)
        self.assertEqual(split[0], layers[0])
        self.assertEqual([l.material for l in split], ['SiO2', 'TiO2', 'SiO2', 'TiO2'])
        self.assertEqual(split[1].thickness_nm + split[3].thickness_nm, 100)
        self.assertEqual(list(insertion_sites(layers, constraints, 2)), [])
        self.assertEqual(sites[0].materials(layers, ['SiO2', 'TiO2']), [])

    def test_positive_thickness_difference_converges_and_preserves_base(self):
        # Same material data and thick incoherent substrate for all evaluations.
        layers = self.seed().layers
        grid = np.arange(400., 1101., 5.)
        objective = objective_arrays(self.target, self.rules, grid)
        site = InsertionSite(0, 60)

        def merit(structure):
            physical = CachedStack(structure, grid).simulate([l.thickness_nm for l in structure])
            return squared_violation(physical, objective, 'linear')

        base = merit(layers)
        slopes = [(merit(site.insert(layers, 'TiO2', h)) - base) / h
                  for h in (PROBE_NM * 10, PROBE_NM, PROBE_NM / 10)]
        self.assertLess(slopes[-1], 0)
        self.assertLess(abs(slopes[1] - slopes[2]), abs(slopes[0] - slopes[1]))
        self.assertAlmostEqual(base, merit(site.insert(layers, 'SiO2', 1e-7)), places=9)

    def test_job_changes_topology_and_preserves_recomputable_design(self):
        request = InverseJobRequest(target=self.target, requirements=self.rules, max_layers=1,
            refinement=self.settings, candidate_count=1)
        search = {'structures':[['SiO2_120']], 'provenance':{('SiO2_120',):['test']}, 'summary':{}}
        manager = InverseJobManager()
        manager._jobs['test'] = {'cancel_requested':False, 'status':'queued'}
        try:
            with patch('app.services.job_service.optogpt_service.generate_many', return_value=search):
                manager._run('test', request)
        finally:
            manager._executor.shutdown(wait=True)
        job = manager.get('test')
        self.assertEqual(job['status'], 'completed', job.get('error'))
        project = ProjectDocument(simulation=SimulationRequest(), candidates=job['result']['candidates'],
            refinement_settings=self.settings)
        restored = ProjectDocument.model_validate_json(project.model_dump_json())
        candidate = restored.candidates[0]
        needle = candidate.refinement['needle']
        self.assertTrue(needle['accepted'], needle)
        self.assertGreater(candidate.layer_count, 1)
        self.assertLessEqual(candidate.layer_count, 3)
        self.assertLess(candidate.requirement_score, needle['baseline_requirement_score'] * .5)
        self.assertEqual(candidate.tokens, ['SiO2_120'])
        self.assertLessEqual(needle['evaluations'], self.settings.needle_max_evaluations)
        self.assertTrue(all(10 <= layer.thickness_nm <= 500 for layer in candidate.layers))
        review = review_candidate(CandidateReviewRequest(candidate=candidate,
            target=self.target, requirements=self.rules))
        self.assertEqual(len(review['initial']['layers']), 1)
        self.assertEqual(review['current']['layers'], [l.model_dump() for l in candidate.layers])
        self.assertAlmostEqual(review['current']['requirement_score'], candidate.requirement_score)

    def test_cancel_keeps_dense_baseline_and_counts_probe(self):
        deadline = time.monotonic() + 20
        baseline = refine_one(self.seed(), self.target, self.rules, self.constraints,
            self.settings, 0, deadline, lambda: False, lambda *_: None)
        calls = []
        result = refine_with_needles(baseline, self.target, self.rules, self.constraints, self.settings,
            deadline, cancelled=lambda: len(calls) >= 2, progress=lambda *_: calls.append(1))
        self.assertEqual(result.layers, baseline.layers)
        self.assertEqual(result.refinement['needle']['status'], 'cancelled')
        self.assertEqual(result.refinement['needle']['evaluations'], len(calls))

    def test_twenty_locked_layers_can_gain_a_verified_boundary_layer(self):
        layers = [Layer(material='TiO2' if i % 2 == 0 else 'SiO2', thickness_nm=50 + 10 * (i % 5))
                  for i in range(20)]
        tokens = [f'{layer.material}_{layer.thickness_nm}' for layer in layers]
        truth = [*layers, Layer(material='TiO2', thickness_nm=30)]
        grid = np.arange(400., 1101., 5.)
        physical = CachedStack(truth, grid).simulate([layer.thickness_nm for layer in truth])
        target = TargetSpectrum(wavelengths_nm=grid.tolist(),
            reflectance=physical['R'].tolist(), transmittance=physical['T'].tolist())
        constraints = ManufacturingConstraints(layers=[
            {'index':i, 'material':layer.material, 'thickness_nm':layer.thickness_nm}
            for i, layer in enumerate(layers, 1)])
        baseline = evaluate_candidate(tokens, target, requirements=self.rules,
            grid=refinement_grid(target, self.rules, 2))
        settings = self.settings.model_copy(update={'needle_max_layers':21, 'needle_max_evaluations':100})
        result = refine_with_needles(baseline, target, self.rules, constraints, settings, time.monotonic()+40)
        self.assertEqual(result.layer_count, 21)
        self.assertEqual(result.layers[:20], layers)
        self.assertLess(result.requirement_score, baseline.requirement_score * .2)


if __name__ == '__main__':
    unittest.main()
