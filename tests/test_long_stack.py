import time
import unittest
from unittest.mock import patch

from app.main import create_long_stack_job, get_long_stack_job
from app.schemas.models import CandidateReviewRequest, Layer, LongStackJobRequest, ProjectDocument
from app.services.long_stack_service import run_long_stack
from app.services.optogpt_service import optogpt_service
from app.services.workflow_service import review_candidate


def request():
    return LongStackJobRequest.model_validate({
        'design': {'target': {'wavelengths_nm': [400, 1100], 'reflectance': [.75, .75],
                              'transmittance': [.25, .25]}},
        'options': {'max_layers': 2, 'max_evaluations': 100, 'max_total_thickness_nm': 150},
        'initial_layers': [{'material': 'TiO2', 'thickness_nm': 64.3125},
                           {'material': 'SiO2', 'thickness_nm': 83.0625}],
    })


class LongStackWorkflowTests(unittest.TestCase):
    def test_user_stack_job_round_trips_audited_versions_without_model(self):
        self.assert_job_roundtrip(request())

    def test_fifty_layer_limit_survives_review_adoption_and_project_roundtrip(self):
        baseline = request().model_dump()
        baseline['options'].update(max_layers=50, max_total_thickness_nm=4000, gradual_evolution=False)
        baseline['initial_layers'] = [Layer(material=material, thickness_nm=thickness).model_dump()
                                     for _ in range(25)
                                     for material, thickness in (('TiO2', 64.3125), ('SiO2', 83.0625))]
        self.assert_job_roundtrip(LongStackJobRequest.model_validate(baseline))

    def assert_job_roundtrip(self, settings):
        with patch.object(optogpt_service, 'load', side_effect=AssertionError('The model loaded for a user seed')):
            job = create_long_stack_job(settings)
            deadline = time.monotonic() + 45
            while job['status'] in ('queued', 'running') and time.monotonic() < deadline:
                time.sleep(.02)
                job = get_long_stack_job(job['id'])
        self.assertEqual(job['status'], 'completed', job.get('error'))
        self.assertEqual(job['mode'], 'long_stack')
        self.assertLessEqual(job['budget']['used'], settings.options.max_evaluations)
        candidates = job['result']['candidates']
        self.assertEqual([c['long_stack']['origin'] for c in candidates], ['seed', 'fixed', 'best'])
        self.assertTrue(all(c['total_thickness_nm'] <= settings.options.max_total_thickness_nm
                            and c['layer_count'] <= settings.options.max_layers for c in candidates))
        self.assertEqual(candidates[0]['layers'], [layer.model_dump() for layer in settings.initial_layers])
        best = candidates[-1]
        self.assertEqual(best['layer_count'], len(settings.initial_layers))
        review = review_candidate(CandidateReviewRequest(candidate=best, target=settings.design.target))
        self.assertEqual(best['long_stack'], review['current']['long_stack'])
        self.assertEqual(best['layers'], review['current']['layers'])
        self.assertEqual(len(best['simulation']['wavelengths_nm']), 2801)
        document = ProjectDocument(schema_version=5, inverse_mode='long_stack', long_stack_options=settings.options,
            candidates=candidates, simulation=review['conditions'], adopted_candidate={
                'candidate': review['current'], 'target': settings.design.target,
                'requirements': review['requirements'], 'conditions': review['conditions']})
        restored = ProjectDocument.model_validate_json(document.model_dump_json())
        self.assertEqual(restored.candidates[-1].layers, restored.adopted_candidate.candidate.layers)
        self.assertEqual(restored.candidates[-1].long_stack, document.candidates[-1].long_stack)

    def test_cancellation_preserves_last_audited_version(self):
        snapshot = {}
        cancelled = False

        def update(**changes):
            nonlocal cancelled
            if 'result' in changes:
                snapshot.update(changes['result'])
                cancelled = True

        result = run_long_stack(request(), 'cancel-test', update, lambda: cancelled)
        self.assertEqual(result, 'cancelled')
        seed, best = snapshot['candidates']
        self.assertEqual(best['layers'], seed['layers'])
        self.assertEqual(best['long_stack']['status'], 'cancelled')
