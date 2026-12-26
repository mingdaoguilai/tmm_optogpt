import unittest

import numpy as np

from app.schemas.models import DesignRequirements, Layer, LayerConstraint, ManufacturingConstraints, TargetSpectrum
from app.services.cavity_seed import align_cavity_seed
from app.services.refinement_service import CachedStack


def native_rt(layers, wavelengths):
    return CachedStack(layers, wavelengths).simulate([layer.thickness_nm for layer in layers])


class CavitySeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mirror = [Layer(material=material, thickness_nm=695 / (4 * index))
                  for _ in range(4) for material, index in [('TiO2', 2.30), ('SiO2', 1.46)]]
        cls.middle = len(mirror)
        cavity = Layer(material='TiO2', thickness_nm=695 / (2 * 2.30))
        aligned = [*mirror, cavity, *mirror[::-1]]
        cls.seed = list(aligned)
        cls.seed[cls.middle] = cavity.model_copy(update={'thickness_nm': cavity.thickness_nm - 8})
        wavelengths = np.linspace(640., 720., 1601)
        physical = native_rt(aligned, wavelengths)
        cls.target = TargetSpectrum(wavelengths_nm=wavelengths.tolist(),
                                    reflectance=physical['R'].tolist(), transmittance=physical['T'].tolist())
        cls.requirements = DesignRequirements(scope='bands', enabled_r=False, bands=[{
            'channel': 'T', 'start_nm': 671., 'end_nm': 691., 'kind': 'match',
        }])

    def test_aligns_a_confirmed_peak_without_changing_other_layers(self):
        trials = []

        def evaluate(layers, wavelengths):
            trials.append(wavelengths.size)
            return native_rt(layers, wavelengths)

        total_limit = sum(layer.thickness_nm for layer in self.seed) + 10
        result = align_cavity_seed(self.seed, self.target, self.requirements, ManufacturingConstraints(),
                                   total_limit, evaluate, max_evaluations=38)
        self.assertEqual(result.status, 'aligned')
        self.assertEqual(result.cavity_index, self.middle)
        self.assertGreater(abs(result.prior_peak_nm - result.target_peak_nm), 3)
        self.assertLess(abs(result.aligned_peak_nm - result.target_peak_nm), .15)
        self.assertEqual(result.evaluations, len(trials))
        self.assertLessEqual(result.evaluations, 38)
        self.assertEqual(sum(size > 1 for size in trials), 2)
        self.assertEqual(result.layers[:self.middle], self.seed[:self.middle])
        self.assertEqual(result.layers[self.middle + 1:], self.seed[self.middle + 1:])
        self.assertEqual(result.layers[self.middle].material, self.seed[self.middle].material)

    def test_locked_or_unconfirmed_cavity_spends_no_budget(self):
        def unexpected_evaluation(*_):
            self.fail('cavity should be skipped without TMM calls')

        lock = [LayerConstraint(index=self.middle + 1, thickness_nm=self.seed[self.middle].thickness_nm)]
        for layers, constraints, requirements, status in [
            (self.seed, ManufacturingConstraints(layers=lock), self.requirements, 'cavity_locked'),
            (self.seed[:-1], ManufacturingConstraints(), self.requirements, 'cavity_unconfirmed'),
            (self.seed, ManufacturingConstraints(), DesignRequirements(enabled_t=False), 'target_unconfirmed'),
        ]:
            with self.subTest(status=status):
                result = align_cavity_seed(layers, self.target, requirements, constraints, 10000, unexpected_evaluation)
                self.assertEqual(result.status, status)
                self.assertEqual(result.layers, layers)
                self.assertEqual(result.evaluations, 0)

    def test_bounds_apply_to_each_probe_and_small_budget(self):
        cavity = self.seed[self.middle]
        limit = sum(layer.thickness_nm for layer in self.seed) + .2
        lock = LayerConstraint(index=self.middle + 1, material=cavity.material, min_nm=cavity.thickness_nm - .2)
        trials = []

        def evaluate(layers, wavelengths):
            trials.append(wavelengths.size)
            self.assertLessEqual(sum(layer.thickness_nm for layer in layers), limit + 1e-10)
            self.assertGreaterEqual(layers[self.middle].thickness_nm, lock.min_nm)
            return native_rt(layers, wavelengths)

        result = align_cavity_seed(self.seed, self.target, self.requirements, ManufacturingConstraints(layers=[lock]),
                                   limit, evaluate, cavity_index=self.middle, max_evaluations=12)
        self.assertEqual(result.status, 'no_alignment')
        self.assertEqual(result.layers, self.seed)
        self.assertEqual(result.evaluations, len(trials))
        self.assertLessEqual(result.evaluations, 12)
