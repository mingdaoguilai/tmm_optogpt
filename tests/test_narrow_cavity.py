import unittest

import numpy as np

from app.schemas.models import DesignRequirements, Layer, LayerConstraint, ManufacturingConstraints, TargetSpectrum
from app.services.long_stack_tmm import search_spectrum
from app.services.material_service import material_service
from app.services.narrow_cavity_service import search_narrow_cavity
from app.services.narrow_peak_service import NarrowPeak, identify_narrow_peak
from app.services.refinement_service import CachedStack


def physical(layers, grid):
    return search_spectrum(CachedStack(layers, grid), [layer.thickness_nm for layer in layers])


class NarrowCavityTests(unittest.TestCase):
    def test_builds_a_high_finesse_seed_within_the_cap_and_constraints(self):
        wavelength = 700.
        materials = ('TiO2', 'SiO2')
        indices = {material: material_service.refractive_index(material, [wavelength])[0].real for material in materials}
        mirror = [Layer(material=material, thickness_nm=wavelength / (4 * indices[material]))
                  for material in materials] * 12
        center = Layer(material='TiO2', thickness_nm=2 * mirror[0].thickness_nm)
        reference = [*mirror, center, *mirror[::-1]]
        grid = np.r_[400., np.linspace(695., 705., 5001), 1100.]
        spectrum = physical(reference, grid)
        target = TargetSpectrum(wavelengths_nm=grid.tolist(), reflectance=np.clip(spectrum['R'], 0, 1).tolist(),
                                transmittance=np.clip(spectrum['T'], 0, 1).tolist())
        requirements = DesignRequirements(scope='bands', enabled_r=False, bands=[{'start_nm': 695., 'end_nm': 705.}])
        peak = identify_narrow_peak(target, requirements)
        self.assertIsNotNone(peak)
        lock = LayerConstraint(index=1, material='TiO2', thickness_nm=mirror[0].thickness_nm)
        constraints = ManufacturingConstraints(layers=[lock])
        total_limit = sum(layer.thickness_nm for layer in reference) + 1
        trials = []

        def evaluate(layers, grid):
            self.assertLessEqual(len(layers), 50)
            self.assertLessEqual(sum(layer.thickness_nm for layer in layers), total_limit)
            self.assertEqual(layers[0], mirror[0])
            self.assertTrue(all(10. <= layer.thickness_nm <= 500. for layer in layers))
            trials.append(grid.size)
            return physical(layers, grid)

        result = search_narrow_cavity(peak, materials, constraints, 50, total_limit, evaluate, max_evaluations=36)
        self.assertEqual(result.status, 'candidate')
        self.assertEqual(len(result.layers), 49)
        self.assertEqual(result.cavity_index, 24)
        self.assertEqual(result.evaluations, len(trials))
        self.assertLessEqual(result.evaluations, 36)
        self.assertLess(result.peak_score, .2)

    def test_impossible_material_lock_does_not_call_tmm(self):
        peak = NarrowPeak(680., .92, 1., 678., 682., .05, .05, .01)
        constraints = ManufacturingConstraints(layers=[LayerConstraint(index=3, material='HfO2')])

        def evaluate(*_):
            self.fail('an infeasible material sequence should not reach TMM')

        result = search_narrow_cavity(peak, ('TiO2', 'SiO2'), constraints, 50, 10000, evaluate)
        self.assertEqual(result.status, 'no_feasible_design')
        self.assertEqual(result.layers, [])
        self.assertEqual(result.evaluations, 0)

    def test_passband_free_spectrum_cannot_be_reported_as_a_seed(self):
        peak = NarrowPeak(680., .92, 1., 678., 682., .05, .05, .01)

        def evaluate(layers, grid):
            return {'T': np.full_like(grid, .5)}

        result = search_narrow_cavity(peak, ('TiO2', 'SiO2'), ManufacturingConstraints(), 30, 10000,
                                      evaluate, max_evaluations=7)
        self.assertEqual(result.status, 'no_usable_peak')
        self.assertEqual(result.layers, [])
        self.assertEqual(result.evaluations, 7)

    def test_peak_below_usable_height_is_reported_as_repairable(self):
        peak = NarrowPeak(680., .92, 1., 678., 682., .05, .05, .01)

        def evaluate(layers, grid):
            return {'T': .755 / (1. + 4. * (grid - 680.) ** 2)}

        result = search_narrow_cavity(peak, ('TiO2', 'SiO2'), ManufacturingConstraints(), 30, 10000,
                                      evaluate, max_evaluations=1)
        self.assertEqual(result.status, 'repairable')
        self.assertTrue(result.layers)
        self.assertEqual(result.evaluations, 1)
