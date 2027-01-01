import unittest

import numpy as np

from app.schemas.models import DesignRequirements, TargetSpectrum
from app.services.narrow_peak_service import identify_narrow_peak


class NarrowPeakTests(unittest.TestCase):
    def setUp(self):
        self.wave = np.linspace(680, 700, 401)
        self.requirements = DesignRequirements(scope='bands', enabled_r=False, bands=[
            {'channel': 'T', 'kind': 'match', 'start_nm': 685, 'end_nm': 695, 'tolerance': .01}
        ])

    def target(self, transmission):
        return TargetSpectrum(wavelengths_nm=self.wave.tolist(), reflectance=np.zeros_like(self.wave).tolist(),
                              transmittance=list(transmission))

    def transmission(self, center, width=1.2):
        return .04 + .88 * np.exp(-4 * np.log(2) * ((self.wave - center) / width)**2)

    def test_single_peak_densifies_grid_and_weights_its_shape(self):
        peak = identify_narrow_peak(self.target(self.transmission(690.15)), self.requirements)
        self.assertIsNotNone(peak)
        self.assertAlmostEqual(peak.wavelength_nm, 690.15)
        self.assertAlmostEqual(peak.width_nm, 1.2, places=2)
        grid = peak.grid([685., 695.])
        self.assertIn(peak.wavelength_nm, grid)
        self.assertLessEqual(np.diff(grid[(grid >= peak.left_nm) & (grid <= peak.right_nm)]).max(), .125)
        self.assertGreater(peak.weighting([peak.wavelength_nm])[0], peak.weighting([685.])[0])

    def test_flat_transmission_and_misplaced_peaks_do_not_pass(self):
        peak = identify_narrow_peak(self.target(self.transmission(690.15)), self.requirements)
        good = peak.measure(self.wave, self.transmission(690.2))
        shifted = peak.measure(self.wave, self.transmission(691.15))
        flat = peak.measure(self.wave, np.full_like(self.wave, .90))
        self.assertTrue(good.usable)
        self.assertTrue(shifted.repairable)
        self.assertFalse(shifted.usable)
        self.assertFalse(flat.usable)
        self.assertFalse(flat.repairable)
        self.assertFalse(peak.protects(good, flat))
        self.assertTrue(peak.protects(flat, good))

    def test_multiple_peaks_and_unscored_transmission_stay_out_of_automatic_branch(self):
        multiple = self.transmission(687) + self.transmission(693) - .04
        self.assertIsNone(identify_narrow_peak(self.target(multiple), self.requirements))
        reflection_only = DesignRequirements(enabled_t=False)
        self.assertIsNone(identify_narrow_peak(self.target(self.transmission(690)), reflection_only))
