"""Identify a single scored transmission resonance and compare its peak shape."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks, peak_widths

from app.services.design_service import objective_arrays
from app.services.tmm_service import interpolate_spectrum


@dataclass(frozen=True)
class PeakFit:
    wavelength_nm: float | None
    height: float
    width_nm: float | None
    center_transmission: float
    left_transmission: float
    right_transmission: float
    usable: bool
    repairable: bool
    score: float

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class NarrowPeak:
    wavelength_nm: float
    height: float
    width_nm: float
    left_nm: float
    right_nm: float
    left_transmission: float
    right_transmission: float
    tolerance: float

    def grid(self, base_grid):
        # Resolve the target center and half-height region on every scoring grid.
        step = min(.125, self.width_nm / 16)
        span = self.right_nm - self.left_nm
        intervals = max(8, int(np.ceil(span / step)))
        fine = np.linspace(self.left_nm, self.right_nm, intervals + 1)
        return np.unique(np.r_[base_grid, fine, self.wavelength_nm])

    def weighting(self, grid):
        """Increase peak and shoulder leverage in thickness trials, keeping the original audit."""
        grid = np.asarray(grid)
        window = (self.left_nm <= grid) & (grid <= self.right_nm)
        center = np.exp(-.5 * ((grid - self.wavelength_nm) / (.35 * self.width_nm)) ** 2)
        left = np.exp(-.5 * ((grid - self.left_nm) / (.35 * self.width_nm)) ** 2)
        right = np.exp(-.5 * ((grid - self.right_nm) / (.35 * self.width_nm)) ** 2)
        return 1. + window * (5. * center + 2. * (left + right))

    def measure(self, grid, transmittance):
        grid = np.asarray(grid)
        transmittance = np.asarray(transmittance)
        left, center, right = map(float, np.interp(
            [self.left_nm, self.wavelength_nm, self.right_nm], grid, transmittance))
        mask = (self.left_nm < grid) & (grid < self.right_nm)
        wave = np.r_[self.left_nm, grid[mask], self.right_nm]
        transmit = np.r_[left, transmittance[mask], right]
        peaks, properties = find_peaks(transmit, prominence=.04)
        if not len(peaks):
            score = 16. + (abs(center - self.height) + abs(left - self.left_transmission)
                           + abs(right - self.right_transmission)) / .10
            return PeakFit(None, float(transmit.max()), None, center, left, right, False, False, score)

        widths = measured_widths(wave, transmit, peaks, properties)
        fits = [self._fit(float(wave[index]), float(transmit[index]), float(width), center, left, right)
                for index, width in zip(peaks, widths)]
        return min(fits, key=lambda fit: (not fit.usable, not fit.repairable, fit.score))

    def _fit(self, wave, height, width, center, left, right):
        displacement = abs(wave - self.wavelength_nm) / self.width_nm
        ratio = width / self.width_nm
        height_error = abs(height - self.height)
        center_error = abs(center - self.height)
        shoulder_error = max(abs(left - self.left_transmission), abs(right - self.right_transmission))
        # These are screening ranges. Full pass/fail is still the pointwise specification.
        height_limit = max(.12, 3 * self.tolerance)
        shoulder_limit = max(.18, 4 * self.tolerance)
        usable = (displacement <= .45 and .50 <= ratio <= 1.80 and height_error <= height_limit
                  and center_error <= height_limit and shoulder_error <= shoulder_limit)
        repairable = (displacement <= 1.5 and .35 <= ratio <= 2.25 and height_error <= 1.5 * height_limit
                      and shoulder_error <= 1.5 * shoulder_limit)
        score = (displacement + abs(np.log(max(ratio, .01))) + height_error / height_limit
                 + center_error / height_limit + shoulder_error / shoulder_limit)
        return PeakFit(wave, height, width, center, left, right, usable, repairable, float(score))

    def protects(self, reference, proposal):
        if reference.usable and not proposal.usable:
            return False
        if reference.wavelength_nm is None:
            return True
        if proposal.wavelength_nm is None:
            return False
        return proposal.score <= reference.score + .15


def measured_widths(wave, transmit, peaks, properties):
    _, _, left, right = peak_widths(transmit, peaks, prominence_data=(
        properties['prominences'], properties['left_bases'], properties['right_bases']))
    samples = np.arange(len(wave))
    return np.interp(right, samples, wave) - np.interp(left, samples, wave)


def identify_narrow_peak(target, requirements):
    """Recognize one prominent, sampled narrow peak in scored T match intervals."""
    if not requirements.enabled_t or requirements.weight_t <= 0:
        return None
    knots = np.asarray(target.wavelengths_nm)
    wave = np.unique(np.r_[knots, [x for b in requirements.bands for x in (b.start_nm, b.end_nm)]])
    wave = wave[(400 <= wave) & (wave <= 1100)]
    objective = objective_arrays(target, requirements, wave)
    active = (objective['weights'][1] > 0) & (objective['kinds'][1] == 0)
    indices = np.flatnonzero(active)
    segments = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    detected = []
    for segment in segments:
        if len(segment) < 5:
            continue
        waves = wave[segment]
        transmit = objective['values'][1, segment]
        peaks, properties = find_peaks(transmit, prominence=.10)
        widths = measured_widths(waves, transmit, peaks, properties)
        for index, width in zip(peaks, widths):
            if width <= 0:
                continue
            center = float(waves[index])
            left = max(float(waves[0]), center - 2 * width)
            right = min(float(waves[-1]), center + 2 * width)
            shoulders = interpolate_spectrum(knots, target.transmittance, [left, right])
            detected.append(NarrowPeak(center, float(transmit[index]), float(width), float(left), float(right),
                                       float(shoulders[0]), float(shoulders[1]),
                                       float(objective['tolerance'][1, segment[index]])))
    if len(detected) == 1 and detected[0].width_nm <= 20:
        return detected[0]
    return None
