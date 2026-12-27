"""Prespecified optical templates for the source-comparison benchmark."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from app.schemas.models import Layer


GENERATION_LAYER_CAP = 20
TITANIA_SILICA = (('TiO2', 2.30), ('SiO2', 1.46))
HAFNIA_SILICA = (('HfO2', 2.0), ('SiO2', 1.46))


def quarter_wave_pairs(centers_nm: Iterable[float], materials=TITANIA_SILICA) -> list[Layer]:
    return [Layer(material=material, thickness_nm=float(center / (4 * index)))
            for center in centers_nm for material, index in materials]


def physical_template(case: str) -> list[Layer]:
    """Build the initial stack from the declared design, without scoring a spectrum."""
    if case == 'broadband-mirror':
        return quarter_wave_pairs(np.linspace(480., 790., 9))
    if case == 'dual-band':
        # Five pairs at the midpoint of each reflection band (493–563,
        # 833–915 nm), with the scored 680–698 nm interval between them.
        return quarter_wave_pairs([530.] * 5 + [874.] * 5)
    if case == 'narrow-bandpass':
        mirror = quarter_wave_pairs([695.] * 3)
        cavity = Layer(material='TiO2', thickness_nm=695. / (2 * 2.30))
        return [*mirror, cavity, *mirror[::-1]]
    if case == 'asymmetric-hafnia-holdout':
        left = quarter_wave_pairs((798.5, 804.75, 811.), HAFNIA_SILICA)
        right = quarter_wave_pairs((823.6, 830.4, 837.2, 844.), HAFNIA_SILICA)
        cavity = Layer(material='HfO2', thickness_nm=810. / (2 * 2.0))
        return [*left, cavity, *right[::-1]]
    raise ValueError(f'Unknown physical seed case: {case}')


def physical_seed(case: str, seed: int, max_layers: int = GENERATION_LAYER_CAP) -> list[Layer]:
    """Apply the prior ±7% layerwise perturbation. This consumes zero TMM evaluations."""
    if not 1 <= max_layers <= GENERATION_LAYER_CAP:
        raise ValueError(f'Physical seed max_layers must be between 1 and {GENERATION_LAYER_CAP}')
    template = physical_template(case)
    if len(template) > max_layers:
        raise ValueError(f'The {case} physical template needs {len(template)} layers')
    scale = np.random.default_rng(seed).uniform(.93, 1.07, len(template))
    layers = [Layer(material=layer.material, thickness_nm=float(layer.thickness_nm * factor))
              for layer, factor in zip(template, scale)]
    if any(not 10. <= layer.thickness_nm <= 500. for layer in layers):
        raise ValueError(f'The {case} physical seed violates the 10–500 nm layer bounds')
    if sum(layer.thickness_nm for layer in layers) > 10_000.:
        raise ValueError(f'The {case} physical seed violates the 10000 nm total thickness bound')
    return layers
