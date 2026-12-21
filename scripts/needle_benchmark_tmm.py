"""Normal-incidence TMM used only by the offline long-stack benchmark."""
from functools import lru_cache

import numpy as np

from app.services.material_service import material_service


@lru_cache(maxsize=16)
def material_grid(grid):
    return {name: material_service.refractive_index(name, grid)
            for name in ('Air', 'Glass_Substrate', 'SiO2', 'TiO2')}


def coherent_rt(indices, propagation):
    """Accumulate a coherent block from the exit interface to the entrance."""
    left, right = indices[:-1], indices[1:]
    reflections = (left - right) / (left + right)
    transmissions = 1 + reflections
    r, t = reflections[-1], transmissions[-1]
    for index in range(len(propagation) - 1, -1, -1):
        phase = propagation[index]
        reflected = r * phase**2
        denominator = 1 + reflections[index] * reflected
        r = (reflections[index] + reflected) / denominator
        t = transmissions[index] * t * phase / denominator
    return np.abs(r)**2, np.abs(t)**2 * (indices[-1].real / indices[0].real)


def simulate(request, grid, polarization, nk_cache=None):
    if (request.incident_material != 'Air' or request.exit_material != 'Air'
            or request.substrate_material != 'Glass_Substrate'
            or request.substrate_coherent or request.angle_deg != 0
            or polarization != 's' or any(not layer.coherent for layer in request.layers)):
        raise ValueError('The offline TMM supports only the benchmark geometry')
    nk = material_grid(tuple(grid)) if nk_cache is None else nk_cache
    indices = np.array([nk['Air'], *(nk[layer.material] for layer in request.layers),
                        nk['Glass_Substrate']])
    if np.any(indices[[0, -1]].imag != 0):
        raise ValueError('The benchmark requires lossless exterior media and substrate')
    thicknesses = np.array([layer.thickness_nm for layer in request.layers])
    phase = np.exp((2j * np.pi / grid) * indices[1:-1] * thicknesses[:, None])
    reflectance, transmission = coherent_rt(indices, phase)
    reverse_r, reverse_t = coherent_rt(indices[::-1], phase[::-1])
    back_r = np.abs((indices[-1] - indices[0]) / (indices[-1] + indices[0]))**2
    # Incoherent round trips in the lossless glass add intensities.
    denominator = 1 - reverse_r * back_r
    return {'R': reflectance + transmission * back_r * reverse_t / denominator,
            'T': transmission * (1 - back_r) / denominator}
