"""Vectorized search optics for coherent coatings on incoherent glass."""
import numpy as np


def coherent_rt(indices, propagation):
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


def search_spectrum(stack, thicknesses):
    """Use the workbench's normal-incidence air/glass/air geometry."""
    indices = np.array([stack.nk['Air'], *(stack.nk[layer.material] for layer in stack.layers),
                        stack.nk['Glass_Substrate']])
    if np.any(indices[[0, -1]].imag != 0) or any(not layer.coherent for layer in stack.layers):
        return stack.simulate(thicknesses)
    phase = np.exp((2j * np.pi / stack.grid) * indices[1:-1] * np.asarray(thicknesses)[:, None])
    reflectance, transmission = coherent_rt(indices, phase)
    reverse_r, reverse_t = coherent_rt(indices[::-1], phase[::-1])
    back_r = np.abs((indices[-1] - indices[0]) / (indices[-1] + indices[0]))**2
    denominator = 1 - reverse_r * back_r
    result = {'R': reflectance + transmission * back_r * reverse_t / denominator,
              'T': transmission * (1 - back_r) / denominator}
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ValueError('长膜系搜索得到非有限光谱')
    return result
