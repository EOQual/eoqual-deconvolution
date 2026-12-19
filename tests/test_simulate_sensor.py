"""Simulateur de capteur avec repliement (simulate_sensor_image)."""
import os

import numpy as np
import pytest

from eoqual.deconvolution.psf import optical_psf, optical_psf_fine
from eoqual.deconvolution.simulate import simulate_sensor_image

SEED = int(os.environ.get("EOQUAL_TEST_SEED", "0"))
KW = dict(zernike={4: 0.12, 6: 0.04, 8: 0.03}, obscuration=0.3, jitter_sigma=0.2, smear_length=0.6,
          smear_angle=np.pi / 2, size=11, oversample=5)


def test_dirac_redonne_optical_psf():
    o, n = 5, 11
    h_fine = optical_psf_fine(1.0, **KW)
    scene = np.zeros((40 * o, 40 * o))
    r, c = 17, 23                                   # pixel du Dirac
    scene[r * o + o // 2, c * o + o // 2] = o**2    # sous-pixel central
    y = simulate_sensor_image(scene, h_fine, o)
    np.testing.assert_allclose(y[r - n // 2 : r + n // 2 + 1, c - n // 2 : c + n // 2 + 1],
                               optical_psf(1.0, **KW), atol=1e-14)
    assert y.sum() == pytest.approx(1.0)


def test_repliement_d_une_sinusoide_au_dela_de_nyquist():
    """Une sinusoïde à 0,7 cycle/pixel (au-delà de Nyquist) ressort à
    0,3 cycle/pixel, d'amplitude |H_fine(0,7)| × transfert de la moyenne
    par blocs (noyau de Dirichlet), comme sur un vrai capteur."""
    o, w, f = 5, 50, 0.7                           # 35 périodes entières
    h_fine = optical_psf_fine(1.0, **KW)
    x = np.arange(w * o)
    scene = np.tile(1.0 + 0.5 * np.cos(2 * np.pi * (f / o) * x), (w * o, 1))
    y = simulate_sensor_image(scene, h_fine, o)
    spec = np.abs(np.fft.fft(y[0] - y[0].mean())) * 2 / w
    k_alias = int(round((1 - f) * w))
    assert spec.argmax() in (k_alias, w - k_alias)
    pad = np.zeros((w * o, w * o))
    hs = h_fine.shape[0]
    pad[:hs, :hs] = h_fine
    pad = np.roll(pad, (-(hs // 2), -(hs // 2)), axis=(0, 1))
    h_f = np.abs(np.fft.fft2(pad)[0, int(round(f / o * w * o))])
    block = abs(np.sin(np.pi * f) / (o * np.sin(np.pi * f / o)))
    assert spec[k_alias] == pytest.approx(0.5 * h_f * block, rel=1e-9)


def test_bruit_a_plus_bL_et_quantification():
    """Variance du bruit sur une scène uniforme : a + b·L à 5 incertitudes-types."""
    o, a, b, level = 3, 4e-4, 2e-3, 0.6
    h_fine = optical_psf_fine(1.0, obscuration=0.3, size=7, oversample=o)
    y = simulate_sensor_image(np.full((300 * o, 300 * o), level), h_fine, o, noise=(a, b), seed=SEED)
    var, n = y.var(ddof=1), y.size
    expected = a + b * level
    u = expected * np.sqrt(2 / (n - 1))
    assert abs(var - expected) < 5 * u
    q = simulate_sensor_image(np.full((30 * o, 30 * o), level), h_fine, o, bits=8, data_range=(0.0, 1.0))
    step = 1 / 255
    np.testing.assert_allclose(q / step, np.round(q / step), atol=1e-9)
    with pytest.raises(ValueError):
        simulate_sensor_image(np.ones((10, 10)), h_fine, 3)
    with pytest.raises(ValueError):
        simulate_sensor_image(np.ones((30, 30)), h_fine, 3, bits=8)
