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


@pytest.mark.parametrize("o", [2, 3, 4, 6, 10])
def test_sur_echantillonnage_pair_ou_impair_centrage(o):
    """PSF centrosymétrique (modes pairs, jitter, sans filé) : la PSF du
    détecteur est symétrique autour du pixel central ; la PSF fine l'est
    autour de l'échantillon ``n·o // 2`` (origine de la convolution) ; un
    carré lumineux couvrant exactement un pixel donne une image symétrique
    autour de ce pixel, pour ``o`` pair comme impair."""
    kw = dict(zernike={4: 0.12, 6: 0.04, 11: 0.02}, obscuration=0.3, jitter_sigma=0.2, size=11, oversample=o)
    det = optical_psf(1.0, **kw)
    np.testing.assert_allclose(det, det[::-1, ::-1], atol=1e-14)
    h = optical_psf_fine(1.0, **kw)
    assert h.shape == (11 * o, 11 * o)
    s0 = (11 * o + 1) % 2                    # taille paire : symétrie autour de l'indice n·o // 2
    np.testing.assert_allclose(h[s0:, s0:], h[s0:, s0:][::-1, ::-1], atol=1e-14)
    n, r = 41, 20
    scene = np.zeros((n * o, n * o))
    scene[r * o : (r + 1) * o, r * o : (r + 1) * o] = 1.0
    y = simulate_sensor_image(scene, h, o)[r - 8 : r + 9, r - 8 : r + 9]
    np.testing.assert_allclose(y, y[::-1, ::-1], atol=1e-12)


def test_psf_du_detecteur_converge_avec_le_sur_echantillonnage():
    """La somme des blocs approche l'intégrale sur le pixel (règle du point
    milieu) : écart à une grille très fine en O(1/o²), pairs et impairs
    confondus. Borne : 0,25 / o², au-dessus de l'écart mesuré (0,19 à 0,20 /
    o² de o = 3 à 10 pour ce front d'onde). Pour ``o`` pair, une PSF du
    détecteur décalée d'un demi-échantillon fin (centrée sur un échantillon
    et non sur le pixel) s'écarterait en O(1/o), au-dessus de la borne."""
    rng = np.random.default_rng(SEED)
    z = {4: 0.1, 5: 0.03, 7: 0.02, 8: -0.03, 11: 0.02}
    z = {j: a * rng.uniform(0.5, 1.5) for j, a in z.items()}
    kw = dict(zernike=z, obscuration=0.3, jitter_sigma=0.3, size=15)
    ref = optical_psf(1.0, oversample=21, **kw)
    for o in range(3, 11):
        h = optical_psf(1.0, oversample=o, **kw)
        assert np.linalg.norm(h - ref) / np.linalg.norm(ref) < 0.25 / o**2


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
