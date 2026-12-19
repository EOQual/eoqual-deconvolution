"""Vignettes de scène et paires simulées (scenes.py)."""
import os

import numpy as np
import pytest

from eoqual.deconvolution.instrument import InstrumentPSFSampler
from eoqual.deconvolution.scenes import SceneTileSampler, SensorSampleGenerator
from eoqual.deconvolution.simulate import simulate_sensor_image

SEED = int(os.environ.get("EOQUAL_TEST_SEED", "0"))


def _scene(n=400, seed=0):
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n)
    k = np.hypot(f[:, None], f[None, :])
    k[0, 0] = 1.0
    x = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) / k**1.5).real
    return (x - x.min()) / (x.max() - x.min())


def test_vignettes_tirees_dans_la_scene():
    im = _scene()
    s = SceneTileSampler([im, np.zeros((10, 10))], tile=32, oversample=5)
    assert len(s.images) == 1                     # image trop petite écartée
    t = s(np.random.default_rng(SEED))
    assert t.shape == (160, 160)
    # la vignette est un extrait de la scène, à une rotation / un retournement près
    variants = [np.rot90(t, -k) for k in range(4)] + [np.rot90(t[:, ::-1], -k) for k in range(4)]
    found = False
    for v in variants:
        r, c = np.unravel_index(np.argmin(np.abs(im - v[0, 0])), im.shape)
        if r + 160 <= im.shape[0] and c + 160 <= im.shape[1] and np.array_equal(im[r:r + 160, c:c + 160], v):
            found = True
    assert found
    with pytest.raises(ValueError):
        SceneTileSampler([np.zeros((10, 10))], tile=32, oversample=5)


def test_paire_simulee_coherente():
    psf = InstrumentPSFSampler(size=11, oversample=5)
    gen = SensorSampleGenerator(SceneTileSampler([_scene()], 32, 5), psf, noise_a=(1e-5, 1e-5),
                                noise_b=(1e-4, 1e-4), bits=12, data_range=(0.0, 1.0))
    smp = gen(np.random.default_rng(SEED))
    assert smp.image.shape == smp.clean.shape == (32, 32)
    np.testing.assert_allclose(smp.clean, simulate_sensor_image(smp.scene, smp.draw.psf_fine, 5))
    # résidu : bruit a + b·L plus quantification (pas² / 12), à 5 incertitudes-types
    res = smp.image - smp.clean
    expected = 1e-5 + 1e-4 * smp.clean.mean() + (1 / 4095) ** 2 / 12
    u = expected * np.sqrt(2 / (res.size - 1))
    assert abs(res.var(ddof=1) - expected) < 5 * u
    with pytest.raises(ValueError):
        SensorSampleGenerator(SceneTileSampler([_scene()], 32, 3), psf)
