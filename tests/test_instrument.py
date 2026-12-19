"""Tirage de PSF d'instrument (InstrumentPSFSampler)."""
import os

import numpy as np
import pytest

from eoqual.deconvolution.instrument import InstrumentPSFSampler
from eoqual.deconvolution.psf import optical_psf

SEED = int(os.environ.get("EOQUAL_TEST_SEED", "0"))


def test_tirage_psf_conforme_aux_parametres():
    s = InstrumentPSFSampler(sampling=(0.9, 1.1), band=(0.85, 1.15), band_samples=3, spiders=4,
                             spider_width=0.02, size=11, oversample=5)
    d = s(np.random.default_rng(SEED))
    assert s.modes == list(range(4, 16)) and list(d.zernike) == s.modes
    assert min(d.nuisance) == 16 and max(d.nuisance) == 36
    assert d.psf.shape == (11, 11) and d.psf_fine.shape == (55, 55)
    np.testing.assert_allclose(d.psf, optical_psf(d.sampling, **s.psf_kwargs(d)), atol=1e-6)   # float32
    assert all(lo <= d.zernike[j] <= hi for j, (lo, hi) in s._zernike.items())
    np.testing.assert_allclose(d.sampling / d.sampling[1], [0.85, 1.0, 1.15])
    # même graine, même tirage
    d2 = s(np.random.default_rng(SEED))
    np.testing.assert_array_equal(d.psf, d2.psf)


def test_valeurs_nominales_et_vraies_hors_optique():
    """Erreur vraie − nominale : moyenne nulle et écart-type ``uncertainty``
    à 5 incertitudes-types (loin de la troncature à 0)."""
    s = InstrumentPSFSampler(known={"jitter": (0.5, 0.8)}, uncertainty={"jitter": 0.05})
    rng = np.random.default_rng(SEED)
    n = 4000
    err = np.array([(lambda d: d.true["jitter"] - d.known["jitter"])(s.draw_parameters(rng)) for _ in range(n)])
    assert abs(err.mean()) < 5 * 0.05 / np.sqrt(n)
    assert abs(err.std(ddof=1) - 0.05) < 5 * 0.05 / np.sqrt(2 * (n - 1))
    d = s.draw_parameters(rng)
    assert d.known["smear"] == d.true["smear"] == 0.0          # absente : nulle et exacte


def test_validations():
    with pytest.raises(ValueError):
        InstrumentPSFSampler(zernike={4: (0, 0.1)}, nuisance={4: (0, 0.01)})
    with pytest.raises(ValueError):
        InstrumentPSFSampler(known={"vent": (0, 1)})
    with pytest.raises(ValueError):
        InstrumentPSFSampler(zernike={1: (0, 0.1)})
