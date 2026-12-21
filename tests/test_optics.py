"""PSF optique aberrée, Wiener–Hunt et déconvolution aveugle contrainte par l'optique."""
import numpy as np
import pytest

from _helpers import gain_db
from conftest import SIGMA
from eoqual.core.fourier.kernel import psf2otf
from eoqual.deconvolution import deconvolve
from eoqual.deconvolution.backends.linear import wiener_hunt_parameters
from eoqual.deconvolution.backends.optics_blind import (
    OpticalModel, _smooth_field, estimate_optical_parameters, optics_blind_deconvolve,
)
from eoqual.deconvolution.psf import (
    defocus_to_zernike, optical_psf, optical_psf_fine, optical_psf_plan, system_psf, wavefront_rms,
)
from eoqual.deconvolution.simulate import simulate_observation
from eoqual.deconvolution.tuning.criteria import wiener_hunt_evidence


# --- optical_psf -----------------------------------------------------------

@pytest.mark.parametrize("q, eps", [(1.0, 0.0), (2.0, 0.3), (0.7, 0.2)])
def test_optical_psf_matches_analytic_airy(q, eps):
    # system_psf : Airy annulaire analytique ; λ = Q, D = f = p = 1 → Q = λf/(Dp)
    a = optical_psf(q, obscuration=eps, size=31, oversample=7)
    b = system_psf(q, 1.0, 1.0, 1.0, obscuration=eps, size=31)
    assert np.abs(a - b).max() < 0.01 * b.max()


def test_optical_psf_mtf_below_diffraction():
    # Inégalité de Schwarz : une aberration ne relève la FTM à aucune fréquence
    ref = np.abs(psf2otf(optical_psf(1.0, obscuration=0.3, size=21), (64, 64)))
    for z in ({4: 0.1}, {6: 0.08, 8: 0.05}, {4: 0.2, 11: 0.05}):
        ab = np.abs(psf2otf(optical_psf(1.0, zernike=z, obscuration=0.3, size=21), (64, 64)))
        assert np.all(ab <= ref + 2e-3)


def test_optical_psf_sign_symmetry_and_names():
    h_plus = optical_psf(1.5, zernike={"defocus": 0.1, "coma_x": 0.05})
    h_minus = optical_psf(1.5, zernike={4: -0.1, 8: -0.05})
    # φ → −φ : PSF tournée de 180°, même module de FTO
    np.testing.assert_allclose(h_minus, h_plus[::-1, ::-1], atol=1e-10)
    assert h_plus.sum() == pytest.approx(1.0) and h_plus.shape[0] % 2 == 1
    with pytest.raises(ValueError):
        optical_psf(0.0)
    with pytest.raises(KeyError):
        optical_psf(1.0, zernike={"inconnu": 0.1})


@pytest.mark.parametrize("eps", [0.0, 0.3])
def test_optical_psf_modes_pairs_de_signe_inverse_meme_psf(eps):
    # Pupille centrosymétrique : inverser tous les modes pairs (Z4, Z5, Z6,
    # Z11) en gardant les impairs (Z7, Z8) donne exactement la même PSF,
    # jitter et bande spectrale compris ; la seule défocalisation, non.
    pairs = {4: 0.1, 5: 0.04, 6: -0.03, 11: 0.02}
    impairs = {7: 0.03, 8: -0.05}
    kw = dict(obscuration=eps, jitter_sigma=0.3, sampling=[1.0, 1.2], weights=[1.0, 0.6])
    h = optical_psf(zernike={**pairs, **impairs}, **kw)
    h_pairs_inverses = optical_psf(zernike={**{j: -a for j, a in pairs.items()}, **impairs}, **kw)
    np.testing.assert_allclose(h_pairs_inverses, h, atol=1e-12)
    h_defoc_inversee = optical_psf(zernike={**pairs, 4: -0.1, **impairs}, **kw)
    assert np.abs(h_defoc_inversee - h).max() > 1e-2 * h.max()


def test_defocus_to_zernike():
    # W020 = Δz/(8N²) ; a4 = W020/(2√3) : Δz = 8N²·2√3·λ donne une onde RMS
    n, lam = 8.0, 0.5e-6
    assert defocus_to_zernike(8 * n**2 * 2 * np.sqrt(3) * lam, n, lam) == pytest.approx(1.0)


def test_noms_de_zernike_et_piston_refuse():
    from eoqual.core.optics.pupil import NOLL_NAMES
    from eoqual.deconvolution.psf import ZERNIKE_NAMES

    assert ZERNIKE_NAMES == NOLL_NAMES and ZERNIKE_NAMES[4] == "defocus"
    with pytest.raises(ValueError):
        OpticalModel(1.0, free={"piston": (0.0, 0.1)})
    assert OpticalModel(1.0, free={"tilt_x": (-0.1, 0.1)}).names == [2]


def test_wavefront_rms_pupille_pleine_et_annulaire():
    # Disque plein : √(Σ a²), modes orthonormés.
    assert wavefront_rms({4: 0.1, 8: 0.05}) == pytest.approx(np.hypot(0.1, 0.05), rel=1e-3)
    # Défocalisation sur un anneau : a₄ (1 − ε²), forme exacte.
    for eps in (0.3, 0.5):
        assert wavefront_rms({"defocus": 0.15}, eps) == pytest.approx(0.15 * (1 - eps**2), rel=1e-3)
    assert wavefront_rms(None) == 0.0
    with pytest.raises(ValueError):
        wavefront_rms({4: 0.1}, 1.0)


def test_wavefront_rms_contre_monte_carlo():
    """Mélange de modes sur un anneau ε = 0,4 : écart-type du front d'onde
    sur des points tirés uniformément dans l'anneau continu, tolérance de
    5 incertitudes-types de l'estimateur."""
    from eoqual.core.optics.pupil import zernike

    eps, coeffs = 0.4, {4: 0.1, 8: 0.05, 11: 0.03, 6: -0.04}
    rng = np.random.default_rng(0)
    n = 400_000
    rho = np.sqrt(rng.uniform(eps**2, 1.0, n))           # aire uniforme
    theta = rng.uniform(-np.pi, np.pi, n)
    w = sum(a * zernike(j, rho, theta) for j, a in coeffs.items())
    d2 = (w - w.mean()) ** 2
    sigma = np.sqrt(d2.mean())
    u = d2.std() / (2 * sigma * np.sqrt(n))               # incertitude-type de l'écart-type
    assert abs(wavefront_rms(coeffs, eps) - sigma) < 5 * u + 1e-4 * sigma


def test_wavefront_rms_araignees_contre_monte_carlo():
    """Anneau ε = 0,3 et trois bras de largeur 0,1 D : points tirés
    uniformément dans l'anneau continu, ceux tombant sur un bras rejetés ;
    tolérance de 5 incertitudes-types, plus l'erreur de discrétisation
    du masque binaire (1e-3 en relatif à 512 échantillons)."""
    from eoqual.core.optics.pupil import zernike

    eps, width, angle, coeffs = 0.3, 0.1, 0.5, {4: 0.1, 7: 0.05, 9: 0.04, 6: -0.03}
    rng = np.random.default_rng(1)
    n = 400_000
    rho = np.sqrt(rng.uniform(eps**2, 1.0, n))
    theta = rng.uniform(-np.pi, np.pi, n)
    keep = np.ones(n, bool)
    for k in range(3):
        a = angle + 2 * np.pi * k / 3
        along = rho * np.cos(theta - a)
        across = np.abs(rho * np.sin(theta - a))
        keep &= ~((along > 0) & (across < width))          # demi-largeur width·R, R = 1
    rho, theta = rho[keep], theta[keep]
    w = sum(a * zernike(j, rho, theta) for j, a in coeffs.items())
    d2 = (w - w.mean()) ** 2
    sigma = np.sqrt(d2.mean())
    u = d2.std() / (2 * sigma * np.sqrt(rho.size))
    got = wavefront_rms(coeffs, eps, spiders=3, spider_width=width, spider_angle=angle, pupil_samples=512)
    assert abs(got - sigma) < 5 * u + 1e-3 * sigma
    # les bras changent bien le résultat (sinon le test ne prouverait rien)
    assert abs(wavefront_rms(coeffs, eps, pupil_samples=512) - sigma) > 5 * u + 1e-3 * sigma


def test_optical_psf_araignees_et_symetrie_de_signe():
    # Sans aberration, la PSF d'une pupille réelle est centrosymétrique, araignées comprises.
    h3 = optical_psf(1.5, obscuration=0.3, spiders=3, spider_width=0.04, size=15)
    np.testing.assert_allclose(h3, h3[::-1, ::-1], atol=1e-12)
    assert np.abs(h3 - optical_psf(1.5, obscuration=0.3, size=15)).max() > 1e-4
    # Inverser les modes pairs ne change pas la PSF avec 4 bras (pupille
    # centrosymétrique), la change avec 3 (ambiguïté de signe levée par la pupille).
    pairs, impairs = {4: 0.1, 6: 0.04}, {8: 0.05}
    flipped = {j: -a for j, a in pairs.items()}
    for n_arms, same in ((4, True), (3, False)):
        kw = dict(obscuration=0.3, spiders=n_arms, spider_width=0.05, size=15)
        h = optical_psf(1.5, zernike={**pairs, **impairs}, **kw)
        hf = optical_psf(1.5, zernike={**flipped, **impairs}, **kw)
        if same:
            np.testing.assert_allclose(hf, h, atol=1e-12)
        else:
            assert np.abs(hf - h).max() > 1e-3 * h.max()
    with pytest.raises(ValueError):
        optical_psf(1.0, spiders=-1)


def test_polychromatic_is_weighted_sum():
    h = optical_psf([1.0, 1.2], weights=[1.0, 0.0], size=15)
    np.testing.assert_allclose(h, optical_psf(1.0, size=15), atol=1e-12)


# --- Wiener–Hunt -----------------------------------------------------------

def test_wiener_hunt_estimates_sigma(blurred, psf):
    est = wiener_hunt_parameters(blurred, psf)
    assert est["sigma"] == pytest.approx(SIGMA, rel=0.15)
    assert est["lam"] > 0


def test_wiener_hunt_close_to_tikhonov_gcv(scene, blurred, psf):
    wh = deconvolve(blurred, psf, "wiener_hunt")
    tk = deconvolve(blurred, psf, "tikhonov")
    assert gain_db(scene, blurred, wh) > gain_db(scene, blurred, tk) - 0.5
    # λ imposé : même filtre que Tikhonov laplacien
    np.testing.assert_allclose(deconvolve(blurred, psf, "wiener_hunt", lam=1e-3),
                               deconvolve(blurred, psf, "tikhonov", lam=1e-3), atol=1e-10)


def test_evidence_known_sigma_is_proper_likelihood(blurred, psf):
    from scipy import fft as spfft
    from eoqual.deconvolution.backends._common import regularizer_power, setup

    pb = setup(blurred, psf, "reflect")
    Y, a2, L2 = spfft.fft2(pb.y), pb.op.abs2, regularizer_power("laplacian", pb.y.shape)
    j_free, s2 = wiener_hunt_evidence(Y, a2, L2, 1e-3)
    j_fixed, _ = wiener_hunt_evidence(Y, a2, L2, 1e-3, sigma=np.sqrt(s2))
    # σ profilé = σ imposé à sa valeur optimale : mêmes critères à une constante près (M)
    m = int((L2 > 0).sum() - (L2[0, 0] > 0))
    assert j_fixed - j_free == pytest.approx(m, rel=1e-6)
    with pytest.raises(ValueError):
        deconvolve(blurred, psf, "tikhonov", rule="inconnue")


# --- blind_optics ----------------------------------------------------------

@pytest.fixture(scope="module")
def big_scene():
    from skimage import color, data

    return color.rgb2gray(data.astronaut())[100:356, 150:406].astype(np.float64)


def test_optical_model_validation():
    with pytest.raises(ValueError):
        OpticalModel(1.0, free={})
    with pytest.raises(ValueError):
        OpticalModel(1.0, free={"defocus": (0.2, 0.1)})
    with pytest.raises(ValueError):
        OpticalModel(1.0, free={"defocus": (0, 0.2)}, fixed={4: 0.1})
    with pytest.raises(ValueError):
        OpticalModel(1.0, free={"jitter": (-0.1, 0.5)})
    m = OpticalModel(1.0, free={"defocus": (0, 0.3), "astig_0": (-0.1, 0.1)}, fixed={"jitter": 0.3})
    assert m.names == [4, 6]
    assert m.as_dict([0.1, 0.02]) == {"jitter": 0.3, "defocus": 0.1, "astig_0": 0.02}


@pytest.mark.slow
def test_blind_optics_recovers_defocus(big_scene):
    model = OpticalModel(1.0, free={"defocus": (0.0, 0.4)}, fixed={"jitter": 0.35}, obscuration=0.3, size=15)
    truth = model.psf([0.25])
    y = simulate_observation(big_scene, truth, SIGMA, boundary="reflect", seed=0)
    theta, s = estimate_optical_parameters(y, model)
    assert theta[0] == pytest.approx(0.25, abs=0.05)
    assert s == pytest.approx(SIGMA, rel=0.3)
    res = optics_blind_deconvolve(y, model, SIGMA)
    # Écart RMS réel sur l'anneau ε = 0,3 : a₄ (1 − ε²), pas a₄.
    assert res.wavefront_rms == pytest.approx(res.params["defocus"] * (1 - 0.3**2), rel=1e-3)
    assert gain_db(big_scene, y, res.image) > gain_db(big_scene, y, deconvolve(y, model.psf([0.0]), "tv_primal_dual", sigma=SIGMA))


def test_blind_optics_runner_and_tiles(blurred):
    out = deconvolve(blurred, None, "blind_optics", sigma=SIGMA, sampling=1.0, free={"defocus": (0, 0.3)},
                     fixed={"jitter": 0.4}, psf_size=9, n_starts=1, restore="wiener_hunt")
    assert out.shape == blurred.shape and np.isfinite(out).all()
    with pytest.raises(ValueError):
        deconvolve(blurred, np.ones((3, 3)), "blind_optics", sampling=1.0)
    with pytest.raises(ValueError):
        deconvolve(blurred, None, "blind_optics")
    model = OpticalModel(1.0, free={"defocus": (0, 0.3)}, fixed={"jitter": 0.4}, size=9)
    res = optics_blind_deconvolve(blurred, model, SIGMA, tile_size=64, overlap=0.5, field_model="constant",
                                  n_starts=1, restore="wiener_hunt")
    assert len(res.psf) == len(res.tiles) == len(res.params) == 9
    assert len({round(p["defocus"], 9) for p in res.params}) == 1      # champ constant
    assert len(res.wavefront_rms) == 9
    assert res.wavefront_rms[0] == pytest.approx(res.params[0]["defocus"], rel=1e-3)   # sans obturation
    assert res.image.shape == blurred.shape and np.isfinite(res.image).all()


def test_point_de_depart_initial(blurred):
    m = OpticalModel(1.0, free={"defocus": (0, 0.3), "astig_0": (-0.1, 0.1), "jitter": (0.0, 0.8)}, size=9)
    np.testing.assert_allclose(m.theta_from({"defocus": 0.5, "jitter": 0.2}), [0.3, 0.0, 0.2])   # borné, 0 au milieu
    np.testing.assert_allclose(m.theta_from({4: 0.1, "astig_0": -0.05}), [0.1, -0.05, 0.0])       # jitter absent : 0
    with pytest.raises(ValueError):
        m.theta_from({"coma_x": 0.01})                                     # mode non libre
    # n_starts = 1 : le seul départ est initial ; L-BFGS-B ne remonte pas le critère
    m1 = OpticalModel(1.0, free={"defocus": (0, 0.3)}, fixed={"jitter": 0.4}, size=9)
    from eoqual.deconvolution.backends.optics_blind import _Evidence
    from eoqual.deconvolution.utils import to_unit_range

    crit = _Evidence(to_unit_range(blurred)[0], 3.0)
    for a0 in (0.02, 0.28):
        theta, _ = estimate_optical_parameters(blurred, m1, n_starts=1, initial={"defocus": a0})
        assert crit(m1.psf(theta)) <= crit(m1.psf([a0])) + 1e-12
    t_l0, _ = estimate_optical_parameters(blurred, m1, estimator="l0", initial={"defocus": 0.1})
    assert 0.0 <= t_l0[0] <= 0.3
    res = optics_blind_deconvolve(blurred, m1, SIGMA, n_starts=1, initial={"defocus": 0.1}, restore="wiener_hunt")
    assert 0.0 <= res.params["defocus"] <= 0.3


def test_field_models():
    c = np.array([[u, v] for u in (-0.3, 0.0, 0.3) for v in (-0.3, 0.0, 0.3)])
    plane = 0.1 + 0.2 * c[:, :1] - 0.1 * c[:, 1:]
    noisy = plane + 0.01 * np.random.default_rng(0).standard_normal(plane.shape)
    np.testing.assert_allclose(_smooth_field(noisy, c, "plane", [(-1, 1)]), plane, atol=0.015)
    quad = 0.1 + 0.5 * (c[:, :1] ** 2 + c[:, 1:] ** 2)
    np.testing.assert_allclose(_smooth_field(quad, c, "quadratic", [(-1, 1)]), quad, atol=1e-10)
    np.testing.assert_allclose(_smooth_field(noisy, c, "independent", [(-1, 1)]), noisy)
    with pytest.raises(ValueError):
        _smooth_field(noisy[:4], c[:4], "quadratic", [(-1, 1)])


def _otf(h, n=64):
    return np.abs(psf2otf(h, (n, n)))


def test_optical_psf_file_et_diffusion_suivent_leur_fto():
    # À Q = 2, la coupure optique est à Nyquist : pas de repliement, et la
    # FTO sur la grille du détecteur est le produit des facteurs. Écart
    # restant : troncature des ailes de la PSF au support (6e-3 à 31 px,
    # 1,8e-3 à 61 px), d'où la tolérance de 2,5e-3 à 61 px.
    base = optical_psf(2.0, obscuration=0.3, size=61)
    n = 64
    f = np.fft.fftfreq(n)
    fy, fx = f[:, None], f[None, :]
    ok = _otf(base, n) > 0.05
    for length, angle in ((2.5, np.pi / 2), (1.5, 0.3)):
        h = optical_psf(2.0, obscuration=0.3, size=61, smear_length=length, smear_angle=angle)
        expected = np.abs(np.sinc(length * (fx * np.cos(angle) + fy * np.sin(angle))))
        np.testing.assert_allclose((_otf(h, n) / _otf(base, n))[ok], expected[ok], atol=2.5e-3)
    h = optical_psf(2.0, obscuration=0.3, size=61, diffusion_sigma=0.4)
    expected = np.exp(-2 * np.pi**2 * 0.4**2 * (fy**2 + fx**2))
    np.testing.assert_allclose((_otf(h, n) / _otf(base, n))[ok], expected[ok], atol=2.5e-3)
    with pytest.raises(ValueError):
        optical_psf(1.0, smear_length=-1.0)


def test_optical_psf_fine_somme_par_blocs_redonne_optical_psf():
    kw = dict(zernike={4: 0.12, 8: 0.04}, obscuration=0.3, spiders=4, spider_width=0.02, jitter_sigma=0.2,
              smear_length=0.8, smear_angle=np.pi / 2, size=11, oversample=5)
    fine = optical_psf_fine(1.0, **kw)
    assert fine.shape == (55, 55) and fine.sum() == pytest.approx(1.0)
    det = fine.reshape(11, 5, 11, 5).sum(axis=(1, 3))
    np.testing.assert_allclose(det / det.sum(), optical_psf(1.0, **kw), atol=1e-14)
    # PSF symétrique : maximum au sous-pixel central du pixel central
    sym = optical_psf_fine(1.0, obscuration=0.3, size=9, oversample=5)
    assert np.unravel_index(sym.argmax(), sym.shape) == (22, 22)


def test_plan_redonne_optical_psf_sur_un_sous_ensemble_de_modes():
    # Le plan (géométrie figée) redonne optical_psf : modes choisis, bande
    # spectrale, araignées, flou hors optique, grilles détecteur et fine. Base
    # réduite contre base dense complétée de zéros : l'ordre de sommation peut
    # changer le dernier bit selon la plateforme, d'où la tolérance relative.
    kw = dict(obscuration=0.3, weights=[1.0, 2.0, 0.5], spiders=3, spider_width=0.03, spider_angle=0.4, size=13,
              oversample=3)
    q = [0.9, 1.0, 1.15]
    plan = optical_psf_plan(q, modes=("defocus", 6, 8, 11), smear_angle=1.2, **kw)
    assert plan.modes == (4, 6, 8, 11) and plan.fine_n == 39 and len(plan.terms) == 3
    a = [0.12, -0.04, 0.03, 0.02]
    nonopt = dict(jitter_sigma=0.3, smear_length=0.6, diffusion_sigma=0.2)
    ref = optical_psf(q, zernike=dict(zip(plan.modes, a)), smear_angle=1.2, **nonopt, **kw)
    np.testing.assert_allclose(plan.evaluate(a, **nonopt), ref, rtol=1e-12, atol=1e-15)
    ref_fine = optical_psf_fine(q, zernike=dict(zip(plan.modes, a)), smear_angle=1.2, **nonopt, **kw)
    np.testing.assert_allclose(plan.evaluate(a, fine=True, **nonopt), ref_fine, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(plan.evaluate(), optical_psf(q, **kw), rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError):
        plan.evaluate([0.1])
    with pytest.raises(ValueError):
        optical_psf_plan(1.0, modes=(4, 4))
    with pytest.raises(ValueError):
        optical_psf_plan(1.0, modes=(0,))


def test_optical_model_parties_hors_optique():
    m = OpticalModel(1.0, free={"defocus": (0.0, 0.25)}, fixed={"jitter": 0.3, "smear": 0.8, "diffusion": 0.2},
                     obscuration=0.3, size=15)
    h = m.psf([0.1])
    np.testing.assert_allclose(h, optical_psf(1.0, zernike={4: 0.1}, obscuration=0.3, size=15, jitter_sigma=0.3,
                                              smear_length=0.8, smear_angle=np.pi / 2, diffusion_sigma=0.2))
    assert m.as_dict([0.1]) == {"jitter": 0.3, "smear": 0.8, "diffusion": 0.2, "defocus": 0.1}
    # l'écart RMS ne porte que sur le front d'onde
    assert m.wavefront_rms([0.1]) == pytest.approx(wavefront_rms({4: 0.1}, 0.3))
    with pytest.raises(ValueError):
        OpticalModel(1.0, free={"smear": (-0.1, 1.0)})
