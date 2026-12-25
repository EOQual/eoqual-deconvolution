#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PSF de synthèse (somme 1, taille impaire, centrées) et recentrage d'une
PSF mesurée.

- :func:`gaussian_psf` : flou optique et détecteur approché, isotrope ou
  anisotrope ;
- :func:`airy_psf` : diffraction d'une pupille circulaire ;
- :func:`moffat_psf` : PSF à ailes larges (turbulence, diffusion) ;
- :func:`disk_psf` : défocalisation en optique géométrique (disque
  uniforme) ;
- :func:`motion_psf` : bougé linéaire uniforme ;
- :func:`center_psf` : ramène le barycentre d'une PSF au centre d'un
  support de taille impaire ;
- :func:`system_psf` : PSF d'un instrument à partir de ses paramètres
  physiques (diffraction d'une pupille annulaire, défocalisation, filé,
  jitter, intégration sur le pixel) ;
- :func:`optical_psf` : diffraction d'une pupille annulaire, avec bras
  d'araignée éventuels, **aberrée** (front d'onde en polynômes de
  Zernike), jitter, filé, diffusion, intégration sur le pixel — le modèle
  paramétrique de la déconvolution aveugle contrainte par l'optique
  (``blind_optics``) ; :func:`optical_psf_fine` : la même avant
  intégration sur le pixel, sur la grille fine ;
- :func:`wavefront_rms` : écart RMS réel du front d'onde sur la pupille
  annulaire, à partir des coefficients de Zernike ;
- :func:`combine_psfs` : convolution de plusieurs PSF (chaîne
  d'acquisition).

Gaussienne, Airy et Moffat sont **intégrées sur la surface du pixel**
(:func:`eoqual.core.optics.psf.integrated_profile`), comme le ferait un
détecteur ; les bords des disques et segments sont anti-crénelés par
sur-échantillonnage (moyenne de ``supersample²`` sous-pixels).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from eoqual.core.fourier.kernel import convolve_circular
from eoqual.core.optics.mtf import nonoptical_otf as _core_nonoptical_otf
from eoqual.core.optics.psf import airy_radius_px, annular_airy, integrated_profile, supersampled_coverage
from eoqual.core.optics.pupil import NOLL_NAMES, pupil_mask
from eoqual.core.optics.wavefront import focal_shift_to_defocus
from eoqual.core.optics.wavefront import wavefront_rms as core_wavefront_rms

__all__ = [
    "gaussian_psf", "airy_psf", "moffat_psf", "disk_psf", "motion_psf", "center_psf",
    "system_psf", "combine_psfs", "annular_airy", "optical_psf", "optical_psf_fine", "defocus_to_zernike",
    "optical_psf_plan", "OpticalPSFPlan", "PlanTerm", "nonoptical_otf",
    "wavefront_rms",
    "ZERNIKE_NAMES", "NON_OPTICAL",
]


def _odd(n: float) -> int:
    n = int(np.ceil(n))
    return n if n % 2 else n + 1


def _profile(n: int, profile: str, params: dict, oversample: int = 7) -> np.ndarray:
    c = (n - 1) / 2.0
    k = integrated_profile((n, n), (c, c), profile, params, oversample)
    return k / k.sum()


def gaussian_psf(
    sigma: float,
    size: int | None = None,
    *,
    sigma_x: float | None = None,
    theta: float = 0.0,
) -> np.ndarray:
    """
    PSF gaussienne de somme 1.

    Parameters
    ----------
    sigma : float
        Écart-type [pixels] (selon ``y`` si ``sigma_x`` est donné).
        FWHM = 2.355 σ.
    size : int, optional
        Côté du support (impair). Défaut : ``2·ceil(4σ) + 1``.
    sigma_x : float, optional
        Écart-type selon ``x`` (PSF anisotrope).
    theta : float, default 0
        Rotation [rad].
    """
    sy = float(sigma)
    sx = sy if sigma_x is None else float(sigma_x)
    if sy <= 0 or sx <= 0:
        raise ValueError("Les écarts-types doivent être strictement positifs.")
    n = _odd(size if size is not None else 2 * np.ceil(4 * max(sy, sx)) + 1)
    return _profile(n, "gaussian", {"sigma": (sy, sx), "theta": theta})


def airy_psf(first_zero_radius: float, size: int | None = None) -> np.ndarray:
    """
    Tache d'Airy de somme 1.

    Parameters
    ----------
    first_zero_radius : float
        Rayon du premier anneau noir [pixels] : ``1.22 λ/D`` multiplié par
        la focale et divisé par le pas pixel. Un système échantillonné à
        Nyquist (``λ/D`` = 2 pixels) a un rayon de 2.44 pixels.
    size : int, optional
        Côté du support (impair). Défaut : ``2·ceil(4·first_zero_radius) + 1``
        (quatre anneaux noirs).
    """
    if first_zero_radius <= 0:
        raise ValueError("first_zero_radius doit être strictement positif.")
    n = _odd(size if size is not None else 2 * np.ceil(4 * first_zero_radius) + 1)
    return _profile(n, "airy", {"radius_zero": float(first_zero_radius)})


def moffat_psf(alpha: float, beta: float = 4.765, size: int | None = None) -> np.ndarray:
    """
    PSF de Moffat ``(1 + r²/α²)^-β`` de somme 1 : ailes plus larges qu'une
    gaussienne (β → ∞ : gaussienne ; β = 4.765 : turbulence
    atmosphérique, Trujillo et al. 2001).

    Parameters
    ----------
    alpha : float
        Échelle [pixels].
    beta : float
        Forme (> 1).
    size : int, optional
        Côté du support (impair). Défaut : rayon où le profil tombe à
        1e-4 du pic.
    """
    if alpha <= 0 or beta <= 1:
        raise ValueError("alpha doit être > 0 et beta > 1.")
    if size is None:
        radius = alpha * np.sqrt(1e-4 ** (-1.0 / beta) - 1.0)
        size = 2 * np.ceil(radius) + 1
    return _profile(_odd(size), "moffat", {"alpha": float(alpha), "beta": float(beta)})


def _supersampled(mask_func, n: int, supersample: int) -> np.ndarray:
    c = (n - 1) / 2.0
    out = supersampled_coverage(mask_func, (n, n), (c, c), supersample)
    return out / out.sum()


def disk_psf(radius: float, size: int | None = None, supersample: int = 8) -> np.ndarray:
    """
    Disque uniforme de rayon ``radius`` [pixels] (défocalisation,
    optique géométrique), somme 1.
    """
    if radius <= 0:
        raise ValueError("radius doit être strictement positif.")
    n = _odd(size if size is not None else 2 * np.ceil(radius) + 3)
    return _supersampled(lambda y, x: (x**2 + y**2 <= radius**2).astype(float), n, supersample)


def motion_psf(
    length: float,
    angle: float = 0.0,
    size: int | None = None,
    supersample: int = 8,
    width: float = 1.0,
) -> np.ndarray:
    """
    Bougé linéaire uniforme, somme 1.

    Parameters
    ----------
    length : float
        Longueur du déplacement [pixels].
    angle : float, default 0
        Direction [rad] par rapport à l'axe ``x``, sens trigonométrique
        (``y`` vers le haut de l'image).
    width : float, default 1
        Épaisseur du segment [pixels].
    """
    if length <= 0:
        raise ValueError("length doit être strictement positif.")
    n = _odd(size if size is not None else np.ceil(length) + 3)
    c, s = np.cos(angle), np.sin(angle)

    def mask(y, x):
        along = x * c - y * s          # ligne 0 en haut : y image vers le bas
        across = x * s + y * c
        return ((np.abs(along) <= length / 2) & (np.abs(across) <= width / 2)).astype(float)

    return _supersampled(mask, n, supersample)


def center_psf(psf: np.ndarray, size: int | None = None) -> np.ndarray:
    """
    Recentre une PSF mesurée : fond négatif mis à zéro, barycentre ramené
    au centre d'un support carré de taille impaire (interpolation
    spline d'ordre 3), somme 1.

    Parameters
    ----------
    psf : np.ndarray
        PSF 2D, pic n'importe où dans le tableau.
    size : int, optional
        Côté du support de sortie (impair). Défaut : plus grande dimension
        de ``psf``, rendue impaire.
    """
    h = np.clip(np.asarray(psf, dtype=np.float64), 0, None)
    if h.ndim != 2 or h.sum() <= 0:
        raise ValueError("PSF 2D de somme positive attendue.")
    n = _odd(size if size is not None else max(h.shape))
    canvas = np.zeros((max(n, h.shape[0]), max(n, h.shape[1])))
    canvas[: h.shape[0], : h.shape[1]] = h
    cy, cx = ndimage.center_of_mass(canvas)
    ty, tx = (canvas.shape[0] - 1) / 2.0, (canvas.shape[1] - 1) / 2.0
    shifted = ndimage.shift(canvas, (ty - cy, tx - cx), order=3, mode="constant")
    oy, ox = (canvas.shape[0] - n) // 2, (canvas.shape[1] - n) // 2
    out = np.clip(shifted[oy : oy + n, ox : ox + n], 0, None)
    return out / out.sum()


def combine_psfs(*psfs: np.ndarray) -> np.ndarray:
    """
    Convolution de plusieurs PSF centrées (optique ⊛ détecteur ⊛ bougé...),
    somme 1, support impair égal à la somme des supports.
    """
    if not psfs:
        raise ValueError("Au moins une PSF attendue.")
    n = _odd(sum(np.shape(h)[0] for h in psfs))
    out = np.zeros((n, n))
    out[n // 2, n // 2] = 1.0
    for h in psfs:
        h = np.asarray(h, dtype=np.float64)
        out = convolve_circular(out, h / h.sum())
    out = np.clip(out, 0, None)
    return out / out.sum()


def system_psf(
    wavelength: float,
    diameter: float,
    focal_length: float,
    pixel_pitch: float,
    *,
    obscuration: float = 0.0,
    defocus_radius: float = 0.0,
    motion_length: float = 0.0,
    motion_angle: float = 0.0,
    jitter_sigma: float = 0.0,
    size: int | None = None,
    oversample: int = 7,
) -> np.ndarray:
    """
    PSF d'un instrument d'observation, sur la grille du détecteur, somme 1.

    Chaîne modélisée (convolutions, calculées sur une grille ``oversample``
    fois plus fine puis intégrées sur la surface de chaque pixel) :

    1. **diffraction** d'une pupille circulaire de diamètre ``D``, avec
       obturation centrale ``ε`` (:func:`annular_airy`) ;
    2. **défocalisation** géométrique (disque de rayon ``defocus_radius``) ;
    3. **filé** linéaire uniforme pendant l'intégration (bougé, défilement
       mal compensé d'un capteur TDI) ;
    4. **jitter** (micro-vibrations) gaussien ;
    5. **intégration sur le pixel** (pixel carré de facteur de remplissage
       1) — c'est elle qui donne la FTM ``sinc(πf)`` du détecteur, 0.64 à
       Nyquist.

    Parameters
    ----------
    wavelength, diameter, focal_length, pixel_pitch : float
        Longueur d'onde, diamètre de pupille, focale, pas pixel (même unité).
    obscuration : float, default 0
        Obturation centrale (rapport des diamètres).
    defocus_radius : float, default 0
        Rayon du disque de défocalisation [pixels].
    motion_length : float, default 0
        Longueur du filé [pixels] ; ``motion_angle`` sa direction [rad].
    jitter_sigma : float, default 0
        Écart-type du jitter [pixels].
    size : int, optional
        Côté du support (impair) ; défaut : quatre anneaux noirs plus les
        étendues du filé, de la défocalisation et du jitter.
    oversample : int, default 7
        Sur-échantillonnage (impair) de la grille de calcul.

    Examples
    --------
    Instrument échantillonné à Nyquist (``λ f / (D p) = 2``), obturation 0.3,
    filé d'un demi-pixel :

    >>> h = system_psf(0.55e-6, 0.3, 3.0, 11e-6, obscuration=0.3, motion_length=0.5)
    """
    if oversample < 1 or oversample % 2 == 0:
        raise ValueError("oversample doit être un entier impair ≥ 1.")
    for name, v in (("defocus_radius", defocus_radius), ("motion_length", motion_length),
                    ("jitter_sigma", jitter_sigma)):
        if v < 0:
            raise ValueError(f"{name} doit être positif ou nul.")
    r0 = airy_radius_px(wavelength, diameter, focal_length, pixel_pitch)
    if size is None:
        size = 2 * np.ceil(4 * r0 + motion_length / 2 + defocus_radius + 3 * jitter_sigma) + 3
    n = _odd(size)
    m = n * oversample
    c = (m - 1) / 2.0
    yy, xx = np.indices((m, m), dtype=np.float64)
    r = np.hypot(yy - c, xx - c) / oversample
    fine = annular_airy(r, r0, obscuration)
    kernels = []
    if defocus_radius > 0:
        kernels.append(disk_psf(defocus_radius * oversample))
    if motion_length > 0:
        kernels.append(motion_psf(motion_length * oversample, motion_angle))
    if jitter_sigma > 0:
        kernels.append(gaussian_psf(jitter_sigma * oversample))
    for k in kernels:
        if k.shape[0] > m:
            raise ValueError("size trop petit pour le filé, la défocalisation ou le jitter demandés.")
        fine = convolve_circular(fine, k)
    fine = np.clip(fine, 0, None)
    det = fine.reshape(n, oversample, n, oversample).sum(axis=(1, 3))
    return det / det.sum()


# ---------------------------------------------------------------------------
# PSF de diffraction avec aberrations (front d'onde en polynômes de Zernike)
# ---------------------------------------------------------------------------

#: Parties hors optique de la PSF (pixels du détecteur) : jitter, longueur
#: de filé, diffusion dans le détecteur (:func:`optical_psf`).
NON_OPTICAL = ("jitter", "smear", "diffusion")

#: Noms usuels des premiers modes de Zernike (indices de Noll 1 à 11) :
#: :data:`eoqual.core.optics.pupil.NOLL_NAMES`.
ZERNIKE_NAMES = dict(NOLL_NAMES)


def defocus_to_zernike(delta_z: float, f_number: float, wavelength: float) -> float:
    """
    Coefficient de Zernike ``a₄`` [ondes RMS] d'un déplacement du plan
    focal ``delta_z`` (même unité que ``wavelength``) pour une ouverture
    ``N = f/D`` : écart de front d'onde ``W₂₀ = Δz / (8 N²)`` (crête à
    bord de pupille), ``a₄ = W₂₀ / (2√3 λ)``
    (:func:`eoqual.core.optics.wavefront.focal_shift_to_defocus`, ramené en
    ondes).
    """
    return float(focal_shift_to_defocus(delta_z, f_number)) / wavelength


def _zernike_array(zernike) -> np.ndarray:
    """Coefficients ``{j: a_j}`` ou séquence (``j = 1, 2, …``) → tableau indexé ``j − 1``."""
    if zernike is None:
        return np.zeros(0)
    if isinstance(zernike, dict):
        if not zernike:
            return np.zeros(0)
        inv = {v: k for k, v in ZERNIKE_NAMES.items()}
        items = {(inv[k] if isinstance(k, str) else int(k)): float(v) for k, v in zernike.items()}
        if min(items) < 1:
            raise ValueError("Les indices de Noll commencent à 1.")
        out = np.zeros(max(items))
        for j, v in items.items():
            out[j - 1] = v
        return out
    return np.asarray(zernike, dtype=np.float64).ravel()


_PUPIL_CACHE: dict = {}


def _pupil_and_basis(n_fft: int, diameter: float, obscuration: float, nterms: int, spiders=(0, 0.0, 0.0)):
    """Pupille anti-crénelée (obturation, araignées) et base de Zernike sur une grille FFT ``n_fft`` (mise en cache)."""
    from eoqual.core.optics.pupil import zernike_basis

    n_arms, width, angle = spiders
    key = (n_fft, round(diameter, 9), round(obscuration, 9), nterms, int(n_arms), round(width, 9), round(angle, 9))
    if key not in _PUPIL_CACHE:
        radius = diameter / 2.0
        c = n_fft // 2
        mask = pupil_mask((n_fft, n_fft), radius, center=(c, c), obscuration=obscuration, spiders=n_arms,
                          spider_width=width, spider_angle=angle, supersample=4)
        yy, xx = np.indices((n_fft, n_fft)) - c
        rho, theta = np.hypot(yy, xx) / radius, np.arctan2(yy, xx)
        basis = zernike_basis(nterms, rho=rho, theta=theta) if nterms else np.zeros((0, n_fft, n_fft))
        if len(_PUPIL_CACHE) > 16:
            _PUPIL_CACHE.clear()
        _PUPIL_CACHE[key] = (mask, basis)
    return _PUPIL_CACHE[key]


def optical_psf(
    sampling,
    *,
    zernike=None,
    obscuration: float = 0.0,
    jitter_sigma: float = 0.0,
    weights=None,
    size: int | None = None,
    oversample: int = 5,
    pupil_samples: int | None = None,
    spiders: int = 0,
    spider_width: float = 0.0,
    spider_angle: float = 0.0,
    smear_length: float = 0.0,
    smear_angle: float = 0.0,
    diffusion_sigma: float = 0.0,
) -> np.ndarray:
    """
    PSF de diffraction d'une pupille annulaire **aberrée** (bras d'araignée
    éventuels), intégrée sur le pixel du détecteur, somme 1, support impair.

    Modèle de Fraunhofer : ``h = |TF(P · exp(2iπ W))|² ⊛ jitter ⊛ filé ⊛
    diffusion ⊛ pixel``,
    avec ``W = Σ_j a_j Z_j`` le front d'onde [ondes] développé sur les
    polynômes de Zernike (Noll, RMS 1, :mod:`eoqual.core.optics.pupil`). Contrairement
    à :func:`system_psf` (Airy analytique, défocalisation géométrique),
    la défocalisation et les aberrations sont ici traitées en optique
    ondulatoire, valable aussi pour les faibles défauts (< 1 onde) qui
    sont le cas courant d'un instrument réglé.

    **Borne physique.** Pour une pupille donnée, la FTM d'un système aberré
    n'excède jamais la FTM de diffraction (inégalité de Schwarz sur
    l'autocorrélation de la pupille) : toute PSF produite ici respecte
    ``|H| ≤ FTM_diffraction × sinc`` par construction.

    Parameters
    ----------
    sampling : float or sequence of float
        Facteur d'échantillonnage ``Q = λ f / (D p)`` (2 : Nyquist ;
        < 2 : sous-échantillonné, cas courant en télédétection, Q ≈ 1).
        Une séquence modélise une bande spectrale (une valeur par longueur
        d'onde, ``Q ∝ λ``), pondérée par ``weights``.
    zernike : dict or sequence, optional
        Coefficients de Zernike de Noll du front d'onde, en **ondes**, à la
        première longueur d'onde de ``sampling`` : ``{4: 0.1, "astig_0":
        0.05}`` (indices de Noll ou noms de :data:`ZERNIKE_NAMES`), ou
        séquence ``a_1, a_2, …``. Les modes sont normalisés sur le disque
        **plein** : ``a_j`` est l'écart RMS apporté par le mode ``j`` sans
        obturation ; avec ``obscuration > 0``, l'écart RMS réel est
        :func:`wavefront_rms`. À une autre longueur d'onde, la phase est
        multipliée par ``λ₁/λ = Q₁/Q``.
    obscuration : float, default 0
        Obturation centrale (rapport des diamètres).
    jitter_sigma : float, default 0
        Écart-type du jitter gaussien [pixels].
    smear_length, smear_angle : float, default 0
        Filé uniforme pendant l'intégration (défilement mal compensé,
        désynchronisation TDI) : longueur [pixels] et direction [rad],
        depuis l'axe des colonnes vers l'axe des lignes (``π/2`` : le long
        des colonnes, sens du défilement d'un push broom dont les lignes
        sont les instants). FTO ``sinc(L · f_∥)``.
    diffusion_sigma : float, default 0
        Écart-type [pixels] d'une diffusion gaussienne dans le détecteur
        (diaphonie, diffusion des porteurs).
    spiders, spider_width, spider_angle :
        Bras d'araignée de la pupille : nombre, largeur totale en fraction
        du diamètre, angle du premier bras [rad]
        (:func:`eoqual.core.optics.pupil.pupil_mask`). Défaut : aucun.
    weights : sequence of float, optional
        Poids spectraux (énergie reçue) associés à ``sampling``.
    size : int, optional
        Côté du support (impair) ; défaut : six anneaux noirs plus
        ``3·jitter_sigma``, au moins 9.
    oversample : int, default 5
        Sur-échantillonnage de la grille focale avant intégration sur le
        pixel. Pair : le centre du pixel tombe entre deux échantillons
        fins, et la PSF est calculée décalée d'un demi-échantillon fin
        (rampe de phase dans la pupille, sans interpolation) avant la
        somme des blocs, pour rester centrée sur le pixel central.
    pupil_samples : int, optional
        Nombre d'échantillons sur le diamètre de la pupille ; défaut :
        au moins 48 et assez pour que la période de la PSF calculée par
        FFT couvre deux fois le support.

    Examples
    --------
    Instrument à Q = 1, obturation 0.3, défocalisation ``a₄ = 0.1`` onde
    (écart RMS réel ``0.1 × (1 − 0.3²) = 0.091`` onde sur l'anneau) :

    >>> h = optical_psf(1.0, zernike={4: 0.1}, obscuration=0.3)
    """
    out, n, oversample = _optical_fine(
        sampling, zernike, obscuration, jitter_sigma, weights, size, oversample, pupil_samples,
        (spiders, spider_width, spider_angle), smear_length, smear_angle, diffusion_sigma)
    out = np.clip(out, 0, None)
    det = out.reshape(n, oversample, n, oversample).sum(axis=(1, 3))
    return det / det.sum()


def optical_psf_fine(
    sampling,
    *,
    zernike=None,
    obscuration: float = 0.0,
    jitter_sigma: float = 0.0,
    weights=None,
    size: int | None = None,
    oversample: int = 5,
    pupil_samples: int | None = None,
    spiders: int = 0,
    spider_width: float = 0.0,
    spider_angle: float = 0.0,
    smear_length: float = 0.0,
    smear_angle: float = 0.0,
    diffusion_sigma: float = 0.0,
) -> np.ndarray:
    """
    Même PSF que :func:`optical_psf`, **avant intégration sur le pixel**,
    sur la grille fine de pas ``p / oversample`` : côté ``size ·
    oversample``, somme 1, centrée sur l'échantillon d'indice ``size ·
    oversample // 2`` (origine de la convolution de
    :func:`eoqual.deconvolution.simulate.blur`) : le sous-pixel central du
    pixel central si ``oversample`` est impair. S'il est pair, le centre du
    pixel tombe entre deux échantillons : cette PSF reste centrée sur un
    échantillon (un point de la scène fine a son image centrée sur lui), et
    la somme de ses blocs est la PSF du détecteur décalée d'un
    demi-échantillon fin ; :func:`optical_psf` la calcule centrée sur le
    pixel. Sa première ligne et sa première colonne, sans symétrique
    autour de ce centre, sont alors nulles.

    Sert à simuler une image avec repliement (scène fine floutée par cette
    PSF puis intégrée sur le pixel et décimée,
    :func:`eoqual.deconvolution.simulate.simulate_sensor_image`) et à
    fournir à la récupération de phase une PSF suréchantillonnée. Pour
    ``oversample`` impair, la somme des blocs ``oversample × oversample``
    redonne exactement :func:`optical_psf` (à la normalisation près).

    Les paramètres sont ceux de :func:`optical_psf` ; ``jitter_sigma``,
    ``smear_length`` et ``diffusion_sigma`` restent en pixels du
    détecteur. Par défaut (tous nuls), la PSF de la seule diffraction.

    Examples
    --------
    >>> h = optical_psf_fine(1.0, zernike={4: 0.1}, obscuration=0.3, size=9, oversample=5)
    >>> h.shape
    (45, 45)
    """
    out, _, _ = _optical_fine(
        sampling, zernike, obscuration, jitter_sigma, weights, size, oversample, pupil_samples,
        (spiders, spider_width, spider_angle), smear_length, smear_angle, diffusion_sigma,
        pixel_centered=False)
    out = np.clip(out, 0, None)
    return out / out.sum()


@dataclass
class PlanTerm:
    """
    Une longueur d'onde d'un :class:`OpticalPSFPlan`.

    Attributes
    ----------
    weight : float
        Poids spectral (non normalisé, comme ``weights``).
    sampling : float
        ``Q`` à cette longueur d'onde.
    phase_scale : float
        Facteur ``2π · Q₁ / Q`` : phase [rad] = ``phase_scale · Σ a_j Z_j``.
    n_fft : int
        Côté de la grille FFT (pupille et plan focal fin).
    mask : np.ndarray
        Transmission de la pupille ``(n_fft, n_fft)``
        (:func:`eoqual.core.optics.pupil.pupil_mask`), centre en
        ``n_fft // 2``.
    basis : np.ndarray
        Modes de Zernike ``(K, n_fft, n_fft)`` dans l'ordre de
        ``OpticalPSFPlan.modes``.
    tilt : np.ndarray or None
        Rampe de phase ``(n_fft, n_fft)`` [rad], même centre que ``mask``,
        qui décale la PSF d'un demi-échantillon fin vers les indices
        décroissants sur chaque axe ; présente quand ``oversample`` est pair
        (le centre du pixel tombe alors entre deux échantillons fins),
        ``None`` sinon. Appliquée pour la PSF du détecteur, pas pour la
        PSF fine (centrée sur un échantillon, :func:`optical_psf_fine`).
    """

    weight: float
    sampling: float
    phase_scale: float
    n_fft: int
    mask: np.ndarray
    basis: np.ndarray
    tilt: np.ndarray | None = None


@dataclass
class OpticalPSFPlan:
    """
    Géométrie figée du calcul de :func:`optical_psf` : tout ce qui ne
    dépend pas des coefficients de Zernike ni du flou hors optique. Sert à
    évaluer la PSF de nombreuses fois (:meth:`evaluate`) et à la calculer
    hors de NumPy (PSF différentiable d'eoqual-neural), sur exactement la
    même pupille et la même grille.

    Le calcul, par longueur d'onde : ``|FFT(ifftshift(mask · exp(i ·
    phase_scale · Σ a_j Z_j)))|²``, filtré par la FTO hors optique
    (:func:`nonoptical_otf`), recentré par ``fftshift``, recadré à
    ``fine_n × fine_n`` autour de ``n_fft // 2``, normalisé par sa somme
    sur toute la grille, pondéré par ``weight`` ; puis valeurs négatives
    mises à 0 et, pour la PSF du détecteur, somme des blocs ``oversample ×
    oversample``.

    Attributes
    ----------
    modes : tuple of int
        Indices de Noll des coefficients attendus, dans l'ordre.
    size, oversample : int
        Côté de la PSF du détecteur et sur-échantillonnage de la grille fine.
    smear_angle : float
        Direction du filé [rad].
    terms : list of PlanTerm
    """

    modes: tuple
    size: int
    oversample: int
    smear_angle: float
    terms: list = field(default_factory=list)

    @property
    def fine_n(self) -> int:
        """Côté de la PSF sur la grille fine."""
        return self.size * self.oversample

    def evaluate(self, coeffs=None, *, jitter_sigma: float = 0.0, smear_length: float = 0.0,
                 diffusion_sigma: float = 0.0, fine: bool = False) -> np.ndarray:
        """
        PSF du détecteur (ou fine si ``fine``) pour les coefficients
        ``coeffs`` (un par mode de ``modes``, en ondes) ; identique à
        :func:`optical_psf` / :func:`optical_psf_fine` aux mêmes
        paramètres (``oversample`` pair : voir ces fonctions pour le
        centrage).
        """
        coeffs = np.zeros(len(self.modes)) if coeffs is None else np.asarray(coeffs, dtype=np.float64)
        if coeffs.shape != (len(self.modes),):
            raise ValueError(f"{len(self.modes)} coefficients attendus (modes {self.modes}).")
        out = _evaluate_plan(self, coeffs, jitter_sigma, smear_length, diffusion_sigma, pixel_centered=not fine)
        out = np.clip(out, 0, None)
        if fine:
            return out / out.sum()
        n, o = self.size, self.oversample
        det = out.reshape(n, o, n, o).sum(axis=(1, 3))
        return det / det.sum()


def optical_psf_plan(
    sampling,
    *,
    modes=(4,),
    obscuration: float = 0.0,
    weights=None,
    size: int | None = None,
    oversample: int = 5,
    pupil_samples: int | None = None,
    spiders: int = 0,
    spider_width: float = 0.0,
    spider_angle: float = 0.0,
    smear_angle: float = 0.0,
) -> OpticalPSFPlan:
    """
    Plan de calcul de :func:`optical_psf` pour les modes de Zernike
    ``modes`` (indices de Noll ou noms de :data:`ZERNIKE_NAMES`).

    Les paramètres sont ceux d':func:`optical_psf` ; ``size`` par défaut :
    celui de la seule diffraction (six anneaux noirs, au moins 9). Le flou
    hors optique (jitter, filé, diffusion) n'entre pas dans le plan : il
    est donné à l'évaluation.

    Examples
    --------
    >>> plan = optical_psf_plan(1.0, modes=range(4, 16), obscuration=0.3, size=15)
    >>> h = plan.evaluate([0.1] + [0.0] * 11, jitter_sigma=0.3)
    >>> bool(np.allclose(h, optical_psf(1.0, zernike={4: 0.1}, obscuration=0.3, jitter_sigma=0.3, size=15)))
    True
    """
    qs = np.atleast_1d(np.asarray(sampling, dtype=np.float64))
    if np.any(qs <= 0):
        raise ValueError("sampling (λf/(Dp)) doit être strictement positif.")
    w = np.ones(qs.size) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != qs.shape or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights doit avoir la taille de sampling, positif, de somme non nulle.")
    if int(oversample) != oversample or oversample < 1:
        raise ValueError("oversample doit être un entier ≥ 1.")
    oversample = int(oversample)
    if not 0.0 <= obscuration < 1.0:
        raise ValueError("obscuration doit être dans [0, 1[.")
    if spiders < 0 or spider_width < 0:
        raise ValueError("spiders et spider_width doivent être positifs ou nuls.")
    inv = {v: k for k, v in ZERNIKE_NAMES.items()}
    modes = tuple(inv[m] if isinstance(m, str) else int(m) for m in modes)
    if any(j < 1 for j in modes) or len(set(modes)) != len(modes):
        raise ValueError("modes : indices de Noll ≥ 1, distincts.")
    if size is None:
        size = max(9, 2 * np.ceil(6 * 0.61 * qs.max()) + 1)
    n = _odd(size)
    fine_n = n * oversample
    nterms = max(modes, default=0)
    idx = [j - 1 for j in modes]
    terms = []
    for q, wk in zip(qs, w):
        if wk == 0:
            continue
        dp = pupil_samples or max(48, int(np.ceil(2 * n / q)))
        n_fft = int(np.ceil(oversample * q * dp))
        n_fft = max(n_fft + (n_fft % 2), fine_n + 1)
        diameter = n_fft / (oversample * q)           # un pixel focal fin = p / oversample
        mask, basis = _pupil_and_basis(n_fft, diameter, obscuration, nterms,
                                       (spiders, spider_width, spider_angle))
        tilt = None
        if oversample % 2 == 0:
            # centre du pixel entre deux échantillons fins : PSF décalée de −1/2 échantillon sur chaque axe
            yy, xx = np.indices((n_fft, n_fft)) - n_fft // 2
            tilt = -np.pi * (yy + xx) / n_fft
        terms.append(PlanTerm(float(wk), float(q), float(2 * np.pi * qs[0] / q), n_fft, mask, basis[idx], tilt))
    return OpticalPSFPlan(modes, n, int(oversample), float(smear_angle), terms)


def _evaluate_plan(plan: OpticalPSFPlan, coeffs, jitter_sigma, smear_length, diffusion_sigma,
                   pixel_centered: bool = True) -> np.ndarray:
    """
    PSF sur la grille fine, avant mise à 0 des négatifs et intégration sur
    le pixel. ``oversample`` pair : centrée au centre du pixel central
    (entre deux échantillons, rampe ``tilt``) si ``pixel_centered``, sur
    l'échantillon d'indice ``fine_n // 2`` sinon (origine de la convolution
    de :func:`eoqual.deconvolution.simulate.blur`).
    """
    fine_n = plan.fine_n
    out = np.zeros((fine_n, fine_n))
    for t in plan.terms:
        phase = t.phase_scale * np.tensordot(coeffs, t.basis, axes=(0, 0)) if coeffs.size else 0.0
        if t.tilt is not None and pixel_centered:
            phase = phase + t.tilt
        amplitude = np.fft.fft2(np.fft.ifftshift(t.mask * np.exp(1j * phase)))
        psf = np.abs(amplitude) ** 2
        otf = nonoptical_otf(t.n_fft, plan.oversample, jitter_sigma, smear_length, plan.smear_angle,
                             diffusion_sigma)
        if otf is not None:
            psf = np.fft.ifft2(np.fft.fft2(psf) * otf).real
        psf = np.fft.fftshift(psf)
        c, lo = t.n_fft // 2, fine_n // 2
        hi = lo + fine_n % 2      # fine_n pair : centre en c − 1/2 (rampe ``tilt``) ou en c, indice lo du recadrage
        crop = psf[c - lo : c + hi, c - lo : c + hi]
        if fine_n % 2 == 0 and not (t.tilt is not None and pixel_centered):
            # centre sur l'échantillon lo : première ligne et première colonne sans symétrique, mises à 0
            crop = crop.copy()
            crop[0, :] = 0.0
            crop[:, 0] = 0.0
        out += t.weight * crop / psf.sum()
    return out


def _optical_fine(sampling, zernike, obscuration, jitter_sigma, weights, size, oversample, pupil_samples,
                  spiders, smear_length, smear_angle, diffusion_sigma, pixel_centered=True):
    """PSF sur la grille fine (avant clip et intégration), côté ``n`` du détecteur, ``oversample``."""
    for name, v in (("jitter_sigma", jitter_sigma), ("smear_length", smear_length),
                    ("diffusion_sigma", diffusion_sigma)):
        if v < 0:
            raise ValueError(f"{name} doit être positif ou nul.")
    coeffs = _zernike_array(zernike)
    if size is None:
        qmax = float(np.max(np.atleast_1d(np.asarray(sampling, dtype=np.float64))))
        size = max(9, 2 * np.ceil(6 * 0.61 * qmax + 3 * jitter_sigma + smear_length / 2
                                  + 3 * diffusion_sigma) + 1)
    plan = optical_psf_plan(sampling, modes=range(1, coeffs.size + 1), obscuration=obscuration, weights=weights,
                            size=size, oversample=oversample, pupil_samples=pupil_samples, spiders=spiders[0],
                            spider_width=spiders[1], spider_angle=spiders[2], smear_angle=smear_angle)
    return (_evaluate_plan(plan, coeffs, jitter_sigma, smear_length, diffusion_sigma, pixel_centered), plan.size,
            plan.oversample)


def nonoptical_otf(n_fft, oversample, jitter_sigma, smear_length, smear_angle, diffusion_sigma):
    """
    FTO du flou hors optique sur une grille fine ``n_fft × n_fft`` (fréquences
    de ``np.fft.fftfreq``, pas ``p / oversample``) : jitter et diffusion
    gaussiens ``exp(−2π² σ² f²)``, filé ``sinc(L · f_∥)`` dans la direction
    ``smear_angle`` ; longueurs en pixels du détecteur. ``None`` si tout est
    nul. Calcul : :func:`eoqual.core.optics.mtf.nonoptical_otf`.
    """
    if jitter_sigma <= 0 and smear_length <= 0 and diffusion_sigma <= 0:
        return None
    return _core_nonoptical_otf(n_fft, oversample, jitter_sigma=max(jitter_sigma, 0.0),
                                smear_length=max(smear_length, 0.0), smear_angle=smear_angle,
                                diffusion_sigma=max(diffusion_sigma, 0.0))


def wavefront_rms(zernike, obscuration: float = 0.0, *, spiders: int = 0, spider_width: float = 0.0,
                  spider_angle: float = 0.0, pupil_samples: int = 256) -> float:
    """
    Écart RMS réel du front d'onde ``W = Σ_j a_j Z_j`` [ondes] sur la
    pupille annulaire (bras d'araignée éventuels), piston exclu.

    Les polynômes de Zernike de Noll ne sont orthonormés que sur le disque
    plein : sans obturation, l'écart RMS vaut ``√(Σ_{j≥2} a_j²)`` ; avec
    une obturation ``ε``, les modes se recouvrent et l'écart se calcule sur
    la carte du front d'onde (:func:`eoqual.core.optics.wavefront.wavefront_rms`).
    Une défocalisation pure ``a₄`` a ainsi un écart RMS ``a₄ (1 − ε²)``.

    Parameters
    ----------
    zernike : dict or sequence
        Coefficients, même forme que pour :func:`optical_psf` (indices de
        Noll ou noms de :data:`ZERNIKE_NAMES`) [ondes].
    obscuration : float, default 0
        Obturation centrale (rapport des diamètres), dans ``[0, 1[``.
    spiders, spider_width, spider_angle :
        Bras d'araignée, comme pour :func:`optical_psf`.
    pupil_samples : int, default 256
        Échantillons sur le diamètre de la pupille. Le calcul retient les
        pixels dont le centre est dans l'anneau (masque binaire) : un
        masque anti-crénelé pondérerait des pixels de bord où les
        polynômes, nuls hors du disque, ne représentent pas le front
        d'onde. Écart à la valeur exacte : 1e-4 en relatif à 256
        échantillons (défocalisation, ε = 0 et 0,3).

    Examples
    --------
    >>> round(wavefront_rms({"defocus": 0.15}, obscuration=0.3), 3)
    0.137
    """
    if not 0.0 <= obscuration < 1.0:
        raise ValueError("obscuration doit être dans [0, 1[.")
    coeffs = _zernike_array(zernike)
    if coeffs.size == 0:
        return 0.0
    from eoqual.core.optics.pupil import zernike_basis

    n = int(pupil_samples) + 4
    c = (n - 1) / 2.0
    yy, xx = np.indices((n, n)) - c
    rho, theta = np.hypot(yy, xx) / (pupil_samples / 2.0), np.arctan2(yy, xx)
    mask = pupil_mask((n, n), pupil_samples / 2.0, center=(c, c), obscuration=obscuration, spiders=spiders,
                      spider_width=spider_width, spider_angle=spider_angle, supersample=1)
    basis = zernike_basis(coeffs.size, rho=rho, theta=theta)
    return core_wavefront_rms(np.tensordot(coeffs, basis, axes=(0, 0)), mask)
