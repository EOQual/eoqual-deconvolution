#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Observations synthétiques : flou par une PSF connue, puis bruit
gaussien ou poisson-gaussien. Sert aux tests, aux exemples et au
benchmark (vérité terrain connue).

Deux cadres :

- :func:`simulate_observation` : flou sur la grille du détecteur
  (``y = h ∗ x``), le modèle discret des méthodes de déconvolution ;
- :func:`simulate_sensor_image` : chaîne d'un capteur échantillonné,
  avec **repliement** — scène sur une grille fine, PSF fine
  (:func:`eoqual.deconvolution.psf.optical_psf_fine`), intégration sur le
  pixel, décimation, bruit ``Var = a + b·L``, quantification. À Q < 2,
  les fréquences de la scène au-delà de Nyquist se replient dans l'image
  comme sur un vrai capteur.
"""
from __future__ import annotations

import numpy as np

from eoqual.core.fourier.kernel import convolve_circular

from .utils import check_image, check_psf

__all__ = ["blur", "add_noise", "simulate_observation", "simulate_sensor_image"]


def blur(image: np.ndarray, psf: np.ndarray, boundary: str = "periodic") -> np.ndarray:
    """
    Convolue ``image`` par ``psf`` (somme ramenée à 1).

    Parameters
    ----------
    boundary : {"periodic", "reflect"}
        ``"periodic"`` : convolution circulaire (exacte pour une
        déconvolution avec ``boundary="periodic"``). ``"reflect"`` :
        prolongement miroir, comme une scène qui se poursuit hors champ —
        plus réaliste, à déconvoluer avec ``boundary="reflect"``.
    """
    x = check_image(image)
    h = check_psf(psf, x.shape)
    if boundary == "periodic":
        return convolve_circular(x, h)
    if boundary == "reflect":
        # Prolongement miroir (« reflect » de scipy = « symmetric » de numpy),
        # puis convolution circulaire : même centrage que psf2otf, y compris
        # pour une PSF de taille paire ; la marge absorbe le repliement.
        my, mx = h.shape
        padded = np.pad(x, ((my, my), (mx, mx)), mode="symmetric")
        return convolve_circular(padded, h)[my:-my, mx:-mx]
    raise ValueError(f"boundary doit valoir 'periodic' ou 'reflect', reçu {boundary!r}.")


def add_noise(
    image: np.ndarray,
    sigma: float = 0.0,
    *,
    gain: float | None = None,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """
    Ajoute un bruit gaussien d'écart-type ``sigma`` et, si ``gain`` est
    donné, un bruit photonique de Poisson.

    Parameters
    ----------
    sigma : float
        Écart-type du bruit gaussien additif (lecture), unités de l'image.
    gain : float, optional
        Nombre de photo-électrons par unité d'image : le signal ``x``
        devient ``Poisson(gain·x) / gain`` (variance ``x / gain``).
    seed : int or Generator, optional
        Graine du tirage.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(image, dtype=np.float64)
    if gain is not None:
        if gain <= 0:
            raise ValueError("gain doit être strictement positif.")
        x = rng.poisson(np.clip(x, 0, None) * gain) / gain
    if sigma > 0:
        x = x + rng.normal(0.0, sigma, x.shape)
    return x


def simulate_observation(
    image: np.ndarray,
    psf: np.ndarray,
    sigma: float = 0.0,
    *,
    gain: float | None = None,
    boundary: str = "periodic",
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Flou (:func:`blur`) puis bruit (:func:`add_noise`)."""
    return add_noise(blur(image, psf, boundary), sigma, gain=gain, seed=seed)


def simulate_sensor_image(
    scene: np.ndarray,
    psf_fine: np.ndarray,
    oversample: int,
    *,
    noise: tuple[float, float] = (0.0, 0.0),
    bits: int | None = None,
    data_range: tuple[float, float] | None = None,
    boundary: str = "periodic",
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """
    Image d'un capteur échantillonné, repliement compris.

    Chaîne : scène fine ``⊛ psf_fine`` (grille de pas ``p / oversample``),
    moyenne sur chaque bloc ``oversample × oversample`` (intégration sur
    le pixel, facteur de remplissage 1, et décimation), bruit, puis
    quantification.

    ``oversample`` impair : une scène réduite à un Dirac d'amplitude
    ``oversample²`` placé au sous-pixel central d'un pixel donne exactement
    :func:`eoqual.deconvolution.psf.optical_psf` centrée sur ce pixel
    (``psf_fine`` venant d':func:`~eoqual.deconvolution.psf.optical_psf_fine`
    avec le même ``oversample``).

    Parameters
    ----------
    scene : np.ndarray
        Luminance sur la grille fine ; chaque côté multiple de
        ``oversample``.
    psf_fine : np.ndarray
        PSF sur la même grille fine (optique et flou hors optique, sans
        intégration sur le pixel), côté impair.
    oversample : int
        Sous-pixels par pixel et par côté.
    noise : (a, b), default (0, 0)
        Bruit de variance ``a + b·L`` (convention EOQual : ``a`` plancher,
        ``b`` pente), en unités de l'image : gaussien d'écart-type ``√a``
        plus photonique de Poisson de gain ``1/b`` (:func:`add_noise`).
    bits : int, optional
        Quantification sur ``2^bits`` niveaux dans ``data_range``
        (écrêtage aux bornes).
    data_range : (min, max), optional
        Plage de la quantification ; obligatoire avec ``bits``.
    boundary : {"periodic", "reflect"}, default "periodic"
        Bords du flou sur la grille fine (:func:`blur`).
    seed : int or Generator, optional
        Graine du bruit.

    Returns
    -------
    np.ndarray
        Image ``(H / oversample, W / oversample)``.

    Examples
    --------
    >>> from eoqual.deconvolution.psf import optical_psf_fine
    >>> h = optical_psf_fine(1.0, zernike={4: 0.1}, obscuration=0.3, size=11, oversample=5)
    >>> y = simulate_sensor_image(np.ones((100, 100)), h, 5, noise=(1e-4, 1e-3), seed=0)
    >>> y.shape
    (20, 20)
    """
    x = check_image(scene)
    o = int(oversample)
    if o < 1:
        raise ValueError("oversample doit valoir au moins 1.")
    if x.shape[0] % o or x.shape[1] % o:
        raise ValueError(f"Les côtés de la scène {x.shape} doivent être multiples de oversample ({o}).")
    a, b = (float(v) for v in noise)
    if a < 0 or b < 0:
        raise ValueError("noise = (a, b) doit être positif ou nul.")
    blurred = blur(x, psf_fine, boundary)
    h, w = x.shape[0] // o, x.shape[1] // o
    y = blurred.reshape(h, o, w, o).mean(axis=(1, 3))
    if a > 0 or b > 0:
        y = add_noise(y, np.sqrt(a), gain=1.0 / b if b > 0 else None, seed=seed)
    if bits is not None:
        if data_range is None:
            raise ValueError("bits demande data_range = (min, max).")
        lo, hi = (float(v) for v in data_range)
        if not hi > lo or bits < 1:
            raise ValueError("data_range doit être croissant et bits ≥ 1.")
        step = (hi - lo) / (2 ** int(bits) - 1)
        y = lo + step * np.clip(np.round((y - lo) / step), 0, 2 ** int(bits) - 1)
    return y
