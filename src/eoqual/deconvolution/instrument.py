#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tirage aléatoire de PSF d'un instrument spatial, pour constituer des
données d'entraînement ou de test à vérité connue (identification de la
PSF, restauration).

Chaque tirage fixe :

- l'**optique** : échantillonnage ``Q`` (ou une plage), pupille
  (obturation, bras d'araignée), bande spectrale, et les coefficients de
  Zernike tirés uniformément dans leurs plages — les modes **estimés**
  (``zernike``, renvoyés comme cibles) et les modes de **nuisance**
  (``nuisance``, ordres élevés présents dans la PSF mais pas dans les
  cibles) ;
- la **partie hors optique connue** (``"jitter"``, ``"smear"``,
  ``"diffusion"``, en pixels) : une valeur nominale tirée dans sa plage,
  celle que l'on connaît et que l'on donnerait à un estimateur, et une
  valeur **vraie** égale à la nominale plus une erreur gaussienne
  d'écart-type ``uncertainty`` (tronquée à 0), celle qui forme la PSF.

La PSF est calculée par :func:`eoqual.deconvolution.psf.optical_psf`
(grille du détecteur) et :func:`~eoqual.deconvolution.psf.optical_psf_fine`
(grille fine, pour :func:`eoqual.deconvolution.simulate.simulate_sensor_image`).

Les plages par défaut sont illustratives (instrument à Q ≈ 1, obturation
0,3, ordres radiaux 2 à 4 estimés, 5 à 7 en nuisance) : elles se règlent
sur le bilan optique et le bilan de stabilité de l'instrument visé.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .psf import NON_OPTICAL, ZERNIKE_NAMES, optical_psf, optical_psf_fine

__all__ = ["PSFDraw", "InstrumentPSFSampler"]
_NAME_TO_J = {v: k for k, v in ZERNIKE_NAMES.items()}


def _noll(key) -> int:
    j = _NAME_TO_J[key] if isinstance(key, str) else int(key)
    if j < 2:
        raise ValueError("Piston (j = 1) sans effet sur la PSF : indices de Noll ≥ 2.")
    return j


def _default_zernike() -> dict:
    # Ordres radiaux 2 à 4 complets (Z4 à Z15), défocalisation ≥ 0.
    out = {4: (0.0, 0.25)}
    out.update({j: (-0.05, 0.05) for j in range(5, 16)})
    return out


def _default_nuisance() -> dict:
    # Ordres radiaux 5 à 7 (Z16 à Z36), faibles.
    return {j: (-0.01, 0.01) for j in range(16, 37)}


@dataclass
class PSFDraw:
    """
    Un tirage d':class:`InstrumentPSFSampler`.

    Attributes
    ----------
    sampling : float or np.ndarray
        ``Q`` (une valeur par longueur d'onde si bande spectrale).
    zernike : dict
        Modes estimés ``{Noll: coefficient}`` [ondes] : les cibles.
    nuisance : dict
        Modes de nuisance ``{Noll: coefficient}`` [ondes], présents dans
        la PSF.
    known : dict
        Valeurs **nominales** des parties hors optique [pixels], celles
        que l'on connaît.
    true : dict
        Valeurs **vraies** des parties hors optique [pixels], celles qui
        forment la PSF.
    psf : np.ndarray or None
        PSF sur la grille du détecteur.
    psf_fine : np.ndarray or None
        PSF sur la grille fine (avant intégration sur le pixel).
    """

    sampling: object
    zernike: dict
    nuisance: dict
    known: dict
    true: dict
    psf: np.ndarray | None = None
    psf_fine: np.ndarray | None = None


@dataclass
class InstrumentPSFSampler:
    """
    Loi des PSF d'un instrument (voir le module).

    Attributes
    ----------
    sampling : float or (float, float)
        ``Q = λf/(Dp)`` à la longueur d'onde centrale, ou plage uniforme.
    band : (float, float), optional
        Bande spectrale relative ``(λ_min/λ_c, λ_max/λ_c)``, échantillonnée
        sur ``band_samples`` longueurs d'onde de poids égaux (``Q ∝ λ``) ;
        ``None`` : monochromatique.
    band_samples : int, default 5
    obscuration, spiders, spider_width, spider_angle :
        Pupille (:func:`eoqual.core.optics.pupil.pupil_mask`).
    zernike : dict
        Modes estimés et leurs plages ``{nom ou Noll: (bas, haut)}``
        [ondes, coefficients de Noll sur le disque plein].
    nuisance : dict
        Modes de nuisance et leurs plages.
    known : dict
        Plages des valeurs nominales hors optique ``{"jitter" | "smear" |
        "diffusion": (bas, haut)}`` [pixels] ; absentes : nulles.
    uncertainty : dict
        Écart-type de l'erreur sur chaque valeur nominale [pixels] ;
        absent : connue exactement.
    smear_angle : float, default π/2
        Direction du filé (le long des colonnes).
    size, oversample :
        Support (impair) de la PSF du détecteur et sur-échantillonnage de
        la grille fine.
    """

    sampling: object = 1.0
    band: tuple | None = None
    band_samples: int = 5
    obscuration: float = 0.3
    spiders: int = 0
    spider_width: float = 0.0
    spider_angle: float = 0.0
    zernike: dict = field(default_factory=_default_zernike)
    nuisance: dict = field(default_factory=_default_nuisance)
    known: dict = field(default_factory=lambda: {"jitter": (0.0, 0.4), "smear": (0.0, 0.5),
                                                 "diffusion": (0.0, 0.3)})
    uncertainty: dict = field(default_factory=lambda: {"jitter": 0.05, "smear": 0.05, "diffusion": 0.05})
    smear_angle: float = float(np.pi / 2)
    size: int = 15
    oversample: int = 5

    def __post_init__(self):
        self._zernike = {_noll(k): (float(lo), float(hi)) for k, (lo, hi) in self.zernike.items()}
        self._nuisance = {_noll(k): (float(lo), float(hi)) for k, (lo, hi) in self.nuisance.items()}
        both = set(self._zernike) & set(self._nuisance)
        if both:
            raise ValueError(f"Modes à la fois estimés et de nuisance : {sorted(both)}.")
        for k in list(self.known) + list(self.uncertainty):
            if k not in NON_OPTICAL:
                raise ValueError(f"Partie hors optique inconnue {k!r} : {NON_OPTICAL}.")
        for k, (lo, hi) in self.known.items():
            if not 0 <= lo <= hi:
                raise ValueError(f"Plage de {k!r} invalide : ({lo}, {hi}).")
        for k, (lo, hi) in {**self._zernike, **self._nuisance}.items():
            if not lo <= hi:
                raise ValueError(f"Plage du mode {k} invalide : ({lo}, {hi}).")

    @property
    def modes(self) -> list[int]:
        """Indices de Noll des modes estimés, dans l'ordre des cibles."""
        return sorted(self._zernike)

    def _sampling(self, rng) -> object:
        q = self.sampling
        q = float(rng.uniform(*q)) if isinstance(q, (tuple, list)) else float(q)
        if self.band is None:
            return q
        lo, hi = self.band
        return q * np.linspace(lo, hi, int(self.band_samples))

    def draw_parameters(self, rng: np.random.Generator) -> PSFDraw:
        """Paramètres d'un tirage, sans calculer la PSF."""
        u = lambda r: float(rng.uniform(*r))
        sampling = self._sampling(rng)
        zernike = {j: u(r) for j, r in sorted(self._zernike.items())}
        nuisance = {j: u(r) for j, r in sorted(self._nuisance.items())}
        known, true = {}, {}
        for k in NON_OPTICAL:
            nominal = u(self.known[k]) if k in self.known else 0.0
            err = float(rng.normal(0.0, self.uncertainty[k])) if self.uncertainty.get(k, 0.0) > 0 else 0.0
            known[k], true[k] = nominal, max(nominal + err, 0.0)
        return PSFDraw(sampling, zernike, nuisance, known, true)

    def psf_kwargs(self, draw: PSFDraw) -> dict:
        """Arguments d':func:`optical_psf` / :func:`optical_psf_fine` formant la PSF vraie d'un tirage."""
        return dict(zernike={**draw.zernike, **draw.nuisance}, obscuration=self.obscuration,
                    spiders=self.spiders, spider_width=self.spider_width, spider_angle=self.spider_angle,
                    jitter_sigma=draw.true["jitter"], smear_length=draw.true["smear"],
                    smear_angle=self.smear_angle, diffusion_sigma=draw.true["diffusion"],
                    size=self.size, oversample=self.oversample)

    def __call__(self, rng: np.random.Generator, *, fine: bool = True) -> PSFDraw:
        """Tirage complet : paramètres, PSF du détecteur et, si ``fine``, PSF fine."""
        draw = self.draw_parameters(rng)
        kw = self.psf_kwargs(draw)
        if fine:
            draw.psf_fine = optical_psf_fine(draw.sampling, **kw).astype(np.float32)
            o, n = self.oversample, self.size
            if o % 2:
                det = draw.psf_fine.astype(np.float64).reshape(n, o, n, o).sum(axis=(1, 3))
                draw.psf = (det / det.sum()).astype(np.float32)
            else:   # PSF fine centrée sur un échantillon, pas sur le pixel : PSF du détecteur recalculée
                draw.psf = optical_psf(draw.sampling, **kw).astype(np.float32)
        else:
            draw.psf = optical_psf(draw.sampling, **kw).astype(np.float32)
        return draw
