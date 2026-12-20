#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scènes d'entraînement et de test : chargement d'images nettes, tirage de
vignettes sur la grille fine, et paires (image de capteur, vérité) pour
l'identification de la PSF. Sans dépendance à PyTorch.

Les scènes sont des images de licence claire (par exemple des
orthophotographies sous Licence Ouverte 2.0), **linéarisées** (le flou
d'un instrument s'applique à la luminance) et réduites par moyenne de
blocs jusqu'au pas de la grille fine ``p / oversample`` du capteur
simulé : une orthophotographie de 0,2 m pour un capteur de 1 m et
``oversample = 5`` s'emploie telle quelle ; plus fine, on la réduit. La
moyenne de blocs d'un facteur entier est l'agrégation exacte (filtre
boîte, méthode ``"box"`` d'eoqual-resampling) ; elle ajoute à la scène le
flou d'un pixel de la grille fine, négligeable devant celui de
l'instrument.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .instrument import InstrumentPSFSampler, PSFDraw
from .simulate import simulate_sensor_image

__all__ = ["load_training_images", "SceneTileSampler", "SensorSample", "SensorSampleGenerator"]


def load_training_images(paths, *, gamma: float | None = None, reduce: int = 1) -> list[np.ndarray]:
    """
    Images d'entraînement en niveaux de gris, flottantes dans [0, 1].

    Parameters
    ----------
    paths : sequence
        Fichiers (TIFF, PNG, JPEG) ou tableaux déjà chargés.
    gamma : float, optional
        Linéarisation ``x**gamma`` d'une image encodée (sRGB ≈ 2.2) : le
        flou d'un instrument s'applique à la luminance **linéaire**.
    reduce : int, default 1
        Réduction par moyenne ``reduce × reduce`` (une orthophotographie
        plus fine que le pixel visé donne des vignettes nettes à l'échelle
        du pixel, sans flou propre marqué).
    """
    out = []
    for p in paths:
        if isinstance(p, np.ndarray):
            img = p.astype(np.float64)
        else:
            path = Path(p)
            if path.suffix.lower() in (".tif", ".tiff"):
                import tifffile

                img = tifffile.imread(path).astype(np.float64)
            else:
                import imageio.v3 as iio

                img = iio.imread(path).astype(np.float64)
        if img.ndim == 3:
            img = img[..., :3] @ np.array([0.2126, 0.7152, 0.0722])[: img.shape[-1]] if img.shape[-1] >= 3 else img[..., 0]
        img = img / (255.0 if img.max() > 1.5 and img.max() <= 255 else (img.max() if img.max() > 1.5 else 1.0))
        if gamma:
            img = np.clip(img, 0, 1) ** gamma
        if reduce > 1:
            h, w = (img.shape[0] // reduce) * reduce, (img.shape[1] // reduce) * reduce
            img = img[:h, :w].reshape(h // reduce, reduce, w // reduce, reduce).mean(axis=(1, 3))
        out.append(img.astype(np.float32))
    return out


class SceneTileSampler:
    """
    Vignettes de scène sur la grille fine : ``tile`` pixels du détecteur
    de côté, soit ``tile · oversample`` échantillons fins, tirées au hasard
    dans une image au hasard, tournées d'un multiple de 90° et retournées.

    Parameters
    ----------
    images : sequence of np.ndarray
        Scènes sur la grille fine (:func:`load_training_images`) ; gardées
        dans leur type flottant (float32 conseillé pour les grandes
        scènes), vignettes rendues en float64.
    tile : int
        Côté de la vignette en pixels du détecteur.
    oversample : int
        Sous-pixels par pixel et par côté.
    """

    def __init__(self, images, tile: int, oversample: int):
        side = int(tile) * int(oversample)
        # flottants gardés tels quels (float32 : moitié moins de mémoire, copiée dans chaque processus de tirage)
        self.images = [im if np.issubdtype(im.dtype, np.floating) else im.astype(np.float64)
                       for im in map(np.asarray, images) if min(im.shape) >= side]
        if not self.images:
            raise ValueError(f"Aucune image d'au moins {side} échantillons de côté.")
        self.tile, self.oversample, self.side = int(tile), int(oversample), side

    def __call__(self, rng: np.random.Generator) -> np.ndarray:
        im = self.images[rng.integers(len(self.images))]
        r = rng.integers(0, im.shape[0] - self.side + 1)
        c = rng.integers(0, im.shape[1] - self.side + 1)
        t = np.rot90(im[r : r + self.side, c : c + self.side], rng.integers(4))
        if rng.random() < 0.5:
            t = t[:, ::-1]
        return np.ascontiguousarray(t, dtype=np.float64)


@dataclass
class SensorSample:
    """
    Une image de capteur simulée et sa vérité.

    Attributes
    ----------
    image : np.ndarray
        Image du détecteur (repliement, bruit, quantification compris).
    clean : np.ndarray
        Même image sans bruit ni quantification.
    scene : np.ndarray
        Vignette de scène sur la grille fine.
    draw : PSFDraw
        Paramètres et PSF du tirage.
    noise : (float, float)
        ``(a, b)`` du bruit ``Var = a + b·L``.
    """

    image: np.ndarray
    clean: np.ndarray
    scene: np.ndarray
    draw: PSFDraw
    noise: tuple


@dataclass
class SensorSampleGenerator:
    """
    Paires (image de capteur, vérité) : vignette de scène, PSF tirée par
    ``psf`` (grille fine), :func:`~eoqual.deconvolution.simulate.simulate_sensor_image`
    avec un bruit ``a + b·L`` tiré dans ``noise_a`` et ``noise_b``
    (uniformes), quantification optionnelle sur ``bits`` dans
    ``data_range``. Bords périodiques : la vignette est floutée comme un
    motif périodique (ses bords ne portent pas la scène voisine).

    Attributes
    ----------
    scenes : SceneTileSampler
    psf : InstrumentPSFSampler
        Son ``oversample`` doit être celui de ``scenes``.
    noise_a, noise_b : (float, float)
        Plages du plancher ``a`` et de la pente ``b`` (unités de la scène).
    bits : int, optional
    data_range : (float, float), optional
    """

    scenes: SceneTileSampler
    psf: InstrumentPSFSampler
    noise_a: tuple = (0.0, 1e-4)
    noise_b: tuple = (0.0, 1e-3)
    bits: int | None = None
    data_range: tuple | None = None

    def __post_init__(self):
        if self.psf.oversample != self.scenes.oversample:
            raise ValueError("psf.oversample et scenes.oversample doivent être égaux.")
        if self.psf.size * self.psf.oversample > self.scenes.side:
            raise ValueError("La vignette doit être au moins aussi grande que le support de la PSF.")

    def __call__(self, rng: np.random.Generator) -> SensorSample:
        scene = self.scenes(rng)
        draw = self.psf(rng, fine=True)
        a, b = float(rng.uniform(*self.noise_a)), float(rng.uniform(*self.noise_b))
        o = self.psf.oversample
        clean = simulate_sensor_image(scene, draw.psf_fine, o)
        image = simulate_sensor_image(scene, draw.psf_fine, o, noise=(a, b), bits=self.bits,
                                      data_range=self.data_range, seed=rng)
        return SensorSample(image, clean, scene, draw, (a, b))
