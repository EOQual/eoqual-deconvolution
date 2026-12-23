#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Banc d'essai de ``blind_optics`` (docs/technique/aveugle.md §8.2,
docs/technique/benchmark.md) : PSNR après restauration TV avec la PSF estimée, comparé à
la vraie PSF, à la PSF nominale (sans aberration) et à ``blind_l0``.

    python examples/blind_optics_benchmark.py [--sensor] [IMAGE.tif]

Scènes : « astronaut » (scikit-image) et, si ``IMAGE.tif`` est donnée
(orthophotographie RVB 8 bits, 2048 px au moins), deux extraits 256×256
réduits d'un facteur 4 (moyenne 2×2 puis un pixel sur deux : scène nette
à l'échelle du pixel, sans flou propre marqué).

L'image se donne par son chemin, ou par son nom dans le catalogue
d'eoqual-images (``examples/_images.py``, variable ``EOQUAL_IMAGES``, par
exemple ``capitole_2048``) ; seul l'extrait 2048 × 2048 du coin haut
gauche est lu, le seul utilisé.

Instrument : Q = 1, obturation 0.3, jitter 0.35 px connu (fixé), cinq
cas d'aberrations inconnues, bruit σ = 0.003 et 0.01.

``--sensor`` : capteur échantillonné, avec repliement. La scène est
donnée sur une grille ``O = 3`` fois plus fine que le détecteur
(« astronaut » : 510×510 échantillons, soit 170×170 pixels ;
orthophotographie : grille native, deux extraits disjoints de 768×768
échantillons, soit 256×256 pixels de 3 pixels natifs) ; l'image est formée par ``simulate_sensor_image`` (PSF
fine, intégration sur le pixel, décimation, bruit gaussien σ). La
référence du PSNR est la scène au sous-pixel central de chaque pixel :
c'est l'objet ``x`` du modèle discret ``y = h ⊛ x`` des méthodes, exact
pour une scène limitée à la bande du détecteur ; l'écart restant mesure
le repliement.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from skimage import color, data

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _images  # noqa: E402  (fichier ou image du catalogue d'eoqual-images)

from eoqual.deconvolution import deconvolve
from eoqual.deconvolution.backends.optics_blind import OpticalModel, optics_blind_deconvolve
from eoqual.deconvolution.psf import optical_psf, optical_psf_fine
from eoqual.deconvolution.simulate import simulate_observation, simulate_sensor_image

Q, EPS, JIT = 1.0, 0.3, 0.35
O = 3   # sur-échantillonnage de la scène en mode --sensor
CASES = {
    "défoc. 0.12": ({"defocus": 0.12}, {"defocus": (0, 0.4)}, {"jitter": JIT}),
    "défoc. 0.25": ({"defocus": 0.25}, {"defocus": (0, 0.4)}, {"jitter": JIT}),
    "défoc. + astig.": ({"defocus": 0.12, "astig_0": 0.06},
                        {"defocus": (0, 0.4), "astig_0": (-0.1, 0.1), "astig_45": (-0.1, 0.1)}, {"jitter": JIT}),
    "défoc. + jitter libre": ({"defocus": 0.12}, {"defocus": (0, 0.4), "jitter": (0, 0.8)}, {}),
    "défoc. + coma": ({"defocus": 0.2, "coma_x": 0.06},
                      {"defocus": (0, 0.4), "coma_x": (-0.1, 0.1), "coma_y": (-0.1, 0.1)}, {"jitter": JIT}),
}


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


def _gray(path):
    rgb = _images.read_rgb8(path, (0, 0, 2048, 2048)).astype(np.float64) / 255.0
    return (rgb**2.2) @ np.array([0.2126, 0.7152, 0.0722])                # luminance linéaire


def scenes(path=None):
    out = {"astronaut": color.rgb2gray(data.astronaut())[100:356, 150:406].astype(np.float64)}
    if path:
        g = _gray(path)
        n = min(g.shape) // 2 * 2
        small = g[:n, :n].reshape(n // 2, 2, n // 2, 2).mean(axis=(1, 3))[::2, ::2]
        out["urbain"] = small[100:356, 150:406]
        out["parc"] = small[0:256, 256:512]
    return out


def fine_scenes(path=None):
    """Scènes sur la grille fine (côtés multiples de ``O``)."""
    out = {"astronaut": color.rgb2gray(data.astronaut())[:510, :510].astype(np.float64)}
    if path:
        g = _gray(path)                                   # grille native, disjoints
        out["urbain"] = g[800:1568, 600:1368]
        out["parc"] = g[0:768, 1280:2048]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image", nargs="?", help="orthophotographie RVB 8 bits (TIFF), ou nom du catalogue d'eoqual-images")
    ap.add_argument("--sensor", action="store_true", help="capteur échantillonné, avec repliement")
    args = ap.parse_args()
    o = O if args.sensor else 5
    sc = (fine_scenes if args.sensor else scenes)(args.image)
    print("| cas | scène | σ | vraie PSF | nominale | blind_l0 | evidence | l0 | θ estimé (evidence) | temps |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for cname, (true, free, fixed) in CASES.items():
        kw = dict(zernike=true, obscuration=EPS, jitter_sigma=JIT, size=15, oversample=o)
        h_true = optical_psf(Q, **kw)
        h_fine = optical_psf_fine(Q, **kw) if args.sensor else None
        model = OpticalModel(Q, free, fixed, EPS, size=15, oversample=o)
        nominal_theta = [JIT if k == "jitter" else 0.0 for k in model.names]
        for sn, scene in sc.items():
            x = scene[o // 2 :: o, o // 2 :: o] if args.sensor else scene
            for sig in (0.003, 0.01):
                if args.sensor:
                    y = simulate_sensor_image(scene, h_fine, o, noise=(sig**2, 0.0), boundary="reflect", seed=1)
                else:
                    y = simulate_observation(x, h_true, sig, boundary="reflect", seed=1)
                r = lambda h: psnr(x, deconvolve(y, h, "tv_primal_dual", sigma=sig))
                t = time.time()
                ev = optics_blind_deconvolve(y, model, sig)
                dt = time.time() - t
                l0 = optics_blind_deconvolve(y, model, sig, estimator="l0")
                bl = deconvolve(y, None, "blind_l0", sigma=sig, psf_size=15)
                est = ", ".join(f"{k} {v:.2f}" for k, v in ev.params.items() if k != "jitter" or "jitter" in free)
                print(f"| {cname} | {sn} | {sig} | {r(h_true):.2f} | {r(model.psf(nominal_theta)):.2f} | "
                      f"{psnr(x, bl):.2f} | {psnr(x, ev.image):.2f} | {psnr(x, l0.image):.2f} | {est} | {dt:.0f} s |",
                      flush=True)


if __name__ == "__main__":
    main()
