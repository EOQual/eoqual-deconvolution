#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Identifiabilité des modes de Zernike sur une PSF de détecteur
(docs/technique/aveugle.md §8.2.5, docs/technique/pistes.md §12.2.5).

    python examples/identifiability.py

1. **Directions mesurables.** Jacobienne de ``optical_psf`` par rapport
   aux modes Z4 à Z_J (basculements exclus : ce sont des décalages),
   linéarisée autour d'un front d'onde faiblement aberrant. Une direction
   singulière est comptée mesurable si une variation ``δ`` (en ondes) le
   long d'elle change la PSF plus que son erreur d'estimation, fixée par
   un rapport signal sur erreur (13, 20, 30 dB) :
   ``s_k · δ > ‖h‖ · 10^(−RSE/20)``.

2. **Signe des modes pairs.** Sur une pupille centrosymétrique, inverser
   tous les modes pairs donne la même PSF ; avec un nombre impair de bras
   d'araignée, la PSF change, peu. Écart relatif en norme 2, comparé à
   l'inversion de la seule défocalisation.

Calcul déterministe, quelques secondes.
"""
from __future__ import annotations

import numpy as np

from eoqual.deconvolution.psf import optical_psf

EPS = 0.3
SIZE = 15
BASE = {4: 0.10, 5: 0.03, 6: -0.02, 7: 0.02, 8: -0.03, 11: 0.02}  # point de linéarisation [ondes]
SNR_DB = (13, 20, 30)


def jacobian(q: float, j_max: int, base: dict, step: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Jacobienne (différences centrées) de la PSF par rapport à Z4…Z_j_max, et PSF au point."""
    f = lambda z: optical_psf(q, zernike=z, obscuration=EPS, size=SIZE)
    cols = []
    for j in range(4, j_max + 1):
        zp, zm = dict(base), dict(base)
        zp[j] = zp.get(j, 0.0) + step
        zm[j] = zm.get(j, 0.0) - step
        cols.append(((f(zp) - f(zm)) / (2 * step)).ravel())
    return np.array(cols).T, f(base)


def measurable(singular: np.ndarray, norm_h: float, delta: float, snr_db: float) -> int:
    return int(np.sum(singular * delta > norm_h * 10 ** (-snr_db / 20)))


def identifiability_table() -> None:
    print("1. Directions mesurables (Q, modes Z4..ZJ, variation δ) à "
          + " / ".join(f"{s} dB" for s in SNR_DB))
    print(f"   obturation {EPS}, PSF {SIZE}×{SIZE}, linéarisation autour de {BASE}")
    print(f"   {'Q':>4} {'J':>4} {'modes':>6} {'δ':>6}   " + "  ".join(f"{s:>5}" for s in SNR_DB))
    for q in (1.0, 2.0):
        for j_max in (11, 15, 36):
            a, h0 = jacobian(q, j_max, BASE)
            s = np.linalg.svd(a, compute_uv=False)
            n0 = float(np.linalg.norm(h0))
            for delta in (0.05, 0.02):
                counts = [measurable(s, n0, delta, snr) for snr in SNR_DB]
                print(f"   {q:4.1f} {j_max:4d} {a.shape[1]:6d} {delta:6.2f}   "
                      + "  ".join(f"{c:5d}" for c in counts))


def sign_ambiguity() -> None:
    q = 1.0
    even, odd = {4: 0.1, 6: 0.04}, {8: 0.05}
    flipped = {j: -a for j, a in even.items()}
    rel = lambda h, g: float(np.linalg.norm(h - g) / np.linalg.norm(h))
    print("\n2. Signe des modes pairs (Q = 1, défoc. 0.1, astig. 0.04, coma 0.05) :"
          " écart relatif en norme 2")
    for arms in (4, 3):
        for width in (0.01, 0.02, 0.03, 0.05):
            kw = dict(obscuration=EPS, spiders=arms, spider_width=width, size=SIZE)
            h = optical_psf(q, zernike={**even, **odd}, **kw)
            h_even = optical_psf(q, zernike={**flipped, **odd}, **kw)
            h_defoc = optical_psf(q, zernike={**even, 4: -0.1, **odd}, **kw)
            print(f"   {arms} bras de {width:.2f} D : modes pairs inversés {100 * rel(h, h_even):5.1f} %,"
                  f" défocalisation seule inversée {100 * rel(h, h_defoc):5.1f} %")


if __name__ == "__main__":
    identifiability_table()
    sign_ambiguity()
