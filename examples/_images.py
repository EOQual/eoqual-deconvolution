#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Images des exemples : un fichier, ou une image du catalogue d'eoqual-images.

Un exemple qui lit une orthophotographie RVB 8 bits accepte indifféremment
son chemin, ou son nom dans le catalogue d'eoqual-images (par exemple
``capitole_10240``, ``pcrs_564400_6264000``, ``oam_kingston_2017``),
dossier désigné par la variable ``EOQUAL_IMAGES`` (local, HTTP(S) ou S3) :

    pip install git+https://github.com/EOQual/eoqual-images.git
    export EOQUAL_IMAGES=/chemin/vers/IMAGES

Un fichier est lu par tifffile, comme avant ; un nom du catalogue par
``eoqual.images.read_image`` (lecture par fenêtre, sans charger toute
l'image). Les niveaux sont identiques (entiers 0–255). Origine, licence
et mention d'attribution de chaque image : documentation d'eoqual-images.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def is_catalog_name(source) -> bool:
    """``source`` n'est pas un fichier existant : c'est un nom du catalogue."""
    return not Path(str(source)).is_file()


def image_shape(source) -> tuple[int, int]:
    """(lignes, colonnes) de l'image."""
    if is_catalog_name(source):
        from eoqual.images import image_shape as shape

        return shape(str(source))
    import tifffile

    with tifffile.TiffFile(source) as tif:
        return tuple(tif.pages[0].shape[:2])


def read_rgb8(source, window=None) -> np.ndarray:
    """
    Bandes RVB en entiers 8 bits ``(lignes, colonnes, 3)``.

    Parameters
    ----------
    source : str or Path
        Fichier, ou nom du catalogue d'eoqual-images.
    window : (ligne, colonne, lignes, colonnes), optional
        Fenêtre lue ; défaut : toute l'image. Bornée à l'image.
    """
    if is_catalog_name(source):
        try:
            from eoqual.images import image_shape as shape
            from eoqual.images import read_image
        except ImportError as exc:
            raise SystemExit(f"{source} : fichier absent, et eoqual-images (noms du catalogue) n'est pas "
                             "installé") from exc
        win = None
        if window is not None:
            rows, cols = shape(str(source))
            r, c, h, w = window
            win = (r, c, min(h, rows - r), min(w, cols - c))
        return np.rint(read_image(str(source), win) * 255.0).astype(np.uint8)
    import tifffile

    rgb = tifffile.imread(source)[..., :3]
    if window is not None:
        r, c, h, w = window
        rgb = rgb[r : r + h, c : c + w]
    return rgb


def attribution(source, default: str = "") -> str:
    """Mention d'attribution du catalogue pour un nom, ``default`` pour un fichier."""
    if is_catalog_name(source):
        from eoqual.images import image_info

        return image_info(str(source)).attribution
    return default


def location(source) -> str:
    """Chemin ou URL lisible par rasterio (géoréférencement)."""
    if is_catalog_name(source):
        from eoqual.images import image_info

        return image_info(str(source)).location
    return str(source)
