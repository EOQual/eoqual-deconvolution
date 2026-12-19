#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chargement des images d'entraînement : chemin de fichier ou tableau."""
import numpy as np
import pytest

from eoqual.deconvolution.scenes import load_training_images


def test_load_from_path_matches_array(tmp_path):
    """Un fichier donné par son chemin donne la même image que le tableau chargé."""
    tifffile = pytest.importorskip("tifffile")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (32, 40)).astype(np.uint8)
    path = tmp_path / "scene.tif"
    tifffile.imwrite(path, img)

    from_path, = load_training_images([path], reduce=2)
    from_str, = load_training_images([str(path)], reduce=2)
    from_array, = load_training_images([img], reduce=2)
    assert from_path.shape == (16, 20)
    np.testing.assert_array_equal(from_path, from_array)
    np.testing.assert_array_equal(from_str, from_array)


def test_reexport_depuis_training():
    pytest.importorskip("torch")                 # le module training exige PyTorch
    from eoqual.deconvolution import scenes, training

    assert training.load_training_images is scenes.load_training_images
