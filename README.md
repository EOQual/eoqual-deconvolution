<p align="center">
  <img src="resources/eoqual_rounded.png" alt="EOQual" width="280">
</p>

# eoqual-deconvolution

📖 **Documentation en ligne : <https://eoqual.github.io/eoqual-deconvolution/>** — documents techniques, notes de version et référence de l'API.

Collection de méthodes de déconvolution d'images, pensée pour
l'observation de la Terre : PSF connue (méthodes linéaires, itératives,
variationnelles, Plug-and-Play) ou estimée (déconvolution aveugle),
traitement des bords, réglage automatique des paramètres. Voir
**[référence technique](docs/technique/index.md)** pour le détail de
chaque méthode (principe, implémentation, limites),
**[tutoriel](docs/technique/tutoriel.md)** pour une progression pas à pas, du modèle
direct au Plug-and-Play et aux données réelles,
**[benchmark](docs/technique/benchmark.md)** pour la comparaison chiffrée,
**[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)** pour l'audit des
licences et **[bibliographie](docs/technique/bibliographie.md)** pour les publications
de référence.

## Sommaire

1. [Installation](#installation)
2. [Démarrage rapide](#démarrage-rapide)
3. [Catalogue des méthodes](#catalogue-des-méthodes)
4. [Conventions](#conventions)
5. [Modules EOQual utilisés](#modules-eoqual-utilisés)
6. [Licence](#licence)
7. [Contribuer](#contribuer)

---

## Installation

### 1. Socle

```bash
pip install git+https://github.com/EOQual/eoqual-deconvolution.git
```

Installe les 8 méthodes à PSF connue hors Plug-and-Play et la méthode
aveugle, le traitement des bords, la simulation et le réglage par GCV ou
discrépance. Dépendances : numpy, scipy, scikit-image, PyWavelets,
plotly, rich, et les modules EOQual eoqual-core, eoqual-metrics et
eoqual-viz, tous sous licence permissive.

### 2. Extras optionnels

| Extra | Commande | Débloque | Pourquoi optionnel |
|---|---|---|---|
| `pnp` | `pip install "eoqual-deconvolution[pnp]"` | `pnp_hqs`, `pnp_admm` avec les débruiteurs du socle d'eoqual-denoising (`nl_ridge`, `nl_bayes`, `tv_chambolle`...) | dépend d'un autre module |
| `deep` | `pip install "eoqual-deconvolution[deep]"` | réseaux de neurones, fournis par [eoqual-neural](https://github.com/EOQual/eoqual-neural) : Plug-and-Play avec les débruiteurs appris (`drunet`...) ; `usrnet` (réseau déplié) et son réentraînement (`eoqual.deconvolution.training`) | dépendance lourde (PyTorch) ; poids DRUNet BSD-3-Clause, poids USRNet MIT (téléchargés à la demande) |
| `optim` | `pip install "eoqual-deconvolution[optim]"` | `optimize_parameters` (optimisation bayésienne) | scikit-optimize (BSD-3-Clause), inutile pour déconvoluer |

Sans l'extra requis, l'appel de la méthode lève une erreur explicite qui
indique quoi installer. Aucune méthode ne plante à l'*import* du paquet.

```python
from eoqual.deconvolution import list_methods
list_methods()      # méthodes, famille, extra, licence, référence
```

---

## Démarrage rapide

```python
from eoqual.deconvolution import deconvolve
from eoqual.deconvolution.psf import gaussian_psf
from eoqual.deconvolution.simulate import simulate_observation

psf = gaussian_psf(2.0)                                   # σ = 2 pixels
blurred = simulate_observation(scene, psf, sigma=0.01, boundary="reflect", seed=0)

x = deconvolve(blurred, psf, "wiener", sigma=0.01)        # instantané
x = deconvolve(blurred, psf, "tikhonov")                  # λ choisi par GCV
x = deconvolve(blurred, psf, "tv_primal_dual", sigma=0.01)
x = deconvolve(blurred, psf, "pnp_hqs", sigma=0.01)       # extra "pnp" (NL-Ridge)
x = deconvolve(blurred, psf, "pnp_hqs", sigma=0.01, denoiser="drunet")   # extra "deep"
```

`sigma` est l'écart-type du bruit **dans les unités de l'image** ; s'il
est omis, il est estimé sur l'image (Donoho & Johnstone).

**Données réelles** : pixels saturés, pixels manquants (no-data, lignes
mortes, NaN), PSF d'instrument :

```python
x = deconvolve(blurred, psf, "tv_primal_dual", sigma=0.01, saturation=0.95)
x = deconvolve(blurred, psf, "tv_primal_dual", sigma=0.01, mask=valid)   # valid : True = pixel valide

from eoqual.deconvolution.psf import system_psf
psf = system_psf(wavelength=0.55e-6, diameter=0.3, focal_length=12.0, pixel_pitch=11e-6,
                 obscuration=0.3, motion_length=1.0)   # diffraction, filé, intégration pixel
```

**Déconvolution aveugle** (PSF inconnue) :

```python
from eoqual.deconvolution.backends.blind import blind_deconvolve
x, psf_est = blind_deconvolve(blurred, psf_size=15, sigma=0.01)
```

**Réglage des paramètres** :

```python
from eoqual.deconvolution.tuning import optimize_parameters, gcv_curve
res = optimize_parameters(blurred, psf, "tv_primal_dual", reference=scene)   # extra "optim"
x = deconvolve(other, psf, "tv_primal_dual", **res.best_kwargs)
res = optimize_parameters(blurred, psf, "tv_primal_dual")   # sans référence : indice SI
```

**Figures** (Plotly, `fig.show()` ou `fig.write_html(...)`) :

```python
from eoqual.deconvolution.plotting import plot_restoration, plot_mtf, plot_gcv
plot_restoration(blurred, {"Wiener": x}, scene).show()
```

Exemples prêts à l'emploi dans `examples/` :

| Script | Usage |
|---|---|
| `quickstart.py` | simuler, déconvoluer avec quatre méthodes, figure comparative |
| `tutorial.py` | chiffres et figures de [tutoriel](docs/technique/tutoriel.md) |
| `tuning.py` | GCV, discrépance, optimisation avec et sans référence |
| `blind.py` | déconvolution aveugle d'un flou de bougé |
| `blind_optics.py` | déconvolution aveugle contrainte par l'optique, PSF variable dans le champ |
| `identifiability.py` | modes de Zernike mesurables sur une PSF, signe des modes pairs avec bras d'araignée ([aveugle](docs/technique/aveugle.md) §8.2.5) |
| `blind_optics_benchmark.py`, `wiener_hunt_benchmark.py`, `usrnet_benchmark.py` | tableaux §6-8 de [benchmark](docs/technique/benchmark.md) |
| `train_usrnet.py` (+ `train_usrnet.jsonc`) | réentraînement d'USRNet sur des PSF d'instrument |
| `figures.py` | schémas PNG de la référence technique |
| `benchmark.py` | tableaux de [benchmark](docs/technique/benchmark.md) |

---

## Catalogue des méthodes

| Méthode | Famille | Principe | Extra |
|---|---|---|---|
| `inverse` | linéaire | filtre inverse tronqué (référence) | — |
| `wiener` | linéaire | Wiener, spectre du signal en loi de puissance ajusté sur l'image | — |
| `wiener_unsupervised` | linéaire | Wiener bayésien non supervisé (Orieux et al. 2010, scikit-image) | — |
| `wiener_hunt` | linéaire | Wiener–Hunt (Hunt 1973), λ et σ par vraisemblance marginale, sans réglage | — |
| `tikhonov` | linéaire | Tikhonov (identité, gradient, laplacien), λ par GCV, discrépance ou vraisemblance marginale | — |
| `richardson_lucy` | itérative | Richardson-Lucy, accélération Biggs-Andrews, option TV | — |
| `landweber` | itérative | gradient projeté, arrêt par discrépance | — |
| `fista_wavelet` | variationnelle | parcimonie en ondelettes, FISTA, *cycle spinning* | — |
| `tv_primal_dual` | variationnelle | variation totale, primal-dual de Condat-Vũ | — |
| `pnp_hqs` | Plug-and-Play | éclatement semi-quadratique, débruiteur eoqual-denoising | `pnp` / `deep` |
| `pnp_admm` | Plug-and-Play | ADMM, débruiteur eoqual-denoising | `pnp` / `deep` |
| `usrnet` | apprise (dépliée) | USRNet : HQS déplié, PSF et σ en entrée, poids publiés (MIT) ou réentraînés sur des PSF d'instrument | `deep` |
| `blind_l0` | aveugle | a priori L0 sur les gradients, multi-échelle (expérimental) | — |
| `blind_optics` | aveugle | PSF contrainte par le modèle optique de l'instrument (diffraction, aberrations de Zernike bornées, jitter), variation dans le champ par tuiles | — |

Toutes les méthodes sont des implémentations originales sous MIT, écrites
à partir des publications citées (sauf `wiener_unsupervised`, qui appelle
scikit-image, et `usrnet`, dont l'architecture reprend celle de KAIR, MIT,
pour charger ses poids : THIRD_PARTY_LICENSES.md §3.2).

Résultats indicatifs (PSNR, image d'évaluation 512×256, bruit 0.01,
réglages par défaut ; détail dans [benchmark](docs/technique/benchmark.md)) :
`tv_primal_dual` est le meilleur compromis du socle (+4.5 à +6.9 dB sur
l'image observée, 2 s) ; `pnp_admm` gagne encore 0.5 à 2.4 dB, au prix
d'un temps de calcul 10 fois plus long ; les méthodes linéaires sont
instantanées (+2.5 à +4.6 dB) et sont le bon point de départ —
`wiener_hunt` sans aucun réglage. Si la PSF est inconnue mais
l'instrument connu, `blind_optics` estime ses défauts (défocalisation,
aberrations, jitter) dans des plages plausibles. Signaler
les pixels manquants (`mask=`) est indispensable sur données réelles.

---

## Conventions

- **Appel unifié** : `deconvolve(image, psf, method, **kwargs)` ;
  chaque méthode a la signature `f(image, psf, sigma=None, ...)` et
  renvoie une image `float64` de même forme (vérifié par test).
- **Image** : 2D ; une image multi-bandes se traite avec
  `channel_axis=` (bande par bande, un σ par bande possible).
- **PSF** : 2D, normalisée en interne à une somme de 1, centre en
  `(kh // 2, kw // 2)` (préférer une taille impaire ;
  `psf.center_psf` recentre une PSF mesurée).
- **Bords** (`boundary=`) : `"unknown"` (la scène est cherchée sur un
  domaine plus grand que l'image et seule l'image est imposée ; la marge,
  inconnue, est jetée à la fin — schéma : [référence technique](docs/technique/modele-bords.md) §2.1 ;
  défaut de `wiener`, `tikhonov`, `fista_wavelet`, `tv_primal_dual`),
  `"reflect"` (prolongement miroir continu et périodique ; défaut des
  autres méthodes), `"perdecomp"` (décomposition périodique + lisse),
  `"periodic"` (aucun traitement, exact pour une simulation circulaire).
- **Données incomplètes** : `mask=` (pixels valides à `True` ; les NaN
  sont alors acceptés) et `saturation=` (seuil : attache aux données
  unilatérale) pour toutes les méthodes sauf `wiener_unsupervised` et
  `blind_l0` ([référence technique](docs/technique/modele-bords.md) §2.2).
- **Paramètres sans dimension ou en multiples de σ** : les résultats ne
  dépendent pas des unités de l'image (8 bits, 12 bits, réflectance),
  vérifié par test.

---

## Modules EOQual utilisés

| Module | Usage |
|---|---|
| [eoqual-core](https://github.com/EOQual/eoqual-core) | `psf2otf`, convolution circulaire, estimation du bruit, profils de PSF intégrés sur le pixel, rayon d'Airy en pixels, tache d'Airy annulaire, polynômes de Zernike et leurs noms, conversion de défocalisation, décomposition périodique + lisse |
| [eoqual-metrics](https://github.com/EOQual/eoqual-metrics) | PSNR, SSIM, indice de netteté SI (réglage, benchmark, figures) |
| [eoqual-viz](https://github.com/EOQual/eoqual-viz) | galerie d'images et courbes Plotly |
| [eoqual-denoising](https://github.com/EOQual/eoqual-denoising) | débruiteurs du Plug-and-Play (extras `pnp`, `deep`) |

---

## Licence

MIT — voir `license.txt`. Licences des dépendances et des extras :
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Contribuer

Voir [CONTRIBUTING.md](CONTRIBUTING.md).
