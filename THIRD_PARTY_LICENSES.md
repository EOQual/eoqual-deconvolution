# Licences tierces — inventaire et statut

> **Avertissement.** Cet inventaire est tenu au meilleur effort, à partir
> des fichiers LICENSE et des métadonnées PyPI des paquets, vérifiés le
> 2026-10-29. Si une erreur y est identifiée, elle sera corrigée dès que
> signalée — et si nécessaire, l'intégration concernée sera retirée
> plutôt que sa licence « arrangée » a posteriori. Pour signaler un
> problème, voir `CONTRIBUTING.md`.

Ce document recense, pour chaque méthode de
`src/eoqual/deconvolution/`, le code qui fait réellement le calcul et sa
licence, au regard de la licence MIT d'`eoqual-deconvolution`
(`license.txt`).

**Principe** : **aucun code tiers n'est copié dans ce dépôt.** Toutes
les méthodes sauf `wiener_unsupervised` sont des implémentations
originales, écrites à partir des publications de
[bibliographie](docs/technique/bibliographie.md) ; `wiener_unsupervised` appelle
scikit-image.

## 1. Légende

- 🟢 permissif (MIT, BSD, Apache-2.0) : aucune restriction au-delà de la
  conservation des notices ;
- 🟡 restriction d'usage à lire avant utilisation.

## 2. Inventaire

### 2.1 Socle (🟢)

| Méthode / brique | Code qui calcule | Licence |
|---|---|---|
| `inverse`, `wiener`, `tikhonov`, `richardson_lucy`, `landweber`, `tv_primal_dual`, `blind_l0` | ce paquet (numpy, scipy) | MIT |
| `fista_wavelet` | ce paquet + PyWavelets (transformée) | MIT |
| `wiener_unsupervised` | scikit-image (`restoration.unsupervised_wiener`) | BSD-3-Clause |
| bords, PSF, bruit, `psf2otf` | ce paquet + eoqual-core | MIT |
| métriques (PSNR, SSIM, SI) | eoqual-metrics (SSIM : scikit-image) | MIT / BSD-3-Clause |
| figures | eoqual-viz + Plotly | MIT |

### 2.2 Extras pip optionnels

| Extra | Paquets | Licence | Remarque |
|---|---|---|---|
| `pnp` | eoqual-denoising | MIT | 🟢 avec les débruiteurs du socle d'eoqual-denoising |
| `deep` | eoqual-denoising, eoqual-neural (torch, deepinv, einops) | BSD-3-Clause / MIT | 🟢 code et poids DRUNet (BSD-3-Clause) ; `usrnet` : architecture reprise de KAIR et poids `usrnet.pth`, `usrnet_tiny.pth` (MIT, © 2019 Kai Zhang), téléchargés à la demande et vérifiés par SHA-256 (§3.2) |
| `optim` | scikit-optimize | BSD-3-Clause |
| cvxpy (développement seulement, test de référence) | Apache-2.0 | 🟢 |

🟡 **Le Plug-and-Play hérite de la licence du débruiteur choisi.** Tous
les débruiteurs d'eoqual-denoising sont acceptés par `denoiser=` ;
certains ont une restriction (par exemple `bm3d` : licence **non
commerciale** ; `gsdrunet`, `epll` : poids sans licence déclarée ;
`nl_ridge_inria`, `nl_bayes_ipol` : **AGPL-3.0** et **GPL-3.0+**).
Vérifier avec `eoqual.denoising.runner.list_methods()` et le
`THIRD_PARTY_LICENSES.md` d'eoqual-denoising avant de les utiliser dans
un logiciel distribué ou un service. Le débruiteur par défaut,
`nl_ridge`, est une réimplémentation MIT.

### 2.3 Dépendances pip — licences déclarées

| Paquet | Licence |
|---|---|
| numpy, scipy, scikit-image | BSD-3-Clause |
| PyWavelets | MIT |
| plotly | MIT |
| rich | MIT |
| eoqual-core, eoqual-metrics, eoqual-viz, eoqual-denoising | MIT |
| scikit-optimize | BSD-3-Clause |
| torch, deepinv (via eoqual-neural) | BSD-3-Clause |
| eoqual-neural | MIT |
| einops | MIT |

eoqual-metrics installe lui-même d'autres dépendances (OpenCV, sewar,
cpbd, pyrtools, pyfftw...) : voir son propre `THIRD_PARTY_LICENSES.md`.

## 3. Principe appliqué : publication vs code

Une méthode publiée peut être réimplémentée librement à partir de
l'article ; un code publié ne peut être repris que selon sa licence.
Les méthodes de ce paquet ont été écrites à partir des seules
publications citées dans l'en-tête de chaque module et dans
[bibliographie](docs/technique/bibliographie.md), sans consulter ni reprendre de code
tiers. Le filtre de Wiener-Tikhonov et ses critères GCV et L-curve
reprennent la formulation d'un prototype personnel de l'auteur, publié
ici sous MIT.

### 3.2 Exception : USRNet (code repris de KAIR, MIT)

Le réseau USRNet, aujourd'hui dans eoqual-neural (`eoqual.neural.unrolled.usrnet`,
même exception documentée), reprend la structure et les noms de paramètres du réseau
USRNet de KAIR (`models/network_usrnet.py`, `models/basicblock.py`,
© 2019 Kai Zhang, **licence MIT**, https://github.com/cszn/KAIR), afin
de charger les poids publiés par l'auteur (`usrnet.pth`,
`usrnet_tiny.pth`, publication v1.0 de KAIR, MIT). C'est la seule
exception à la règle « écrit depuis les seules publications » : le code
a été consulté et adapté (API FFT complexe actuelle de PyTorch au lieu de
`torch.rfft`, supprimée ; branchement sur les bords, l'échelle et le
registre du paquet ; boucle d'inférence réécrite), la notice de licence
est citée en tête du module, et la licence MIT de KAIR est compatible avec
celle du paquet. Les poids ne sont pas redistribués : ils sont téléchargés
depuis la publication de KAIR et vérifiés par empreinte
(`eoqual.neural.weights`). Les outils d'entraînement (`training.py`, et la
boucle `eoqual.neural.unrolled.training`) sont
écrits pour ce paquet, depuis l'article et le protocole décrit dans
[référence technique](docs/technique/plug-and-play.md) §7.3.

### 3.1 Méthodes étudiées, non reprises (vérifié le 2026-11-08)

| Méthode | Code et poids publiés | Licence | Statut |
|---|---|---|---|
| DWDN (Dong, Roth & Schiele, NeurIPS 2020) | GitHub `dongjxjx/dwdn` et GitLab du MPI, poids `model_DWDN.pt` | **aucune** (tous droits réservés) | 🔴 ni code ni poids réutilisables ; réimplémentation propre depuis l'article envisagée ([référence technique](docs/technique/pistes.md) §12.2.4) |
| Deep-Blur (Debarnot & Weiss, *Biological Imaging* 2024) | GitHub `pierre-weiss/deepblur` (architecture, générateur de PSF, démo) ; poids sur Hugging Face `pweiss/DeepBlur` ; entraînement non publié | code des auteurs **CC0 1.0** ; fichiers tiers embarqués : `basicblock.py`, `network_unet.py` (KAIR, MIT ; d'après BasicSR, Apache-2.0), `didn_class.py` (sigmanet, Imperial College, MIT), `common.py`, `DownSampler.py` (Deep Image Prior, Apache-2.0, l'auteur demande à être contacté pour un usage commercial) ; **poids CC BY-NC 4.0** | 🟡 code réutilisable (CC0 ; notices des fichiers tiers à conserver, exception au §3 à documenter si repris), mais non nécessaire : l'encodeur est un ResNet18 (torchvision, BSD-3-Clause), réimplémentable depuis l'article ; 🔴 poids non commerciaux, non reprenables ; estimateur appris envisagé ([référence technique](docs/technique/pistes.md) §12.2.5). Dans DeepInv (vérifié le 2026-12-19) : demande de fusion #1494, en brouillon, d'une architecture différente (PSF en sortie directe), poids de licence non vérifiée, sans code d'entraînement |
| `deepinv.models.KernelIdentificationNetwork` (Carbajal et al. 2023, J-MKPD) | dans DeepInv ; poids Hugging Face `deepinv/kernel_identification` | code DeepInv BSD-3-Clause (« adapté avec la permission de l'auteur », dépôt d'origine `GuillermoCarbajal/J-MKPD` sans licence) ; poids BSD-3-Clause | 🟢 utilisable via l'extra `deep` ; autre méthode que Deep-Blur (noyaux libres et poids variables, flou de bougé), non évaluée pour l'observation de la Terre |
| ErA (Vo & Park, NeurIPS 2025 COML) | aucun | article CC BY 4.0 | 🟡 réimplémentation propre possible mais article incomplet ; idées transposables sans apprentissage ([référence technique](docs/technique/pistes.md) §12.2.6) |

## 4. Images

Les tests, exemples et benchmarks utilisent l'image « astronaut »
fournie par scikit-image (NASA, domaine public).

Les bancs d'essai `examples/wiener_hunt_benchmark.py` et
`examples/blind_optics_benchmark.py` ([benchmark](docs/technique/benchmark.md) §6-7) utilisent en
outre, si on la leur fournit, un extrait de l'**Orthophotoplan 2024** de
Toulouse Métropole, © Toulouse Métropole, **Licence Ouverte 2.0**
(Etalab) —
<https://data.toulouse-metropole.fr/explore/dataset/orthophotoplan-2024/>.
L'image n'est pas versionnée dans ce dépôt.
