# PSF, simulation et tests

## 10. PSF, simulation, figures

- ``psf.py`` : ``gaussian_psf`` (anisotrope, rotation), ``airy_psf``
  (rayon du premier anneau noir en pixels), ``moffat_psf``, intégrées sur
  la surface du pixel (``eoqual.core.optics.psf.integrated_profile``) ;
  ``disk_psf`` (défocalisation) et ``motion_psf`` (bougé) anti-crénelées
  par sur-échantillonnage ; ``center_psf`` (barycentre au centre d'un
  support impair, interpolation spline).
- **PSF d'instrument** : ``system_psf(wavelength, diameter, focal_length,
  pixel_pitch, obscuration=, defocus_radius=, motion_length=,
  motion_angle=, jitter_sigma=)``. Sur une grille ``oversample`` fois plus
  fine (7 par défaut) : diffraction d'une pupille annulaire
  (``annular_airy`` d'``eoqual.core.optics.psf`` :
  ``[2J1(v)/v − ε²·2J1(εv)/(εv)]²/(1 − ε²)²``, Born & Wolf ; Mahajan),
  convolée par la défocalisation (disque), le filé
  (segment) et le jitter (gaussienne), puis **intégrée sur la surface de
  chaque pixel** (sommation par blocs) — d'où la FTM ``sinc(πf)`` du
  détecteur. Rayon d'Airy en pixels : ``eoqual.core.optics.psf.airy_radius_px``
  (``1.22 λf/(Dp)``). Validation : FTM = FTM de diffraction × sinc à 1 %
  près (``tests/test_socle.py``). Les ailes de la tache d'Airy décroissent
  en 1/r³ : avec le support par défaut (quatre anneaux), la FTM aux
  fréquences moyennes est surestimée d'environ 2 % ; 121 pixels la
  ramènent à 0.8 %.
- **PSF aberrée** : ``optical_psf(sampling, zernike=, obscuration=,
  spiders=, jitter_sigma=, smear_length=, smear_angle=, diffusion_sigma=,
  weights=)`` — diffraction en optique de Fourier d'une pupille annulaire
  (bras d'araignée éventuels) avec front d'onde en polynômes de Zernike,
  jitter, filé, diffusion et intégration sur le pixel ; ``optical_psf_fine``
  la donne avant intégration sur le pixel, sur la grille fine. Validation
  à Q = 2 (pas de repliement) : FTO du filé et de la diffusion égales à
  ``sinc(L·f_∥)`` et ``exp(−2π²σ²f²)`` à 2,5·10⁻³ près sur 61 px (écart dû
  à la troncature des ailes) ; somme par blocs de ``optical_psf_fine``
  égale à ``optical_psf`` (``tests/test_optics.py``) ; modèle de ``blind_optics`` ([§8.2.2](aveugle.md#822-modèle-optique-psfoptical_psf)) ;
  ``defocus_to_zernike`` convertit un déplacement du plan focal. Les
  modes se désignent par leur indice de Noll ou par leur nom usuel
  (``ZERNIKE_NAMES``, repris d'``eoqual.core.optics.pupil.NOLL_NAMES`` :
  ``tilt_x``, ``defocus``, ``astig_0``…, piston exclu).
- **Plan de calcul** : ``optical_psf_plan(sampling, modes=, …)`` fige
  tout ce qui ne dépend ni des coefficients ni du flou hors optique
  (pupille par ``pupil_mask``, base de Zernike des ``modes`` choisis,
  grille FFT et poids de chaque longueur d'onde) ;
  ``plan.evaluate(coeffs, jitter_sigma=, smear_length=,
  diffusion_sigma=, fine=)`` rend la PSF du détecteur ou fine.
  ``optical_psf`` et ``optical_psf_fine`` passent par ce plan : la
  géométrie n'est définie qu'à un endroit. Validation : identique au bit
  près à ``optical_psf`` (modes choisis, bande, araignées, flou hors
  optique, ``tests/test_optics.py``). Le plan expose la pupille, la
  base et les grilles (``plan.terms``) : une autre bibliothèque de calcul
  peut évaluer la même PSF, par exemple une version différentiable, sans
  reconstruire la géométrie.
- ``wavefront_rms(zernike, obscuration)`` : écart RMS réel du front
  d'onde sur la pupille annulaire, piston exclu. Les coefficients de
  ``optical_psf`` sont normalisés sur le disque plein ; avec une
  obturation ``ε``, ``√(Σ a_j²)`` n'est plus l'écart RMS (défocalisation
  pure : ``a₄ (1 − ε²)``). Calcul sur la carte du front d'onde, pixels
  dont le centre est dans l'anneau, 256 échantillons sur le diamètre :
  écart à la forme exacte 1e-4 en relatif.
- ``combine_psfs`` : convolution de PSF (chaîne optique ⊛ détecteur ⊛
  bougé) ; les variances s'ajoutent.
- ``simulate.py`` : ``blur`` (circulaire ou miroir), ``add_noise``
  (gaussien, Poisson par ``gain``), ``simulate_observation`` (flou sur la
  grille du détecteur, le modèle discret des méthodes).
- **Capteur échantillonné, avec repliement** :
  ``simulate_sensor_image(scene, psf_fine, oversample, noise=(a, b),
  bits=, data_range=)``. La scène est donnée sur une grille ``oversample``
  fois plus fine que le détecteur ; elle est floutée par la PSF fine
  (``optical_psf_fine`` : optique et flou hors optique, sans le pixel),
  moyennée sur chaque bloc ``oversample × oversample`` (intégration sur
  le pixel et décimation), bruitée (``Var = a + b·L`` : gaussien ``√a``
  et Poisson de gain ``1/b``) puis quantifiée. À Q < 2, les fréquences de
  la scène au-delà de Nyquist se replient dans l'image comme sur un vrai
  capteur, ce que ``simulate_observation`` ne représente pas.
  ``oversample`` peut être pair (pas au sol multiple pair de celui de la
  scène) : le centre du pixel tombe alors entre deux échantillons fins.
  ``optical_psf_fine`` reste centrée sur un échantillon (l'image d'un
  point de la scène est centrée sur lui : origine de la convolution), et
  ``optical_psf``, image d'un point au centre d'un pixel, est calculée
  décalée d'un demi-échantillon par une rampe de phase dans la pupille
  (sans interpolation) ; elle n'est alors pas la somme des blocs de la PSF
  fine. Confondre les deux décalerait l'image d'un demi-échantillon fin
  par rapport à sa PSF du détecteur, soit 5 à 13 % d'écart sur cette PSF
  (``oversample`` de 10 à 4). L'intégration sur le pixel par somme de
  blocs est la règle du point milieu : écart de la PSF du détecteur à sa
  limite de 0,2 / ``oversample²`` (jitter 0,3 px) à 0,3 /
  ``oversample²`` (sans jitter), soit 2 à 3,4 % à ``oversample`` = 3.
  Validation (``tests/test_simulate_sensor.py``) : un Dirac au
  sous-pixel central d'un pixel redonne ``optical_psf`` à 1e-14 près
  (``oversample`` impair) ; un carré couvrant un pixel, flouté par une PSF
  centrosymétrique, donne une image symétrique autour de ce pixel
  (``oversample`` de 2 à 10, pairs et impairs, 1e-12) ; écart à une
  grille très fine sous 0,25 / ``oversample²`` (de 3 à 10) ; une
  sinusoïde à 0,7 cycle/pixel ressort à 0,3 cycle/pixel avec l'amplitude
  attendue (FTO fine × noyau de Dirichlet de la moyenne par blocs, 1e-9
  en relatif) ; variance du bruit à 5 incertitudes-types (30 graines).
- **Loi des PSF d'un instrument** (``instrument.py``, sans PyTorch) :
  ``InstrumentPSFSampler`` tire des PSF à vérité connue pour
  l'identification de la PSF et la restauration. Chaque tirage
  (``PSFDraw``) fixe ``Q`` (valeur ou plage ; bande spectrale optionnelle,
  ``Q ∝ λ``), la pupille (obturation, bras d'araignée), les modes de
  Zernike **estimés** (``zernike``, les cibles ; par défaut ordres
  radiaux 2 à 4 complets, Z4 à Z15) et des modes de **nuisance**
  (``nuisance``, présents dans la PSF mais absents des cibles ; par
  défaut Z16 à Z36, faibles). Les parties hors optique (``"jitter"``,
  ``"smear"``, ``"diffusion"``, en pixels) ont une valeur **nominale**
  (``known``, celle que l'on connaît) et une valeur **vraie** (``true``,
  nominale plus une erreur gaussienne d'écart-type ``uncertainty``,
  tronquée à 0) qui forme la PSF. ``psf_kwargs(draw)`` rend les
  arguments d'``optical_psf`` correspondants ; la PSF du détecteur est la
  somme par blocs de la PSF fine. Les plages par défaut sont
  illustratives et se règlent sur le bilan de l'instrument visé.
- **Scènes et paires de capteur** (``scenes.py``, sans PyTorch) :
  ``load_training_images`` (images nettes en niveaux de gris dans
  [0, 1]) ; ``SceneTileSampler`` (vignettes de ``tile · oversample``
  échantillons fins, rotation d'un multiple de 90°, retournement) ;
  ``SensorSampleGenerator`` (vignette, PSF tirée,
  ``simulate_sensor_image`` avec ``a`` et ``b`` tirés dans leurs plages,
  quantification optionnelle) rend un ``SensorSample`` : image bruitée,
  image sans bruit, scène, tirage de PSF et ``(a, b)``. Bords
  périodiques : la vignette est floutée comme un motif périodique.
  Validation (``tests/test_instrument.py``, ``tests/test_scenes.py``) :
  PSF du détecteur égale à ``optical_psf`` (1e-6, float32), coefficients
  dans leurs plages, moyenne et écart-type de l'erreur sur les valeurs
  nominales, vignettes extraites de la scène, image sans bruit égale à
  ``simulate_sensor_image`` et variance du bruit, à 5
  incertitudes-types ; aucun échec sur 30 graines.
- ``plotting.py`` (Plotly via eoqual-viz) : ``plot_restoration``
  (galerie avec PSNR), ``plot_psf``, ``plot_mtf`` (coupe de ``|H|``
  jusqu'à Nyquist), ``plot_convergence`` avec ``ConvergenceRecorder``
  (rappel ``callback`` des méthodes itératives), ``plot_gcv``,
  ``plot_optimization``.

### 10.1 Jitter et filé : deux mouvements différents

Les deux termes désignent un déplacement de la ligne de visée pendant le
temps d'intégration ``T``, et la littérature les emploie parfois l'un
pour l'autre (« image motion », « smear », « jitter »). Ils décrivent
pourtant deux mouvements différents, à la FTM différente. Ce qui les
sépare est la **durée caractéristique du mouvement comparée à ``T``**
(Wulich & Kopeika 1987 ; Fiete 2010) :

| | Filé (*smear*, *linear motion blur*) | Jitter |
|---|---|---|
| Mouvement | dérive **déterministe**, à vitesse constante pendant ``T`` | vibrations **aléatoires**, nombreuses oscillations pendant ``T`` |
| Origines typiques | défilement mal compensé (vitesse au sol, synchronisation d'un TDI, dépointage lent), bougé | micro-vibrations : roues à réaction, cryoréfrigérateurs, mécanismes, structure |
| PSF | segment de longueur ``L`` dans la direction du mouvement | gaussienne d'écart-type ``σ`` (somme de nombreux petits déplacements indépendants) |
| FTM | ``|sinc(π L f∥)| = |sin(π L f∥)/(π L f∥)|``, **directionnelle**, nulle en ``f∥ = k/L`` | ``exp(−2π² σ² f²)``, sans zéro, isotrope si les vibrations le sont |
| Paramètre dans ce paquet | ``system_psf(motion_length=, motion_angle=)``, ``motion_psf`` | ``system_psf(jitter_sigma=)``, ``optical_psf(jitter_sigma=)``, paramètre ``"jitter"`` de ``blind_optics`` |

Cas intermédiaire : une vibration **sinusoïdale** d'amplitude ``a`` et de
période petite devant ``T`` donne la FTM ``|J₀(2π a f)|`` (Bessel) ; une
vibration de période **longue** devant ``T`` ne floute presque pas
l'image mais la déforme (déplacement variable d'une ligne ou d'une image
à l'autre) — un problème de géométrie, pas de déconvolution.

**Pourquoi on les confond, et quand cela compte.** Aux basses
fréquences, les deux FTM coïncident à variance de déplacement égale :
``sinc(πLf) ≈ 1 − (πLf)²/6 ≈ exp(−2π² (L²/12) f²)``, soit un jitter
d'écart-type ``σ = L/√12``. Elles divergent aux hautes fréquences, d'autant
plus que le filé est long :

| Filé ``L`` (px) | jitter équivalent ``σ = L/√12`` | FTM à 0.25 cycle/px (filé / jitter) | FTM à Nyquist 0.5 (filé / jitter) |
|---|---|---|---|
| 1 | 0.29 | 0.90 / 0.90 | 0.64 / 0.66 |
| 2 | 0.58 | 0.64 / 0.66 | **0.00** / 0.19 |
| 3 | 0.87 | 0.30 / 0.40 | 0.21 / 0.03 |

Conséquences :

- un **filé d'un pixel au plus** se modélise indifféremment par un
  jitter ``σ = L/√12`` (écart de FTM < 0.03 jusqu'à Nyquist), mais
  seulement dans la direction du filé : le jitter de ce paquet est
  isotrope ;
- au-delà, le filé a des **zéros** que le jitter n'a pas : déconvoluer
  un filé avec un jitter équivalent ne restaure pas les bonnes fréquences
  (et un filé de 3 px garde plus de contraste à Nyquist qu'un jitter
  « équivalent », 0.21 contre 0.03, à cause des lobes secondaires du
  sinus cardinal) ;
- dans ``blind_optics``, le paramètre ``"jitter"`` peut absorber un
  petit filé, au même titre qu'une petite défocalisation ([§8.2.5](aveugle.md#825-ce-qui-est-identifiable--et-ce-qui-ne-lest-pas)) ; un
  jitter estimé nettement plus grand que celui attendu de la plateforme
  doit faire soupçonner un filé (ou un flou de la scène). Le filé n'est
  pas un paramètre de ``blind_optics`` ([§12.1](pistes.md#121-méthodes-classiques)) ;
- **imageur à balayage (push-broom)** : pendant le temps de ligne, la
  scène défile d'un pixel dans le sens de la trace ; ce défilement
  nominal est un filé de longueur ``L = 1`` px (FTM ``sinc(π f)`` le long
  de la trace, en plus de celle du pixel) — sauf en TDI, où il est
  compensé, et où seul le défaut de synchronisation laisse un filé
  résiduel.

## 11. Tests

``pytest`` (``pytest -m "not slow"`` : passe rapide). Données
synthétiques seulement (« astronaut » de scikit-image, flou et bruit
connus).

| Fichier | Contenu |
|---|---|
| ``test_socle.py`` | PSF (somme, centrage, formes), PSF système (FTM de diffraction × pixel, obturation, filé), contrôles, simulation, adjoints ``∇``/``div`` et ``H``/``Hᵀ``, bords (aller-retour, continuité périodique) |
| ``test_incomplete.py`` | lignes mortes masquées, NaN, saturation, marge inconnue sur flou de bougé, états des pixels, pas de Barzilai-Borwein |
| ``test_reference_cvxpy.py`` | TV primal-duale = optimum calculé par CVXPY (sauté sans CVXPY) |
| ``test_methods.py`` | contrat d'appel, gain minimal par méthode, PSF Dirac, invariance d'échelle, bords, bandes, cas d'erreur, propriétés (Wiener = Tikhonov identité, accélération RL, arrêt de Landweber, décroissance TV) |
| ``test_tuning.py`` | GCV proche de l'oracle, discrépance, L-curve, espaces de recherche, optimisation (avec et sans référence) |
| ``test_usrnet.py`` | OTF = ``psf2otf``, module de données = formule fermée de Wiener–Tikhonov, lois de tirage, entraînement depuis zéro et rechargement ; avec les poids publiés (marqueur ``deep``) : nombre de paramètres, gain sur Tikhonov, marge inconnue sur bougé (> miroir + 10 dB, > TV), lignes masquées |
| ``test_pnp.py`` | débruiteur fourni, ``tv_chambolle``, ``nl_ridge`` ; ``drunet`` (marqueur ``deep``) |
| ``test_blind.py`` | PSF estimée plus proche de la vraie que le Dirac, gain positif |
| ``test_simulate_sensor.py`` | simulateur à repliement : Dirac, centrage pour ``oversample`` pair et impair, convergence de l'intégration sur le pixel, sinusoïde repliée, bruit et quantification |
| ``test_optics.py`` | ``optical_psf`` = Airy analytique, FTM sous la diffraction, symétrie ``φ → −φ``, défocalisation physique, bande spectrale ; Wiener–Hunt (σ estimé, égal à Tikhonov à λ imposé, critère profilé) ; ``blind_optics`` (validation du modèle, défocalisation retrouvée, tuiles, modèles de champ) |
| ``test_plotting.py``, ``test_examples.py`` | figures, exemples (dont le tutoriel) |
