# Change Log

Versions publiées et contenu de chacune.

## Version History

0.8.0 (2026-12-25)

:   -   `optical_psf`, `optical_psf_fine`, `optical_psf_plan` et
        `InstrumentPSFSampler` acceptent un `oversample` **pair** (pas
        au sol multiple pair de celui de la scène, par exemple 20 cm
        pour une scène à 5 cm). La PSF fine reste centrée sur un
        échantillon, origine de la convolution de
        `simulate_sensor_image` ; la PSF du détecteur, image d'un point
        au centre d'un pixel, est calculée décalée d'un demi-échantillon
        (rampe de phase dans la pupille, `PlanTerm.tilt`). Résultats
        inchangés pour `oversample` impair. `system_psf` reste limitée à
        `oversample` impair.
    -   Tests : centrage de l'image et de la PSF pour `oversample` de 2
        à 10 ; convergence de l'intégration sur le pixel en
        0,25 / `oversample²`.

0.7.2 (2026-12-23)

:   -   Exemples `blind_optics_benchmark.py`, `usrnet_benchmark.py`,
        `wiener_hunt_benchmark.py` et `train_usrnet.py` : l'image se
        donne aussi par son nom dans le catalogue d'eoqual-images
        (`capitole_2048`), lue par fenêtre (`examples/_images.py`,
        groupe de dépendances optionnel `examples`). Les bancs ne lisent
        plus que l'extrait 2048 × 2048 du coin haut gauche, le seul
        utilisé : résultats inchangés.
    -   `training.evaluate_usrnet` : fonction documentée qui délègue à
        eoqual-neural (elle était réexportée telle quelle) ; même
        comportement, et l'API se publie sans avertissement.

0.7.1 (2026-12-22)

:   -   `psf.nonoptical_otf` délègue le calcul à
        `eoqual.core.optics.mtf.nonoptical_otf` (noyau commun avec
        eoqual-phaseretrieval) ; PSF inchangées à l'arrondi près.
    -   eoqual-core épinglé sur v0.9.0.
    -   eoqual-metrics épinglé sur v1.3.3 (même version d'eoqual-core).

0.7.0 (2026-12-21)

:   -   **Documentation** : `aveugle.md` §8.2.5 distingue les deux
        symétries de signe. Inverser tous les modes pairs donne
        exactement la même PSF (et non seulement le même module de FTO) :
        aucun estimateur, appris compris, ne lève ce signe sur une image
        seule ; nouveau test `test_optical_psf_modes_pairs_de_signe_inverse_meme_psf`.
        `pistes.md` §12.2.5 (Deep-Blur) corrigé et complété : l'encodeur
        est un ResNet18 ; d'après l'article, entraîner le réseau de
        restauration sur l'opérateur estimé n'apporte rien ; deux formes
        de sortie à comparer (Zernike, base de PSF propres suivie d'une
        récupération de phase) ; parties connues de la PSF en entrée et
        nombre de modes estimables ; demande de fusion DeepInv #1494.
        `THIRD_PARTY_LICENSES.md` mis à jour en conséquence.
    -   **Bras d'araignée** : `optical_psf`, `wavefront_rms`,
        `OpticalModel` et `blind_optics` acceptent `spiders`,
        `spider_width` (largeur totale en fraction du diamètre) et
        `spider_angle`, par `eoqual.core.optics.pupil.pupil_mask`. Sans
        bras, PSF et écart RMS identiques au bit près. Tests : écart RMS
        contre un Monte-Carlo sur l'anneau à trois bras ; PSF
        centrosymétrique sans aberration ; signe des modes pairs
        indiscernable à quatre bras, discernable à trois. eoqual-core
        épinglé sur v0.8.0 et eoqual-metrics sur v1.3.2 (qui suit
        eoqual-core v0.8.0).
    -   **Flou hors optique et PSF fine** : `optical_psf` accepte un filé
        orienté (`smear_length`, `smear_angle`) et une diffusion dans le
        détecteur (`diffusion_sigma`), appliqués en Fourier comme le
        jitter ; `optical_psf_fine` rend la même PSF avant intégration sur
        le pixel, sur la grille fine. `OpticalModel` accepte `"smear"` et
        `"diffusion"`, libres ou fixés comme `"jitter"`, et
        `smear_angle`. PSF inchangées au bit près quand ces termes sont
        nuls.
    -   **Simulateur de capteur avec repliement** :
        `simulate.simulate_sensor_image` (scène fine, PSF fine,
        intégration sur le pixel, décimation, bruit `a + b·L`,
        quantification).
    -   **Tirage de PSF d'instrument et de scènes** (sans PyTorch) :
        `instrument.InstrumentPSFSampler` (Q ou plage, bande spectrale,
        pupille, modes de Zernike estimés et de nuisance, parties hors
        optique nominales et vraies) ; module `scenes`
        (`SceneTileSampler`, `SensorSampleGenerator`, `SensorSample`).
        `load_training_images` déplacée de `training` vers `scenes`,
        toujours importable depuis `training`.
    -   **Exemples** : `examples/identifiability.py` (modes de Zernike
        mesurables selon la précision de la PSF, signe des modes pairs
        avec bras d'araignée) ; `blind_optics_benchmark.py --sensor`
        (banc rejoué sur le simulateur à repliement, `benchmark.md`
        §7.1). `aveugle.md` §8.2.5 : 24 % environ (et non 25 %) en
        inversant la seule défocalisation.
    -   **Plan de calcul de la PSF** : `psf.optical_psf_plan` et
        `OpticalPSFPlan.evaluate` (géométrie figée : pupille, base de
        Zernike des modes choisis, grilles par longueur d'onde) ;
        `optical_psf` et `optical_psf_fine` passent par lui, PSF
        identiques au bit près. Le plan sert aussi à calculer la même
        PSF hors de NumPy (PSF différentiable). `psf.nonoptical_otf`
        devient public.
    -   `SceneTileSampler` garde les scènes flottantes dans leur type
        (float32 : moitié moins de mémoire par processus de tirage) ;
        vignettes toujours rendues en float64.
    -   **Point de départ de `blind_optics`** : `initial` (valeurs
        nommées comme `free`) dans `estimate_optical_parameters` et
        `optics_blind_deconvolve` ; premier départ de « evidence » (les
        autres viennent de la grille), départ de « l0 ». Sert à raffiner
        l'estimation d'une autre méthode. `OpticalModel.theta_from`.

0.6.9 (2026-12-19)

:   -   **Correction de documentation et nouvel indicateur** : les
        coefficients de Zernike de `optical_psf` et `blind_optics` étaient
        présentés comme des « ondes RMS ». Ce sont des coefficients de
        Noll, normalisés sur le disque plein : avec une obturation `ε`,
        l'écart RMS réel du front d'onde n'est plus `√(Σ a_j²)` (une
        défocalisation pure `a₄` donne `a₄ (1 − ε²)`, 0,137 onde au lieu
        de 0,15 pour le cas du banc d'essai à `ε = 0,3`). Calcul de la PSF
        inchangé. Nouveaux : `psf.wavefront_rms(zernike, obscuration)`,
        `OpticalModel.wavefront_rms(theta)` et le champ `wavefront_rms`
        d'`OpticsBlindResult` (par tuile le cas échéant). Tests contre la
        forme exacte de la défocalisation et contre un Monte-Carlo sur
        l'anneau continu.

0.6.8 (2026-12-19)

:   -   eoqual-core épinglé sur v0.7.0 et eoqual-metrics sur v1.3.1 (qui
        suit eoqual-core v0.7.0). `annular_airy` vient de
        `eoqual.core.optics.psf` (même formule, toujours importable depuis
        `eoqual.deconvolution.psf`) ; `ZERNIKE_NAMES` reprend
        `eoqual.core.optics.pupil.NOLL_NAMES` ; `defocus_to_zernike`
        s'appuie sur `eoqual.core.optics.wavefront.focal_shift_to_defocus`
        (mêmes valeurs).
    -   `ZERNIKE_NAMES` nomme désormais aussi les modes 1 à 3 (`piston`,
        `tilt_x`, `tilt_y`) : `blind_optics` affiche `tilt_x` et `tilt_y`
        au lieu de `Z2` et `Z3`, et accepte ces noms dans `free` et
        `fixed`. Le piston reste refusé, par son nom comme par son
        indice.

0.6.7 (2026-12-19)

:   -   Dépendance eoqual-metrics v1.3.0 (qui suit eoqual-core
        v0.6.0).
    -   eoqual-core épinglé sur v0.6.0 (modules rangés en
        sous-paquets) : imports `eoqual.core.fourier.kernel`,
        `fourier.transform`, `estimation.noise`, `optics.psf`,
        `optics.pupil` et `image.tiling`, dans le code, les
        tests, les exemples et la documentation. Aucun
        changement de comportement.
    -   Pistes (§12.2.7) : représentations neuronales implicites (SIREN)
        pour la déconvolution, la fusion multi-images et l'aveugle —
        analyse non testée, fondée sur la littérature ; identifiabilité
        de l'aveugle en multi-images ; protocole de test proposé.
    -   Correction : `load_training_images` levait `NameError` quand une
        image était donnée par son chemin (import de `Path` manquant) ;
        test ajouté.
    -   Référence technique découpée en documents spécialisés dans
        `docs/technique/` (modèle et bords, méthodes classiques,
        Plug-and-Play, aveugle, optimisation, PSF et simulation, pistes) ;
        les chapitres gardent leur numéro.
    -   Documentation réorganisée : documents techniques dans
        `docs/technique/`, publiés avec l'API et les notes de version
        par Sphinx et MyST (`docs/`). Les documents décrivent l'état
        présent ; ce qui change d'une version à l'autre est dans ce
        fichier, et les variantes de méthode écartées sont décrites au
        présent dans les documents.

0.6.6 (2026-11-23)

:   -   Dépendance eoqual-metrics v1.2.4 (était v1.2.3), sans changement de code ni de résultat : la correction de `s3` dans eoqual-metrics ne touche pas l'indice SI, seul indicateur employé ici (`tuning`).

0.6.5 (2026-11-23)

:   -   Extras `pnp` et `deep` : eoqual-denoising v0.6.0 (nlbayes-ext v0.2.0), sans changement de code ni de résultat : les sorties de `nl_bayes` sont identiques au bit près.

0.6.4 (2026-11-19)

:   -   Extras `pnp` et `deep` : eoqual-denoising v0.5.0, sans changement de code. NL-Bayes couleur y filtre les trois canaux ensemble à l'étape 2 (correction de la 0.4.1, +0,6 à +0,8 dB en couleur) et est calculé par la bibliothèque nlbayes-ext ; le Plug-and-Play avec `nl_bayes` change donc de résultat sur image couleur.

0.6.3 (2026-11-18)

:   -   **Notation du bruit d'entraînement** (`NoiseSampler`) : σ² = a + b·L, `a` plancher, `b` pente (bruit stationnaire a = σ², b = 0), commune à tous les modules EOQual, eoqual-measure 0.4.0 compris ; lettres inversées par rapport à 0.6.2, tirages inchangés. Extras `pnp` et `deep` : eoqual-denoising v0.4.0.

0.6.2 (2026-11-17)

:   -   **Notation du bruit d'entraînement** (`NoiseSampler`) alignée sur eoqual-measure : σ² = a·L + b, `a` pente, `b` plancher ; tirages inchangés. Extra `pnp` : eoqual-denoising v0.3.2.

0.6.1 (2026-11-16)

:   -   Dépendances des extras mises à jour, sans changement de code :
        eoqual-denoising v0.3.1 (arguments d'`optimize_parameters`
        vérifiés avant l'import de scikit-optimize) et eoqual-neural
        v0.1.1 (correctif d'installation par Poetry).

0.6.0 (2026-11-16)

:   -   **Réseau USRNet déplacé dans eoqual-neural** (nouveau module qui
        regroupe les réseaux d'EOQual par rôle) : architecture, poids et
        boucle d'apprentissage dans `eoqual.neural.unrolled`. Ce paquet
        garde la méthode `usrnet` et ce qui relève de la déconvolution
        (bords, pixels masqués ou saturés, échelle : `backends/usrnet.py`)
        et les paires de réentraînement (`eoqual.deconvolution.training`,
        même `train_usrnet`). Sorties identiques.
    -   `eoqual.deconvolution.deep` déprécié (renvois avec
        `DeprecationWarning`) ; cache des poids `~/.cache/eoqual/neural`,
        l'ancien cache étant réutilisé.
    -   Extra `deep` = eoqual-denoising 0.3.0 + eoqual-neural 0.1.0.

0.5.0 (2026-11-08)

:   -   `usrnet` (nouvelle méthode, extra `deep`) : USRNet (Zhang, Van Gool
        & Timofte 2020), HQS déplié dont le débruiteur et les paramètres
        de chaque itération sont appris ; **PSF et σ en entrée**. Poids
        publiés de KAIR (`usrnet`, `usrnet_tiny`, MIT) téléchargés à la
        demande et vérifiés par SHA-256 (`deep/weights.py`) ; architecture
        reprise de KAIR (MIT) pour les charger, réécrite pour l'API FFT
        actuelle de PyTorch (THIRD_PARTY_LICENSES.md §3.2). CUDA, GPU Apple
        (MPS) ou CPU.
    -   Bords : `boundary="unknown"` (défaut) complète la marge, et les
        pixels masqués ou saturés, **avant** le réseau par le flou d'une
        restauration de Wiener–Hunt à marge inconnue — le réseau, entraîné
        en flou circulaire, exige un domaine cohérent avec la PSF. Bougé :
        16.8 dB (miroir) → 36.7 dB ; compléter à chaque itération diverge
        (REFERENCE_TECHNIQUE.md §7.2).
    -   Résultats (24 cas, poids publiés) : 33.4 dB en moyenne, contre
        32.1 (`pnp_hqs`), 31.0 (TV), 30.6 (`wiener_hunt`) ; au-dessus de
        la TV dans tous les cas (BENCHMARK.md §8).
    -   **Réentraînement** (`deep/training.py`) : lois des PSF d'instrument
        (`PSFSampler` : modèle optique, gaussiennes, filés) et du bruit
        (`NoiseSampler` : gaussien ou poisson-gaussien), paires à la volée,
        boucle d'entraînement reproductible, validation sur images
        disjointes, points de contrôle avec architecture et empreinte ;
        `examples/train_usrnet.py` et `train_usrnet.jsonc` ; protocole en
        huit étapes (REFERENCE_TECHNIQUE.md §7.3). Paires à bords réels
        par défaut (`borders="real"` : zone floutée puis recadrée, marge
        complétée par Wiener–Hunt comme à l'inférence). Démonstration sur
        orthophotographie, 24 vignettes à bords réels : +0.44 dB en
        moyenne (jusqu'à +3.4 dB là où les poids publiés étaient faibles),
        23 cas améliorés sur 24, aucune perte au-delà de 0.11 dB (0.39 dB
        avec des paires en flou circulaire) ; plateau après ~3 500
        itérations.
    -   `REFERENCE_TECHNIQUE.md` : §7 « Plug-and-Play et réseaux dépliés »
        (7.1 Plug-and-Play, 7.2 `usrnet`, 7.3 réentraînement) ; §12 séparé
        en 12.1 méthodes classiques et 12.2 méthodes apprises, avec un
        **panorama des solutions neuronales** (licence, publication, code
        d'entraînement, poids) : recommandées, utilisables, écartées.
    -   Exemple `usrnet_benchmark.py`, BENCHMARK.md §8, tutoriel §6.

0.4.3 (2026-11-08)

:   -   Documentation seulement, aucun changement de code ni de résultat.
    -   `REFERENCE_TECHNIQUE.md` §12 (Deep-Blur) : état vérifié dans
        DeepInv (commit `e34c06f`, 2026-11-06) — méthode **non recodée**,
        ni poids ni code d'entraînement ; seule la génération de PSF
        (`DiffractionBlurGenerator`, `ProductConvolutionBlurGenerator`) y
        figure. La voie « dépendre de la version DeepInv » est retirée :
        reste la réutilisation de l'architecture CC0 avec un entraînement
        à écrire. Distinction avec `KernelIdentificationNetwork`
        (Carbajal et al. 2023, noyaux libres).
    -   `THIRD_PARTY_LICENSES.md` §3.1 : ce constat, et une ligne pour
        `KernelIdentificationNetwork` (code et poids BSD-3-Clause).

0.4.2 (2026-11-08)

:   -   Documentation seulement, aucun changement de code ni de résultat.
    -   `REFERENCE_TECHNIQUE.md` §12 : **Deep-Blur** (Debarnot & Weiss
        2024), identification apprise des coefficients de Zernike d'une
        PSF puis restauration déroulée — candidat pour un estimateur
        `estimator="learned"` de `blind_optics` ; démarche (voie du code,
        entraînement à écrire, réentraînement pour l'observation de la
        Terre, signe, validation sur le banc §8.2.7) et limites (domaine
        de la microscopie, un réseau par famille de PSF, validation
        visuelle, GPU).
    -   `THIRD_PARTY_LICENSES.md` §3.1 : licences pièce par pièce du dépôt
        `pierre-weiss/deepblur` (code CC0, fichiers tiers MIT et
        Apache-2.0) et des poids (CC BY-NC 4.0).
    -   `BIBLIOGRAPHY.md` (pistes) : Debarnot & Weiss 2024.

0.4.1 (2026-11-08)

:   -   Documentation seulement, aucun changement de code ni de résultat.
    -   `REFERENCE_TECHNIQUE.md` §12 (évolutions envisagées) :
        -   **DWDN** (Wiener profond, Dong et al. 2020) : code et poids
            sans licence, donc non réutilisables ; démarche complète pour
            une réimplémentation propre (données d'entraînement ouvertes
            d'observation de la Terre, paires simulées avec `optical_psf`,
            entraînement reproductible, poids sous licence explicite,
            validation face à `wiener_hunt`, la TV et DRUNet) ;
        -   **ErA** (déroulement d'ALM « conscient de l'erreur », Vo &
            Park 2025) : méthode, licence (article CC BY 4.0, aucun code
            publié), limites (article incomplet, domaine de la photographie,
            gain faible, terme d'erreur appris), et deux idées
            transposables sans apprentissage — terme d'erreur parcimonieux
            pour une PSF imparfaite, base de PSF à poids variables dans le
            champ — avec leur protocole de validation.
    -   `BIBLIOGRAPHY.md` (pistes) : Dong et al. 2020, Vo & Park 2025,
        Ji & Wang 2012, Nagy & O'Leary 1998, Denis et al. 2015.
    -   `THIRD_PARTY_LICENSES.md` §3.1 : méthodes étudiées et non reprises,
        avec le statut de leur licence.

0.4.0 (2026-11-08)

:   -   `wiener_hunt` (nouvelle méthode linéaire) : déconvolution de
        Wiener–Hunt (Hunt 1973), filtre `H*Y/(|H|² + λ|D|²)`, λ et σ
        estimés par **vraisemblance marginale** (la scène intégrée
        analytiquement en Fourier), sans réglage ni connaissance du
        bruit ; version déterministe du Wiener–Hunt non supervisé
        d'Orieux et al. (2010). Marge inconnue, pixels masqués et saturés
        gérés. 24 cas : au niveau de `tikhonov` (GCV, +0.02 dB en
        moyenne), +1.15 dB sur `wiener_unsupervised` (jusqu'à +8.8 dB),
        σ à 3 % près (REFERENCE_TECHNIQUE.md §3.5, BENCHMARK.md §6).
        `wiener_hunt_parameters` renvoie λ, σ et le critère.
    -   `tikhonov(rule="evidence")` et `tuning.criteria` :
        `wiener_hunt_evidence`, `wiener_hunt_estimate`, `evidence_curve`.
    -   `blind_optics` (nouvelle méthode aveugle) et
        `backends.optics_blind` : **déconvolution aveugle contrainte par
        l'optique** — la PSF est celle d'un modèle physique de
        l'instrument (`OpticalModel` : échantillonnage Q, obturation,
        paramètres connus fixés, défocalisation / aberrations de
        Zernike / jitter estimés dans des bornes plausibles), estimée par
        vraisemblance marginale (`estimator="evidence"`, a priori de
        scène en |ω|^-3) ou par les contours (`estimator="l0"`) ;
        variation dans le champ par tuiles avec modèle de champ
        (constant, plan, quadratique) et recollement de Hann. 30 cas :
        1.2 dB sous la vraie PSF en moyenne, contre 3.1 dB pour
        `blind_l0` (REFERENCE_TECHNIQUE.md §8.2, BENCHMARK.md §7) ; limites
        d'identifiabilité documentées (signe, aberrations impaires, flou
        isotrope doux, anisotropie de la scène).
    -   `psf.optical_psf` : PSF de diffraction d'une pupille annulaire
        aberrée (Zernike de Noll, ondes RMS), jitter, intégration sur le
        pixel, bande spectrale ; identique à l'Airy analytique à 0.4 %
        près ; FTM toujours sous la diffraction. `psf.defocus_to_zernike`.
    -   Base de Zernike et PSF de phase prises dans eoqual-core 0.5.0
        (`eoqual.core.pupil`, déplacées depuis eoqual-phaseretrieval).
    -   Exemples `blind_optics.py`, `blind_optics_benchmark.py`,
        `wiener_hunt_benchmark.py` ; figure `resources/optical_psfs.png`
        (`examples/figures.py`) ; tutoriel §3 et §7.
    -   `REFERENCE_TECHNIQUE.md` §10.1 : jitter et filé, deux mouvements
        différents (FTM gaussienne contre sinus cardinal directionnel,
        équivalence aux basses fréquences σ = L/√12, cas du push-broom
        et du TDI).
    -   Dépendances : eoqual-core `v0.5.0`, eoqual-metrics `v1.2.3` (même
        core, pour que poetry résolve).

0.3.1 (2026-11-04)

:   -   `REFERENCE_TECHNIQUE.md` §2.1 : le schéma des modes de bords
        (`reflect`, `unknown`) devient une figure PNG
        (`resources/boundary_modes.png`), régénérable par
        `examples/figures.py`, au lieu d'un dessin en caractères.
    -   Dépend d'eoqual-core 0.4.0 (`psf.airy_radius_px`,
        `psf.supersampled_coverage`). `psf._supersampled` (interne,
        `disk_psf`/`motion_psf`) délègue maintenant à
        `eoqual.core.psf.supersampled_coverage` plutôt que de dupliquer
        le même calcul — refactor pur, comportement et sortie numérique
        inchangés (111 tests, aucune régression).
    -   **Correctif CI** : `eoqual-metrics` relevé à 1.2.2 — l'ancien
        pin (1.2.1) épinglait lui-même `eoqual-core` à 0.1.0, en
        conflit avec le pin direct 0.4.0 (`SolverProblemError` de
        poetry : deux tags d'un même paquet git ne peuvent pas
        coexister). eoqual-metrics 1.2.2 relève ce même pin à 0.4.0.

0.3.0 (2026-11-02)

:   Version intermédiaire 0.2.0 non publiée : son contenu est intégré ici.

    -   **Réglages par défaut optimisés** (PSNR moyen sur quatre flous ×
        trois niveaux de bruit, vérifié sur une image distincte) :
        `inverse` seuil 0.15 (+4.6 dB), `richardson_lucy` 50 itérations
        avec `tv_weight=0.005` (+1.4 dB), `fista_wavelet` λ 0.15 et
        5 niveaux (+0.2 dB), `pnp_hqs` `sigma_start=0.05` (+1.2 dB),
        `pnp_admm` `sigma_start=0.1` (+0.4 dB) ; REFERENCE_TECHNIQUE.md §9.1.
    -   **Données incomplètes** pour toutes les méthodes sauf
        `wiener_unsupervised` et `blind_l0` : `mask=` (pixels masqués,
        NaN), `saturation=` (attache unilatérale), et
        `boundary="unknown"` (marge inconnue, Almeida & Figueiredo 2013),
        par un même remplissage des données (EM pour les méthodes
        linéaires et Richardson-Lucy, gradient exact pour les autres).
    -   `boundary="unknown"` par défaut pour `wiener`, `tikhonov`,
        `fista_wavelet` et `tv_primal_dual` (+0.8 à +2.2 dB sur flou de
        bougé).
    -   `landweber(acceleration=True)` : pas de Barzilai-Borwein.
    -   `psf.system_psf` (diffraction d'une pupille annulaire,
        défocalisation, filé, jitter, intégration sur le pixel),
        `psf.annular_airy`, `psf.combine_psfs`.
    -   `TUTORIEL.md` et `examples/tutorial.py` ; bibliographie enrichie
        (« Pour aller plus loin ») ; `BENCHMARK.md` §4 (données
        incomplètes).
    -   Test de référence par CVXPY (dépendance de développement).
    -   Dépend d'eoqual-core 0.3.0 (`psf.airy_radius_px`) et
        d'eoqual-metrics 1.2.1.

0.1.0 (2026-10-29)

:   -   **11 méthodes de déconvolution**, appel unifié
        `deconvolve(image, psf, method, **kwargs)` (signature commune
        `f(image, psf, sigma=None, ...)`, garantie par test), images
        multi-bandes par `channel_axis` :
        -   linéaires : `inverse`, `wiener` (spectre du signal ajusté sur
            l'image), `wiener_unsupervised` (scikit-image), `tikhonov`
            (identité, gradient, laplacien ; λ par GCV ou discrépance) ;
        -   itératives : `richardson_lucy` (accélération Biggs-Andrews,
            option TV), `landweber` (arrêt par discrépance) ;
        -   variationnelles : `fista_wavelet`, `tv_primal_dual`
            (Condat-Vũ) ;
        -   Plug-and-Play (extras `pnp`, `deep`) : `pnp_hqs`, `pnp_admm`,
            débruiteurs d'eoqual-denoising ou fonction fournie ;
        -   aveugle (expérimentale) : `blind_l0` / `blind_deconvolve`.
    -   **Bords** : marge miroir continue et périodique, décomposition
        périodique + lisse, ou périodique.
    -   **Réglage** : GCV, discrépance, L-curve ; optimisation bayésienne
        (extra `optim`) avec référence (PSNR, SSIM) ou sans (indice SI),
        métriques d'eoqual-metrics, espaces de recherche JSONC.
    -   **PSF et simulation** : gaussienne, Airy, Moffat (intégrées sur le
        pixel), défocalisation, bougé, recentrage ; flou et bruit
        gaussien ou poissonien.
    -   **Figures** Plotly via eoqual-viz.
    -   **Benchmark** (`BENCHMARK.md`) : quatre flous, réglages par défaut
        et optimisés, séparation réglage / évaluation.
    -   Dépend d'eoqual-core 0.2.0, eoqual-metrics 1.2.1, eoqual-viz 0.2.0
        (et eoqual-denoising 0.1.0 pour le Plug-and-Play).
