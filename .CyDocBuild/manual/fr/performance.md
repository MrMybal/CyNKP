---
id: performance
title: Mesures de performance
description: Interpréter les mesures d’origine et exécuter le programme de mesure.
section: CyNKP
order: 6
parent: overview
sourceRevision: 1
---

## Périmètre des mesures {#scope}

Les tableaux conservent les mesures du README d’origine. Elles n’ont pas été refaites pour cette mise à jour documentaire. Les temps dépendent du périphérique, du pilote et des fréquences ; la qualité porte sur la scène synthétique fournie, sans images de moteur de production.

## Écarts numériques {#parity}

Écarts moyens des sorties CPU/GPU lors des mesures d’origine sur RTX 3090 et GPU intégré AMD :

| Comparaison | NVIDIA RTX 3090 (`meanDiff`) | GPU intégré AMD Radeon (`meanDiff`) |
|---|---|---|
| Analytique mode 1 (Agrandissement) | `2.09e-8` | `2.15e-8` |
| Analytique mode 2 (Débruitage + mouvement de réflexion + A-Trous) | `8.06e-8` | `5.60e-8` |
| KPN neuronal `gpu-fp16` (intégré sans copie) | `4.82e-6` | `4.82e-6` |
| KPN neuronal `gpu-dp4a` (INT8 intégré) | `2.63e-6` | `2.72e-6` |
| KPN neuronal `gpu-coopmat` (CyNNL CoopMat) | `7.90e-6` | `2.93e-5` |
| KPN neuronal `gpu-coopvec` (disposition optimale intégrée) | `7.90e-6` | *(non pris en charge)* |
| Gradients de perte KPN, 1 image (écart max prédiction / gradient, mode 1 / modes 2-3) | `1.19e-7` / `4.14e-6` / `2.49e-6` | *(non remesuré avec CyNNL 0.3)* |
| Gradients de perte KPN, 3 images avec terme temporel reprojeté (écart max gradient, mode 1 / modes 2-3) | `6.00e-6` / `1.07e-6`, perte CPU/GPU identique | *(non remesuré)* |

Les lignes de gradients distinguent les pertes sur une image et les pertes temporelles reprojetées. Une entrée non prise en charge ou non remesurée ne valide pas cette capacité sur le périphérique.

## Qualité sur séquence distincte {#quality}

La mesure de qualité GPU emploie 10 images d’entraînement, 14 époques, les modèles Balanced et une RTX 3090. La validation change la graine de bruit et avance l’animation au-delà de l’entraînement. Chaque cellule donne PSNR / SSIM et, lorsqu’elle est disponible, l’erreur de désocclusion.

| Mode et résolution | Référence brute / bilinéaire | Repli analytique | **CyNKP neuronal (Balanced)** | Gain face à l’analytique |
|---|---|---|---|---|
| **Mode 1** `UpscaleRaster` (128→256) | 25.89 dB / SSIM 0.802 / Disocc 0.0347 | 28.44 dB / SSIM 0.857 / Disocc 0.0417 | **28.89 dB / SSIM 0.896 / Disocc 0.0363** | **+0.45 dB**, +0.039 SSIM, **-13% erreur de désocclusion** |
| **Mode 2** `DenoiseNative` (128² 1 SPP) | 17.03 dB / SSIM 0.378 | 22.25 dB / SSIM 0.799 | **24.61 dB / SSIM 0.841** | **+2.36 dB**, +0.042 SSIM |
| **Mode 3** `JointDenoiseUpscale` (128→256 1 SPP) | 18.24 dB / SSIM 0.384 | 22.17 dB / SSIM 0.749 | **24.64 dB / SSIM 0.788** | **+2.48 dB**, +0.039 SSIM |

Le gain du mode 1 sur séquence distincte est de +0.45 dB, contre +0.67 dB précédemment sur l’entraînement. Le petit essai CPU Tiny du mode 1 (entrée 32×32, 8 images, 14 époques) est à -0.35 dB face à l’analytique sur le PSNR de validation, mais à +0.14 de SSIM ; le mode 2 CPU gagne +1.8 dB. Les anciens résultats 256→512 mesurés sur l’entraînement ne sont pas repris ici.

## Temps sur buffers constants {#constant}

Requêtes de chronométrage Vulkan sur RTX 3090, en millisecondes par image, avec entrées constantes `vkCmdFillBuffer`. Il ne s’agit pas du coût total d’un moteur de rendu.

| Mode | Résolution | Profil | Moteur | DilMV | Pyr | Repr | **KPN** | A-Trous | Remod | **Total (ms)** |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `upscale` | 540p→1080p | — | `analytical` | 0.019 | 0.066 | 0.705 | 0.387 | — | 0.078 | **1.254** |
| `upscale` | 540p→1080p | `tiny` (2×16) | `gpu-coopvec` | 0.019 | 0.066 | 0.705 | **0.980** | — | 0.080 | **1.849** |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.019 | 0.067 | 0.703 | **1.341** | — | 0.078 | **2.207** |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-coopmat` | 0.019 | 0.066 | 0.679 | 5.069 | — | 0.077 | 5.910 |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-dp4a` | 0.016 | 0.067 | 0.659 | 3.546 | — | 0.079 | 4.367 |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-fp16` | 0.018 | 0.065 | 0.656 | 7.535 | — | 0.080 | 8.355 |
| `upscale` | 540p→1080p | `ultra` (3×64) | `gpu-coopvec` | 0.019 | 0.066 | 0.705 | 5.034 | — | 0.078 | 5.901 |
| `upscale` | 720p→1440p | `balanced` (2×32) | `gpu-coopvec` | 0.028 | 0.116 | 1.414 | **2.069** | — | 0.344 | **3.971** |
| `upscale` | 1080p→4K | `balanced` (2×32) | `gpu-coopvec` | 0.063 | 0.261 | 3.287 | **5.623** | — | 0.306 | **9.543** |
| `denoise` | 1080p | — | `analytical` | 0.063 | 0.511 | 1.763 | 1.043 | 1.085 | 0.305 | 4.772 |
| `denoise` | 1080p | `tiny` (2×16) | `gpu-coopvec` | 0.065 | 0.510 | 2.129 | **1.689** | 1.080 | 0.307 | **5.782** |
| `denoise` | 1080p | `balanced` (2×32) | `gpu-coopvec` | 0.062 | 0.512 | 2.041 | **2.669** | 0.876 | 0.523 | **6.684** |
| `denoise` | 1440p | `balanced` (2×32) | `gpu-coopvec` | 0.110 | 0.904 | 3.540 | **4.328** | 1.759 | 0.760 | **11.402** |
| `joint` | 540p→1080p | `tiny` (2×16) | `gpu-coopvec` | 0.019 | 0.132 | 1.444 | **1.391** | 0.886 | 0.307 | **4.181** |
| `joint` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.019 | 0.130 | 1.446 | **2.147** | 1.102 | 0.310 | **5.154** |
| `joint` | 720p→1440p | `balanced` (2×32) | `gpu-coopvec` | 0.032 | 0.233 | 2.603 | **3.793** | 1.642 | 0.546 | **8.849** |
| `joint` | 1080p→4K | `balanced` (2×32) | `gpu-coopvec` | 0.064 | 0.507 | 5.511 | **9.399** | 4.199 | 1.684 | **21.364** |

La comparaison d’origine relevait une reprojection environ 0.2 ms plus lente à sortie 1080p, environ 1.2 ms en 4K, alors que les enregistrements par pixel passaient de 112 à 128 octets. Cette corrélation n’isole pas la cause. Les fréquences introduisent quelques pourcents de variation entre exécutions.

## Scène synthétique animée {#moving}

Images réellement transférées, caméra et obstacle mobiles, bruit à 1 SPP pour les modes path tracing et sortie 1080p. Les matrices caméra ne sont pas liées ; le mouvement spéculaire virtuel est donc inactif.

| Mode | Résolution | Profil | Moteur | DilMV | Pyr | Repr | **KPN** | A-Trous | Remod | **Total (ms)** |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `upscale` | 540p→1080p | — | `analytical` | 0.019 | 0.066 | 0.903 | 0.390 | — | 0.293 | **1.672** |
| `upscale` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.021 | 0.068 | 0.940 | **1.335** | — | 0.077 | **2.442** |
| `denoise` | 1080p | — | `analytical` | 0.066 | 0.509 | 1.755 | 1.040 | 1.070 | 0.306 | **4.746** |
| `denoise` | 1080p | `balanced` (2×32) | `gpu-coopvec` | 0.068 | 0.517 | 2.103 | **2.712** | 1.106 | 0.318 | **6.824** |
| `joint` | 540p→1080p | — | `analytical` | 0.020 | 0.129 | 1.814 | 0.767 | 1.087 | 0.306 | **4.122** |
| `joint` | 540p→1080p | `balanced` (2×32) | `gpu-coopvec` | 0.021 | 0.129 | 1.675 | **2.657** | 1.105 | 0.309 | **5.896** |

## Référence sur autre constructeur {#cross-vendor}

AMD Radeon(TM) Graphics, GPU intégré à deux unités de calcul, 540p→1080p :

| Profil | Moteur | KPN (ms) | Total (ms) | Accélération face au FP16 |
|---|---|---:|---:|---:|
| — | `analytical` | 12.55 | 45.22 | *(repli sans calcul neuronal)* |
| `tiny` (2×16) | `gpu-dp4a` | **119.17** | **152.01** | **2.5×** face au FP16 (298.0 ms) |
| `balanced` (2×32) | `gpu-coopmat` | **193.66** | **225.20** | **3.9×** face au FP16 (750.6 ms) |
| `balanced` (2×32) | `gpu-dp4a` | **200.51** | **227.93** | **3.7×** face au FP16 (750.6 ms) |

## Exécuter les mesures {#run}

Compiler avec Vulkan et `CYNKP_BUILD_BENCHMARKS=ON`, puis sélectionner un périphérique par indice ou nom :

```sh
./build/vk-release/bench/cynkp-bench --filter RTX --quick
./build/vk-release/bench/cynkp-bench --filter RTX --dump-images out/ppm --dump-only
```

Les fichiers PPM comprennent la référence, l’entrée bruitée, les résultats analytiques et neuronaux des trois modes, et une visualisation alpha/désocclusion. Garder les mêmes scène, profil, moteur, préchauffage et matériel pour les comparaisons.
