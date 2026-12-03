---
id: training
title: Entraînement des modèles
description: Entraîner avec le CLI C++ ou fournir des séquences externes.
section: CyNKP
order: 4
parent: overview
sourceRevision: 1
---

## Outil CLI {#cli}

```sh
./build/cpu-release/cynkp-train --backend cpu --mode upscale --preset tiny --in-res 64x64 --out-res 128x128 --frames 8 --epochs 14 --out upscale.cynkp
./build/vk-release/cynkp-train --backend gpu --mode denoise --preset balanced --in-res 128x128 --frames 12 --epochs 16 --out denoise.cynkp
```

Choisir `--backend auto|gpu|cpu`, `--mode upscale|denoise|joint` et `--preset tiny|balanced|ultra`. `--in-res WxH` fixe les dimensions d’entrée. `--out-res WxH` vaut par défaut deux fois l’entrée pour les modes agrandissement/conjoint et la même résolution pour le débruitage. Le débruitage natif exige des dimensions identiques. Les autres paramètres sont `--frames`, `--epochs`, `--gt-spp`, `--lr`, `--device` et `--out` ; `--help` donne les valeurs par défaut.

Le résultat est un conteneur `.cynkp`. L’outil affiche les pertes KPN initiale/finale et les PSNR, SSIM et erreurs moyennes absolues de désocclusion analytiques/neuronales sur une séquence de validation distincte. Celle-ci change la graine de bruit et utilise une partie ultérieure de l’animation, sans recouvrement.

## Point d’entrée de la bibliothèque {#library}

Inclure `cynkp/train/trainer.hpp`, lier `cynkp::train` et appeler :

```cpp
Result<TrainReport> trainNkpModel(
    const TrainConfig& cfg,
    std::span<const SyntheticFrame> sequence,
    std::span<const SyntheticFrame> validation = {});
```

Fournir une validation de mêmes résolutions. Si elle est vide, le rapport mesure les images d’entraînement ; `TrainReport::heldOutValidation` distingue ces cas. Utiliser `makeValidationSceneConfig` pour la scène synthétique intégrée, ou construire des séquences et références externes représentatives. La scène fournie comporte une caméra et un obstacle mobiles, une sphère brillante, des damiers et des références à grand nombre d’échantillons.

## KPN différentiable {#gradients}

Le réseau émet des logits bruts avec `Activation::None` et `LossType::External`. CyNKP dérive le filtrage softmax, le mélange temporel sigmoïde, la limitation douce et l’accentuation/filtrage large. La perte combine Charbonnier relatif HDR, Charbonnier des gradients spatiaux 2D et stabilité temporelle ; la référence précédente est reprojetée suivant le mouvement.

Le CPU utilise `CpuNetwork::infer`, `computeKpnLossAndGrads` et `trainStepFromOutputGrad`. Le GPU enregistre `recordTrainForward`, les passes de prédiction/gradients KPN et `recordTrainBackward` avec Adam et EMA. Le gradient externe est multiplié par `lossGradScale / N`, pour une perte moyenne par pixel. Les pertes GPU utilisent une réduction de groupe d’ordre fixe puis une somme sur l’hôte.

Inférence et entraînement partagent les règles de reconstruction par pixel. L’historique est limité à 32 ; les moments de luminance utilisent le centre bruité mélangé par alpha effectif ; A-Trous prend la variance spatiale avant quatre échantillons d’historique, puis la variance temporelle. L’entraînement évalue les prédictions brutes tandis que l’inférence ramène les valeurs négatives à zéro. Aucune pile Python, PyTorch ou CUDA n’est nécessaire.
