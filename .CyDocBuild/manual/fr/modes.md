---
id: modes
title: Modes et chaîne de traitement
description: Choisir les buffers et règles de filtrage des trois modes.
section: CyNKP
order: 2
parent: overview
sourceRevision: 1
---

## Choisir un mode {#choose-mode}

| Mode | Entrées à la résolution d’entrée | Entrées à la résolution de sortie |
| --- | --- | --- |
| `UpscaleRaster` | Couleur HDR avec jitter, profondeur linéaire, normale monde/rugosité, mouvement en UV ; masque réactif optionnel. | Aucune. |
| `DenoiseNative` | Diffus et spéculaire démodulés, distance du rayon spéculaire en `.w`, profondeur, normale/rugosité, mouvement. | Albédos diffus/spéculaire et émissif optionnels ; dimensions d’entrée et sortie identiques. |
| `JointDenoiseUpscale` | Mêmes canaux bruités que le débruitage natif, à plus basse résolution. | Albédos diffus/spéculaire et émissif optionnels à pleine résolution. |

## Reconstruction {#pipeline}

La boucle commune emploie le jitter Halton(2,3), une dilatation du mouvement 3×3 selon la profondeur la plus proche, une pyramide de caractéristiques 1×/2×/4× et une reprojection Catmull-Rom à cinq échantillons dans l’espace YCoCg après transformation de Karis. Les désaccords de profondeur et de normale rejettent l’historique des désocclusions. Le KPN prédit les poids spatiaux, le mélange temporel et les paramètres de limitation adaptative sur la grille de sortie.

La super-résolution ajoute une accentuation adaptative limitant les oscillations. Les modes débruitage et conjoint emploient des réseaux diffus/spéculaire séparés, puis des passes A-Trous optionnelles de pas 1, 2 et 4 respectant les contours, et une remodulation par albédos/émissif. Le mode conjoint accumule directement sur la grille cible pour éviter deux boucles temporelles consécutives.

Le diffus suit le mouvement de surface. Avec les matrices caméra, le spéculaire peut employer un mouvement virtuel fondé sur la distance de réflexion. Cette correction est désactivée pour le ciel, dès `0.9 × farZ`. Elle reste inactive sans matrices caméra.

## Moteurs de calcul {#backends}

`Backend::Analytical` fonctionne sans modèle. L’inférence neuronale CPU utilise `NeuralCpu`. Les choix Vulkan sont `NeuralGpuAuto`, `NeuralGpuFp16`, `NeuralGpuDp4a`, `NeuralGpuCoopMat` et `NeuralGpuCoopVec` ; leurs capacités dépendent du périphérique et de CyNNL. Auto sélectionne des chemins compatibles ; un choix explicite incompatible peut renvoyer une erreur.

Tous les profils neuronaux possèdent 32 entrées et 12 logits de sortie. Faire correspondre le mode et les canaux du modèle à la session ; voir les [modèles](doc:models#validation).
