---
id: troubleshooting
title: Dépannage
description: Résoudre les erreurs de dépendances, d’entrées, d’historique et de moteur.
section: CyNKP
order: 7
parent: overview
sourceRevision: 2
---

## CyNNL introuvable {#dependency}

Faire pointer `CYNNL_DIR` vers les sources CyNNL 0.4 contenant `CMakeLists.txt`, ou choisir le paquet installé et renseigner `CMAKE_PREFIX_PATH`. Une dépendance plus ancienne est refusée : CyNNL 0.2 n’a pas les interfaces d’entraînement scindé/shaders, et la 0.3 échoue au contrôle de version 0.4 (`find_package` exige la même version mineure ; `cynkp/core/types.hpp` contrôle une arborescence `add_subdirectory`). Reconfigurer après le changement.

## Échec de compilation des shaders {#shader}

Lire l’erreur précise de capacité Slang. Utiliser la version attendue par CyNNL, y compris la compilation des vecteurs coopératifs. Pour une intégration CPU seule, configurer `CYNKP_ENABLE_VULKAN=OFF` supprime entièrement la compilation des shaders.

## InvalidArgument ou sortie absente {#inputs}

Vérifier le nombre d’éléments, les résolutions, les canaux requis et la disposition du modèle. Le débruitage natif utilise des dimensions d’entrée/sortie identiques. Un moteur neuronal exige un modèle valide ; choisir `Backend::Analytical` pour commencer sans modèle. Contrôler le statut retourné au lieu de soumettre un enregistrement GPU en échec.

## Traînées après un changement caméra {#history}

Remettre l’historique à zéro aux coupures caméra et vérifier le signe du mouvement UV (`prevUV = curUV + motion`), la profondeur linéaire, l’espace des normales et les unités du jitter. Fournir des indices d’image consécutifs et préserver la durée de vie des buffers. Le mouvement virtuel spéculaire exige des matrices caméra et distances de réflexion correctes ; il est désactivé pour le ciel.

## Couleurs inattendues ou lenteur {#quality}

Vérifier la démodulation des radiances diffuse/spéculaire et la résolution cible des albédos/émissif. Comparer au moteur analytique sur les mêmes images. Consulter `activeBackend()` et les temps par passe ; un repli sur un autre constructeur peut être bien plus lent que les vecteurs coopératifs de la référence NVIDIA. Entraîner et mesurer sur des données distinctes représentatives du moteur.
