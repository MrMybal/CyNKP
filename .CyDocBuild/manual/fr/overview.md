---
id: overview
title: CyNKP
description: Choisir un mode de reconstruction et intégrer CyNKP dans un moteur de rendu.
section: CyNKP
order: 0
sourceRevision: 1
---

## Commencer {#getting-started}

CyNKP 0.1.0 est une bibliothèque de reconstruction C++20 reposant sur CyNNL 0.3. Elle combine reprojection temporelle et prédiction de paramètres de filtrage pour la super-résolution raster, le débruitage du path tracing et leur traitement conjoint. Elle fournit une référence CPU, des sessions de calcul Vulkan 1.3 optionnelles et un outil d’entraînement C++.

1. [Compiler la configuration CPU](doc:build#cpu) pour travailler sans dépendance GPU.
2. [Choisir le mode](doc:modes#choose-mode) adapté aux buffers du moteur de rendu.
3. [Exécuter l’exemple CPU](doc:integration#cpu-example), puis raccorder les données du moteur.
4. [Entraîner et enregistrer un modèle](doc:training#cli), ou commencer avec le moteur analytique.

## Paramètres de filtrage {#controls}

Un MLP à 32 caractéristiques produit 12 logits : neuf poids softmax 3×3, un facteur temporel sigmoïde, une largeur adaptative de limitation douce de variance YCoCg dans [0.5, 3.5], et une accentuation dans [0, 0.5] pour l’agrandissement ou une force de filtrage large/A-Trous pour le débruitage. Tiny possède deux couches cachées de 16 unités, Balanced deux de 32 et Ultra trois de 64, avec activation cachée LeakyReLU.

Seul le mélange spatial normalisé possède la propriété élémentaire de combinaison convexe. L’historique temporel, les transformations non linéaires et l’accentuation ne permettent pas d’en déduire une garantie globale de conservation d’énergie ou de borne des couleurs. La transformation de Karis limite la luminance à environ 2000.

## Parcourir le manuel {#topics}

- [Compilation et dépendances](doc:build)
- [Modes et chaîne de reconstruction](doc:modes)
- [API publique et intégration des images](doc:integration)
- [Entraînement](doc:training)
- [Fichiers de modèles](doc:models)
- [Mesures de performance](doc:performance)
- [Dépannage](doc:troubleshooting)

CyNKP utilise la licence MIT. Le lecteur généré utilise CyDoc 0.2.0 ; sa licence ne remplace pas celle de CyNKP. Cette distribution des sources ne fournit ni binaires précompilés ni modèles préentraînés à télécharger.
