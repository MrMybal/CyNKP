---
id: models
title: Fichiers de modèles
description: Enregistrer, charger et valider les conteneurs .cynkp version 1.
section: CyNKP
order: 5
parent: overview
sourceRevision: 1
---

## Chargement et enregistrement {#load-save}

Inclure `cynkp/core/serializer.hpp` et lier `cynkp::core`. `loadModelFromFile(path)` renvoie un `Result<NkpModel>`. `saveModelToFile(model, path)` renvoie un `Status`. Les variantes en mémoire sont `serializeModel(model)` et `deserializeModel(bytes)`. Contrôler le statut avant d’utiliser un résultat. La session CPU emprunte `NkpModel` ; la session Vulkan copie les réseaux au transfert.

## Structure du conteneur {#format}

Le format version 1 possède un en-tête de 64 octets (`CynkpFileHeader`) avec signature `CYNKP\0\r\n`, mode, profil, drapeaux, dimensions (32 entrées / 12 sorties), nombre de sections, taille totale et contrôles IEEE CRC32. Chaque entrée de table (`CynkpSectionEntry`) fait 32 octets ; les données sont alignées sur 64 octets et possèdent leur propre CRC32.

| Balise | Données |
| --- | --- |
| `META` | Schéma de caractéristiques, étapes d’entraînement, bornes de limitation/accentuation et PSNR/SSIM de validation. |
| `NNDF` | Réseau principal/agrandissement ou diffus en données `.cynnl` intégrées. |
| `NNSP` | Réseau spéculaire pour les dispositions débruitage/conjointe. |

## Validation et compatibilité {#validation}

`validateModelForMode(model, mode)` vérifie la disposition des canaux et chaque réseau intégré. Le chargeur refuse les sections invalides, dupliquées ou manquantes, les données hors limites ou mal alignées, les CRC incohérents, les drapeaux/schémas inconnus, les dimensions/encodages incompatibles et les hyperparamètres non finis ou incohérents. Un autre schéma de caractéristiques demande un réentraînement ou un producteur explicitement compatible ; renommer l’extension ne suffit pas.

`saveModelToFile` écrit d’abord un fichier temporaire voisin, puis le renomme sur la destination, pour éviter de remplacer un modèle existant par une écriture tronquée. Les sessions neuronales nécessitent un modèle adapté ; les sessions analytiques n’en ont pas besoin. Les modèles créés par `NkpModel::createUntrained` n’ont pas encore appris de paramètres utiles.
