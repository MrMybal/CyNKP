---
id: build
title: Compilation et dépendances
description: Compiler le cœur CPU ou activer Vulkan et Slang.
section: CyNKP
order: 1
parent: overview
sourceRevision: 1
---

## Prérequis {#requirements}

Utiliser un compilateur C++20, CMake 3.23+ et Ninja. Placer CyNNL 0.3 et CyNKP dans des dossiers voisins. La branche GitHub `main` de CyNNL fournit actuellement la 0.2, incompatible avec cet instantané. Utiliser le checkout local 0.3 à la révision `48208809c274b5b555663325e891bd58ecf72580` jusqu’à sa publication. Sous Windows, employer un environnement développeur Visual Studio. Des configurations CI Windows et Linux sont incluses ; toute autre cible doit être validée par le projet intégrateur.

```sh
git clone https://github.com/MrMybal/CyNKP.git
cd CyNKP
```

## Compilation CPU {#cpu}

```sh
cmake -B build/cpu-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=OFF
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

Le cœur ne dépend pas de Vulkan. `cynkp-train --help` affiche les options d’entraînement. Sous Windows, ajouter `.exe` aux exécutables lorsque nécessaire.

## Compilation Vulkan {#vulkan}

Installer un pilote compatible Vulkan 1.3 et un compilateur Slang prenant en charge les capacités demandées par CyNNL et le moteur choisi. La compilation par défaut inclut les variantes à vecteurs coopératifs et les variantes de repli ; une ancienne version de Slang peut donc échouer même si le GPU ne prend pas en charge les vecteurs coopératifs.

```sh
cmake -B build/vk-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=ON
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
```

## Intégration CMake {#cmake}

```cmake
add_subdirectory(external/CyNKP)
target_link_libraries(my_engine PRIVATE cynkp::core)
```

Renseigner `CYNNL_DIR` avec les sources CyNNL, ou activer `CYNKP_USE_INSTALLED_CYNNL=ON` avec `CMAKE_PREFIX_PATH` vers un paquet CyNNL 0.3 installé. Les cibles publiques sont `cynkp::core`, `cynkp::vk` pour le GPU et `cynkp::train`. La cible Vulkan existe seulement lorsque Vulkan est activé.

| Option | Rôle |
| --- | --- |
| `CYNKP_ENABLE_VULKAN` | Compiler les sessions Vulkan et l’entraînement GPU. |
| `CYNKP_BUILD_TESTS` | Compiler les tests CPU et éventuellement Vulkan ; récupère doctest 2.4.11. |
| `CYNKP_BUILD_BENCHMARKS` | Compiler `cynkp-bench` lorsque Vulkan est activé. |
| `CYNKP_BUILD_TOOLS` | Compiler l’outil CLI `cynkp-train`. |
| `CYNKP_PUBLIC_SLANG_DIR` | Dossier des modules publics Slang, normalement `shaders/public`. |

CyNNL fournit les outils de compilation des shaders, les en-têtes Vulkan et le chargeur volk. Conserver leurs licences lors de leur distribution. Les tests nécessitent doctest, qui n’est pas une dépendance d’exécution du cœur.
