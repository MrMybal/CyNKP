<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNKP">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNKP</strong></td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>SOURCES</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNKP — Cy Neural Kernel Prediction</h1>

Bibliothèque C++20 destinée aux développeurs de moteurs de rendu pour le débruitage neuronal du path tracing et la super-résolution temporelle. CyNKP prédit des paramètres de filtrage avec de petits réseaux CyNNL, propose un repli analytique et une implémentation optionnelle Vulkan 1.3/Slang.

> **Distribution des sources · 0.1.0**
>
> Compiler avec CyNNL 0.3. Consulter les [notes de version et limites](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNKP/issues). Cette publication des sources ne fournit ni binaire précompilé ni téléchargement de modèle préentraîné.

## Fonctionnement

Le réseau prédit neuf poids spatiaux normalisés, un facteur de mélange temporel, une largeur de limitation de variance et une intensité d’accentuation ou de filtrage large. La reprojection, la validation de l’historique et le filtrage A-Trous optionnel utilisent ces paramètres pour reconstruire l’image HDR.

| Mode | Valeur API | Objectif |
| --- | --- | --- |
| Super-résolution temporelle | `Mode::UpscaleRaster` | Reconstruire l’image à la résolution de sortie depuis une entrée raster décalée par jitter. |
| Débruitage natif | `Mode::DenoiseNative` | Filtrer les radiances diffuse/spéculaire du path tracing à résolution native. |
| Reconstruction conjointe | `Mode::JointDenoiseUpscale` | Débruiter et agrandir dans une seule boucle temporelle, avec remodulation par l’albédo à la résolution de sortie. |

Les poids spatiaux softmax sont positifs ou nuls et leur somme vaut un. Cette propriété ne borne pas à elle seule toute la chaîne temporelle avec limitation et accentuation, et ne garantit pas une conservation globale de l’énergie.

## Fonctionnalités

- **Trois profils :** Tiny (2×16), Balanced (2×32), Ultra (3×64), avec 32 caractéristiques d’entrée et 12 logits de sortie.
- **CPU et GPU :** `cynkp::core`, `cynkp::vk` et `cynkp::train` ; moteurs analytique, neuronal CPU et neuronaux Vulkan selon le matériel.
- **Entraînement C++ :** gradients exacts des sorties KPN transmis à l’entraînement scindé CyNNL 0.3 ; scène synthétique animée et séquence de validation distincte.
- **Intégration moteur :** vues CPU empruntées, entrées Vulkan `BufferSlice`, périphérique/file appartenant à l’hôte, remise à zéro de l’historique et synchronisation explicites.
- **Fichiers de modèles :** conteneurs `.cynkp` versionnés, sections alignées, contrôles CRC32 et validation défensive.
- **Mesures :** chronométrage GPU par passe et export PPM. Les [mesures de performance](Documentation/Documentation.html#/fr/performance) du manuel conservent les résultats propres au matériel d’origine.

---

## Installation

CyNKP se compile depuis ses sources avec un compilateur C++20, CMake 3.23+ et Ninja. La configuration CPU ne nécessite pas Vulkan. La configuration GPU demande en plus un périphérique/pilote Vulkan 1.3 et un compilateur Slang prenant en charge les capacités de shaders choisies. Des tâches de compilation Windows et Linux sont fournies ; les autres cibles demandent une validation par l’intégrateur.

Placer les sources CyNNL **0.3** à côté de CyNKP, puis compiler la configuration CPU. La branche GitHub `main` de CyNNL fournit actuellement la **0.2**, incompatible avec cet instantané ; utiliser le checkout local 0.3 (révision `48208809c274b5b555663325e891bd58ecf72580`) jusqu’à sa publication.

```sh
git clone https://github.com/MrMybal/CyNKP.git
cd CyNKP
```

```sh
cmake -B build/cpu-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=OFF
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

Sous Windows, utiliser un environnement développeur Visual Studio. Les compilations Ninja à configuration unique placent les outils `.exe` dans les mêmes dossiers.

## Sources, compilation et intégration

<details>
<summary>Compilation Vulkan et options CMake</summary>

```sh
cmake -B build/vk-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNKP_ENABLE_VULKAN=ON
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
```

Pour un paquet CyNNL 0.3 déjà installé, choisir `-DCYNKP_USE_INSTALLED_CYNNL=ON` et renseigner `CMAKE_PREFIX_PATH`. Les options `CYNKP_BUILD_TESTS`, `CYNKP_BUILD_BENCHMARKS` et `CYNKP_BUILD_TOOLS` contrôlent les tests, les mesures et l’outil CLI.

</details>

```cmake
add_subdirectory(external/CyNKP)
target_link_libraries(my_engine PRIVATE cynkp::core) # ou cynkp::vk / cynkp::train
```

Utiliser `CpuNkpSession::create` / `processFrame` ou `VkNkpSession::create` / `recordFrame`. Contrôler chaque statut et remettre l’historique à zéro après une coupure caméra. Une session CPU emprunte son modèle, qui doit rester vivant. Synchroniser chaque session extérieurement. L’hôte Vulkan doit rendre les écritures d’entrée visibles avant l’enregistrement et les écritures de sortie visibles avant la consommation du résultat.

Le [manuel hors ligne](Documentation/Documentation.html#/fr/overview) détaille la configuration, les conventions des images, un petit exemple CPU, l’entraînement, les modèles et le dépannage. Cloner ou télécharger le dépôt, puis ouvrir `Documentation/Documentation.html` en conservant `DocData/` à côté.

### Entraîner un modèle

```sh
./build/cpu-release/cynkp-train --backend cpu --mode upscale --preset tiny --in-res 64x64 --out-res 128x128 --frames 8 --epochs 14 --out upscale.cynkp
./build/vk-release/cynkp-train --backend gpu --mode denoise --preset balanced --in-res 128x128 --frames 12 --epochs 16 --out denoise.cynkp
```

L’outil CLI génère toujours une séquence de validation distincte. La qualité sur scène synthétique ne garantit pas celle des contenus du moteur ; employer des données d’entraînement et de validation représentatives.

---

## Licence

CyNKP utilise la [licence MIT](LICENSE). Les copyrights et notices des composants existants sont conservés.

| Bibliothèque · source | Licence · conditions | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.3](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Cœur CPU requis ; moteur Vulkan et outils de shaders/entraînement optionnels. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 ou MIT](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | En-têtes Vulkan fournis par CyNNL. |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Chargeur Vulkan optionnel fourni par CyNNL. |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 avec exception LLVM et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilation des shaders GPU ; conserver les notices de la distribution du compilateur. |
| [doctest 2.4.11](https://github.com/doctest/doctest) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Tests uniquement. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/notices/CyDoc-LICENSE.txt) | Génération de documentation et lecteur hors ligne distribué. |
| [Prism](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/notices/Prism-LICENSE.txt) | Coloration du code lors de la génération du manuel. |
| [marked](https://github.com/markedjs/marked) | [MIT et notice Markdown historique](Documentation/DocData/notices/marked-LICENSE.txt) | Compilation Markdown du manuel. |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/notices/esbuild-LICENSE.txt) | Assemblage du lecteur lors de la génération. |

Ce tableau indexe les principaux composants et leur périmètre. Conserver les notices complètes fournies avec chaque dépendance redistribuée.

## Références

- [Manuel anglais](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Notes de version](VERSION.fr.md) · [Problèmes](https://github.com/MrMybal/CyNKP/issues)
- [CyNNL](https://github.com/MrMybal/CyNNL) · [En-têtes publics](include/cynkp)
