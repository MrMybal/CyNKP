---
id: integration
title: Intégration des images et API publique
description: Créer les sessions, lier les images et synchroniser le travail Vulkan.
section: CyNKP
order: 3
parent: overview
sourceRevision: 1
---

## Exemple CPU minimal {#cpu-example}

Lier ce programme à `cynkp::core`. Il génère deux petites images raster et les reconstruit analytiquement sans modèle.

```cpp
#include <cynkp/core/session_cpu.hpp>
#include <cynkp/core/synthetic_scene.hpp>

int main() {
    cynkp::SyntheticSceneConfig scene;
    scene.inputWidth = scene.inputHeight = 32;
    scene.outputWidth = scene.outputHeight = 64;
    scene.numFrames = 2;
    auto frames = cynkp::generateSyntheticSequence(cynkp::Mode::UpscaleRaster, scene);

    cynkp::CpuSessionConfig config;
    config.backend = cynkp::Backend::Analytical;
    config.outputWidth = config.outputHeight = 64;
    auto result = cynkp::CpuNkpSession::create(config);
    if (!result.ok()) return 1;

    cynkp::FrameOutputs output;
    for (const auto& frame : frames) {
        if (!result.value().processFrame(frame.asFrameInputs(frame.frameIndex == 0), output).ok())
            return 2;
    }
    return output.colorHdr.size() == 64 * 64 ? 0 : 3;
}
```

## Conventions des images {#frame-data}

Inclure `cynkp/core/types.hpp` et `cynkp/core/session_cpu.hpp`. `FrameInputs` emprunte des spans ; conserver leurs données pendant l’appel. Fournir au moins largeur × hauteur d’entrée éléments pour chaque buffer requis. Couleur et normale/rugosité utilisent `Vec4`, la profondeur est un `float` linéaire dans l’espace caméra, et le mouvement un `Vec2` en UV avec `prevUV = curUV + motion`. Le jitter est exprimé en pixels d’entrée, normalement dans [-0.5, 0.5).

Pour le débruitage, les radiances diffuse/spéculaire sont démodulées ; `.w` du spéculaire contient la distance de réflexion. Albédos et émissif sont à la résolution de sortie. Ils sont indépendamment optionnels : albédo diffus absent = 1, albédo spéculaire et émissif absents = 0. Un masque réactif absent vaut zéro. `FrameOutputs` possède ses vecteurs de sortie.

## Sessions et modèles {#sessions}

`CpuNkpSession::create(config, model)` renvoie un `Result<CpuNkpSession>`. Tester `.ok()` avant `.value()`. `processFrame`, `setModel` et `setBackend` renvoient un `Status` ; consulter son `message` en cas d’échec. Le modèle d’une session neuronale CPU doit vivre jusqu’à la destruction de la session ou au prochain changement de modèle. `resetHistory()` ou `FrameInputs::resetHistory` efface l’accumulation obsolète après une coupure caméra.

Une session n’est pas sûre pour des appels simultanés. N’utiliser une session que depuis un thread à la fois ; des sessions distinctes peuvent travailler en parallèle. Un changement de modèle/moteur refusé laisse la session CPU inchangée.

## Enregistrement Vulkan {#vulkan-recording}

Inclure `cynkp/vk/session_vk.hpp` et lier `cynkp::vk`. `VkNkpSession::create` reçoit le `cynnl::vk::VkContext` de l’hôte, la configuration et éventuellement un modèle et une file/pool de transfert. Le modèle neuronal est copié dans des buffers GPU pendant le transfert. L’hôte conserve la propriété de l’instance, du périphérique, de la file et des buffers Vulkan.

Renseigner `VkFrameBindings` avec des `BufferSlice` CyNNL non propriétaires. Faire correspondre `VkFrameUniforms` aux buffers liés. Rendre les écritures d’entrée visibles au calcul avant `recordFrame`, puis ajouter la barrière nécessaire avant de lire les sorties. Vérifier le `Status` ; ne pas soumettre un buffer de commandes inutilisable après un échec d’enregistrement.

Si `maxFramesInFlight > 0`, appeler `beginFrame(slot)` seulement après la fin de l’utilisation précédente de cet emplacement. Synchroniser extérieurement la file et la session. `runFrameSync` fournit un parcours synchrone transfert/exécution/lecture. `activeBackend`, `isCoopVecOptimalLayoutActive` et `allocatedDeviceMemoryBytes` exposent le chemin choisi et l’usage mémoire. `decodeTimings` convertit les 12 emplacements de chronométrage en millisecondes par passe.
