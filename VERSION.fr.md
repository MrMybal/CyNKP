# CyNKP 0.1.0

Distribution des sources. Cette version désigne le projet CMake ; CyNNL 0.4 et l’outil de documentation CyDoc 0.2.0 ont leurs propres versions.

## Contenu

- Référence CPU et implémentation optionnelle Vulkan/Slang pour la super-résolution temporelle, le débruitage natif et leur traitement conjoint.
- Repli analytique et moteurs neuronaux, modèles Tiny/Balanced/Ultra, outil d’entraînement C++ et format `.cynkp` version 1.
- Entraînement scindé CyNNL (apparu en 0.3, compilé contre la 0.4) avec gradients de sortie externes, règles KPN communes à l’inférence et à l’entraînement, validation sur séquence synthétique distincte.
- Manuels hors ligne en anglais et français, guides de compilation et d’intégration.

## Limites

- Compilation depuis les sources ; cette publication ne fournit ni binaire applicatif précompilé ni téléchargement de modèle préentraîné.
- CyNKP exige CyNNL 0.4.x (validé avec le checkout local de développement à la révision `4b3812b8ad0faa3276dbea9f70422735d066866f`) ; CyNNL 0.3 et antérieur sont refusés à la configuration ou à la compilation. Compiler contre des sources CyNNL 0.4, pas contre une branche publiée plus ancienne.
- Le moteur Vulkan nécessite Vulkan 1.3, un compilateur Slang adapté et les capacités GPU du moteur sélectionné. Les vecteurs coopératifs dépendent du constructeur ; le moteur analytique ou un autre moteur neuronal compatible reste sélectionnable.
- La qualité sur scènes synthétiques et les temps propres à un matériel sont des exemples, sans garantie pour chaque moteur de rendu ou GPU. L’intégrateur doit entraîner sur des données représentatives.
- Une session exige une synchronisation externe. Les sessions CPU empruntent leur modèle. L’application hôte conserve la propriété du périphérique, de la file et des buffers Vulkan d’entrée/sortie.
- La transformation de Karis limite la luminance à environ 2000. CyNKP ne garantit ni conservation globale de l’énergie ni borne d’enveloppe convexe pour toute la chaîne temporelle avec accentuation.

Les problèmes se signalent dans le [suivi des tickets](https://github.com/MrMybal/CyNKP/issues). Ces notes décrivent les limites actuelles sans prétendre recenser chaque défaut.
