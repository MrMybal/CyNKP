# Documentation sources

The public reader is `../Documentation/Documentation.html`. This workspace contains its English and French inputs; it is not part of the manual delivered to readers.

Use a built official [CyDoc](https://github.com/MrMybal/CyDoc) checkout with **package version 0.2.0** and Node.js 22+. In that checkout, install its locked dependencies with `npm ci` and run `npm run build`. Then, from the CyNKP root:

```sh
node .CyDocBuild/build.mjs /path/to/built/CyDoc-0.2.0
node /path/to/built/CyDoc-0.2.0/tools/cli.mjs check .CyDocBuild/cydoc.config.json
```

Replace the checkout argument with its real path. The wrapper rejects any version other than 0.2.0 and adds full dependency notices. Both commands write the export. The asset directory is created by the wrapper; no optional media readers are required.

Edit `manual/en` first, increment `revision` when meaning changes, translate the corresponding French page and update `sourceRevision`. Keep page IDs, parent IDs and explicit anchors identical across locales. Keep internal notes outside both content roots. Do not edit the generated data or bundles.

Open the exported HTML directly through a file URL. Verify navigation, search, both languages, contextual anchors, narrow layouts and keyboard controls. Ship the entire `Documentation/` folder.
