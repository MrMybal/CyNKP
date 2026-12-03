import { readFile, mkdir, copyFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const workspace = dirname(fileURLToPath(import.meta.url));
const root = resolve(workspace, '..');
const cydocRoot = process.argv[2];
if (!cydocRoot) throw new Error('Usage: node .CyDocBuild/build.mjs /path/to/built/CyDoc-0.2.0');
if (Number(process.versions.node.split('.')[0]) < 22) throw new Error('Node.js 22 or later is required.');
const toolRoot = resolve(cydocRoot);
const pkg = JSON.parse(await readFile(resolve(toolRoot, 'package.json'), 'utf8'));
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0') {
  throw new Error(`CyDoc 0.2.0 is required; found ${pkg.name} ${pkg.version}.`);
}
const { buildSite } = await import(pathToFileURL(resolve(toolRoot, 'tools/build.mjs')));
await mkdir(resolve(workspace, 'assets'), { recursive: true });
await buildSite(resolve(workspace, 'cydoc.config.json'));

// License files are copied separately; never modify the generated reader bundles.
const notices = resolve(root, 'Documentation/DocData/notices');
await mkdir(notices, { recursive: true });
await copyFile(resolve(toolRoot, 'LICENSE'), resolve(notices, 'CyDoc-LICENSE.txt'));
await copyFile(resolve(toolRoot, 'node_modules/prismjs/LICENSE'), resolve(notices, 'Prism-LICENSE.txt'));
await copyFile(resolve(toolRoot, 'node_modules/marked/LICENSE.md'), resolve(notices, 'marked-LICENSE.txt'));
await copyFile(resolve(toolRoot, 'node_modules/esbuild/LICENSE.md'), resolve(notices, 'esbuild-LICENSE.txt'));
console.log('Documentation generated with CyDoc 0.2.0; dependency notices copied.');
