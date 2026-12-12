// Copies the files the page needs from node_modules into www/ (run automatically after `npm install`).
// Everything is bundled into the app, so nothing is loaded from third-party CDNs at runtime
// (offline start, and no Google Fonts requests, which German courts have ruled a GDPR problem).
import {cpSync, mkdirSync} from 'node:fs';
mkdirSync('www/fonts', {recursive: true});
mkdirSync('www/vendor', {recursive: true});
cpSync('node_modules/@capacitor/core/dist/capacitor.js', 'www/vendor/capacitor.js');
for (const set of ['latin', 'latin-ext'])
  for (const w of [400, 600, 700])
    cpSync(`node_modules/@fontsource/inter/files/inter-${set}-${w}-normal.woff2`, `www/fonts/inter-${set}-${w}.woff2`);
console.log('vendor files copied to www/');
