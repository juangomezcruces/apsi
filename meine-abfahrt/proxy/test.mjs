// Tests for worker.js without Cloudflare: fakes the cache and VBB. Run: node proxy/test.mjs
import assert from 'node:assert/strict';
import worker from './worker.js';

const store = new Map();
globalThis.caches = {default: {
  match: async r => { const v = store.get(r.url); return v ? v.clone() : undefined; },
  put: async (r, res) => { store.set(r.url, res); },
}};
const calls = [];
let upstreamStatus = 200;
globalThis.fetch = async url => {
  calls.push(String(url));
  return new Response(upstreamStatus === 200 ? '{"Departure":[]}' : '<Error accessId="SECRET"/>', {status: upstreamStatus});
};
const env = {VBB_ACCESS_ID: 'SECRET'};
const pending = [];
const ctx = {waitUntil: p => pending.push(p)};
const get = (path, origin = 'capacitor://localhost') => worker.fetch(new Request('https://proxy.test' + path, {headers: {Origin: origin}}), env, ctx);

// forwards an allowed request with the key, drops unknown parameters, sets CORS for the app
let r = await get('/departureBoard?id=900100003&duration=120&evil=1&accessId=STOLEN');
assert.equal(r.status, 200);
assert.equal(await r.text(), '{"Departure":[]}');
assert.equal(r.headers.get('Access-Control-Allow-Origin'), 'capacitor://localhost');
assert.equal(calls.length, 1);
const up = new URL(calls[0]);
assert.equal(up.origin + up.pathname, 'https://vbb.hafas.cloud/api/fahrinfo/latest/departureBoard');
assert.equal(up.searchParams.get('accessId'), 'SECRET');
assert.equal(up.searchParams.get('format'), 'json');
assert.equal(up.searchParams.get('evil'), null);
await Promise.all(pending);
assert.ok([...store.keys()].every(k => !k.includes('SECRET')), 'key must not be part of the cache key');

// second identical request (parameters in another order) comes from the cache
r = await get('/departureBoard?duration=120&id=900100003');
assert.equal(r.status, 200);
assert.equal(calls.length, 1);

// unknown services, other methods, foreign websites
assert.equal((await get('/journeyDetail?id=1')).status, 404);
assert.equal((await worker.fetch(new Request('https://proxy.test/location.name', {method: 'POST'}), env, ctx)).status, 405);
r = await get('/location.name?input=Zoo', 'https://evil.example');
assert.equal(r.headers.get('Access-Control-Allow-Origin'), null);

// VBB errors are not passed on (their body could contain the key) and not cached
upstreamStatus = 401;
r = await get('/location.name?input=Alexanderplatz');
assert.equal(r.status, 502);
assert.ok(!(await r.text()).includes('SECRET'));
upstreamStatus = 200;
r = await get('/location.name?input=Alexanderplatz');
assert.equal(r.status, 200);

// not configured
assert.equal((await worker.fetch(new Request('https://proxy.test/departureBoard?id=1'), {}, ctx)).status, 503);
console.log('proxy tests passed');
