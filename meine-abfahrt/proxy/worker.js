// meine Abfahrt API proxy (Cloudflare Worker)
//
// VBB does not allow its API access key (accessId) inside an app, so the app calls this proxy instead.
// It forwards only the three requests the app needs, adds the secret key, and caches the answers. The cache serves
// many users from one VBB request (VBB asks for departure boards no more often than every 30 s).
//
//   GET /departureBoard?id=900100003&duration=120&maxJourneys=60&products=15&lang=de
//   GET /location.name?input=Alexanderplatz&type=S&maxNo=5
//   GET /location.nearbystops?originCoordLat=52.52&originCoordLong=13.41&r=1500&maxNo=40
//
// Secrets and settings (see README.md):  VBB_ACCESS_ID (secret, required), VBB_UPSTREAM (optional),
// LIMITER (optional rate-limit binding).

const UPSTREAM = 'https://vbb.hafas.cloud/api/fahrinfo/latest';

// service -> [seconds to cache, allowed query parameters]
const SERVICES = {
  'departureBoard': [30, ['id', 'date', 'time', 'duration', 'maxJourneys', 'products', 'lang', 'type']],
  'location.name': [86400, ['input', 'type', 'maxNo', 'withProducts', 'products', 'lang']],
  'location.nearbystops': [3600, ['originCoordLat', 'originCoordLong', 'r', 'maxNo', 'type', 'products', 'lang']],
};

// Web origins of the app: iOS app, Android app, local development. Native apps ignore CORS, but this stops
// other websites from using the proxy from their visitors' browsers.
const ORIGINS = ['capacitor://localhost', 'https://localhost', 'http://localhost', 'http://localhost:8080'];

function cors(req) {
  const o = req.headers.get('Origin');
  const h = {'Access-Control-Allow-Methods': 'GET, OPTIONS', 'Access-Control-Max-Age': '86400', 'Vary': 'Origin'};
  if (o && ORIGINS.includes(o)) h['Access-Control-Allow-Origin'] = o;
  return h;
}
const reply = (req, status, body, extra) =>
  new Response(body, {status, headers: Object.assign({'Content-Type': 'application/json; charset=utf-8'}, cors(req), extra || {})});

export default {
  async fetch(req, env, ctx) {
    if (req.method === 'OPTIONS') return new Response(null, {status: 204, headers: cors(req)});
    if (req.method !== 'GET') return reply(req, 405, '{"error":"method not allowed"}');

    const url = new URL(req.url);
    const svc = url.pathname.replace(/^\/+|\/+$/g, '');
    const conf = SERVICES[svc];
    if (!conf) return reply(req, 404, '{"error":"unknown service"}');
    if (!env.VBB_ACCESS_ID) return reply(req, 503, '{"error":"proxy not configured"}');

    if (env.LIMITER) {                                   // optional: per-IP rate limit
      const ip = req.headers.get('CF-Connecting-IP') || 'unknown';
      const {success} = await env.LIMITER.limit({key: ip});
      if (!success) return reply(req, 429, '{"error":"too many requests"}', {'Retry-After': '60'});
    }

    const [ttl, allowed] = conf;
    const q = new URLSearchParams();
    for (const k of allowed) { const v = url.searchParams.get(k); if (v !== null && v.length <= 200) q.set(k, v); }
    q.set('format', 'json');
    q.sort();
    const cacheKey = new Request(`https://proxy-cache.invalid/${svc}?${q}`);
    const cache = caches.default;

    let res = await cache.match(cacheKey);
    if (!res) {
      const up = new URLSearchParams(q);
      up.set('accessId', env.VBB_ACCESS_ID);
      let upstream;
      try {
        upstream = await fetch(`${env.VBB_UPSTREAM || UPSTREAM}/${svc}?${up}`,
          {headers: {'Accept': 'application/json', 'Accept-Encoding': 'gzip'}, signal: AbortSignal.timeout(15000)});
      } catch (e) {
        return reply(req, 504, '{"error":"VBB not reachable"}');
      }
      if (!upstream.ok) {                                // never pass VBB's error body on (it could echo the request)
        console.log(`VBB ${svc} HTTP ${upstream.status}`);
        return reply(req, 502, JSON.stringify({error: 'VBB error', status: upstream.status}));
      }
      res = new Response(await upstream.text(), {status: 200,
        headers: {'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': `public, max-age=${ttl}`}});
      ctx.waitUntil(cache.put(cacheKey, res.clone()));
    }
    const out = new Response(res.body, res);
    for (const [k, v] of Object.entries(cors(req))) out.headers.set(k, v);
    return out;
  },
};
