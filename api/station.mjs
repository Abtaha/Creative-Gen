import { experimental_generateImage as generateImage, createGateway } from 'ai';

const MODEL = 'prodia/flux-fast-schnell';
const BRANCH = 'preview/station-prompt';
const INTERVAL = 15_000;
const WINDOW = 60 * 60 * 1_000;

const json = (data, status = 200, more = {}) => Response.json(data, {
  status,
  headers: { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff', ...more },
});
const fail = (message, status, headers) => json({ message }, status, headers);

async function render(prompt, abortSignal, token, isOidc) {
  const gateway = createGateway({ apiKey: token, headers: isOidc ? { "ai-gateway-auth-method": "oidc" } : {} });
  const { image } = await generateImage({
    model: gateway.image(MODEL),
    prompt: 'Create a fictional train station image. Follow this creative direction: ' + prompt,
    n: 1,
    aspectRatio: '1:1',
    maxRetries: 0,
    abortSignal,
  });
  return { bytes: image.uint8Array, mediaType: image.mediaType };
}

async function readPayload(request) {
  if (Number(request.headers.get('content-length')) > 4096 || !request.body) throw new Error();
  const reader = request.body.getReader();
  const chunks = [];
  let length = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    length += value.byteLength;
    if (length > 4096) {
      await reader.cancel();
      throw new Error();
    }
    chunks.push(value);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

export function createHandler({ env = process.env, generate = render, clock = Date.now } = {}) {
  const lastByIp = new Map();
  let windowStart = -1;
  let attempted = 0;
  let active = false;

  return async function fetch(request) {
    if (env.VERCEL_ENV !== 'preview' || env.VERCEL_GIT_COMMIT_REF !== BRANCH) {
      return fail('Hosted generation is preview-only.', 404);
    }
    const token = env.AI_GATEWAY_API_KEY || request.headers.get('x-vercel-oidc-token') || env.VERCEL_OIDC_TOKEN;
    const enabled = Boolean(token);
    if (request.method === 'GET') return json({ enabled, model: 'FLUX.1 Schnell' });
    if (request.method !== 'POST') return fail('Method not allowed.', 405, { Allow: 'GET, POST' });
    if (!enabled) return fail('The preview does not have model access.', 503);

    const origin = request.headers.get('origin');
    const site = request.headers.get('sec-fetch-site');
    if (origin !== new URL(request.url).origin || (site && site !== 'same-origin')) {
      return fail('Generate from the station preview page.', 403);
    }
    if (request.headers.get('content-type')?.split(';')[0].trim().toLowerCase() !== 'application/json') {
      return fail('Expected a JSON request.', 415);
    }
    let payload;
    try { payload = await readPayload(request); } catch { return fail('Invalid or oversized request.', 400); }
    const prompt = typeof payload?.prompt === 'string' ? payload.prompt.trim() : '';
    if (prompt.length < 4 || prompt.length > 420) return fail('Enter a prompt of 4–420 characters.', 400);

    const now = clock();
    if (windowStart < 0 || now - windowStart >= WINDOW) {
      windowStart = now;
      attempted = 0;
      lastByIp.clear();
    }
    const ip = request.headers.get('x-vercel-forwarded-for')?.split(',')[0]?.trim() || 'unknown';
    const wait = INTERVAL - (now - (lastByIp.get(ip) ?? -Infinity));
    if (wait > 0 || active || attempted >= 20) {
      const retry = attempted >= 20 ? WINDOW - (now - windowStart) : Math.max(wait, 1000);
      return fail('The preview has a generation limit. Try again shortly.', 429, {'Retry-After': String(Math.ceil(retry / 1000))});
    }

    attempted += 1;
    lastByIp.set(ip, now);
    active = true;
    try {
      const { bytes, mediaType } = await generate(prompt, AbortSignal.timeout(45_000), token, !env.AI_GATEWAY_API_KEY);
      if (!['image/png', 'image/jpeg', 'image/webp'].includes(mediaType) || !bytes?.byteLength || bytes.byteLength > 4_000_000) {
        return fail('The model did not return a usable image.', 502);
      }
      return new Response(bytes, { headers: {
        'Content-Type': mediaType, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
      } });
    } catch (error) {
      console.warn("Station image provider failed", { name: error?.name, status: error?.statusCode, type: error?.type });
      return fail('The image service couldn’t finish this request. Try again in a moment.', 502);
    } finally {
      active = false;
    }
  };
}

export default { fetch: createHandler() };
