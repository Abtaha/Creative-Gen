import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHandler } from '../api/station.mjs';

const url = 'https://preview.example.com/api/station';
const env = { VERCEL_ENV: 'preview', VERCEL_GIT_COMMIT_REF: 'preview/station-prompt', VERCEL_OIDC_TOKEN: 'fake' };
const image = Uint8Array.from([137,80,78,71]);
function req(data, origin = new URL(url).origin) {
  return new Request(url, {method:'POST', headers:{origin, 'content-type':'application/json'}, body:JSON.stringify(data)});
}

test('production and unrelated preview branches cannot generate', async () => {
  for (const e of [{...env, VERCEL_ENV:'production'}, {...env, VERCEL_GIT_COMMIT_REF:'other'}]) {
    const handler = createHandler({env:e, generate:()=>assert.fail('must not run')});
    assert.equal((await handler(req({prompt:'A station'}))).status, 404);
  }
});
test('no credentials reports unavailable, and does not invoke the provider', async () => {
  const handler = createHandler({env:{...env, VERCEL_OIDC_TOKEN:''}, generate:()=>assert.fail('must not run')});
  assert.equal((await (await handler(new Request(url))).json()).enabled, false);
  assert.equal((await handler(req({prompt:'A station'}))).status, 503);
});
test('cross-origin, short and oversized inputs are rejected', async () => {
  const handler = createHandler({env, generate:()=>assert.fail('must not run')});
  assert.equal((await handler(req({prompt:'A station'}, 'https://elsewhere.example'))).status, 403);
  assert.equal((await handler(req({prompt:'  x  '}))).status, 400);
  assert.equal((await handler(req({prompt:'x'.repeat(5000)}))).status, 400);
});
test('returns image bytes and limits repeated requests', async () => {
  let observed;
  const handler = createHandler({env, clock:()=>12345, generate:async(prompt)=>{ observed=prompt; return {bytes:image,mediaType:'image/png'}; }});
  assert.equal((await (await handler(new Request(url))).json()).enabled, true);
  const result = await handler(req({prompt:'  Art Deco station  '}));
  assert.equal(result.status, 200);
  assert.equal(result.headers.get('content-type'), 'image/png');
  assert.deepEqual(new Uint8Array(await result.arrayBuffer()),image);
  assert.equal(observed, 'Art Deco station');
  assert.equal((await handler(req({prompt:'Second station'}))).status, 429);
});
test('provider failures return a helpful error without leaking details', async () => {
  const handler = createHandler({env, generate:async()=>{throw Error('private provider error'); }});
  const result = await handler(req({prompt:'A station'}));
  assert.equal(result.status,502);
  assert.doesNotMatch(await result.text(), /private provider error/);
});

test('Vercel runtime OIDC authenticates without a build-time token', async () => {
  const handler = createHandler({env:{...env, VERCEL_OIDC_TOKEN:''}, generate:async(_prompt,_signal,token)=>{
    assert.equal(token, 'runtime-token');
    return {bytes:image,mediaType:'image/png'};
  }});
  const request = req({prompt:'A station'});
  request.headers.set('x-vercel-oidc-token','runtime-token');
  assert.equal((await handler(request)).status,200);
});
