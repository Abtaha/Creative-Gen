const byId = (id) => document.getElementById(id);
const form = byId('generation'), button = byId('make'), state = byId('state');
const promptInput = byId('prompt'), download = byId('download');
let resultUrl, world = false;
const pipeline = [
  ['seed', '1 · Seed', 'SDXL generates the station image. Depth Anything V2 estimates depth for the initial 3D cloud.'],
  ['reproject', '2 · Reproject', 'View that cloud from a moved camera. Black gaps show where the existing world has no samples.'],
  ['mask', '3 · Mask', 'White marks the pixels SDXL can change. Known pixels stay protected.'],
  ['complete', '4 · Complete', 'SDXL inpaints the holes while restoring the known pixels.'],
  ['fusion', '5 · Fuse', 'Depth alignment and geometric checks decide which new points to add. The expanded cloud is rendered from the same moved camera.'],
];
const tiles = new Map();
function setUpWorld() {
  byId('modeCopy').textContent = 'Go from your prompt to a persistent 3D station, using the same SDXL and depth-fusion pipeline as the original project. This demo expands one accepted camera view and shows its five outputs; it does not render a new LEGO film.';
  byId('privacyCopy').textContent = 'Runs on the course GPU server. One job at a time. Don’t enter personal information.';
  byId('seedControls').hidden = false;
  byId('still').hidden = true;
  byId('worldStages').hidden = false;
  button.textContent = 'Generate five stages';
  for (const [key, title, explanation] of pipeline) {
    const figure = document.createElement('figure');
    const name = document.createElement('h3');
    const image = document.createElement('img');
    const caption = document.createElement('p');
    const status = document.createElement('figcaption');
    name.textContent = title;
    caption.textContent = explanation;
    image.alt = title + ' output for this run';
    image.hidden = true;
    status.textContent = 'Waiting for a run';
    figure.append(name, image, status, caption);
    byId('stageGrid').append(figure);
    tiles.set(key, { image, status });
  }
}
async function checkedJson(path, options, timeout = 10_000) {
  const response = await fetch(path, { cache: 'no-store', signal: AbortSignal.timeout(timeout), ...options });
  if (!response.headers.get('content-type')?.includes('application/json')) throw Error('The response was not from the GPU server.');
  const data = await response.json();
  if (!response.ok) throw Error(data.message || 'Request failed.');
  return data;
}
async function runWorld() {
  const seed = Number(byId('seed').value);
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295 || byId('seed').value === '') {
    throw Error('Enter an integer seed between 0 and 4294967295.');
  }
  const job = await checkedJson('/api/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: promptInput.value.trim(), seed }),
  });
  byId('metrics').textContent = '';
  for (const { image, status } of tiles.values()) {
    image.hidden = true;
    image.removeAttribute('src');
    status.textContent = 'Waiting for this stage';
  }
  const deadline = Date.now() + 510_000;
  while (Date.now() < deadline) {
    const update = await checkedJson('/api/jobs/' + encodeURIComponent(job.id));
    state.textContent = update.message;
    for (const [key, asset] of Object.entries(update.stages || {})) {
      const tile = tiles.get(key);
      if (!tile || tile.image.getAttribute('src') === asset) continue;
      tile.image.src = asset;
      tile.image.hidden = false;
      tile.status.textContent = 'Ready';
    }
    if (update.state === 'failed') {
      for (const { image, status } of tiles.values()) if (image.hidden) status.textContent = 'Not generated';
      return;
    }
    if (update.state === 'ready') {
      const { before, after, added } = update.metrics;
      const percent = (x) => (100*x).toFixed(1) + '%';
      byId('metrics').textContent = 'Missing coverage: ' + percent(before) + ' → ' + percent(after) + '. Added ' + added.toLocaleString() + ' validated points.';
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  throw Error('The pipeline exceeded the preview time limit.');
}

for (const example of document.querySelectorAll('[data-example]')) {
  example.addEventListener('click', () => { promptInput.value = example.dataset.example; promptInput.focus(); });
}

try {
  const ws = await checkedJson('/api/world-status').catch(() => null);
  if (ws?.enabled && ws.mode === 'world') {
    world = true;
    setUpWorld();
  } else {
    const response = await fetch('/api/station', { cache: 'no-store' });
    if (!response.ok || !(await response.json()).enabled) throw Error();
  }
  state.textContent = 'Ready to generate.';
  button.disabled = false;
} catch {
  state.textContent = 'Live generation is unavailable in this deployment. You can still explore the saved demo.';
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  button.disabled = true;
  state.textContent = 'Generating your station…';
  try {
    if (world) { await runWorld(); return; }
    const response = await fetch('/api/station', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: promptInput.value.trim() }),
      signal: AbortSignal.timeout(55_000),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => null);
      throw Error(detail?.message || 'Generation failed. Please try again.');
    }
    const blob = await response.blob();
    if (!['image/png', 'image/jpeg', 'image/webp'].includes(blob.type)) throw Error('Expected an image.');
    const next = URL.createObjectURL(blob);
    if (resultUrl) URL.revokeObjectURL(resultUrl);
    resultUrl = next;
    byId('result').src = next;
    byId('result').alt = 'Your newly generated fictional train station';
    byId('caption').textContent = 'Generated from your prompt with FLUX.2 Klein 4B.';
    download.href = next;
    download.download = 'my-station.' + (blob.type === 'image/jpeg' ? 'jpg' : blob.type.split('/')[1]);
    download.hidden = false;
    state.textContent = 'Your image is ready.';
  } catch (error) {
    state.textContent = error.name === 'TimeoutError' ? 'Generation took too long. Please try again.' : error.message;
  } finally {
    button.disabled = false;
  }
});
