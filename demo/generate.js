const byId = (id) => document.getElementById(id);
const form = byId('generation'), button = byId('make'), state = byId('state');
const promptInput = byId('prompt'), download = byId('download');
let resultUrl;

for (const example of document.querySelectorAll('[data-example]')) {
  example.addEventListener('click', () => { promptInput.value = example.dataset.example; promptInput.focus(); });
}

try {
  const response = await fetch('/api/station', { cache: 'no-store' });
  if (!response.ok || !(await response.json()).enabled) throw Error();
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
