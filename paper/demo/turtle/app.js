'use strict';
const el = (id) => document.getElementById(id);
const worker = new Worker('pen.js?weights1' + (location.search.includes('cpu') ? '&cpu' : ''));
let current,
  animation,
  request = 0,
  backend = '';
const motion = matchMedia('(prefers-reduced-motion: reduce)');
function replay(animate = true) {
  cancelAnimationFrame(animation);
  const start = performance.now();
  const draw = (time) => {
    const t = animate && !motion.matches ? Math.min(1, Math.max(0, (time - start) / 1700)) : 1;
    paint(el('art'), current, t);
    if (t < 1) animation = requestAnimationFrame(draw);
  };
  draw(start);
}

function display(program, example = false) {
  const p = traceProgram(program);
  current = p;
  el('caption').textContent = example ? 'Saved prediction' : p.strokes + ' strokes · ' + p.steps + ' lines';
  el('art').setAttribute(
    'aria-label',
    example
      ? 'Saved model prediction for “Could you illustrate a cat for me”'
      : 'Model sketch for “' + el('prompt').value + '”',
  );
  el('who').textContent = 'Turtle program · ' + program.length + ' symbols';
  el('code').textContent = listing(p);
  el('replay').disabled = el('save').disabled = false;
  replay(!example);
}
function busy(value) {
  el('prompt').readOnly = value;
  for (const b of document.querySelectorAll('form button,.suggestions button')) b.disabled = value;
  el('run').lastChild.textContent = value ? 'Writing…' : 'Draw';
  el('compose').setAttribute('aria-busy', String(value));
}
function fail(reason) {
  el('transfer').hidden = true;
  el('status').textContent = backend || 'Try again';
  el('note').textContent = reason;
  busy(false);
}
worker.onmessage = ({ data }) => {
  if (data.cache) {
    el('transfer').hidden = true;
    el('note').textContent = data.cache === 'restored' ? 'Loading saved model…' : 'Preparing model…';
  } else if (data.writing) {
    el('note').textContent = 'Writing the sketch · ' + data.writing + ' symbols';
  } else if (data.download !== undefined) {
    document.querySelector('label[for="progress"]').textContent =
      data.patchOnly ? 'Downloading adapter' : 'Downloading model';
    el('transfer').hidden = false;
    el('progress').value = data.download;
    el('amount').textContent =
      (data.loaded / 1e6).toFixed(1) + ' / ' + (data.total / 1e6).toFixed(1) + ' MB';
    el('status').textContent = data.download === 100 ? 'Preparing…' : data.download + '%';
  } else if (data.backend) {
    backend = data.backend + ' · Local';
    el('status').textContent = backend;
    el('transfer').hidden = true;
  } else if (data.id === request) {
    if (data.error) {
      fail(data.error);
      return;
    }
    try {
      display(data.response);
      el('note').textContent =
        data.calls === 2
          ? 'DAWG drew each subject separately. Your browser placed them side by side.'
          : 'Drawn locally. Open the turtle program to see each move.';
      busy(false);
    } catch (e) {
      fail(e.message);
    }
  }
};
worker.onerror = () => fail('Could not start the model. Reload to try again.');
function run(text) {
  if (!text.trim()) return;
  el('prompt').value = text;
  busy(true);
  el('note').textContent = 'DAWG is writing turtle commands…';
  worker.postMessage({ id: ++request, text });
}
el('compose').onsubmit = (e) => {
  e.preventDefault();
  run(el('prompt').value);
};
el('prompt').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!el('run').disabled) run(e.target.value);
  }
};
for (const b of document.querySelectorAll('[data-prompt]')) b.onclick = () => run(b.dataset.prompt);
el('random').onclick = () => {
  const pick = (a) => a[Math.floor(Math.random() * a.length)];

  const name = pick([
    'cat',
    'dog',
    'rabbit',
    'elephant',
    'fish',
    'bird',
    'sailboat',
    'apple',
    'flower',
    'house',
    'rocket',
    'car',
    'palm tree',
    'owl',
    'butterfly',
    'robot',
  ]);
  const color = pick(Object.keys(pigments));
  run('Draw ' + (/^[aeiou]/.test(color) ? 'an ' : 'a ') + color + ' ' + name);
};
el('save').onclick = () => {
  replay(false);
  const a = document.createElement('a');
  a.href = el('art').toDataURL();
  a.download = 'dawg-sketch.png';
  a.click();
};
el('replay').onclick = () => replay();

paint(el('art'), null, 1);
fetch('turtle/sample.json')
  .then((r) => r.json())
  .then((sample) => {
    if (!sample.pair)
      el('pairNote').textContent =
        'Use “and,” “beside” or “next to” for two subjects. Your browser splits the prompt, runs DAWG once per subject and places the two sketches side by side.';
    if (!request) display(sample.code, true);
  })
  .catch(() => {
    if (!request) el('note').textContent = 'Press Draw to make a sketch.';
  });
