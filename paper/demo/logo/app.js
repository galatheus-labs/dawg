'use strict';
const el = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const cpu = query.has('cpu');
const mobile = navigator.userAgentData?.mobile || matchMedia('(pointer: coarse) and (hover: none)').matches;
const intro = {
  tiny: '488 KB of weights · Runs on your CPU. Try a short description with a name and color.',
  ai: '154.50 MB of weights on first use. Try a conversational request. Your prompt stays on this device.',
  direct: 'Draw instantly without AI. Try “three blue cats” or browse the library below.',
};
let worker, method, direct;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let sequence = 0,
  animation = 0,
  current,
  scene,
  pending,
  backend,
  storage,
  names,
  library,
  omit,
  alphabetical,
  inks,
  numbers;
function replay(animate = true) {
  cancelAnimationFrame(animation);
  if (!current) return;
  const start = performance.now(),
    length = Math.min(4600, 1200 + current.total * 0.16);
  function tick(now) {
    const t = animate && !reduced.matches ? Math.min(1, (now - start) / length) : 1;
    paint(el('art'), current, t);
    if (t < 1) animation = requestAnimationFrame(tick);
  }
  tick(start);
}
function button(text, action) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = text;
  b.onclick = action;
  return b;
}
function gallery() {
  const filter = el('find').value.trim().toLowerCase();
  const results = alphabetical
    .filter((n) => n.includes(filter))
    .sort((a, b) => Number(b.startsWith(filter)) - Number(a.startsWith(filter)));
  const max = Number(el('subjects').dataset.limit || 18);
  const grid = el('subjects');
  grid.replaceChildren();
  for (const n of results.slice(0, max))
    grid.append(
      button(n, () => {
        el('browse').open = false;
        run('Draw ' + n, n);
      }),
    );
  if (!results.length)
    grid.textContent = 'No matching name. Try a related word, or choose DAWG to make a guess.';
  el('more').hidden = results.length <= max;
}
el('find').oninput = () => {
  el('subjects').dataset.limit = '18';
  gallery();
};
el('more').onclick = () => {
  el('subjects').dataset.limit = String(Number(el('subjects').dataset.limit || 18) + 36);
  gallery();
};
function show(predictions, layout, example = false) {
  const items = predictions.map((o) => ({
    name: names[o.shape],
    lines: library[o.shape],
    ink: inks[o.ink],
    count: o.count,
    size: o.size,
  }));
  const drawing = arrange(items, layout.relations);
  const picture = trace(drawing);
  const code = logo(drawing);
  current = picture;
  scene = code;
  el('code').textContent = code.main + '\n\n' + code.definitions;
  el('who').textContent = 'Logo program · ' + picture.strokes.length + ' pen strokes';
  el('caption').textContent = example
    ? 'Example · ' + items.map((o) => o.name).join(', ')
    : (direct ? 'Library · ' : method === 'tiny' ? 'Tiny DAWG · ' : 'DAWG 1.3B · ') +
      items.reduce((n, o) => n + o.count, 0) +
      ' ' +
      (items.length === 1 && items[0].count === 1 ? 'figure' : 'figures');
  const labels = items.map((o) => (o.count === 1 ? '' : o.count + ' × ') + o.ink + ' ' + o.name);
  el('art').setAttribute('aria-label', labels.join(', '));
  el('replay').disabled = el('save').disabled = el('export').disabled = false;
  const list = el('picks');
  list.replaceChildren();
  if (!example) {
    const uncertain =
      !direct &&
      predictions.some(
        (p, i) => p.score < 0.55 || !layout.subjects[i].name || names[p.shape] !== layout.subjects[i].name,
      );
    list.textContent = (uncertain ? 'DAWG’s guess · ' : 'Drawn · ') + labels.join(' + ');
    if (uncertain) {
      const alternatives = document.createElement('div');
      alternatives.className = 'suggestions';
      for (const [i, p] of predictions.entries()) {
        if (layout.subjects[i].name === names[p.shape] && p.score >= 0.55) continue;
        for (const alt of p.choices.filter((v) => v !== p.shape).slice(0, 2)) {
          alternatives.append(
            button('Try ' + names[alt], () => {
              if (el('run').disabled) return;
              const edited = predictions.slice();
              edited[i] = { ...p, shape: alt };
              show(edited, layout);
              el('note').textContent = 'Showing your selection from DAWG’s suggested procedures.';
            }),
          );
        }
      }
      list.append(alternatives);
    }
  }
  replay(!example);
}
function busy(value) {
  el('compose').setAttribute('aria-busy', String(value));
  el('prompt').readOnly = value;
  el('run').lastChild.textContent = value ? 'Drawing…' : 'Draw';
  for (const b of document.querySelectorAll('form .actions button,.suggestions button')) b.disabled = value;
}
function fail(text) {
  busy(false);
  el('status').textContent = direct ? 'Library' : backend || 'Try again';
  el('transfer').hidden = true;
  el('note').textContent = text;
}
function progress(phase, detail, value) {
  el('transfer').hidden = false;
  el('phase').textContent = phase;
  el('progress').value = value;
  el('amount').textContent = detail;
}
function receive({ data }) {
  if (data.cache) {
    storage = data.cache;
    el('transfer').hidden = true;
    el('note').textContent = {
      checking: 'Checking this browser for saved weights…',
      restored: 'Loading DAWG from this device…',
      saved: 'Model saved in this browser. Preparing DAWG…',
      temporary: 'Browser storage unavailable. Preparing DAWG for this session…',
    }[storage];
  } else if (data.download !== undefined) {
    el('note').textContent =
      data.download === 100
        ? 'Verifying the weights…'
        : data.patchOnly
          ? 'The base model is already on this device.'
          : 'Your prompt stays on this device.';
    progress(
      data.patchOnly ? 'Downloading adapter' : 'Downloading model',
      method === 'tiny'
        ? Math.round(data.loaded / 1000) + ' / ' + Math.round(data.total / 1000) + ' KB'
        : (data.loaded / 1e6).toFixed(1) + ' / ' + (data.total / 1e6).toFixed(1) + ' MB',
      data.download,
    );
    el('status').textContent = data.download === 100 ? 'Preparing…' : data.download + '%';
  } else if (data.backend) {
    backend = data.backend + ' · Local';
    el('status').textContent = backend;
    el('transfer').hidden = true;
  } else if (data.layer !== undefined) {
    if (!data.layer)
      el('note').textContent =
        'Keep this page open while DAWG draws. Switch to Library for an instant drawing without AI.';
    progress('DAWG on CPU', 'Layer ' + data.layer + ' of ' + data.layers, (100 * data.layer) / data.layers);
  } else if (data.drawing) {
    el('note').textContent = 'Choosing a procedure · ' + data.drawing + ' of ' + data.total;
  } else if (data.id === sequence) {
    el('transfer').hidden = true;
    if (data.error) return fail(data.error + ' You can also draw from the Library.');
    try {
      show(data.response, pending);
      el('note').textContent =
        {
          restored: 'Drawn with the model saved in this browser.',
          saved: 'Drawn on this device. Model saved for next time.',
          temporary: 'Drawn locally. This browser couldn’t save the weights for next time.',
        }[storage] || 'Drawn on this device. Open the Logo program to see the turtle commands.';
      storage = null;
      busy(false);
    } catch (e) {
      fail(e.message);
    }
  }
}
function releaseWorker() {
  if (worker) {
    worker.onmessage = worker.onerror = null;
    worker.terminate();
    worker = null;
  }
  backend = storage = null;
}
function startWorker() {
  if (worker) return;
  worker = new Worker('logo-worker.js?tiny1' + (method === 'tiny' ? '&tiny' : cpu ? '&cpu' : ''));
  worker.onmessage = receive;
  worker.onerror = () => {
    releaseWorker();
    fail('DAWG could not start. Choose Library to draw without the model.');
  };
}
// Library mode is an explicit user choice. It never produces model scores.
function selectProcedure({ text, name }) {
  if (!name)
    throw Error('Search the drawing procedures for a name, or choose DAWG to interpret your description.');
  const words = text.split(' ');
  const count = words.find((w) => /^[1-8]$/.test(w) || numbers.includes(w));
  const ink = words.find((w) => inks.includes(w));
  return {
    shape: names.indexOf(name),
    ink: ink ? inks.indexOf(ink) : 0,
    count: count ? Number(count) || numbers.indexOf(count) + 1 : 1,
    size: words.includes('small') ? 1 : words.includes('large') ? 2 : 0,
  };
}
function changeMethod(next) {
  if (method === next) return;
  const drawing = el('run').disabled;
  method = next;
  direct = method === 'direct';
  sequence++;
  releaseWorker();
  busy(false);
  el('transfer').hidden = true;
  for (const key of Object.keys(intro)) el(key).setAttribute('aria-pressed', String(method === key));
  el('modelName').textContent = direct ? 'Library' : method === 'tiny' ? 'Tiny DAWG' : 'DAWG 1.3B';
  el('status').textContent = direct ? 'Library' : 'Local model';
  el('picks').replaceChildren();
  el('note').textContent = intro[method];
  if (direct && drawing) run(el('prompt').value);
}
for (const key of Object.keys(intro)) el(key).onclick = () => changeMethod(key);
async function run(text, pickedName) {
  if (el('run').disabled) return;
  el('prompt').value = text;
  el('prompt').blur();
  const id = ++sequence;
  busy(true);
  el('note').textContent = 'Preparing the turtle…';
  try {
    await initialized;
    if (id !== sequence) return;
    // A gallery name such as “three stacked books” is one literal procedure.
    pending =
      direct && pickedName
        ? { subjects: [{ text: '', name: pickedName }], relations: [] }
        : describe(text, new Set(alphabetical));
    if (direct) {
      show(pending.subjects.map(selectProcedure), pending);
      el('note').textContent = 'Drawn from the Logo library without AI.';
      busy(false);
      return;
    }
    try {
      startWorker();
    } catch {
      throw Error('This browser cannot start DAWG. Choose Library to draw without the model.');
    }
    worker.postMessage({ id, subjects: pending.subjects, omit });
  } catch (e) {
    fail(e.message);
  }
}
el('compose').onsubmit = (e) => {
  e.preventDefault();
  run(el('prompt').value);
};
el('prompt').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    run(e.target.value);
  }
};
for (const b of document.querySelectorAll('[data-prompt]')) b.onclick = () => run(b.dataset.prompt);
el('random').onclick = () => {
  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  const scenes = [
    'a purple dragon',
    'a pink butterfly',
    'a blue whale',
    'a green dinosaur',
    'a teal horse',
    'a pink cat',
    'an orange fox',
    'a yellow submarine',
    'a blue robot',
    'a purple castle',
    'a green turtle',
    'a pink elephant',
    'a blue owl',
    'a white rabbit',
    'a teal rocket',
    'an orange fish',
    'a pink mushroom',
  ];
  const sky = pick(['a yellow sun', 'a white cloud', 'three yellow stars', 'a purple moon']);
  run('Draw ' + sky + ' above ' + pick(scenes.filter((x) => alphabetical.includes(x.split(' ').at(-1)))));
};
el('replay').onclick = () => replay();
function save(href, name) {
  const a = document.createElement('a');
  a.download = name;
  a.href = href;
  a.click();
}
el('save').onclick = () => {
  replay(false);
  save(el('art').toDataURL(), 'dawg-sketch.png');
};
el('export').onclick = () => {
  const url = URL.createObjectURL(
    new Blob([scene.definitions + '\n\n' + scene.main + '\n'], { type: 'text/plain' }),
  );
  save(url, 'dawg-sketch.lgo');
  setTimeout(() => URL.revokeObjectURL(url), 1500);
};
if (window.parent !== window && new URLSearchParams(location.search).has('embed')) {
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      window.parent.postMessage('dawg-close', location.origin);
    }
  });
  window.parent.postMessage('dawg-ready', location.origin);
}
paint(el('art'), null, 1);
async function init() {
  const files = await Promise.all(
    ['logo/fields.json', 'logo/procedures.json'].map(async (file) => {
      const response = await fetch(file);
      if (!response.ok) throw Error('Reload to load the drawing library.');
      return response.json();
    }),
  );
  [names, inks, numbers] = files[0].values;
  library = files[1];
  if (library.length !== names.length) throw Error('The drawing library changed. Reload the page.');
  omit = names.map((n, i) => (library[i] ? null : i)).filter((i) => i !== null);
  alphabetical = names.filter((n, i) => library[i]);
  el('count').textContent = alphabetical.length.toLocaleString('en-US');
  gallery();
  if (!current && !el('run').disabled) {
    const example = describe(el('prompt').defaultValue, new Set(alphabetical));
    show(example.subjects.map(selectProcedure), example, true);
  }
}
const initialized = init();
initialized.catch((e) => fail(e.message));

// An explicit CPU link is the full model's WASM test path. Never escalate a
// failed small download to the 154 MB model without a user selection.
const initial = query.get('model') || (mobile ? 'tiny' : 'full');
changeMethod(typeof Worker === 'undefined' ? 'direct' : !cpu && initial === 'tiny' ? 'tiny' : 'ai');
