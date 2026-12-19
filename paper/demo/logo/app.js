'use strict';
const el = (id) => document.getElementById(id);
const worker = new Worker(
  'logo-worker.js' + (new URLSearchParams(location.search).has('cpu') ? '?cpu' : ''),
);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let sequence = 0,
  animation = 0,
  current,
  scene,
  pending,
  backend,
  names,
  library,
  omit,
  alphabetical,
  inks;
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
        run('Draw ' + n);
      }),
    );
  if (!results.length) grid.textContent = 'No matching name. Try a related word, or let DAWG make a guess.';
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
    ? 'Example · horse'
    : 'DAWG · ' +
      items.reduce((n, o) => n + o.count, 0) +
      ' ' +
      (items.length === 1 && items[0].count === 1 ? 'figure' : 'figures');
  const labels = items.map((o) => (o.count === 1 ? '' : o.count + ' × ') + o.ink + ' ' + o.name);
  el('art').setAttribute('aria-label', labels.join(', '));
  el('replay').disabled = el('save').disabled = el('export').disabled = false;
  const list = el('picks');
  list.replaceChildren();
  if (!example) {
    const uncertain = predictions.some(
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
  for (const b of document.querySelectorAll('form button,.suggestions button')) b.disabled = value;
}
function fail(text) {
  busy(false);
  el('status').textContent = backend || 'Try again';
  el('transfer').hidden = true;
  el('note').textContent = text;
}
worker.onmessage = ({ data }) => {
  if (data.download !== undefined) {
    el('transfer').hidden = false;
    el('progress').value = data.download;
    el('amount').textContent =
      (data.loaded / 1e6).toFixed(1) + ' / ' + (data.total / 1e6).toFixed(1) + ' MB';
    el('status').textContent = data.download === 100 ? 'Preparing…' : data.download + '%';
  } else if (data.backend) {
    backend = data.backend + ' · Local';
    el('status').textContent = backend;
    el('transfer').hidden = true;
  } else if (data.drawing) {
    el('note').textContent = 'Choosing a procedure · ' + data.drawing + ' of ' + data.total;
  } else if (data.id === sequence) {
    if (data.error) return fail(data.error);
    try {
      show(data.response, pending);
      el('note').textContent = 'Drawn on this device. Open the Logo program to see the turtle commands.';
      busy(false);
    } catch (e) {
      fail(e.message);
    }
  }
};
worker.onerror = () => fail('The model could not start. Reload the page to try again.');
async function run(text) {
  if (el('run').disabled) return;
  el('prompt').value = text;
  busy(true);
  el('note').textContent = 'Preparing the turtle…';
  try {
    await initialized;
    pending = describe(text, new Set(alphabetical));
    worker.postMessage({ id: ++sequence, subjects: pending.subjects, omit });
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
  [names, inks] = files[0].values;
  library = files[1];
  if (library.length !== names.length) throw Error('The drawing library changed. Reload the page.');
  omit = names.map((n, i) => (library[i] ? null : i)).filter((i) => i !== null);
  alphabetical = names.filter((n, i) => library[i]);
  el('count').textContent = alphabetical.length.toLocaleString('en-US');
  gallery();
  if (!sequence)
    show(
      [{ shape: names.indexOf('horse'), ink: inks.indexOf('teal'), count: 1, size: 0 }],
      { relations: [] },
      true,
    );
}
const initialized = init();
initialized.catch((e) => fail(e.message));
