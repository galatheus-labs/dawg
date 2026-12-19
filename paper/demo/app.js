'use strict';
const $ = (id) => document.getElementById(id);
const worker = new Worker('model.js?weights1' + (location.search.includes('cpu') ? '&cpu' : ''));
const pending = new Map();
let sequence = 0,
  busy = false;
worker.onmessage = ({ data }) => {
  if (data.cache) {
    $('download').hidden = true;
    $('state').textContent = data.cache === 'restored' ? 'Loading saved model…' : 'Preparing model…';
    return;
  }
  if (data.download !== undefined) {
    document.querySelector('label[for="downloadBar"]').textContent =
      data.patchOnly ? 'Downloading adapter' : 'Downloading model';
    $('download').hidden = false;
    $('downloadBar').value = data.download;
    $('downloadAmount').textContent = (data.loaded / 1e6).toFixed(1) + ' / ' + (data.total / 1e6).toFixed(1) + ' MB';
    $('state').textContent = data.download === 100 ? 'Preparing model…' : 'Loading · ' + data.download + '%';
    return;
  }
  if (data.backend) {
    $('download').hidden = true;
    $('state').textContent = data.backend + ' · Local';
    $('runtime').textContent = (data.backend === 'WASM' ? 'WebAssembly · CPU' : 'WebGPU') + ' · FP32 math';
    return;
  }
  const job = pending.get(data.id);
  if (!job) return;
  if (data.progress) {
    $('hint').textContent = 'Comparing pictures · ' + data.progress + ' / ' + data.total;
    return;
  }
  pending.delete(data.id);
  if (data.error) {
    $('download').hidden = true;
    if ($('state').textContent.includes('Loading') || $('state').textContent.includes('Preparing'))
      $('state').textContent = 'Load failed';
    job.reject(Error(data.error));
  } else job.resolve(data.response);
};
worker.onerror = () => {
  $('download').hidden = true;
  $('state').textContent = 'Model unavailable';
  pending.forEach((job) => job.reject(Error('The local model could not start. Please reload.')));
  pending.clear();
};
function run(type, text = '') {
  return new Promise((resolve, reject) => {
    const id = ++sequence;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, type, text });
  });
}
const rows = ['top', 'middle', 'bottom'],
  cols = ['left', 'center', 'right'];
const motifs = [
  'moon',
  'star',
  'planet',
  'tree',
  'flower',
  'house',
  'mountain',
  'sun',
  'cloud',
  'rocket',
  'fish',
  'boat',
];
const cell = (i) => (i === 4 ? 'center' : rows[Math.floor(i / 3)] + ' ' + cols[i % 3]);
// Initial sample reproduces seven recorded tool outputs. It is not a fake chat turn.
const sample = [
  'yellow moon',
  'white star',
  'pink planet',
  null,
  'orange rocket',
  null,
  'purple mountain',
  'red house',
  'green tree',
].map((s) => s && { color: s.split(' ')[0], motif: s.split(' ')[1] });
let scene = Array(9).fill(null),
  focus = -1;
const historyStack = [];
const describe = () =>
  scene.map((s, i) => s && s.color + ' ' + s.motif + ' at the ' + cell(i)).filter(Boolean);
function show() {
  illustrate($('sky'), scene);
  const items = describe();
  $('number').textContent = scene === sample ? 'Example' : items.length + ' / 9 spots';
  $('sky').setAttribute('aria-label', 'Night sky with ' + (items.join(', ') || 'no objects'));
  $('undo').disabled = busy || historyStack.length === 0;
  $('clear').disabled = busy || !items.length;
  $('reset').disabled = busy || scene === sample;
}
function change(next, last = -1) {
  historyStack.push({ scene, focus });
  focus = last;
  if (historyStack.length > 50) historyStack.shift();
  scene = next;
  show();
}
function message(label, text, actions) {
  const item = document.createElement('div');
  item.className = label ? 'message' : 'message user';
  if (label) {
    const title = document.createElement('span');
    title.textContent = label;
    item.append(title);
  }
  const body = document.createElement('p');
  body.textContent = text;
  item.append(body);
  if (actions) {
    const details = document.createElement('details');
    const more = document.createElement('summary');
    more.textContent = 'View tool call' + (actions.length === 1 ? '' : 's');
    const code = document.createElement('pre');
    code.textContent = actions.map((a) => JSON.stringify(a, null, 2)).join('\n');
    details.append(more, code);
    item.append(details);
  }
  const log = $('history');
  log.append(item);
  log.scrollTop = log.scrollHeight;
}
function control(name) {
  if (busy) return;
  if (name === 'undo') {
    if (!historyStack.length) return message('Canvas', 'There are no changes to undo.');
    ({ scene, focus } = historyStack.pop());
    show();
    message('Canvas', 'Undid the last change.');
  } else if (name === 'clear') {
    if (!scene.some(Boolean)) return message('Canvas', 'The sky is already empty.');
    change(Array(9).fill(null));
    message('Canvas', 'Cleared the sky. Undo brings it back.');
  } else {
    if (scene !== sample) change(sample);
    message('Canvas', 'Loaded the example. Undo brings back your drawing.');
  }
}
for (const id of ['undo', 'clear', 'reset']) $(id).onclick = () => control(id);
$('save').onclick = () => {
  const a = document.createElement('a');
  a.download = 'dawg-sketchbook.png';
  a.href = $('sky').toDataURL('image/png');
  a.click();
};
const help =
  'Try “Draw a sun” or give me a clue like “Draw something that sails across the ocean.” To finish a sentence, type “Continue” followed by your opening words.';
const normalize = (s) =>
  s
    .trim()
    .toLowerCase()
    .replace(/\ba ([aeiou])/g, 'an $1')
    .replaceAll('?', '')
    .replace(/[.!]+$/, '')
    .replaceAll('’', "'");
const textOnly = /^(?:hello|hi|hey|thank(?:s| you)|how are you)\b/;
const forbidden =
  /\b(?:do not|don'?t|never|not|without|avoid|no|instead|except|if|unless|maybe|whether|ignore|run|download|upload|file|script|website|code)\b|[<>{}]/;
// A prompt must name a unique supported subject and color. These dictionaries
// check the model's choices. They never fill in a missing or conflicting field.
const names = {
  tree: /\b(?:tree|pine)\b/,
  flower: /\b(?:flower|daisy|blossom)\b/,
  house: /\b(?:house|cottage|cabin)\b/,
  mountain: /\b(?:mountain|peak|summit)\b/,
  sun: /\b(?:sun|sunshine)\b/,
  star: /\bstar\b/,
  moon: /\b(?:moon|crescent)\b/,
  planet: /\b(?:planet|saturn|ringed world)\b/,
  cloud: /\bcloud\b/,
  rocket: /\b(?:rocket|spaceship|spacecraft)\b/,
  fish: /\b(?:fish|goldfish|minnow)\b/,
  boat: /\b(?:boat|sailboat|yacht)\b/,
};
const hues = {
  red: /\b(?:red|crimson)\b/,
  orange: /\b(?:orange|tangerine)\b/,
  yellow: /\b(?:yellow|golden)\b/,
  green: /\b(?:green|emerald)\b/,
  blue: /\bblue\b/,
  purple: /\b(?:purple|violet)\b/,
  pink: /\b(?:pink|rose)\b/,
  white: /\b(?:white|ivory)\b/,
};
function unique(s, patterns) {
  const matches = Object.keys(patterns).filter((key) => patterns[key].test(s));
  return matches.length === 1 ? matches[0] : null;
}
const marker = /\b(?:(?:top|upper|middle|center|bottom|lower) (?:left|right|middle|center)|middle|center)\b/g;
// Only an imperative, a direct request or a compact label can authorize an edit.
// Asking about an earlier edit or explaining a drawing should leave the scene alone.
function requestFrame(s, location) {
  const frame = s
    .replace(location, '@')
    .replace(/^(?:at|for|on|in|near) (?:the )?@,?\s+/, '')
    .replace(/^(?:(?:can|could|would|will) you|let's)\s+/, '')
    .replace(/^please\s+/, '');
  if (/^(?:erase|delete|empty|remove|clear)\b/.test(frame)) return 'erase';
  if (
    /^(?:draw|put|place|add|sketch|paint|decorate|i want|i would like|i'd like|could i get|can i get)\b/.test(
      frame,
    )
  )
    return 'draw';
  return null;
}
const eraseVerb = /\b(?:erase|delete|empty|remove|clear)\b/;
function allowed(s) {
  if (forbidden.test(s) || /^(?:what|how|when|where|why|who|is|does|can a)\b/.test(s)) return null;
  const locations = s.match(marker);
  if (locations?.length !== 1) return null;
  const location = locations[0];
  const pos = location.split(' ');
  const row =
    pos.length === 1 ? 'middle' : { upper: 'top', lower: 'bottom', center: 'middle' }[pos[0]] || pos[0];
  const column = pos[1] === 'middle' ? 'center' : pos[1] || 'center';
  const frame = requestFrame(s, location);
  if (frame === 'erase') {
    if (/\b(?:draw|put|place|add|sketch|paint|decorate)\b/.test(s)) return null;
    return { action: 'erase', row, column };
  }
  const motif = unique(s, names),
    color = unique(s, hues);
  if (!motif || !color || eraseVerb.test(s)) return null;
  // A terse label such as “blue cloud top right” can stand on its own.
  // Reject extra prose in the absence of an explicit drawing request.
  if (
    frame !== 'draw' &&
    s
      .replace(location, '')
      .replace(names[motif], '')
      .replace(hues[color], '')
      .replace(/[\s,:-]/g, '')
  )
    return null;
  return { action: 'draw', motif, color, row, column };
}
// Rephrase a reference to the most recent drawing. The model still chooses all fields.
function followUp(text) {
  const last = scene[focus];
  if (!last) return null;
  const match = text.match(
    /^(?:make|paint|color|turn) (?:it|that|the last one) (red|orange|yellow|green|blue|purple|pink|white)$/,
  );
  if (match) return 'draw a ' + match[1] + ' ' + last.motif + ' at the ' + cell(focus);
  if (/^(?:erase|remove|delete) (?:it|that|the last one)$/.test(text)) return 'erase the ' + cell(focus);
  return null;
}
function validate(pred, expected) {
  const { result: r, probs: p } = pred;
  const row = rows.indexOf(r.row),
    col = cols.indexOf(r.column);
  if (
    !expected ||
    Object.entries(expected).some(([k, v]) => r[k] !== v) ||
    row < 0 ||
    col < 0 ||
    [p[0], p[3], p[4]].some((x) => !(x >= 0.5))
  )
    return null;
  const a = { action: r.action, position: cell(3 * row + col) };
  if (expected.action === 'draw') {
    if (!motifs.includes(r.motif) || !Object.hasOwn(paints, r.color) || !(Math.min(p[1], p[2]) >= 0.5))
      return null;
    a.motif = r.motif;
    a.color = r.color;
  }
  return { index: 3 * row + col, action: a };
}
function working(value) {
  busy = value;
  $('send').disabled = value;
  $('hint').textContent = value ? 'Thinking locally…' : 'Enter to send';
  for (const x of document.querySelectorAll('[data-prompt]')) x.disabled = value;
  show();
}
const colors = {
  tree: 'green',
  flower: 'pink',
  house: 'red',
  mountain: 'purple',
  sun: 'yellow',
  star: 'white',
  moon: 'yellow',
  planet: 'pink',
  cloud: 'blue',
  rocket: 'orange',
  fish: 'orange',
  boat: 'blue',
};

// Complete short instructions only when every supplied word is accounted for.
// No implicit edit may displace a drawing or override a requested color.
function planEdits(parts) {
  const taken = scene.map(Boolean);
  const plan = [];
  for (const part of parts) {
    let text = part;
    let expected = allowed(text);
    if (!expected) {
      if (forbidden.test(text)) return null;
      const cmd = text.match(
        /^(?:(?:can|could|would|will) you |let's )?(?:please )?(?:draw|add|put|place|paint|sketch|i want|i'd like)(?: me)? (?:a |an |the )?(.+?)(?: please)?$/,
      );
      if (!cmd) return null;
      const subject = cmd[1];
      const motif = unique(subject, names);
      const hue = unique(subject, hues);
      if (!motif) return null;
      const locations = subject.match(marker) || [];
      if (locations.length > 1) return null;
      let rest = subject.replace(names[motif], '');
      if (hue) rest = rest.replace(hues[hue], '');
      if (locations.length)
        rest = rest.replace(
          /(?:(?:at|in|on|to|near) )?(?:the )?(?:(?:top|upper|middle|center|bottom|lower) (?:left|right|middle|center)|middle|center)(?: corner)?$/,
          '',
        );
      if (rest.replace(/[ ,]/g, '')) return null;
      const favorite = {
        sun: 1,
        moon: 0,
        planet: 2,
        star: 1,
        cloud: 0,
        tree: 6,
        house: 7,
        mountain: 8,
        flower: 7,
        boat: 7,
        rocket: 4,
        fish: 4,
      }[motif];
      const open = [favorite, 4, 1, 7, 3, 5, 0, 2, 6, 8].find((i) => !taken[i]);
      if (open === undefined && !locations.length) return { full: true };
      const color = hue || colors[motif];
      text = normalize('draw a ' + color + ' ' + motif + ' at the ' + (locations[0] || cell(open)));
      expected = allowed(text);
      if (!expected) return null;
    }
    const index = rows.indexOf(expected.row) * 3 + cols.indexOf(expected.column);
    taken[index] = expected.action === 'draw';
    plan.push({ text, expected });
  }
  return { plan };
}
// Guessing is opt-in. The model chooses the object. The app supplies its
// palette color and the first empty cell. Never overwrite an existing edit.
async function drawGuess(clue) {
  const index = scene.indexOf(null);
  if (index < 0) return message('Canvas', 'All nine spots are full. Erase one so I can draw my guess.');
  const ranked = await run('guess', clue);
  const motif = ranked[0]?.motif;
  if (!Object.hasOwn(colors, motif)) throw Error('I couldn’t match that clue.');
  const color = colors[motif],
    position = cell(index);
  const next = scene.slice();
  next[index] = { motif, color };
  change(next, index);
  message(
    'DAWG · My guess',
    'I picked the ' + motif + ' and drew it at the ' + position + '. Try “Make it red” or “Undo”.',
    [{ action: 'draw', motif, color, position }],
  );
}
async function ask(raw) {
  if (!raw.trim() || busy) return;
  const text = normalize(raw);
  message(null, raw);
  if (/^(?:undo|undo that|undo last change)$/.test(text)) return control('undo');
  if (/^(?:clear|clear (?:the )?(?:canvas|sky|scene)|clear all|start over)$/.test(text))
    return control('clear');
  if (
    /^(?:example|show (?:an |the )?example|restore|restore (?:the )?(?:example|sample|scene|sample scene))$/.test(
      text,
    )
  )
    return control('reset');
  if (
    /^(?:what(?:'s| is) (?:on|in)|describe|show me what is on) (?:my |the |this )?(?:canvas|drawing|scene|picture|sky)$/.test(
      text,
    )
  ) {
    const items = describe();
    return message('Canvas inventory', items.length ? items.join(', ') + '.' : 'The sky is empty.');
  }
  if (textOnly.test(text)) return message('Local guide', 'Hi! I can help you change this picture. ' + help);
  if (/^(?:what can you do|help|how does this work|what can i ask)$/.test(text))
    return message('Local guide', help);
  const completion = raw.match(/^(?:continue|complete|finish this sentence)[: ]+\s*(.+)$/i);
  const clue = text.match(/^(?:please )?draw something that ([a-z][a-z ,'-]{3,100})$/);
  const guessing =
    clue && !forbidden.test(text) && !/\b(?:draw|erase|clear|delete|remove|instead|undo)\b/.test(clue[1]);
  const follow = followUp(text);
  const parts = (follow || text)
    .split(/\s*(?:[.;\n]+|\band then\b|\band (?=draw|put|place|add|sketch|paint|erase|remove))\s*/)
    .filter(Boolean);
  const edits = !guessing && !completion && parts.length && parts.length <= 9 ? planEdits(parts) : null;
  if (edits?.full)
    return message('Canvas', 'All nine spots are full. Name a spot to replace or erase one first.');
  if (!guessing && !completion && !edits)
    return message('Local guide', 'I left the picture unchanged. ' + help);
  working(true);
  try {
    if (guessing) {
      await drawGuess(clue[1]);
      return;
    }
    if (completion) {
      const tail = await run('text', completion[1]);
      message('Base model · Text completion', completion[1] + tail);
      return;
    }
    const next = scene.slice(),
      actions = [];
    let last = -1;
    for (const { text: instruction, expected } of edits.plan) {
      const out = validate(await run('canvas', instruction), expected);
      if (!out)
        return message(
          'Canvas · No change',
          'I couldn’t match that reliably. Try a standard object name, color and spot from the guide.',
        );
      const { index, action } = out;
      if (
        follow &&
        (index !== focus ||
          (action.action === 'draw' &&
            (action.motif !== scene[focus].motif || !text.endsWith(' ' + action.color))))
      )
        return message(
          'Canvas · No change',
          'I couldn’t identify the change reliably. Please include the object, color and spot.',
        );
      last = action.action === 'draw' ? index : -1;
      actions.push(action);
      next[index] = action.action === 'erase' ? null : { motif: action.motif, color: action.color };
    }
    change(next, last);
    message(
      follow ? 'DAWG · Canvas + local context' : 'DAWG · Canvas',
      actions
        .map((a) =>
          a.action === 'erase'
            ? 'Cleared the ' + a.position + '.'
            : 'Placed a' +
              (/^[aeiou]/.test(a.color) ? 'n' : '') +
              ' ' +
              a.color +
              ' ' +
              a.motif +
              ' at the ' +
              a.position +
              '.',
        )
        .join(' '),
      actions,
    );
  } catch (error) {
    message('Local guide', 'The picture is unchanged. ' + error.message);
  } finally {
    working(false);
  }
}
$('ask').onsubmit = (e) => {
  e.preventDefault();
  if (busy || !$('prompt').value.trim()) return;
  const text = $('prompt').value.trim();
  $('prompt').value = '';
  ask(text);
};
$('prompt').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $('ask').requestSubmit();
  }
};
for (const b of document.querySelectorAll('[data-prompt]')) b.onclick = () => ask(b.dataset.prompt);
function guide(title, lines) {
  $('title').textContent = title;
  $('details').replaceChildren(
    ...lines.map((s) => {
      const p = document.createElement('p');
      p.textContent = s;
      return p;
    }),
  );
  document.querySelector('dialog').showModal();
}
$('guide').onclick = () =>
  guide('What can I ask?', [
    'Start with “Draw a sun.” I’ll pick a color and an empty spot unless you name them. Use Example to load a finished picture and Undo to go back.',
    'Give me a clue like “Draw something that swims underwater and has fins.” I’ll guess from twelve pictures and use an empty spot. Then try “Make it blue.”',
    'Try “Draw a blue boat at the bottom left” or “Erase the top right.” Each spot holds one object. Add several requests in separate sentences to make one edit. Then try “Make it green” or “Erase it”.',
    'Choose a ' + motifs.slice(0, -1).join(', ') + ' or boat.',
    'Use red, orange, yellow, green, blue, purple, pink or white. Pick a row (top, middle, bottom) and a column (left, center, right).',
    'Ask “What’s on my canvas?” or type “undo”, “clear” or “restore”. Try “Continue Once upon a time” for text completion.',
  ]);
$('about').onclick = () =>
  guide('How it works', [
    'DAWG stores 73 million parameters and generates 24 layers with the dimensions of a 1.3B-parameter transformer. Your browser loads 146.1 MB of FP16 weights and an 8.4 MB drawing patch. The patch tunes the final eight layers to predict an action, object, color, row and column.',
    'For direct edits, the app fills in a default color and an empty spot if needed. The model’s prediction must agree with the requested edit. The canvas draws one of twelve hand-designed illustrations. Open “View tool call” after an edit to inspect those choices.',
    'For “Draw something that…” the original model scores your clue after each possible subject. For example, is “sails across the ocean” more likely after “The boat” or “The tree”? The app draws the best guess in an empty spot using a preset color. It can guess wrong.',
    'The guide, inventory, undo and clear use fixed rules. A local rule resolves “it” to the last object you placed. “Continue” runs the original text model. The chat is designed for drawing and sentence completion.',
    'The scene and conversation stay in this tab. Only the PNG button saves an image.',
  ]);
show();
if (window.parent !== window && new URLSearchParams(location.search).has('embed')) {
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !document.querySelector('dialog').open) {
      event.preventDefault();
      window.parent.postMessage('dawg-close', location.origin);
    }
  });
  window.parent.postMessage('dawg-ready', location.origin);
}
if (!document.body.hasAttribute('data-hosted'))
  run('init').catch((e) => {
    $('state').textContent = 'Unavailable';
    message('Local guide', e.message);
  });
