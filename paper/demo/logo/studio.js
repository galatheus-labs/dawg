'use strict';
// The only drawing operations are numeric pen moves from the verified library.
// The Logo listing and the canvas are two views of the same bounded scene.
const COLORS = {
  teal: '#6aead1',
  yellow: '#ffdc68',
  pink: '#ff98c7',
  blue: '#83c2ff',
  orange: '#ff9b58',
  purple: '#bea0ff',
  red: '#ff716d',
  green: '#94e787',
  white: '#ecf7f4',
};
const sizes = [1, 0.65, 1.14];
function describe(text, names) {
  const raw = text
    .trim()
    .toLowerCase()
    .replace(/[.!?]+$/, '')
    .replace(/\s+/g, ' ')
    .replace(/\b(?:sitting on|standing on|riding|flying over|on) (?=(?:a|an|the) )/g, 'above ');
  if (!raw) throw Error('Give the turtle a subject to draw.');
  const parts = raw.split(
    /\s+(above|below|under|over|on top of|beside|next to|to the left of|to the right of|with|and|&|plus)\s+|,\s*(?:and\s+)?/,
  );
  const subjects = [],
    relations = [];
  for (let i = 0; i < parts.length; i += 2) {
    const phrase = parts[i]?.trim();
    if (!phrase) continue;
    if (subjects.length) relations.push(parts[i - 1] || 'and');
    const text = phrase
      .replace(
        /^(please |could you |can you )?(please )?(draw|sketch|show me|make|paint|create|illustrate)( me)? (a picture of |an image of )?/,
        'draw ',
      )
      .replace(/ for me$/, '')
      .replace(/\b(tiny|little)\b/g, 'small')
      .replace(/\b(big|huge)\b/g, 'large');
    const name = text
      .replace(/^draw /, '')
      .replace(
        /^(?:(?:an?|the|one|two|three|four|five|six|seven|eight|[1-8]|small|medium|large|teal|yellow|pink|blue|orange|purple|red|green|white)\s+)+/,
        '',
      );
    let singular = [name, name.replace(/ies$/, 'y'), name.replace(/s$/, ''), name.replace(/es$/, '')].find(
      (s) => names.has(s),
    );
    // Recover the most specific supported noun in a descriptive phrase.
    // DAWG still needs to predict the corresponding procedure on the retry.
    const words = name.split(' ');
    for (let length = Math.min(4, words.length - 1); !singular && length > 0; length--) {
      for (let end = words.length; end >= length; end--) {
        const term = words.slice(end - length, end).join(' ');
        if (['can', 'one', 'a', 'draw', 'please'].includes(term)) continue;
        singular = [term, term.replace(/ies$/, 'y'), term.replace(/s$/, '')].find((x) => names.has(x));
        if (singular) break;
      }
    }
    subjects.push({ text, name: singular });
  }
  if (subjects.length > 6 || !subjects.length) throw Error('Try a scene with one to six subjects.');
  return { subjects, relations };
}

function arrange(items, relations) {
  const vertical =
    items.length === 2 && ['above', 'below', 'under', 'over', 'on top of'].includes(relations[0]);
  const reverse = items.length === 2 && ['below', 'under', 'to the right of'].includes(relations[0]);
  const cols = vertical ? 1 : items.length === 1 ? 1 : items.length === 4 ? 2 : Math.min(3, items.length);
  const rows = Math.ceil(items.length / cols);
  return items.map((o, i) => {
    if (
      !Array.isArray(o.lines) ||
      o.lines.length > 44 ||
      !Object.hasOwn(COLORS, o.ink) ||
      !Number.isInteger(o.count) ||
      o.count < 1 ||
      o.count > 8 ||
      !sizes[o.size]
    )
      throw Error('Invalid drawing procedure.');
    const n = reverse ? 1 - i : i;
    const across = Math.min(cols, items.length - Math.floor(n / cols) * cols);
    const cx = 300 + (((n % cols) - (across - 1) / 2) * 544) / cols,
      cy = 300 + ((Math.floor(n / cols) - (rows - 1) / 2) * 544) / rows;
    const w = 544 / cols,
      h = 544 / rows;
    let colCount = 1,
      cell = 0;
    for (let c = 1; c <= o.count; c++) {
      const edge = Math.min(w / c, h / Math.ceil(o.count / c));
      if (edge > cell || (edge === cell && c <= 3)) {
        colCount = c;
        cell = edge;
      }
    }
    const rowCount = Math.ceil(o.count / colCount);
    const span = Math.round(cell * 0.835 * sizes[o.size]);
    const commands = [];
    for (let r = 0; r < rowCount; r++) {
      const count = Math.min(colCount, o.count - r * colCount);
      const pitch = Math.round(cell * 0.99);
      commands.push({
        count,
        x: Math.round(cx - ((count - 1) * pitch) / 2),
        y: Math.round(cy + (r - (rowCount - 1) / 2) * pitch),
        pitch,
      });
    }
    return { ...o, commands, span, width: Math.max(1.5, Math.min(5, cell * 0.01)) };
  });
}
function trace(scene) {
  const strokes = [];
  let total = 0;
  for (const obj of scene) {
    for (const row of obj.commands) {
      for (let i = 0; i < row.count; i++)
        for (const line of obj.lines) {
          if (line.length < 4 || line.length % 2 || line.length > 1024) throw Error('Invalid pen path.');
          const pts = [];
          for (let k = 0; k < line.length; k += 2) {
            const x = row.x + row.pitch * i + (line[k] / 1000 - 0.5) * obj.span;
            const y = row.y + (line[k + 1] / 1000 - 0.5) * obj.span;
            if (!(x >= 0 && x <= 600 && y >= 0 && y <= 600)) throw Error('The turtle ran out of room.');
            if (k) total += Math.hypot(x - pts.at(-1)[0], y - pts.at(-1)[1]);
            pts.push([x, y]);
          }
          strokes.push({ ink: COLORS[obj.ink], width: obj.width, pts });
        }
    }
  }
  return { strokes, total };
}
function logo(scene) {
  const defs = new Map(),
    lines = ['CLEARSCREEN', 'SETBACKGROUND [12 35 48]', 'HIDETURTLE'];
  for (const obj of scene) {
    const name = 'DRAW.' + obj.name.toUpperCase().replace(/[^A-Z0-9]+/g, '.');
    const rgb = COLORS[obj.ink]
      .slice(1)
      .match(/../g)
      .map((s) => parseInt(s, 16))
      .join(' ');
    lines.push(
      'SETPENCOLOR [' + rgb + ']',
      'SETPENSIZE [' + Math.round(obj.width) + ' ' + Math.round(obj.width) + ']',
    );
    for (const row of obj.commands) {
      const x = row.x - 300,
        y = 300 - row.y;
      lines.push(
        row.count === 1
          ? name + ' ' + x + ' ' + y + ' ' + obj.span
          : 'REPEAT ' +
              row.count +
              ' [ ' +
              name +
              ' (' +
              x +
              ' + (REPCOUNT - 1) * ' +
              row.pitch +
              ') ' +
              y +
              ' ' +
              obj.span +
              ' ]',
      );
    }
    if (defs.has(name)) continue;
    const body = ['TO ' + name + ' :X :Y :S'];
    for (const line of obj.lines) {
      body.push('  PENUP');
      for (let k = 0; k < line.length; k += 2) {
        if (k === 2) body.push('  PENDOWN');
        body.push(
          '  SETXY (:X + :S * ' +
            (line[k] - 500) / 1000 +
            ') (:Y + :S * ' +
            (500 - line[k + 1]) / 1000 +
            ')',
        );
      }
    }
    defs.set(name, body.concat(['  PENUP', 'END']).join('\n'));
  }
  return { main: lines.join('\n'), definitions: Array.from(defs.values()).join('\n\n') };
}
function paint(canvas, art, fraction) {
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(canvas.width / 600, canvas.height / 600);
  ctx.fillStyle = '#0c2330';
  ctx.fillRect(0, 0, 600, 600);
  ctx.fillStyle = '#24404a';
  for (let x = 12; x < 600; x += 24)
    for (let y = 12; y < 600; y += 24) {
      ctx.beginPath();
      ctx.arc(x, y, 1, 0, Math.PI * 2);
      ctx.fill();
    }
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  let left = (art?.total || 0) * fraction;
  for (const { ink, width, pts } of art?.strokes || []) {
    if (left <= 0) break;
    ctx.strokeStyle = ink;
    ctx.lineWidth = width;
    let [x, y] = pts[0];
    ctx.beginPath();
    ctx.moveTo(x, y);
    for (let i = 1; i < pts.length; i++) {
      const [a, b] = pts[i],
        length = Math.hypot(a - x, b - y);
      const f = length ? Math.min(1, left / length) : 1;
      x += (a - x) * f;
      y += (b - y) * f;
      ctx.lineTo(x, y);
      left -= length;
      if (left <= 0) break;
    }
    ctx.stroke();
    if (left <= 0 && fraction < 1) {
      ctx.fillStyle = '#ffc068';
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}
