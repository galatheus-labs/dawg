// Bounded turtle interpreter. Draw only finite coordinates from the model alphabet.
'use strict';
const pigments = {
  blue: ['#6599fb', '#93e5ff'],
  red: ['#fe5855', '#ffb491'],
  green: ['#73da8c', '#ccff8f'],
  yellow: ['#ffae48', '#fff0a3'],
  orange: ['#ff8552', '#ffd18b'],
  pink: ['#ff7fa9', '#ffc3de'],
  purple: ['#9983ff', '#efbfff'],
  teal: ['#37c9bf', '#b4ffdc'],
  white: ['#c9e3e6', '#ffffff'],
};
// Parse the entire program before painting. Never execute text as JavaScript.
function traceProgram(code) {
  const invalid = () => {
    throw Error('DAWG left this sketch unfinished. Try a shorter description.');
  };
  if (!Array.isArray(code) || code.length > 192 || code.at(-1) !== 'stop') invalid();
  const parts = [];
  let i = 0,
    steps = 0,
    strokes = 0;
  while (i < code.length - 1) {
    const ink = code[i++];
    if (!Object.hasOwn(pigments, ink) || parts.length === 2) invalid();
    const lines = [];
    while (code[i] === 'lift') {
      i++;
      const line = [];
      while (/^p(0|[1-9]\d{0,3})$/.test(code[i])) {
        const pt = Number(code[i++].slice(1));
        if (pt >= 48 * 48) invalid();
        line.push([pt % 48, Math.floor(pt / 48)]);
      }
      if (line.length < 2) invalid();
      steps += line.length - 1;
      lines.push(line);
      strokes++;
    }
    if (!lines.length) invalid();
    parts.push({ ink, lines });
    if (code[i] === 'stop') break;
    if (code[i++] !== 'next' || i >= code.length - 1) invalid();
  }
  if (!steps || i !== code.length - 1) invalid();
  return { parts, steps, strokes };
}
function listing({ parts }) {
  return (
    parts
      .map(({ ink, lines }) =>
        [
          'INK ' + ink.toUpperCase(),
          ...lines.map(
            ([head, ...tail]) =>
              'PENUP  GOTO ' +
              head.join(' ') +
              '\nPENDOWN  ' +
              tail.map((p) => 'GOTO ' + p.join(' ')).join('  '),
          ),
        ].join('\n'),
      )
      .join('\nNEXT\n') + '\nSTOP'
  );
}
function paint(canvas, program, t) {
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(canvas.width / 600, canvas.height / 600);
  ctx.fillStyle = '#0c2330';
  ctx.fillRect(0, 0, 600, 600);
  ctx.fillStyle = '#24404a';
  for (let x = 12; x < 600; x += 24)
    for (let y = 12; y < 600; y += 24) {
      ctx.beginPath();
      ctx.arc(x, y, 1, 0, 2 * Math.PI);
      ctx.fill();
    }
  if (program) {
    const n = program.parts.length;
    const width = n === 2 ? 247 : 464;
    const pitch = width / 47;
    let left = program.steps * t;
    for (const [j, part] of program.parts.entries()) {
      const x0 = (n === 2 ? 158 + 284 * j : 300) - width / 2,
        y0 = 300 - width / 2;
      const color = ctx.createLinearGradient(x0, y0 + width, x0 + width, y0);
      const [a, b] = pigments[part.ink];
      color.addColorStop(0, a);
      color.addColorStop(1, b);
      ctx.strokeStyle = color;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = n === 2 ? 3.5 : 5.5;
      for (const line of part.lines) {
        if (left <= 0) break;
        let [x, y] = line[0];
        ctx.beginPath();
        ctx.moveTo(x0 + pitch * x, y0 + pitch * y);
        for (const [u, v] of line.slice(1)) {
          const s = Math.min(1, left);
          x += (u - x) * s;
          y += (v - y) * s;
          ctx.lineTo(x0 + x * pitch, y0 + y * pitch);
          left -= s;
          if (left <= 0) break;
        }
        ctx.stroke();
        if (left <= 0 && t < 1) {
          ctx.fillStyle = '#ffcb72';
          ctx.beginPath();
          ctx.arc(x0 + x * pitch, y0 + y * pitch, 6, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
  }
  ctx.restore();
}
