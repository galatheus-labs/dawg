'use strict';
importScripts('model.js?procedures');

async function decode(text, omit) {
  const { fields, tok } = assets;
  const prompt = tok.encode(fields.prefix + text + fields.suffix);
  if (prompt.length > 75) throw Error('Try a shorter description for each part of the drawing.');
  await model.prefill(prompt);
  const logits = model.logits();
  return fields.ids.map((ids, field) => {
    const order = ids
      .map((token, i) => ({ i, v: logits[token] }))
      .filter((o) => field !== 0 || !omit.includes(o.i));
    if (!order.length || order.some((o) => !Number.isFinite(o.v)))
      throw Error('Could not read the drawing instructions.');
    order.sort((a, b) => b.v - a.v);
    const total = order.reduce((n, o) => n + Math.exp(o.v - order[0].v), 0);
    return { index: order[0].i, score: 1 / total, choices: order.slice(0, 3).map((o) => o.i) };
  });
}

self.onmessage = ({ data: { id, subjects, omit } }) => {
  queue = queue
    .then(async () => {
      await setup('canvas', 'logo/');
      const response = [];
      for (const [i, subject] of subjects.entries()) {
        postMessage({ drawing: i + 1, total: subjects.length });
        const [shape, ink, count, size] = await decode(subject.text, omit);
        // A named subject is also a useful independent model prompt. Retry only if
        // the more complex instruction caused DAWG to lose the requested shape.
        let chosen = shape;
        if (subject.name && assets.fields.values[0][shape.index] !== subject.name) {
          const [candidate] = await decode('draw a ' + subject.name, omit);
          if (assets.fields.values[0][candidate.index] === subject.name) chosen = candidate;
        }
        response.push({
          shape: chosen.index,
          ink: ink.index,
          count: count.index + 1,
          size: size.index,
          score: chosen.score,
          choices: chosen.choices,
        });
      }
      postMessage({ id, response });
    })
    .catch((e) => postMessage({ id, error: e.message }));
};
