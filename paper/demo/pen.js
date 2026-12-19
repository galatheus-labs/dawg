'use strict';
// Reuse the verified DAWG loader and browser backend. The only outputs are the coordinate and pen symbols.
importScripts('model.js?procedures');
async function plot(text, offset = 0) {
  const { tok, fields } = assets;
  const prompt = tok.encode(
    fields.prefix +
      text
        .trim()
        .toLowerCase()
        .replace(/[.!?]+$/, '') +
      fields.suffix,
  );
  if (prompt.length + fields.limit > 256) throw Error('Try a shorter sketch prompt.');
  await model.prefill(prompt);
  const sequence = [];
  for (let step = 0; step < fields.limit; step++) {
    const scores = model.logits();
    let best = 0;
    for (let i = 0; i < fields.ids.length; i++) {
      const s = scores[fields.ids[i]];
      if (!Number.isFinite(s)) throw Error('Model returned an invalid token score.');
      if (s > scores[fields.ids[best]]) best = i;
    }
    const command = fields.tokens[best];
    sequence.push(command);
    if (sequence.length % 12 === 0) postMessage({ writing: offset + sequence.length });
    if (command === 'stop') break;
    if (step + 1 < fields.limit) await model.step(fields.ids[best], prompt.length + step);
  }
  return sequence;
}
self.onmessage = ({ data: { id, text } }) => {
  queue = queue
    .then(async () => {
      await setup('canvas','turtle/');
      // Only the single-object checkpoint needs help with layout. The split
      // never examines a subject name or selects coordinates.
      const parts = assets.fields.compose ? text.trim().split(/\s+(?:and|next to|beside)\s+/i) : [text];
      if (parts.length > 2) throw Error('Try just two subjects, such as a cat and a dog.');
      const response = await plot(parts[0]);
      if (parts.length === 2) {
        if (response.at(-1) !== 'stop' || response.includes('next'))
          throw Error('Try a shorter first description.');
        response.pop();
        response.push('next');
        const last = await plot(parts[1], response.length);
        if (last.includes('next')) throw Error('Try a shorter second description.');
        response.push(...last);
      }
      postMessage({ id, response, calls: parts.length });
    })
    .catch((e) => postMessage({ id, error: e.message }));
};
