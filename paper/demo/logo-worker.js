'use strict';
importScripts('model.js?weights1', 'logo/cpu.js?prompt1');

function decode(logits, omit) {
  return assets.fields.ids.map((ids, field) => {
    const order = ids
      .map((token, i) => ({ i, v: logits[token] }))
      .filter((o) => field !== 0 || !omit.includes(o.i));
    if (
      !order.length ||
      order.some((o) => !Number.isFinite(o.v)) ||
      (field === 0 && order.every((o) => o.v === order[0].v))
    )
      throw Error('Could not read the drawing instructions.');
    order.sort((a, b) => b.v - a.v);
    const total = order.reduce((n, o) => n + Math.exp(o.v - order[0].v), 0);
    return { index: order[0].i, score: 1 / total, choices: order.slice(0, 3).map((o) => o.i) };
  });
}

async function cpu() {
  model?.destroy();
  model = null;
  model = await createLogoCPU(assets);
  postMessage({ backend: 'WASM', memory: model.bytes });
}

async function setupLogo() {
  if (!assets) assets = await load('logo/', true);
  if (model) return;
  if (navigator.gpu && !new URLSearchParams(location.search).has('cpu')) {
    try {
      model = await createWebGPUEngine(assets.tuned, assets.meta);
    } catch (_) {
      // A browser can expose WebGPU but still refuse this adapter or model.
    }
  }
  if (model) postMessage({ backend: 'WebGPU' });
  else await cpu();
}

async function draw(subjects, omit) {
  const { fields, tok } = assets;
  const prompts = new Map();
  function add(text) {
    if (!prompts.has(text)) {
      const ids = tok.encode(fields.prefix + text + fields.suffix);
      if (ids.length > 75) throw Error('Try a shorter description for each part of the drawing.');
      prompts.set(text, ids);
    }
  }
  const alternate = (s) => 'draw a ' + s.name;
  for (const subject of subjects) add(subject.text);
  const decoded = new Map();

  async function predict() {
    if (model.predict) {
      // Batch the short name checks with the full instructions. All subjects
      // share one walk through the generator, even when a retry is needed.
      for (const s of subjects) if (s.name) add(alternate(s));
      const outputs = model.predict([...prompts.values()]);
      [...prompts.keys()].forEach((text, i) => decoded.set(text, decode(outputs[i], omit)));
    } else {
      for (const [i, s] of subjects.entries()) {
        postMessage({ drawing: i + 1, total: subjects.length });
        await model.prefill(prompts.get(s.text));
        const result = decode(model.logits(), omit);
        decoded.set(s.text, result);
        if (s.name && fields.values[0][result[0].index] !== s.name) {
          add(alternate(s));
          await model.prefill(prompts.get(alternate(s)));
          decoded.set(alternate(s), decode(model.logits(), omit));
        }
      }
    }
  }
  try {
    await predict();
  } catch (error) {
    if (model.predict) throw error;
    // The device can also be lost on the first dispatch. Retry on CPU
    // without downloading the weights again.
    await cpu();
    await predict();
  }
  return subjects.map((s) => {
    const [shape, ink, count, size] = decoded.get(s.text);
    const check = s.name && fields.values[0][shape.index] !== s.name && decoded.get(alternate(s))?.[0];
    const chosen = check && fields.values[0][check.index] === s.name ? check : shape;
    return {
      shape: chosen.index,
      ink: ink.index,
      count: count.index + 1,
      size: size.index,
      score: chosen.score,
      choices: chosen.choices,
    };
  });
}

self.onmessage = ({ data: { id, subjects, omit } }) => {
  queue = queue
    .then(async () => {
      await setupLogo();
      postMessage({ id, response: await draw(subjects, omit) });
    })
    .catch((e) => postMessage({ id, error: e.message }));
};
