'use strict';
// Shared by the drawing workers and the text completion page. Only verified
// weights go on disk. Prompts, generated text and drawings stay in memory.
const DAWGWeights = (() => {
  const name = 'dawg-demo-weights-v1';
  // Read and write in bounded chunks so phones don't have to serialize an
  // entire model at once. Each file replacement is one atomic transaction.
  const chunk = 8 * 1024 * 1024;
  const hex = async (data) =>
    Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (x) =>
      x.toString(16).padStart(2, '0'),
    ).join('');

  function openCache() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open(name, 1);
      const timer = setTimeout(() => {
        expired = true;
        resolve(null);
      }, 4000);
      let expired = false;
      request.onupgradeneeded = () => request.result.createObjectStore('weights');
      request.onerror = () => {
        clearTimeout(timer);
        reject(request.error);
      };
      request.onsuccess = () => {
        clearTimeout(timer);
        const db = request.result;
        db.onversionchange = () => db.close();
        if (expired) db.close();
        else resolve(db);
      };
    });
  }

  function transfer(db, file, write) {
    if (!db) return false;
    return new Promise((resolve) => {
      const tx = db.transaction('weights', write ? 'readwrite' : 'readonly');
      const store = tx.objectStore('weights');
      let offset = 0;
      tx.onabort = () => resolve(false);
      tx.oncomplete = () => resolve(offset === file.bytes);
      // Remove old chunks if a new revision is smaller. A failed write
      // rolls the delete back, so a quota error cannot leave a partial file.
      if (write) store.delete(IDBKeyRange.bound(file.key, file.key + '\uffff'));
      function next() {
        if (offset >= file.bytes) return;
        const key = file.key + offset;
        const end = Math.min(offset + chunk, file.bytes);
        const request = write
          ? store.put({ sha256: file.sha256, bytes: file.data.slice(offset, end) }, key)
          : store.get(key);
        request.onsuccess = () => {
          if (!write) {
            const part = request.result;
            if (
              part?.sha256 !== file.sha256 ||
              !(part.bytes instanceof Uint8Array) ||
              part.bytes.length !== end - offset
            )
              return;
            file.data.set(part.bytes, offset);
          }
          offset = end;
          next();
        };
      }
      next();
    }).catch(() => false);
  }

  async function download(file, progress, signal) {
    const response = await fetch(file.url, { signal, credentials: 'omit', referrerPolicy: 'no-referrer' });
    if (!response.ok) throw Error('Could not download the weights. Please try again.');
    const reader = response.body.getReader();
    let offset = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.length > file.bytes) {
        await reader.cancel();
        throw Error('Unexpected weight data. Please reload.');
      }
      file.data.set(value, offset);
      offset += value.length;
      progress(value.length);
    }
    if (offset !== file.bytes || (await hex(file.data)) !== file.sha256)
      throw Error('The weights failed verification. Please try again.');
  }

  async function load(specs, notify, signal) {
    notify({ cache: 'checking' });
    async function read() {
      let cache;
      try {
        cache = await openCache();
      } catch {
        // Some browsers deny persistent storage, including in private tabs.
      }
      try {
        const files = specs.map((spec) => ({
          ...spec,
          key: new URL('./.weights/' + spec.slot + '/', location.href).href,
          data: new Uint8Array(spec.bytes),
        }));
        const missing = [];
        for (const file of files) {
          if (signal?.aborted) throw signal.reason;
          if (!(await transfer(cache, file, false)) || (await hex(file.data)) !== file.sha256)
            missing.push(file);
        }
        const total = missing.reduce((n, f) => n + f.bytes, 0);
        if (!total) {
          notify({ cache: 'restored' });
        } else {
          let loaded = 0,
            last = -1;
          function progress(n) {
            loaded += n;
            const download = Math.floor((100 * loaded) / total);
            if (last !== download)
              notify({
                download,
                loaded,
                total,
                patchOnly: missing[0].slot !== 'base' && missing[0].slot !== 'tiny',
              });
            last = download;
          }
          progress(0);
          let saved = true;
          for (const file of missing) {
            await download(file, progress, signal);
            if (!(await transfer(cache, file, true))) saved = false;
          }
          notify({ cache: saved ? 'saved' : 'temporary' });
        }
        return files.map((f) => f.data.buffer);
      } finally {
        cache?.close();
      }
    }
    // Concurrent tabs should check again after the first tab fills the cache.
    let entered = false;
    try {
      if (navigator.locks)
        return await navigator.locks.request(name, signal ? { signal } : {}, () => {
          entered = true;
          return read();
        });
    } catch (err) {
      if (entered || signal?.aborted) throw err;
    }
    return read();
  }
  return { hex, load };
})();
