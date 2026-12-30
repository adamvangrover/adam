/**
 * Universal Cross-OS Offline Shard Loader (OPFS + IndexedDB + File System Access API
 * + standard <input type=file> / Drag-and-Drop graceful fallback).
 * Supports gzip-compressed .json.gz shards and .delta.json bitemporal patch packs.
 */

export async function decodeShardFile(file) {
  const name = file.name || 'shard.json';
  const buf = await file.arrayBuffer();
  let text = '';

  if (name.endsWith('.gz')) {
    if (typeof DecompressionStream !== 'undefined') {
      const ds = new DecompressionStream('gzip');
      const stream = new Blob([buf]).stream().pipeThrough(ds);
      text = await new Response(stream).text();
    } else {
      throw new Error('Browser does not support DecompressionStream("gzip"). Load an uncompressed .json or .delta.json file.');
    }
  } else {
    text = new TextDecoder().decode(buf);
  }
  return JSON.parse(text);
}

/**
 * Cache a shard JSON string in OPFS when available, falling back silently to IndexedDB.
 */
export async function cacheShardOffline(shardId, jsonObj) {
  const serialized = JSON.stringify(jsonObj);
  try {
    if (typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle('afos_shards', { create: true });
      const fh = await dir.getFileHandle(`${shardId}.json`, { create: true });
      const writable = await fh.createWritable();
      await writable.write(serialized);
      await writable.close();
      return { backend: 'OPFS', bytes: serialized.length };
    }
  } catch {
    // Fall through to IndexedDB
  }

  if (typeof indexedDB !== 'undefined') {
    return new Promise((resolve) => {
      try {
        const req = indexedDB.open('afos_workstation_shards_v1', 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains('shards')) db.createObjectStore('shards');
        };
        req.onsuccess = () => {
          const db = req.result;
          const tx = db.transaction('shards', 'readwrite');
          tx.objectStore('shards').put(serialized, shardId);
          tx.oncomplete = () => resolve({ backend: 'IndexedDB', bytes: serialized.length });
          tx.onerror = () => resolve({ backend: 'memory_only', bytes: serialized.length });
        };
        req.onerror = () => resolve({ backend: 'memory_only', bytes: serialized.length });
      } catch {
        resolve({ backend: 'memory_only', bytes: serialized.length });
      }
    });
  }
  return { backend: 'memory_only', bytes: serialized.length };
}

/**
 * Mount a loaded shard or delta patch into the live AFOS_STATE bus.
 */
export async function mountShardPayload(bus, payload, filename = 'uploaded') {
  if (payload && payload.patch_id && payload.target_shard === 'shard_corporates_credit') {
    bus.applyDeltaToCorporates(payload);
    const cacheInfo = await cacheShardOffline(payload.patch_id, payload);
    return { kind: 'delta', id: payload.patch_id, cache: cacheInfo };
  }
  const map = {
    shard_corporates_credit: 'corporates',
    shard_macro_portfolio: 'macro',
    shard_publishing_templates: 'publishing',
    shard_slm_evals: 'slm',
  };
  const slot = map[payload?.shard_id];
  if (!slot) {
    throw new Error(`Unrecognized shard or delta file (${filename}). Expected shard_id or patch_id.`);
  }
  bus.state.shards[slot] = payload;
  const cacheInfo = await cacheShardOffline(payload.shard_id, payload);
  bus.logAudit('INFO', 'SHARD_MOUNTED_OFFLINE', {
    shard_id: payload.shard_id,
    as_of_ts: payload.as_of_ts,
    records: payload.record_count,
    cache_backend: cacheInfo.backend,
  });
  bus.emit('shards', bus.state.shards);
  return { kind: 'shard', id: payload.shard_id, cache: cacheInfo };
}
