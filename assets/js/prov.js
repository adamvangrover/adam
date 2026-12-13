/* ADAM OS W3C PROV-O Trace Emitter (PR-1 Contract)
 * Emits JSON-LD (prov:Activity / prov:Entity / prov:Agent) with SHA-256 digests over canonical JSON.
 * SHA-256 uses a bundled pure-JS implementation so hashes are identical in browsers (incl. file://) and Node.
 * UMD: window.AdamProv in browsers, module.exports in Node.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.AdamProv = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var VERSION = "adam.prov.v1";
  var CONTEXT = {
    prov: "http://www.w3.org/ns/prov#",
    xsd: "http://www.w3.org/2001/XMLSchema#",
    adam: "https://adamvangrover.github.io/adam/ns#",
    "prov:value": { "@id": "http://www.w3.org/ns/prov#value", "@type": "@json" }
  };
  var EPISTEMIC_TAGS = ["LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE"];

  function canonicalize(value) {
    if (value === null || typeof value !== "object") {
      if (typeof value === "number" && !isFinite(value)) return JSON.stringify(String(value));
      return JSON.stringify(value === undefined ? null : value);
    }
    if (Array.isArray(value)) {
      return "[" + value.map(canonicalize).join(",") + "]";
    }
    var keys = Object.keys(value).filter(function (k) { return value[k] !== undefined; }).sort();
    return "{" + keys.map(function (k) { return JSON.stringify(k) + ":" + canonicalize(value[k]); }).join(",") + "}";
  }

  function utf8Bytes(str) {
    if (typeof TextEncoder !== "undefined") return new TextEncoder().encode(str);
    var out = [];
    for (var i = 0; i < str.length; i++) {
      var c = str.charCodeAt(i);
      if (c < 0x80) out.push(c);
      else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 63));
      else if (c >= 0xd800 && c < 0xdc00 && i + 1 < str.length) {
        var c2 = str.charCodeAt(++i);
        var cp = 0x10000 + ((c & 0x3ff) << 10) + (c2 & 0x3ff);
        out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 63), 0x80 | ((cp >> 6) & 63), 0x80 | (cp & 63));
      } else out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
    }
    return new Uint8Array(out);
  }

  var K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
  ];

  function sha256Hex(input) {
    var bytes = typeof input === "string" ? utf8Bytes(input) : input;
    var len = bytes.length;
    var bitLenHi = Math.floor(len / 0x20000000);
    var bitLenLo = (len << 3) >>> 0;
    var padded = new Uint8Array(((len + 9 + 63) >> 6) << 6);
    padded.set(bytes);
    padded[len] = 0x80;
    var pl = padded.length;
    padded[pl - 8] = (bitLenHi >>> 24) & 255; padded[pl - 7] = (bitLenHi >>> 16) & 255;
    padded[pl - 6] = (bitLenHi >>> 8) & 255; padded[pl - 5] = bitLenHi & 255;
    padded[pl - 4] = (bitLenLo >>> 24) & 255; padded[pl - 3] = (bitLenLo >>> 16) & 255;
    padded[pl - 2] = (bitLenLo >>> 8) & 255; padded[pl - 1] = bitLenLo & 255;

    var H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    var W = new Array(64);
    for (var off = 0; off < pl; off += 64) {
      for (var t = 0; t < 16; t++) {
        var j = off + t * 4;
        W[t] = ((padded[j] << 24) | (padded[j + 1] << 16) | (padded[j + 2] << 8) | padded[j + 3]) >>> 0;
      }
      for (t = 16; t < 64; t++) {
        var x = W[t - 15], y = W[t - 2];
        var s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3);
        var s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10);
        W[t] = (W[t - 16] + s0 + W[t - 7] + s1) >>> 0;
      }
      var a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
      for (t = 0; t < 64; t++) {
        var S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
        var ch = (e & f) ^ (~e & g);
        var t1 = (h + S1 + ch + K[t] + W[t]) >>> 0;
        var S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
        var maj = (a & b) ^ (a & c) ^ (b & c);
        var t2 = (S0 + maj) >>> 0;
        h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      H[0] = (H[0] + a) >>> 0; H[1] = (H[1] + b) >>> 0; H[2] = (H[2] + c) >>> 0; H[3] = (H[3] + d) >>> 0;
      H[4] = (H[4] + e) >>> 0; H[5] = (H[5] + f) >>> 0; H[6] = (H[6] + g) >>> 0; H[7] = (H[7] + h) >>> 0;
    }
    return H.map(function (v) { return ("00000000" + v.toString(16)).slice(-8); }).join("");
  }

  function digest(value) {
    return sha256Hex(canonicalize(value));
  }

  function slug(s) {
    return String(s || "unnamed").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  }

  /**
   * emitTrace({ activity, agent, inputs, outputs, epistemicTag, jsonLogicVersion, startedAt, endedAt })
   * Returns a PROV-O JSON-LD document. Timestamps default to a fixed epoch only when `deterministic` is set.
   */
  function emitTrace(opts) {
    opts = opts || {};
    var tag = opts.epistemicTag || "API_HYDRATE";
    if (EPISTEMIC_TAGS.indexOf(tag) === -1) throw new RangeError("AdamProv: unknown epistemicTag " + tag);
    var now = opts.deterministic ? "1970-01-01T00:00:00Z" : new Date().toISOString();
    var inputs = opts.inputs || {};
    var outputs = opts.outputs || {};
    var inputHash = digest(inputs);
    var outputHash = digest(outputs);
    var activityId = "adam:activity/" + slug(opts.activity) + "/" + outputHash.slice(0, 12);
    var agentId = "adam:agent/" + slug(opts.agent || "adam-os-browser");
    var inEntity = "adam:entity/input/" + inputHash.slice(0, 16);
    var outEntity = "adam:entity/output/" + outputHash.slice(0, 16);

    var doc = {
      "@context": CONTEXT,
      "@id": "adam:trace/" + digest({ a: activityId, i: inputHash, o: outputHash }).slice(0, 24),
      "adam:version": VERSION,
      "adam:jsonLogicVersion": opts.jsonLogicVersion || null,
      "adam:epistemicTag": tag,
      "@graph": [
        { "@id": agentId, "@type": "prov:SoftwareAgent", "prov:label": opts.agent || "adam-os-browser" },
        {
          "@id": activityId, "@type": "prov:Activity", "prov:label": opts.activity || "unnamed",
          "prov:startedAtTime": { "@value": opts.startedAt || now, "@type": "xsd:dateTime" },
          "prov:endedAtTime": { "@value": opts.endedAt || now, "@type": "xsd:dateTime" },
          "prov:wasAssociatedWith": { "@id": agentId },
          "prov:used": { "@id": inEntity }
        },
        { "@id": inEntity, "@type": "prov:Entity", "adam:sha256": inputHash, "prov:value": inputs },
        {
          "@id": outEntity, "@type": "prov:Entity", "adam:sha256": outputHash, "prov:value": outputs,
          "prov:wasGeneratedBy": { "@id": activityId },
          "prov:wasDerivedFrom": { "@id": inEntity },
          "prov:wasAttributedTo": { "@id": agentId }
        }
      ]
    };
    doc["adam:traceSha256"] = digest(doc);
    return doc;
  }

  function verifyTrace(doc) {
    if (!doc || typeof doc !== "object") return false;
    var copy = JSON.parse(JSON.stringify(doc));
    var claimed = copy["adam:traceSha256"];
    delete copy["adam:traceSha256"];
    return typeof claimed === "string" && claimed === digest(copy);
  }

  return {
    VERSION: VERSION,
    CONTEXT: CONTEXT,
    EPISTEMIC_TAGS: EPISTEMIC_TAGS,
    canonicalize: canonicalize,
    sha256Hex: sha256Hex,
    digest: digest,
    emitTrace: emitTrace,
    verifyTrace: verifyTrace
  };
});
