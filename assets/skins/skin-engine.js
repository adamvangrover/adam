/* ADAM OS Shared Skin Engine (PR-1 Contract)
 * Resolution precedence: ?skin=<id> -> localStorage('adam.skin') -> <html data-skin> -> default ('obsidian-quant').
 * API: window.AdamSkins = { SKINS, DEFAULT_SKIN, get, set, cycle, mountSwitchers, onChange, init }
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    var api = factory();
    root.AdamSkins = api;
    if (typeof document !== "undefined") {
      if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", function () { api.init(); });
      } else {
        api.init();
      }
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var STORAGE_KEY = "adam.skin";
  var DEFAULT_SKIN = "obsidian-quant";
  var SKINS = [
    { id: "obsidian-quant", label: "Obsidian Quant", mode: "dark" },
    { id: "cyber-retro-95", label: "Cyber Retro 95", mode: "dark" },
    { id: "swiss-editorial", label: "Swiss Editorial", mode: "light" },
    { id: "phosphor-terminal", label: "Phosphor Terminal", mode: "dark" },
    { id: "spatial-glass", label: "Spatial Glass", mode: "dark" }
  ];

  var VALID_IDS = SKINS.map(function (s) { return s.id; });
  var listeners = [];
  var currentSkin = DEFAULT_SKIN;

  function isValid(skinId) {
    return typeof skinId === "string" && VALID_IDS.indexOf(skinId) !== -1;
  }

  function readQuerySkin() {
    try {
      if (typeof window === "undefined" || !window.location) return null;
      var params = new URLSearchParams(window.location.search);
      var q = params.get("skin");
      return isValid(q) ? q : null;
    } catch (_e) {
      return null;
    }
  }

  function readStoredSkin() {
    try {
      if (typeof localStorage === "undefined") return null;
      var s = localStorage.getItem(STORAGE_KEY);
      return isValid(s) ? s : null;
    } catch (_e) {
      return null;
    }
  }

  function readDomSkin() {
    try {
      if (typeof document === "undefined" || !document.documentElement) return null;
      var d = document.documentElement.getAttribute("data-skin");
      return isValid(d) ? d : null;
    } catch (_e) {
      return null;
    }
  }

  function resolveInitialSkin(fallback) {
    return (
      readQuerySkin() ||
      readStoredSkin() ||
      readDomSkin() ||
      (isValid(fallback) ? fallback : DEFAULT_SKIN)
    );
  }

  function syncSwitchers(skinId) {
    if (typeof document === "undefined") return;
    var selects = document.querySelectorAll("[data-skin-switcher] select.adam-skin-select");
    for (var i = 0; i < selects.length; i++) {
      if (selects[i].value !== skinId) {
        selects[i].value = skinId;
      }
    }
  }

  function set(skinId, opts) {
    opts = opts || {};
    var next = isValid(skinId) ? skinId : DEFAULT_SKIN;
    currentSkin = next;

    if (typeof document !== "undefined" && document.documentElement) {
      document.documentElement.setAttribute("data-skin", next);
      var meta = SKINS.find(function (s) { return s.id === next; });
      if (meta) {
        document.documentElement.classList.toggle("dark", meta.mode === "dark");
      }
    }

    if (opts.persist !== false) {
      try {
        if (typeof localStorage !== "undefined") {
          localStorage.setItem(STORAGE_KEY, next);
        }
      } catch (_e) {
        /* ignore storage quota / privacy mode */
      }
    }

    syncSwitchers(next);

    if (typeof window !== "undefined" && typeof CustomEvent === "function") {
      window.dispatchEvent(new CustomEvent("adam:skin-change", { detail: { skin: next } }));
    }
    for (var i = 0; i < listeners.length; i++) {
      try { listeners[i](next); } catch (_e) { /* listener isolation */ }
    }
    return next;
  }

  function get() {
    return currentSkin;
  }

  function cycle() {
    var idx = VALID_IDS.indexOf(currentSkin);
    var next = VALID_IDS[(idx + 1) % VALID_IDS.length];
    return set(next);
  }

  function onChange(cb) {
    if (typeof cb === "function") {
      listeners.push(cb);
    }
    return function unsubscribe() {
      var idx = listeners.indexOf(cb);
      if (idx !== -1) listeners.splice(idx, 1);
    };
  }

  function mountSwitchers(rootEl) {
    if (typeof document === "undefined") return 0;
    var scope = rootEl || document;
    var hosts = scope.querySelectorAll("[data-skin-switcher]");
    var mounted = 0;
    for (var i = 0; i < hosts.length; i++) {
      var host = hosts[i];
      if (host.getAttribute("data-skin-mounted") === "true") continue;
      host.classList.add("adam-skin-switcher");
      var label = document.createElement("label");
      var selectId = "adam-skin-select-" + i + "-" + Math.random().toString(36).slice(2, 6);
      label.setAttribute("for", selectId);
      label.textContent = "SKIN";
      label.style.opacity = "0.75";
      var select = document.createElement("select");
      select.id = selectId;
      select.className = "adam-skin-select";
      select.setAttribute("aria-label", "Select ADAM OS skin");
      for (var j = 0; j < SKINS.length; j++) {
        var opt = document.createElement("option");
        opt.value = SKINS[j].id;
        opt.textContent = SKINS[j].label;
        if (SKINS[j].id === currentSkin) opt.selected = true;
        select.appendChild(opt);
      }
      select.addEventListener("change", function (ev) {
        set(ev.target.value);
      });
      host.innerHTML = "";
      host.appendChild(label);
      host.appendChild(select);
      host.setAttribute("data-skin-mounted", "true");
      mounted++;
    }
    return mounted;
  }

  function init(opts) {
    opts = opts || {};
    var initial = resolveInitialSkin(opts.defaultSkin);
    set(initial, { persist: Boolean(readQuerySkin()) });
    mountSwitchers(opts.root);
    return initial;
  }

  return {
    STORAGE_KEY: STORAGE_KEY,
    DEFAULT_SKIN: DEFAULT_SKIN,
    SKINS: SKINS,
    isValid: isValid,
    resolveInitialSkin: resolveInitialSkin,
    get: get,
    set: set,
    cycle: cycle,
    onChange: onChange,
    mountSwitchers: mountSwitchers,
    init: init
  };
});
