/* ADAM OS Zero-Dependency Skin Engine
 * Reads ?skin= URL param -> localStorage -> default ('obsidian-quant').
 * Sets data-skin on <html>, exposes window.AdamSkins, renders into [data-skin-switcher].
 */
(function (global) {
  "use strict";

  var STORAGE_KEY = "adam_os_skin";
  var DEFAULT_SKIN = "obsidian-quant";

  var SKINS = [
    { id: "obsidian-quant", label: "Obsidian Quant", desc: "Dark slate institutional default" },
    { id: "cyber-retro-95", label: "Cyber Retro 95", desc: "Win95 bevels + neon CRT" },
    { id: "swiss-editorial", label: "Swiss Editorial", desc: "Warm paper + serif headlines" },
    { id: "phosphor-terminal", label: "Phosphor Terminal", desc: "CRT black + #33ff66 mono" },
    { id: "spatial-glass", label: "Spatial Glass", desc: "Midnight gradient + frosted blur" }
  ];

  var VALID_IDS = {};
  for (var i = 0; i < SKINS.length; i++) {
    VALID_IDS[SKINS[i].id] = true;
  }

  function resolveInitialSkin() {
    try {
      var params = new URLSearchParams(global.location.search);
      var fromUrl = params.get("skin");
      if (fromUrl && VALID_IDS[fromUrl]) {
        return fromUrl;
      }
    } catch (_) {
      /* ignore URL parsing issues */
    }
    try {
      var fromStorage = global.localStorage.getItem(STORAGE_KEY);
      if (fromStorage && VALID_IDS[fromStorage]) {
        return fromStorage;
      }
    } catch (_) {
      /* ignore storage restrictions */
    }
    return DEFAULT_SKIN;
  }

  function syncSelects(skin) {
    if (!global.document) return;
    var selects = global.document.querySelectorAll("select[data-adam-skin-select]");
    for (var i = 0; i < selects.length; i++) {
      if (selects[i].value !== skin) {
        selects[i].value = skin;
      }
    }
  }

  function applySkin(name, persist) {
    var skin = VALID_IDS[name] ? name : DEFAULT_SKIN;
    if (global.document && global.document.documentElement) {
      global.document.documentElement.setAttribute("data-skin", skin);
    }
    if (persist !== false) {
      try {
        global.localStorage.setItem(STORAGE_KEY, skin);
      } catch (_) {
        /* ignore */
      }
    }
    syncSelects(skin);
    if (typeof global.dispatchEvent === "function" && typeof global.CustomEvent === "function") {
      global.dispatchEvent(new global.CustomEvent("adam:skin-change", { detail: { skin: skin } }));
    }
    return skin;
  }

  function getSkin() {
    if (global.document && global.document.documentElement) {
      var attr = global.document.documentElement.getAttribute("data-skin");
      if (attr && VALID_IDS[attr]) return attr;
    }
    return resolveInitialSkin();
  }

  function mountSwitchers(root) {
    if (!global.document) return;
    var scope = root || global.document;
    var mounts = scope.querySelectorAll("[data-skin-switcher]");
    var current = getSkin();

    for (var i = 0; i < mounts.length; i++) {
      var el = mounts[i];
      if (el.querySelector("select[data-adam-skin-select]")) {
        el.querySelector("select[data-adam-skin-select]").value = current;
        continue;
      }
      var select = global.document.createElement("select");
      select.className = "adam-skin-select";
      select.setAttribute("data-adam-skin-select", "true");
      select.setAttribute("aria-label", "Select ADAM OS visual skin");
      for (var j = 0; j < SKINS.length; j++) {
        var opt = global.document.createElement("option");
        opt.value = SKINS[j].id;
        opt.textContent = SKINS[j].label;
        if (SKINS[j].id === current) opt.selected = true;
        select.appendChild(opt);
      }
      select.addEventListener("change", function (ev) {
        applySkin(ev.target.value, true);
      });
      el.appendChild(select);
    }
  }

  function subscribe(listener) {
    var handler = function (ev) {
      listener(ev.detail.skin);
    };
    global.addEventListener("adam:skin-change", handler);
    return function () {
      global.removeEventListener("adam:skin-change", handler);
    };
  }

  var initial = resolveInitialSkin();
  applySkin(initial, false);

  if (global.document) {
    if (global.document.readyState === "loading") {
      global.document.addEventListener("DOMContentLoaded", function () {
        mountSwitchers(global.document);
      });
    } else {
      mountSwitchers(global.document);
    }
  }

  global.AdamSkins = {
    SKINS: SKINS,
    DEFAULT_SKIN: DEFAULT_SKIN,
    get: getSkin,
    set: function (name) {
      return applySkin(name, true);
    },
    mount: mountSwitchers,
    subscribe: subscribe
  };
})(typeof window !== "undefined" ? window : globalThis);
