/* ADAM OS Shared Shell (Vanilla ES6, Zero External Dependencies, XSS-Safe DOM APIs)
 * Renders sticky top bar with inline //A: emblem, breadcrumbs, theme switcher,
 * and Cmd+K / Ctrl+K command palette reading ./site_map.json (or BASE + "site_map.json").
 */
(() => {
  "use strict";

  const BASE = (typeof window !== "undefined" && window.__ADAM_BASE__) || "/adam/";
  const THEME_KEY = "adam_ui_theme";
  let cachedItems = null;

  function normalizeBase(b) {
    if (!b || typeof b !== "string") return "/adam/";
    return b.endsWith("/") ? b : `${b}/`;
  }

  function resolvePath(rel) {
    const clean = String(rel || "").replace(/^\/+/, "");
    return `${normalizeBase(BASE)}${clean}`;
  }

  function applyTheme(theme) {
    const t = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", t);
    try {
      localStorage.setItem(THEME_KEY, t);
    } catch (_) {
      // ignore storage errors in restricted contexts
    }
    const btn = document.getElementById("adam-theme-toggle");
    if (btn) {
      btn.textContent = t === "dark" ? "Theme: Obsidian" : "Theme: Editorial";
      btn.setAttribute("aria-pressed", String(t === "light"));
    }
  }

  function getSavedTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {
      // ignore
    }
    return document.documentElement.getAttribute("data-theme") || "dark";
  }

  function buildEmblemSvg() {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 64 28");
    svg.setAttribute("width", "48");
    svg.setAttribute("height", "22");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "ADAM OS Emblem //A:");

    const rect = document.createElementNS(NS, "rect");
    rect.setAttribute("x", "1");
    rect.setAttribute("y", "1");
    rect.setAttribute("width", "62");
    rect.setAttribute("height", "26");
    rect.setAttribute("rx", "4");
    rect.setAttribute("fill", "#0B0E14");
    rect.setAttribute("stroke", "#C8A24A");
    rect.setAttribute("stroke-width", "1.5");

    const text = document.createElementNS(NS, "text");
    text.setAttribute("x", "32");
    text.setAttribute("y", "19");
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("font-family", "ui-monospace,SFMono-Regular,Menlo,monospace");
    text.setAttribute("font-size", "14");
    text.setAttribute("font-weight", "700");
    text.setAttribute("fill", "#C8A24A");
    text.textContent = "//A:";

    svg.appendChild(rect);
    svg.appendChild(text);
    return svg;
  }

  function buildBreadcrumbs() {
    const nav = document.createElement("nav");
    nav.className = "adam-breadcrumbs";
    nav.setAttribute("aria-label", "Breadcrumb");

    const baseNorm = normalizeBase(BASE);
    const pathname = window.location ? window.location.pathname : "";
    let rel = pathname.startsWith(baseNorm) ? pathname.slice(baseNorm.length) : pathname.replace(/^\/+/, "");
    const segments = rel.split("/").filter(Boolean);

    const homeLink = document.createElement("a");
    homeLink.href = resolvePath("");
    homeLink.textContent = "ADAM";
    nav.appendChild(homeLink);

    let acc = "";
    segments.forEach((seg, idx) => {
      const sep = document.createElement("span");
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "/";
      nav.appendChild(sep);

      acc += (acc ? "/" : "") + seg;
      if (idx === segments.length - 1) {
        const current = document.createElement("span");
        current.setAttribute("aria-current", "page");
        current.textContent = seg;
        nav.appendChild(current);
      } else {
        const a = document.createElement("a");
        a.href = resolvePath(`${acc}/`);
        a.textContent = seg;
        nav.appendChild(a);
      }
    });
    return nav;
  }

  async function loadSiteMap() {
    if (cachedItems) return cachedItems;
    const candidates = [resolvePath("site_map.json"), "./site_map.json"];
    for (const url of candidates) {
      try {
        const res = await fetch(url, { credentials: "same-origin" });
        if (res.ok) {
          const data = await res.json();
          cachedItems = Array.isArray(data.items) ? data.items : [];
          return cachedItems;
        }
      } catch (_) {
        // try next candidate
      }
    }
    cachedItems = [];
    return cachedItems;
  }

  function renderPaletteResults(listEl, items, query) {
    while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
    const q = (query || "").trim().toLowerCase();
    const matches = items.filter((it) => {
      if (!q) return true;
      const hay = `${it.title || ""} ${it.path || ""} ${it.category || ""} ${it.series || ""}`.toLowerCase();
      return hay.includes(q);
    }).slice(0, 20);

    if (!matches.length) {
      const li = document.createElement("li");
      li.className = "adam-cmdk-item";
      li.textContent = "No matching surfaces found.";
      listEl.appendChild(li);
      return;
    }

    matches.forEach((it) => {
      const li = document.createElement("li");
      li.className = "adam-cmdk-item";
      const a = document.createElement("a");
      a.href = resolvePath(it.path || "");
      const titleSpan = document.createElement("span");
      titleSpan.textContent = it.title || it.path || "Untitled";
      const metaSpan = document.createElement("span");
      metaSpan.className = "adam-mono";
      metaSpan.style.fontSize = "0.72rem";
      metaSpan.style.color = "var(--adam-text-muted)";
      metaSpan.textContent = `${it.series || it.category || ""} · ${it.path || ""}`;
      a.appendChild(titleSpan);
      a.appendChild(metaSpan);
      li.appendChild(a);
      listEl.appendChild(li);
    });
  }

  function mountShell() {
    applyTheme(getSavedTheme());

    const mount = document.getElementById("adam-shell-mount");
    const header = document.createElement("header");
    header.className = "adam-shell-bar";
    header.setAttribute("role", "banner");

    const inner = document.createElement("div");
    inner.className = "adam-shell-inner";

    const brand = document.createElement("a");
    brand.className = "adam-shell-brand";
    brand.href = resolvePath("");
    brand.appendChild(buildEmblemSvg());
    const brandText = document.createElement("span");
    brandText.textContent = "ADAM OS";
    brand.appendChild(brandText);
    inner.appendChild(brand);

    const nav = document.createElement("nav");
    nav.className = "adam-shell-nav";
    nav.setAttribute("aria-label", "Primary navigation");

    const links = [
      ["Launchpad", ""],
      ["Directory", "directory/"],
      ["Catalog", "catalog/"],
      ["Market Mayhem", "market-mayhem/"],
      ["Fortress & Hunt", "fortress-hunt/"],
    ];
    links.forEach(([label, rel]) => {
      const a = document.createElement("a");
      a.href = resolvePath(rel);
      a.textContent = label;
      nav.appendChild(a);
    });

    const cmdBtn = document.createElement("button");
    cmdBtn.type = "button";
    cmdBtn.id = "adam-cmdk-trigger";
    cmdBtn.className = "adam-btn adam-btn-primary";
    cmdBtn.textContent = "⌘K Search";
    nav.appendChild(cmdBtn);

    const themeBtn = document.createElement("button");
    themeBtn.type = "button";
    themeBtn.id = "adam-theme-toggle";
    themeBtn.className = "adam-btn";
    themeBtn.textContent = getSavedTheme() === "dark" ? "Theme: Obsidian" : "Theme: Editorial";
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
    });
    nav.appendChild(themeBtn);

    inner.appendChild(nav);
    header.appendChild(inner);
    header.appendChild(buildBreadcrumbs());

    if (mount) {
      mount.replaceWith(header);
    } else if (!document.querySelector(".adam-shell-bar")) {
      document.body.insertBefore(header, document.body.firstChild);
    }

    // Build Cmd+K Palette overlay
    const backdrop = document.createElement("div");
    backdrop.id = "adam-shell-cmdk";
    backdrop.className = "adam-cmdk-backdrop";
    backdrop.setAttribute("role", "dialog");
    backdrop.setAttribute("aria-modal", "true");
    backdrop.setAttribute("aria-label", "ADAM Command Palette");

    const dialog = document.createElement("div");
    dialog.className = "adam-cmdk-dialog";

    const input = document.createElement("input");
    input.type = "search";
    input.id = "adam-shell-cmdk-input";
    input.className = "adam-cmdk-input";
    input.placeholder = "Search ADAM surfaces (site_map.json)...";
    input.setAttribute("aria-label", "Search ADAM surfaces");

    const listEl = document.createElement("ul");
    listEl.className = "adam-cmdk-list";

    dialog.appendChild(input);
    dialog.appendChild(listEl);
    backdrop.appendChild(dialog);
    document.body.appendChild(backdrop);

    async function openPalette() {
      backdrop.classList.add("open");
      input.value = "";
      const items = await loadSiteMap();
      renderPaletteResults(listEl, items, "");
      input.focus();
    }

    function closePalette() {
      backdrop.classList.remove("open");
    }

    cmdBtn.addEventListener("click", openPalette);
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) closePalette();
    });
    input.addEventListener("input", async () => {
      const items = await loadSiteMap();
      renderPaletteResults(listEl, items, input.value);
    });
    document.addEventListener("keydown", (ev) => {
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        if (backdrop.classList.contains("open")) closePalette();
        else openPalette();
      } else if (ev.key === "Escape" && backdrop.classList.contains("open")) {
        closePalette();
      }
    });
  }

  window.AdamShell = {
    BASE: normalizeBase(BASE),
    resolvePath,
    applyTheme,
    loadSiteMap,
    mountShell,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountShell);
  } else {
    mountShell();
  }
})();
