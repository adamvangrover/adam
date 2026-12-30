/* ADAM OS Unified Institutional Shell (Vanilla ES6, Zero External Dependencies, XSS-Safe DOM APIs)
 * Renders the single canonical top navigation spine (including Coverage 60, Fortress & Hunt,
 * Market Mayhem, ADAM Daily, Workstation, Showcase, Field Guide & FAQ, Directory, and Catalog),
 * breadcrumbs, theme switcher, Offline-to-Live Handoff trigger, automatic Historical/Experimental
 * provenance banners (from api/surface_classification.json), and universal Cmd+K search across
 * both site_map.json surfaces AND all 60 live coverage tickers.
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
    try { localStorage.setItem(THEME_KEY, t); } catch (_) {}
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
    } catch (_) {}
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
    const rel = pathname.startsWith(baseNorm) ? pathname.slice(baseNorm.length) : pathname.replace(/^\/+/, "");
    const segments = rel.split("/").filter(Boolean);

    const homeLink = document.createElement("a");
    homeLink.href = resolvePath("");
    homeLink.textContent = "ADAM v30.2";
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

  async function loadSearchItems() {
    if (cachedItems) return cachedItems;
    const out = [];
    const seen = new Set();
    const push = (item) => {
      if (!item || !item.path || seen.has(item.path)) return;
      seen.add(item.path);
      out.push(item);
    };
    const [smRes, rtRes] = await Promise.all([
      fetch(resolvePath("site_map.json"), { credentials: "same-origin" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch(resolvePath("api/ratings_targets.json"), { credentials: "same-origin" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    if (rtRes && Array.isArray(rtRes.issuers)) {
      rtRes.issuers.forEach((iss) => {
        push({
          title: `${iss.ticker} — ${iss.entity_name} (${iss.shadow_rating} · TP $${iss.target_price})`,
          path: iss.report_path || `coverage/reports/${iss.ticker}_report.html`,
          category: `ISSUER · ${iss.credit_bucket} · ${iss.sector}`,
        });
      });
    }
    if (smRes && Array.isArray(smRes.items)) {
      smRes.items.forEach(push);
    }
    cachedItems = out;
    return cachedItems;
  }

  function renderPaletteResults(listEl, items, query) {
    while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
    const q = (query || "").trim().toLowerCase();
    const matches = items.filter((it) => {
      if (!q) return true;
      const hay = `${it.title || ""} ${it.path || ""} ${it.category || ""} ${it.series || ""}`.toLowerCase();
      return hay.includes(q);
    }).slice(0, 24);

    if (!matches.length) {
      const li = document.createElement("li");
      li.className = "adam-cmdk-item";
      li.textContent = "No matching surfaces or issuers found.";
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

  function openHandoff() {
    if (window.AdamHandoff && typeof window.AdamHandoff.open === "function") {
      window.AdamHandoff.open();
      return;
    }
    const sc = document.createElement("script");
    sc.src = resolvePath("shared/ui/adam_handoff.js");
    sc.onload = () => { if (window.AdamHandoff) window.AdamHandoff.open(); };
    document.head.appendChild(sc);
  }

  async function maybeMountProvenanceBanner(headerEl) {
    try {
      const baseNorm = normalizeBase(BASE);
      const pathname = window.location ? window.location.pathname : "";
      const rel = pathname.startsWith(baseNorm) ? pathname.slice(baseNorm.length) : pathname.replace(/^\/+/, "");
      if (!rel || rel === "index.html") return;
      const res = await fetch(resolvePath("api/surface_classification.json"), { credentials: "same-origin" });
      if (!res.ok) return;
      const data = await res.json();
      const hit = data && data.banner_lookup && (data.banner_lookup[rel] || data.banner_lookup[`showcase/${rel}`]);
      if (!hit) return;

      const bar = document.createElement("div");
      bar.setAttribute("role", "status");
      bar.style.cssText = "background:rgba(245,158,11,.13);border-bottom:1px solid rgba(245,158,11,.45);color:#fde68a;padding:6px 16px;font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between";
      const msg = document.createElement("span");
      const badge = hit.tier === "EXPERIMENTAL_LAB_HISTORICAL" ? "EXPERIMENTAL PROTOTYPE ARCHIVE" : "HISTORICAL ARCHIVE";
      msg.textContent = `${badge} · Re-classified Era: ${hit.era} (${hit.date}) — Preserved for provenance & learning.`;
      bar.appendChild(msg);
      if (hit.successor && hit.successor.url) {
        const a = document.createElement("a");
        a.href = hit.successor.url;
        a.textContent = `Open Live v30.2: ${hit.successor.label} →`;
        a.style.cssText = "color:#38bdf8;font-weight:700;text-decoration:underline;white-space:nowrap";
        bar.appendChild(a);
      }
      headerEl.insertAdjacentElement("afterend", bar);
    } catch (_) {}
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
      ["Coverage (60)", "coverage/index.html"],
      ["Fortress & Hunt", "fortress-hunt/"],
      ["Market Mayhem", "market-mayhem/"],
      ["ADAM Daily", "daily/"],
      ["Workstation", "workstation/index.html"],
      ["Showcase", "showcase/"],
      ["Guide & FAQ", "guide/"],
      ["Directory", "directory/"],
      ["Catalog", "catalog/"],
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
    cmdBtn.textContent = "⌘K";
    nav.appendChild(cmdBtn);

    const handoffBtn = document.createElement("button");
    handoffBtn.type = "button";
    handoffBtn.id = "adam-handoff-trigger";
    handoffBtn.className = "adam-btn";
    handoffBtn.textContent = "Handoff ↗";
    handoffBtn.title = "Open Offline Sandbox → Live Prompt / Gateway / MCP Handoff";
    handoffBtn.addEventListener("click", openHandoff);
    nav.appendChild(handoffBtn);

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

    maybeMountProvenanceBanner(header);

    // Build Cmd+K Palette overlay (searches surfaces + all 60 live issuers)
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
    input.placeholder = "Search 60 issuers (AAPL, CHTR, CYH...) or any ADAM surface...";
    input.setAttribute("aria-label", "Search ADAM surfaces and issuers");

    const listEl = document.createElement("ul");
    listEl.className = "adam-cmdk-list";

    dialog.appendChild(input);
    dialog.appendChild(listEl);
    backdrop.appendChild(dialog);
    document.body.appendChild(backdrop);

    async function openPalette() {
      backdrop.classList.add("open");
      input.value = "";
      const items = await loadSearchItems();
      renderPaletteResults(listEl, items, "");
      input.focus();
    }

    function closePalette() {
      backdrop.classList.remove("open");
    }

    cmdBtn.addEventListener("click", openPalette);
    backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closePalette(); });
    input.addEventListener("input", async () => {
      const items = await loadSearchItems();
      renderPaletteResults(listEl, items, input.value);
    });
    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        if (document.getElementById("overlay-cmdk")) return;
        e.preventDefault();
        openPalette();
      } else if (e.key === "Escape" && backdrop.classList.contains("open")) {
        closePalette();
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountShell);
  } else {
    mountShell();
  }
})();
