/* AFOS Institutional Shell — Dual-Env Base Path Auto-Detect, 6-Skin Switcher,
 * Cmd+K Global Palette, Slide-Over Artifact Inspector, and Zero-Backend Feedback Loop.
 * Pure ES6, Zero External Dependencies, Zero innerHTML (XSS-safe DOM APIs).
 */
(() => {
  "use strict";

  const THEME_KEY = "afos_theme_skin_v1";
  const FEEDBACK_KEY = "afos_feedback_queue_v1";
  const THEMES = [
    { id: "obsidian", label: "Obsidian Terminal" },
    { id: "swiss-luxury", label: "Swiss Luxury" },
    { id: "broadsheet", label: "Broadsheet" },
    { id: "war-room", label: "War Room" },
    { id: "blueprint", label: "Blueprint" },
    { id: "monochrome", label: "Monochrome Audit" },
  ];

  const CANONICAL_NAV = [
    { label: "Launchpad", path: "index.html" },
    { label: "Coverage (122)", path: "coverage/index.html" },
    { label: "Sectors", path: "sectors/" },
    { label: "Data Centers", path: "datacenter/" },
    { label: "Portfolio", path: "portfolio/" },
    { label: "Fortress & Hunt", path: "fortress-hunt/" },
    { label: "Market Mayhem", path: "market-mayhem/" },
    { label: "ADAM Daily", path: "daily/" },
    { label: "Benchmarks", path: "benchmarks.html" },
    { label: "Publications", path: "publications.html" },
    { label: "Workstation", path: "workstation/index.html" },
    { label: "Guide & FAQ", path: "guide/" },
    { label: "Directory", path: "directory/" },
    { label: "Catalog", path: "catalog/" },
  ];

  function detectBasePath() {
    const p = (window.location && window.location.pathname) || "/";
    if (p === "/adam" || p.startsWith("/adam/")) return "/adam/";
    return "/";
  }

  const SITE_BASE = detectBasePath();

  function url(rel) {
    const clean = String(rel || "").replace(/^\/+/, "");
    return SITE_BASE + clean;
  }

  function el(tag, attrs = {}, text = null) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === "class") node.className = v;
      else node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function getSavedTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (THEMES.some((t) => t.id === saved)) return saved;
    } catch (_) {}
    return document.documentElement.getAttribute("data-theme") || "obsidian";
  }

  function setTheme(themeId) {
    const valid = THEMES.some((t) => t.id === themeId) ? themeId : "obsidian";
    document.documentElement.setAttribute("data-theme", valid);
    try { localStorage.setItem(THEME_KEY, valid); } catch (_) {}
    const sel = document.getElementById("afos-theme-select");
    if (sel) sel.value = valid;
  }

  function loadFeedbackQueue() {
    try {
      const parsed = JSON.parse(localStorage.getItem(FEEDBACK_KEY) || "[]");
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function saveFeedbackQueue(list) {
    try { localStorage.setItem(FEEDBACK_KEY, JSON.stringify(list)); } catch (_) {}
    updateFeedbackBadge();
  }

  function exportFeedbackJsonl() {
    const list = loadFeedbackQueue();
    const lines = list.map((item) => JSON.stringify(item)).join("\n") + (list.length ? "\n" : "");
    const d = new Date().toISOString().slice(0, 10).replace(/-/g, "");
    const blob = new Blob([lines], { type: "application/x-ndjson" });
    const dl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = dl;
    a.download = `adam-feedback-${d}.jsonl`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(dl), 1200);
  }

  let cachedSearchIndex = null;
  let cachedGitSha = "main";

  async function loadSearchData() {
    if (cachedSearchIndex) return cachedSearchIndex;
    const [siteMap, pubs, prompts, rtRes, secRes] = await Promise.all([
      fetch(url("data/site_map.json")).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch(url("data/publications.json")).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch(url("data/prompts_index.json")).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch(url("api/ratings_targets.json")).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch(url("api/sector_analytics.json")).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    if (siteMap && siteMap.git_sha) cachedGitSha = siteMap.git_sha;
    const rows = [];
    for (const iss of (rtRes?.issuers || [])) {
      rows.push({
        kind: `ISSUER · ${iss.credit_bucket}`,
        title: `${iss.ticker} — ${iss.entity_name} (${iss.shadow_rating} · TP $${iss.target_price})`,
        subtitle: `${iss.sector}${iss.is_data_center_ai ? " · Data Center / AI" : ""}`,
        href: url(iss.report_path || `coverage/reports/${iss.ticker}_report.html`),
      });
    }
    for (const s of (secRes?.sectors || [])) {
      rows.push({
        kind: "GICS SECTOR",
        title: `${s.sector} (${s.issuer_count} issuers)`,
        subtitle: `$${Math.round(s.total_mkt_cap_usd_b)}B · ${s.cyclicality_profile || ""}`,
        href: url(`sectors/#sec-${String(s.short_code || "").toLowerCase()}`),
      });
    }
    for (const r of (siteMap?.routes || siteMap?.items || [])) {
      rows.push({
        kind: r.category || "SURFACE",
        title: r.title || r.path,
        subtitle: r.path,
        href: url(r.path),
      });
    }
    for (const p of (pubs?.publications || [])) {
      rows.push({
        kind: p.brand || "PUBLICATION",
        title: p.title,
        subtitle: `${p.date} · ${p.verdict} · publications/${p.slug}.html`,
        href: url(`publications/${p.slug}.html`),
      });
    }
    for (const pr of (prompts?.prompts || [])) {
      rows.push({
        kind: "PROMPT",
        title: `${pr.id}: ${pr.title}`,
        subtitle: `${pr.group || ""} · primary=${pr.primary || ""}`,
        href: url(`workflows.html#prompt-${encodeURIComponent(pr.id)}`),
      });
    }
    cachedSearchIndex = rows;
    return rows;
  }

  // ---- Shared Overlays: Backdrop, Inspector Drawer, Feedback Drawer, Cmd+K ----
  let backdrop, inspectorDrawer, inspectorBody, inspectorTitle;
  let feedbackDrawer, feedbackQueueList, fbArtifactInput, fbCategorySelect, fbNoteInput;
  let cmdkModal, cmdkInput, cmdkResults;

  function closeAllOverlays() {
    [backdrop, inspectorDrawer, feedbackDrawer, cmdkModal].forEach((n) => n && n.classList.remove("open"));
  }

  function updateFeedbackBadge() {
    const b = document.getElementById("afos-fb-count");
    if (b) b.textContent = String(loadFeedbackQueue().length);
  }

  function renderFeedbackQueue() {
    if (!feedbackQueueList) return;
    clear(feedbackQueueList);
    const items = loadFeedbackQueue();
    if (!items.length) {
      feedbackQueueList.appendChild(el("p", { class: "mono", style: "font-size:0.75rem;" }, "No local critiques queued yet."));
      return;
    }
    items.slice(0, 12).forEach((item) => {
      const box = el("div", { class: "panel", style: "padding:0.65rem;" });
      const head = el("div", { class: "mono", style: "font-size:0.7rem;color:var(--afos-gold);" }, `${item.ts_utc.slice(0, 19)}Z · ${item.category} · ${item.artifact_id}`);
      const body = el("div", { style: "font-size:0.8rem;margin-top:0.25rem;" }, item.note);
      box.appendChild(head);
      box.appendChild(body);
      feedbackQueueList.appendChild(box);
    });
  }

  function openInspector(spec = {}) {
    closeAllOverlays();
    if (!inspectorDrawer || !inspectorBody) return;
    inspectorTitle.textContent = spec.title || "Artifact Inspector";
    clear(inspectorBody);

    const metaRow = el("div", { style: "display:flex;flex-wrap:wrap;gap:0.4rem;" });
    if (spec.id) metaRow.appendChild(el("span", { class: "badge badge-core" }, spec.id));
    if (spec.layer) metaRow.appendChild(el("span", { class: "badge" }, spec.layer));
    if (spec.maturity) {
      const cls = spec.maturity === "CORE" ? "badge-pass" : spec.maturity === "LAB" ? "badge-lab" : "badge-hold";
      metaRow.appendChild(el("span", { class: `badge ${cls}` }, spec.maturity));
    }
    inspectorBody.appendChild(metaRow);

    if (spec.summary) {
      inspectorBody.appendChild(el("p", { style: "margin:0;font-size:0.88rem;color:var(--afos-text);" }, spec.summary));
    }

    const kv = el("div", { class: "panel", style: "padding:0.75rem;display:flex;flex-direction:column;gap:0.35rem;" });
    if (spec.repoPath) {
      kv.appendChild(el("div", { class: "mono", style: "font-size:0.74rem;" }, `repo_path: ${spec.repoPath}`));
    }
    if (spec.sha256) {
      kv.appendChild(el("div", { class: "mono", style: "font-size:0.74rem;word-break:break-all;" }, `sha256:    ${spec.sha256}`));
    }
    if (kv.childNodes.length) inspectorBody.appendChild(kv);

    if (spec.payload !== undefined) {
      const pre = el("pre", { class: "code-block", style: "max-height:320px;" }, typeof spec.payload === "string" ? spec.payload : JSON.stringify(spec.payload, null, 2));
      inspectorBody.appendChild(pre);
    }

    const actions = el("div", { style: "display:flex;gap:0.5rem;flex-wrap:wrap;" });
    const flagBtn = el("button", { type: "button", class: "btn btn-primary" }, "Flag / Refine This Artifact");
    flagBtn.addEventListener("click", () => openFeedback(spec.id || document.body.getAttribute("data-artifact-id") || "afos-surface"));
    actions.appendChild(flagBtn);

    if (spec.href) {
      actions.appendChild(el("a", { class: "btn", href: spec.href }, "Open Linked Surface →"));
    }
    inspectorBody.appendChild(actions);

    backdrop.classList.add("open");
    inspectorDrawer.classList.add("open");
  }

  function openFeedback(artifactId = null) {
    closeAllOverlays();
    if (!feedbackDrawer) return;
    if (fbArtifactInput) {
      fbArtifactInput.value = artifactId || document.body.getAttribute("data-artifact-id") || window.location.pathname;
    }
    renderFeedbackQueue();
    backdrop.classList.add("open");
    feedbackDrawer.classList.add("open");
  }

  async function openCmdK() {
    closeAllOverlays();
    if (!cmdkModal) return;
    backdrop.classList.add("open");
    cmdkModal.classList.add("open");
    if (cmdkInput) {
      cmdkInput.value = "";
      cmdkInput.focus();
    }
    const rows = await loadSearchData();
    renderCmdKRows(rows, "");
  }

  function renderCmdKRows(rows, q) {
    if (!cmdkResults) return;
    clear(cmdkResults);
    const term = q.trim().toLowerCase();
    const matches = rows.filter((r) => !term || `${r.kind} ${r.title} ${r.subtitle}`.toLowerCase().includes(term)).slice(0, 24);
    if (!matches.length) {
      cmdkResults.appendChild(el("div", { class: "mono", style: "padding:0.8rem;color:var(--afos-muted);font-size:0.78rem;" }, "No matching issuers, sectors, publications, or prompts."));
      return;
    }
    matches.forEach((m) => {
      const a = el("a", { class: "afos-cmdk-row", href: m.href });
      const left = el("div");
      left.appendChild(el("div", { style: "font-size:0.86rem;font-weight:600;" }, m.title));
      left.appendChild(el("div", { class: "mono", style: "font-size:0.7rem;color:var(--afos-muted);" }, m.subtitle));
      a.appendChild(left);
      a.appendChild(el("span", { class: "badge" }, m.kind));
      cmdkResults.appendChild(a);
    });
  }

  function mountShell() {
    setTheme(getSavedTheme());

    const curPath = (window.location && window.location.pathname) || "";
    const curFile = curPath.split("/").pop() || "index.html";

    const header = el("header", { class: "afos-topbar" });
    const inner = el("div", { class: "afos-topbar-inner" });

    const brand = el("a", { class: "afos-brand", href: url("index.html") });
    brand.appendChild(el("span", { class: "afos-brand-mark" }, "//A:"));
    brand.appendChild(el("span", {}, "AFOS"));
    inner.appendChild(brand);

    const nav = el("nav", { class: "afos-nav", "aria-label": "AFOS Institutional Navigation" });
    CANONICAL_NAV.forEach((item) => {
      const isOverview = item.path === "showcase/index.html" && (curPath.endsWith("/showcase/") || curPath.endsWith("/showcase/index.html"));
      const isActive = isOverview || curFile === item.path;
      const a = el("a", { href: url(item.path), class: isActive ? "active" : "" }, item.label);
      nav.appendChild(a);
    });
    inner.appendChild(nav);

    const actions = el("div", { class: "afos-shell-actions" });

    const themeSel = el("select", { id: "afos-theme-select", "aria-label": "Select theme skin" });
    THEMES.forEach((t) => {
      const opt = el("option", { value: t.id }, t.label);
      if (t.id === getSavedTheme()) opt.selected = true;
      themeSel.appendChild(opt);
    });
    themeSel.addEventListener("change", (e) => setTheme(e.target.value));
    actions.appendChild(themeSel);

    const cmdkBtn = el("button", { type: "button", class: "btn btn-sm", id: "afos-open-cmdk" }, "⌘K Search");
    cmdkBtn.addEventListener("click", () => openCmdK());
    actions.appendChild(cmdkBtn);

    const fbBtn = el("button", { type: "button", class: "btn btn-sm btn-primary", id: "afos-open-feedback" }, "Flag / Refine (");
    fbBtn.appendChild(el("span", { id: "afos-fb-count" }, String(loadFeedbackQueue().length)));
    fbBtn.appendChild(document.createTextNode(")"));
    fbBtn.addEventListener("click", () => openFeedback());
    actions.appendChild(fbBtn);

    inner.appendChild(actions);
    header.appendChild(inner);

    const mount = document.getElementById("afos-shell-header");
    if (mount) {
      clear(mount);
      mount.appendChild(header);
    } else {
      document.body.insertBefore(header, document.body.firstChild);
    }

    // Build shared overlays
    backdrop = el("div", { class: "afos-backdrop", id: "afos-backdrop" });
    backdrop.addEventListener("click", closeAllOverlays);
    document.body.appendChild(backdrop);

    // Inspector Drawer
    inspectorDrawer = el("aside", { class: "afos-drawer", id: "afos-inspector", "aria-label": "Artifact Inspector" });
    const iHead = el("div", { class: "afos-drawer-head" });
    inspectorTitle = el("h3", { style: "margin:0;font-size:1rem;" }, "Artifact Inspector");
    const iClose = el("button", { type: "button", class: "btn btn-sm" }, "Close");
    iClose.addEventListener("click", closeAllOverlays);
    iHead.appendChild(inspectorTitle);
    iHead.appendChild(iClose);
    inspectorBody = el("div", { class: "afos-drawer-body" });
    inspectorDrawer.appendChild(iHead);
    inspectorDrawer.appendChild(inspectorBody);
    document.body.appendChild(inspectorDrawer);

    // Feedback & Refine Drawer
    feedbackDrawer = el("aside", { class: "afos-drawer", id: "afos-feedback-drawer", "aria-label": "Operator Feedback and Refine Loop" });
    const fHead = el("div", { class: "afos-drawer-head" });
    fHead.appendChild(el("h3", { style: "margin:0;font-size:1rem;" }, "Operator Feedback & Eval Loop"));
    const fClose = el("button", { type: "button", class: "btn btn-sm" }, "Close");
    fClose.addEventListener("click", closeAllOverlays);
    fHead.appendChild(fClose);
    const fBody = el("div", { class: "afos-drawer-body" });

    fBody.appendChild(el("p", { style: "margin:0;font-size:0.82rem;" }, "Zero-backend critique loop: open a prefilled GitHub Issue or stage JSONL critiques locally for evals/ and EXPERIENCE.md."));

    fbArtifactInput = el("input", { type: "text", id: "fb-artifact", placeholder: "artifact_id", style: "width:100%;" });
    fbCategorySelect = el("select", { id: "fb-category", style: "width:100%;" });
    ["eval-candidate", "pdil-math-check", "epistemic-grounding", "publication-errata", "ui-ux-refinement"].forEach((c) => {
      fbCategorySelect.appendChild(el("option", { value: c }, c));
    });
    fbNoteInput = el("textarea", { id: "fb-note", rows: "4", placeholder: "Structured critique, observed mismatch, or eval case suggestion...", style: "width:100%;" });

    fBody.appendChild(el("label", { class: "mono", style: "font-size:0.72rem;" }, "Artifact ID"));
    fBody.appendChild(fbArtifactInput);
    fBody.appendChild(el("label", { class: "mono", style: "font-size:0.72rem;" }, "Category"));
    fBody.appendChild(fbCategorySelect);
    fBody.appendChild(el("label", { class: "mono", style: "font-size:0.72rem;" }, "Critique / Observation"));
    fBody.appendChild(fbNoteInput);

    const fBtns = el("div", { style: "display:flex;flex-wrap:wrap;gap:0.5rem;" });
    const stageBtn = el("button", { type: "button", class: "btn btn-primary", id: "fb-stage-local" }, "Queue Locally (JSONL)");
    stageBtn.addEventListener("click", () => {
      const note = (fbNoteInput.value || "").trim();
      if (!note) return;
      const rec = {
        ts_utc: new Date().toISOString(),
        route: window.location.pathname,
        artifact_id: fbArtifactInput.value.trim() || "afos-surface",
        git_sha: cachedGitSha,
        category: fbCategorySelect.value,
        note,
      };
      const q = loadFeedbackQueue();
      q.unshift(rec);
      saveFeedbackQueue(q);
      fbNoteInput.value = "";
      renderFeedbackQueue();
    });

    const ghBtn = el("button", { type: "button", class: "btn", id: "fb-github-issue" }, "Open Prefilled GitHub Issue ↗");
    ghBtn.addEventListener("click", () => {
      const art = fbArtifactInput.value.trim() || "afos-surface";
      const cat = fbCategorySelect.value;
      const note = (fbNoteInput.value || "").trim() || "(Describe observed issue or eval case)";
      const title = `[AFOS Console] ${cat}: ${art}`;
      const body = [
        "---",
        `ts_utc: "${new Date().toISOString()}"`,
        `route: "${window.location.pathname}"`,
        `artifact_id: "${art}"`,
        `git_sha: "${cachedGitSha}"`,
        `category: "${cat}"`,
        "---",
        "",
        "### Operator Critique",
        note,
      ].join("\n");
      const href = `https://github.com/adamvangrover/adam/issues/new?labels=from-console,eval-candidate&title=${encodeURIComponent(title)}&body=${encodeURIComponent(body)}`;
      window.open(href, "_blank", "noopener,noreferrer");
    });

    const dlBtn = el("button", { type: "button", class: "btn", id: "fb-export-jsonl" }, "Export JSONL");
    dlBtn.addEventListener("click", exportFeedbackJsonl);

    fBtns.appendChild(stageBtn);
    fBtns.appendChild(ghBtn);
    fBtns.appendChild(dlBtn);
    fBody.appendChild(fBtns);

    fBody.appendChild(el("div", { class: "mono", style: "font-size:0.72rem;margin-top:0.5rem;color:var(--afos-muted);" }, "LOCAL OPERATOR LOOP QUEUE"));
    feedbackQueueList = el("div", { style: "display:flex;flex-direction:column;gap:0.5rem;" });
    fBody.appendChild(feedbackQueueList);

    feedbackDrawer.appendChild(fHead);
    feedbackDrawer.appendChild(fBody);
    document.body.appendChild(feedbackDrawer);

    // Cmd+K Modal
    cmdkModal = el("div", { class: "afos-cmdk-modal", id: "afos-cmdk", role: "dialog", "aria-label": "Global AFOS Search" });
    const cHead = el("div", { style: "padding:0.75rem;border-bottom:1px solid var(--afos-border);display:flex;gap:0.5rem;" });
    cmdkInput = el("input", { type: "search", placeholder: "Search routes, Market Mayhem, Fortress & Hunt, Top 50 prompts...", style: "flex:1;" });
    cmdkInput.addEventListener("input", async () => {
      const rows = await loadSearchData();
      renderCmdKRows(rows, cmdkInput.value);
    });
    const cClose = el("button", { type: "button", class: "btn btn-sm" }, "Esc");
    cClose.addEventListener("click", closeAllOverlays);
    cHead.appendChild(cmdkInput);
    cHead.appendChild(cClose);
    cmdkResults = el("div", { class: "afos-cmdk-results" });
    cmdkModal.appendChild(cHead);
    cmdkModal.appendChild(cmdkResults);
    document.body.appendChild(cmdkModal);

    // Footer
    if (!document.querySelector("footer.afos-footer")) {
      const footer = el("footer", { class: "afos-footer" });
      const fIn = el("div", { class: "afos-footer-inner" });
      fIn.appendChild(el("span", {}, "//A: AFOS — ADAM Financial Operating System · Safety Over Reward · W3C PROV-O"));
      const links = el("span", { style: "display:flex;gap:0.9rem;flex-wrap:wrap;" });
      links.appendChild(el("a", { href: url("index.html") }, "Gateway Launchpad"));
      links.appendChild(el("a", { href: url("workstation/") }, "Standalone Workstation"));
      links.appendChild(el("a", { href: url("tutorials/") }, "Tutorials"));
      links.appendChild(el("a", { href: url("data/site_map.json") }, "site_map.json"));
      links.appendChild(el("a", { href: url("directory/") }, "Directory"));
      fIn.appendChild(links);
      footer.appendChild(fIn);
      document.body.appendChild(footer);
    }

    // Keyboard shortcuts (Cmd+K / Ctrl+K & Escape)
    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openCmdK();
      } else if (e.key === "Escape") {
        closeAllOverlays();
      }
    });
  }

  window.AFOS = {
    basePath: SITE_BASE,
    url,
    setTheme,
    getSavedTheme,
    openInspector,
    openFeedback,
    openCmdK,
    loadFeedbackQueue,
    saveFeedbackQueue,
    exportFeedbackJsonl,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountShell);
  } else {
    mountShell();
  }
})();
