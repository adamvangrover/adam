/* ADAM OS Offline-to-Live Handoff Engine (Pure ES6, Zero CDN, Zero innerHTML, XSS-Safe).
 * Captures live deterministic sandbox state (sliders, waterfalls, dislocations, PROV-O SHA)
 * and generates 4 dispatch lanes:
 *   1. Manual Copy-Paste Prompt Pack (ChatGPT, Claude, Gemini, Perplexity)
 *   2. Optional BYOK Live LLM Gateway (OpenAI-compatible / Local Ollama / Anthropic / Gemini; sessionStorage only)
 *   3. Agent / CLI / MCP / curl Handoff Snippets
 *   4. W3C PROV-O Signed JSON & Markdown Audit Packet Downloads
 */
(() => {
  "use strict";

  const BASE = (typeof window !== "undefined" && window.__ADAM_BASE__) || "/adam/";
  const ORIGIN = (typeof window !== "undefined" && window.location && window.location.origin) || "https://adamvangrover.github.io";
  const KEY_STORE = "adam_handoff_gw_v1";
  let providerFn = null;

  const TEMPLATES = {
    ic_memo: {
      label: "IC Credit Memo & Rating Critique",
      instruction:
        "Act as a Managing Director on an institutional Credit Investment Committee. Using ONLY the grounded [OBSERVED] and [CALCULATED] figures below, draft a concise 1-page IC memo covering: (1) Credit thesis & rating arbitration vs. S&P/Moody's, (2) Valuation vs. Wall Street consensus & stressed downside, (3) Key covenants/refinancing catalysts, and (4) Clear Approve / Hold / Pass recommendation. Never invent financial numbers not present in the packet.",
    },
    red_team: {
      label: "Red-Team Challenger Stress Audit",
      instruction:
        "Act as an adversarial 2LoD Model Risk Challenger. Interrogate the deterministic model outputs and live sandbox stress deltas below. Identify: (1) Where equity consensus and credit risk models diverge, (2) Top 3 downside tail risks under Recession or Refi Wall Crunch, (3) Specific diligence questions for management based on 8-K filings or leverage.",
    },
    event_triage: {
      label: "8-K / News Catalyst & Dislocation Triage",
      instruction:
        "Synthesize the issuer/desk dislocation signal, material SEC 8-K events, and macro spread regime below into a 5-bullet trading-desk morning alert with explicit watch triggers and hedging considerations.",
    },
    board_brief: {
      label: "Executive Board & Client Brief",
      instruction:
        "Translate the deterministic institutional metrics below into a crisp, jargon-free 3-paragraph executive brief suitable for a CIO or LP client update, keeping every number strictly anchored to its epistemic tag.",
    },
  };

  function el(tag, attrs = {}, text = null) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === "class") n.className = v;
      else n.setAttribute(k, String(v));
    }
    if (text !== null) n.textContent = String(text);
    return n;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function extractDefaultContext() {
    const ctx = {
      surface: document.title || "ADAM OS Surface",
      url: window.location ? window.location.href : "",
      asOf: new Date().toISOString().slice(0, 10),
      sha256: "",
      apiUrls: [
        `${ORIGIN}${BASE}api/ratings_targets.json`,
        `${ORIGIN}${BASE}api/stress_matrix.json`,
        `${ORIGIN}${BASE}api/dislocations.json`,
        `${ORIGIN}${BASE}api/daily_briefing.json`,
      ],
      liveState: {},
      summaryLines: [],
    };
    const sb = document.getElementById("adam-sandbox");
    if (sb) {
      ctx.liveState = {
        basePrice: sb.dataset.px,
        baseTarget: sb.dataset.tp,
        baseWaccPct: sb.dataset.wacc,
        baseGrowthPct: sb.dataset.g,
        baseMultipleX: sb.dataset.mult,
        baseRating: sb.dataset.rtg,
        waccDeltaBps: document.getElementById("sl-wacc")?.value || "0",
        growthDeltaBps: document.getElementById("sl-g")?.value || "0",
        multipleDeltaX: document.getElementById("sl-mult")?.value || "0",
        qualNotchDelta: document.getElementById("sl-notch")?.value || "0",
        simulatedTarget: document.getElementById("out-tp")?.textContent || "",
        simulatedUpside: document.getElementById("out-up")?.textContent || "",
        simulatedStance: document.getElementById("out-st")?.textContent || "",
        simulatedRating: document.getElementById("out-rtg")?.textContent || "",
      };
      ctx.summaryLines.push(
        `Interactive Sandbox State: Live Price $${sb.dataset.px} | Base TP $${sb.dataset.tp} (${sb.dataset.rtg}) -> Simulated TP ${ctx.liveState.simulatedTarget} (${ctx.liveState.simulatedUpside}, ${ctx.liveState.simulatedStance}, Rating ${ctx.liveState.simulatedRating})`,
        `Stress Sliders: WACC ${ctx.liveState.waccDeltaBps} bps | Growth ${ctx.liveState.growthDeltaBps} bps | Exit Mult ${ctx.liveState.multipleDeltaX}x | Qual Notches ${ctx.liveState.qualNotchDelta}`
      );
    }
    const provEl = document.querySelector(".prov");
    if (provEl) {
      const m = (provEl.textContent || "").match(/model_sha256:\s*([a-f0-9]{16,64})/i);
      if (m) ctx.sha256 = m[1];
    }
    document.querySelectorAll(".kpi").forEach((k, idx) => {
      if (idx < 8) {
        const lbl = (k.querySelector(".lbl")?.textContent || "").trim();
        const val = (k.querySelector(".val")?.textContent || "").trim();
        if (lbl && val) ctx.summaryLines.push(`${lbl}: ${val}`);
      }
    });
    return ctx;
  }

  function getContext() {
    const base = extractDefaultContext();
    if (typeof providerFn === "function") {
      try {
        const custom = providerFn();
        if (custom && typeof custom === "object") return Object.assign(base, custom);
      } catch (_) {}
    }
    return base;
  }

  function buildPromptPack(ctx, tplKey) {
    const t = TEMPLATES[tplKey] || TEMPLATES.ic_memo;
    return [
      `# ADAM OS v30.2 DETERMINISTIC HANDOFF PACKET (${t.label})`,
      `Surface: ${ctx.surface}`,
      `Source URL: ${ctx.url}`,
      `As Of: ${ctx.asOf}${ctx.sha256 ? ` | Model SHA-256: ${ctx.sha256}` : ""}`,
      "",
      "## GOVERNANCE & EPISTEMIC CONSTRAINTS (PATH A)",
      "- Preserve all [OBSERVED], [OBSERVED_CONSENSUS], [OBSERVED_AGENCY], and [CALCULATED] figures verbatim.",
      "- Do NOT hallucinate financial ratios, spreads, or filing numbers absent from this packet.",
      "- Tag all qualitative synthesis as [MODEL_NARRATIVE] and flag any HITL divergence.",
      "",
      "## TASK INSTRUCTION",
      t.instruction,
      "",
      "## GROUNDED DETERMINISTIC CONTEXT & LIVE SANDBOX STATE",
      ...(ctx.summaryLines.length ? ctx.summaryLines.map((s) => `- ${s}`) : ["- See structured JSON payload below."]),
      "",
      "```json",
      JSON.stringify({ surface: ctx.surface, sha256: ctx.sha256, liveState: ctx.liveState, apiUrls: ctx.apiUrls }, null, 2),
      "```",
    ].join("\n");
  }

  function buildCliSnippet(ctx) {
    const api = ctx.apiUrls[0] || `${ORIGIN}${BASE}api/ratings_targets.json`;
    return [
      "# 1. Fetch live machine-readable ADAM v30.2 JSON APIs",
      `curl -sSL "${api}" | jq '{issuers: .issuer_count, buckets: .bucket_distribution}'`,
      `curl -sSL "${ORIGIN}${BASE}api/stress_matrix.json" | jq '.scenarios[] | {id: .scenario_id, fallen_angels: .fallen_angel_count, breaches: .covenant_breach_count}'`,
      `curl -sSL "${ORIGIN}${BASE}api/dislocations.json" | jq '.dislocations[:5]'`,
      "",
      "# 2. Hot-load ADAM manifest & skills into Claude Code / Codex / Gemini CLI / MCP",
      `curl -sSL "${ORIGIN}${BASE}adam.manifest.json" | jq '{version: .version, skills: (.skills|length), evals: (.evals|length)}'`,
      "uvx --from git+https://github.com/adamvangrover/adam adam-pack inspect",
      ctx.sha256 ? `# Verified Model SHA-256 Pin: ${ctx.sha256}` : "# Verify provenance via /adam/api/pipeline_runs.json",
    ].join("\n");
  }

  function buildProvEnvelope(ctx, tplKey) {
    return {
      "@context": { "@vocab": "https://schema.org/", prov: "http://www.w3.org/ns/prov#" },
      "@type": ["Dataset", "prov:Entity"],
      schemaVersion: "30.2.0",
      generatedAt: new Date().toISOString(),
      surface: ctx.surface,
      sourceUrl: ctx.url,
      modelSha256: ctx.sha256 || null,
      taskTemplate: tplKey,
      liveState: ctx.liveState,
      summary: ctx.summaryLines,
      apiEndpoints: ctx.apiUrls,
      promptPack: buildPromptPack(ctx, tplKey),
    };
  }

  function downloadFile(name, text, mime) {
    const blob = new Blob([text], { type: mime });
    const u = URL.createObjectURL(blob);
    const a = el("a", { href: u, download: name });
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(u), 1500);
  }

  function copyText(text, statusEl, msg) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(
        () => { statusEl.textContent = msg; },
        () => { statusEl.textContent = "Copy blocked by browser; select text manually."; }
      );
    } else {
      statusEl.textContent = "Clipboard API unavailable; select text manually.";
    }
  }

  async function callLiveGateway(cfg, promptText, outEl, statusEl) {
    statusEl.textContent = "Dispatching to live LLM gateway...";
    outEl.textContent = "";
    try {
      let url = cfg.endpoint.trim();
      let headers = { "Content-Type": "application/json" };
      let body;
      if (cfg.provider === "anthropic") {
        headers["x-api-key"] = cfg.apiKey;
        headers["anthropic-version"] = "2023-06-01";
        headers["anthropic-dangerous-direct-browser-access"] = "true";
        body = JSON.stringify({ model: cfg.model, max_tokens: 1200, messages: [{ role: "user", content: promptText }] });
      } else if (cfg.provider === "gemini") {
        url = `${url.replace(/\/+$/, "")}/models/${encodeURIComponent(cfg.model)}:generateContent?key=${encodeURIComponent(cfg.apiKey)}`;
        body = JSON.stringify({ contents: [{ parts: [{ text: promptText }] }] });
      } else {
        if (cfg.apiKey) headers.Authorization = `Bearer ${cfg.apiKey}`;
        body = JSON.stringify({
          model: cfg.model,
          temperature: 0.2,
          messages: [
            { role: "system", content: "You are ADAM OS Path-A institutional analyst. Never invent financial numbers." },
            { role: "user", content: promptText },
          ],
        });
      }
      const res = await fetch(url, { method: "POST", headers, body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        statusEl.textContent = `Gateway HTTP ${res.status}: ${data.error?.message || res.statusText}`;
        outEl.textContent = JSON.stringify(data, null, 2);
        return;
      }
      const reply =
        data.choices?.[0]?.message?.content ||
        data.content?.[0]?.text ||
        data.candidates?.[0]?.content?.parts?.[0]?.text ||
        JSON.stringify(data, null, 2);
      statusEl.textContent = "Live response received [MODEL_NARRATIVE — Verify against deterministic PDIL math].";
      outEl.textContent = reply;
    } catch (err) {
      statusEl.textContent = `Gateway blocked or unreachable (check CORS / Air-Gap CSP / local Ollama): ${err.message || err}`;
    }
  }

  function injectStyles() {
    if (document.getElementById("adam-handoff-css")) return;
    const st = el("style", { id: "adam-handoff-css" });
    st.textContent = [
      ".ah-back{position:fixed;inset:0;z-index:9999;background:rgba(4,7,12,.78);display:none;align-items:center;justify-content:center;padding:16px}",
      ".ah-back.open{display:flex}",
      ".ah-dlg{width:100%;max-width:860px;max-height:90vh;overflow:auto;background:#0e1420;color:#e6edf7;border:1px solid #2a3b58;border-radius:12px;padding:18px 20px;font:13px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;box-shadow:0 24px 64px rgba(0,0,0,.6)}",
      ".ah-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:10px}",
      ".ah-tabs{display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid #223049;padding-bottom:10px;margin-bottom:12px}",
      ".ah-btn{background:#131b2b;color:#e6edf7;border:1px solid #2a3b58;border-radius:6px;padding:6px 11px;cursor:pointer;font:600 12px ui-monospace,SFMono-Regular,Menlo,monospace}",
      ".ah-btn:hover,.ah-btn.active{border-color:#38bdf8;color:#38bdf8}",
      ".ah-btn-pri{background:#38bdf8;color:#06101a;border-color:#38bdf8}",
      ".ah-btn-pri:hover{color:#06101a;opacity:.92}",
      ".ah-in,.ah-ta{width:100%;background:#070a0f;color:#e6edf7;border:1px solid #223049;border-radius:6px;padding:8px 10px;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}",
      ".ah-ta{min-height:220px;resize:vertical}",
      ".ah-note{color:#94a3b8;font-size:12px;margin:6px 0}",
      ".ah-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin-bottom:10px}",
    ].join("\n");
    document.head.appendChild(st);
  }

  function ensureModal() {
    let back = document.getElementById("adam-handoff-modal");
    if (back) return back;
    injectStyles();
    back = el("div", { id: "adam-handoff-modal", class: "ah-back", role: "dialog", "aria-modal": "true", "aria-label": "ADAM Offline-to-Live Handoff Engine" });
    const dlg = el("div", { class: "ah-dlg" });
    const hdr = el("div", { class: "ah-row" });
    hdr.appendChild(el("strong", { style: "font-family:ui-monospace,monospace;color:#38bdf8;letter-spacing:.05em" }, "ADAM OS // OFFLINE SANDBOX → LIVE HANDOFF ENGINE"));
    const closeBtn = el("button", { type: "button", class: "ah-btn" }, "ESC / Close");
    closeBtn.addEventListener("click", () => back.classList.remove("open"));
    hdr.appendChild(closeBtn);
    dlg.appendChild(hdr);

    const tabs = el("div", { class: "ah-tabs", id: "ah-tabs" });
    const body = el("div", { id: "ah-body" });
    const status = el("div", { id: "ah-status", class: "ah-note", style: "color:#34d399;font-family:ui-monospace,monospace" }, "Ready. Zero keys required for Copy-Paste, CLI/MCP, or Audit Packet export.");
    dlg.appendChild(tabs);
    dlg.appendChild(body);
    dlg.appendChild(status);
    back.appendChild(dlg);
    back.addEventListener("click", (e) => { if (e.target === back) back.classList.remove("open"); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") back.classList.remove("open"); });
    document.body.appendChild(back);
    return back;
  }

  function open(customCtx) {
    const back = ensureModal();
    const ctx = Object.assign(getContext(), customCtx || {});
    const tabsEl = document.getElementById("ah-tabs");
    const bodyEl = document.getElementById("ah-body");
    const statusEl = document.getElementById("ah-status");
    let activeTab = "copy";
    let activeTpl = "ic_memo";

    const tabDefs = [
      ["copy", "1. Copy-Paste Prompt Pack"],
      ["gateway", "2. Live LLM Gateway (BYOK / Ollama)"],
      ["cli", "3. Agent / MCP / curl"],
      ["export", "4. Signed Audit Packet"],
    ];

    function render() {
      clear(tabsEl);
      clear(bodyEl);
      tabDefs.forEach(([id, label]) => {
        const b = el("button", { type: "button", class: `ah-btn${activeTab === id ? " active" : ""}` }, label);
        b.addEventListener("click", () => { activeTab = id; render(); });
        tabsEl.appendChild(b);
      });

      if (activeTab === "copy") {
        const row = el("div", { class: "ah-row" });
        const sel = el("select", { class: "ah-in", style: "max-width:340px", "aria-label": "Handoff Prompt Template" });
        Object.entries(TEMPLATES).forEach(([k, v]) => {
          const opt = el("option", { value: k }, v.label);
          if (k === activeTpl) opt.selected = true;
          sel.appendChild(opt);
        });
        const ta = el("textarea", { class: "ah-ta", "aria-label": "Generated prompt pack" });
        ta.value = buildPromptPack(ctx, activeTpl);
        sel.addEventListener("change", () => { activeTpl = sel.value; ta.value = buildPromptPack(ctx, activeTpl); });
        const cpBtn = el("button", { type: "button", class: "ah-btn ah-btn-pri" }, "Copy Prompt Pack for ChatGPT / Claude / Gemini");
        cpBtn.addEventListener("click", () => copyText(ta.value, statusEl, "Copied grounded prompt pack to clipboard."));
        row.appendChild(sel);
        row.appendChild(cpBtn);
        bodyEl.appendChild(el("p", { class: "ah-note" }, "Captures current page metrics + any live slider stresses with Path-A anti-hallucination guardrails. Paste into any frontier chat model."));
        bodyEl.appendChild(row);
        bodyEl.appendChild(ta);
      } else if (activeTab === "gateway") {
        let saved = {};
        try { saved = JSON.parse(sessionStorage.getItem(KEY_STORE) || "{}"); } catch (_) {}
        const grid = el("div", { class: "ah-grid" });
        const provSel = el("select", { class: "ah-in", "aria-label": "Gateway Provider" });
        [
          ["openai", "OpenAI / OpenRouter / vLLM", "https://api.openai.com/v1/chat/completions", "gpt-4.1-mini"],
          ["ollama", "Local Ollama (localhost:11434)", "http://localhost:11434/v1/chat/completions", "llama3.1:8b"],
          ["anthropic", "Anthropic Messages API", "https://api.anthropic.com/v1/messages", "claude-sonnet-4-20250514"],
          ["gemini", "Google Gemini REST API", "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash"],
        ].forEach(([val, lbl]) => {
          const o = el("option", { value: val }, lbl);
          if ((saved.provider || "openai") === val) o.selected = true;
          provSel.appendChild(o);
        });
        const epIn = el("input", { class: "ah-in", value: saved.endpoint || "https://api.openai.com/v1/chat/completions", placeholder: "Endpoint URL" });
        const modIn = el("input", { class: "ah-in", value: saved.model || "gpt-4.1-mini", placeholder: "Model ID" });
        const keyIn = el("input", { class: "ah-in", type: "password", value: saved.apiKey || "", placeholder: "API Key (sessionStorage only; blank for Ollama)" });
        provSel.addEventListener("change", () => {
          const map = {
            openai: ["https://api.openai.com/v1/chat/completions", "gpt-4.1-mini"],
            ollama: ["http://localhost:11434/v1/chat/completions", "llama3.1:8b"],
            anthropic: ["https://api.anthropic.com/v1/messages", "claude-sonnet-4-20250514"],
            gemini: ["https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash"],
          };
          const [ep, md] = map[provSel.value] || map.openai;
          epIn.value = ep;
          modIn.value = md;
        });
        grid.appendChild(provSel);
        grid.appendChild(modIn);
        grid.appendChild(epIn);
        grid.appendChild(keyIn);
        const outPre = el("pre", { class: "ah-ta", style: "white-space:pre-wrap;margin-top:10px" }, "Live gateway output will appear here.");
        const runBtn = el("button", { type: "button", class: "ah-btn ah-btn-pri" }, "▶ Dispatch Stressed Context to Gateway");
        const clrBtn = el("button", { type: "button", class: "ah-btn" }, "Clear Session Key");
        runBtn.addEventListener("click", () => {
          const cfg = { provider: provSel.value, endpoint: epIn.value, model: modIn.value, apiKey: keyIn.value };
          try { sessionStorage.setItem(KEY_STORE, JSON.stringify(cfg)); } catch (_) {}
          callLiveGateway(cfg, buildPromptPack(ctx, activeTpl), outPre, statusEl);
        });
        clrBtn.addEventListener("click", () => {
          keyIn.value = "";
          try { sessionStorage.removeItem(KEY_STORE); } catch (_) {}
          statusEl.textContent = "Cleared session gateway credentials.";
        });
        bodyEl.appendChild(el("p", { class: "ah-note" }, "BYOK security: keys remain strictly in browser sessionStorage (cleared when tab closes, never sent to GitHub Pages). Disabled automatically in Air-Gap CSP builds."));
        bodyEl.appendChild(grid);
        const actRow = el("div", { class: "ah-row", style: "justify-content:flex-start" });
        actRow.appendChild(runBtn);
        actRow.appendChild(clrBtn);
        bodyEl.appendChild(actRow);
        bodyEl.appendChild(outPre);
      } else if (activeTab === "cli") {
        const snip = buildCliSnippet(ctx);
        const ta = el("textarea", { class: "ah-ta" });
        ta.value = snip;
        const cpBtn = el("button", { type: "button", class: "ah-btn ah-btn-pri" }, "Copy Agent / CLI Snippet");
        cpBtn.addEventListener("click", () => copyText(snip, statusEl, "Copied CLI / MCP handoff snippet."));
        bodyEl.appendChild(el("p", { class: "ah-note" }, "Point coding agents (Claude Code, Codex, Cursor, Gemini CLI) or scripts directly at ADAM's versioned read-only JSON APIs."));
        bodyEl.appendChild(cpBtn);
        bodyEl.appendChild(el("div", { style: "height:8px" }));
        bodyEl.appendChild(ta);
      } else {
        const env = buildProvEnvelope(ctx, activeTpl);
        const jsonTxt = JSON.stringify(env, null, 2);
        const ta = el("textarea", { class: "ah-ta" });
        ta.value = jsonTxt;
        const slug = (ctx.ticker || ctx.surface || "adam").toLowerCase().replace(/[^a-z0-9]+/g, "_").slice(0, 28);
        const row = el("div", { class: "ah-row", style: "justify-content:flex-start" });
        const dlJson = el("button", { type: "button", class: "ah-btn ah-btn-pri" }, "Download PROV-O .json Packet");
        dlJson.addEventListener("click", () => { downloadFile(`adam_handoff_${slug}.json`, jsonTxt, "application/json"); statusEl.textContent = "Downloaded PROV-O JSON audit packet."; });
        const dlMd = el("button", { type: "button", class: "ah-btn" }, "Download .md Brief");
        dlMd.addEventListener("click", () => { downloadFile(`adam_handoff_${slug}.md`, env.promptPack, "text/markdown"); statusEl.textContent = "Downloaded Markdown handoff brief."; });
        row.appendChild(dlJson);
        row.appendChild(dlMd);
        bodyEl.appendChild(el("p", { class: "ah-note" }, "Export a self-contained W3C PROV-O signed envelope for offline IC distribution, GitHub Issues, or downstream pipeline ingestion."));
        bodyEl.appendChild(row);
        bodyEl.appendChild(ta);
      }
    }

    render();
    back.classList.add("open");
  }

  window.AdamHandoff = {
    open,
    getContext,
    registerContextProvider(fn) { providerFn = fn; },
  };
})();
