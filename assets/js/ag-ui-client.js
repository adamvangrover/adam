/* ADAM OS Static AG-UI Protocol Client & Deterministic Tool Runtime
 * Zero-network, zero-LLM-hallucination AG-UI event stream over AdamMath + AdamProv.
 * Emits AG-UI event envelopes: RUN_STARTED, TOOL_CALL_START, TOOL_CALL_RESULT,
 * STATE_SNAPSHOT, RUN_FINISHED, CUSTOM.
 * UMD: window.AdamAGUI in browsers, module.exports in Node.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory(require("./deterministic-math.js"), require("./prov.js"));
  } else {
    root.AdamAGUI = factory(root.AdamMath, root.AdamProv);
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function (AdamMath, AdamProv) {
  "use strict";

  var PROTOCOL = "ag-ui/1.0";
  var VERSION = "adam.ag-ui-client.v1";

  var TOOLS = [
    {
      name: "credit_waterfall",
      description: "Deterministic 4-tier DSCR / APR leveraged-credit waterfall (Senior Interest, Senior Amort, Mezz Interest, Equity Residual).",
      epistemicDefault: "LIVE_OBSERVED",
      sampleArgs: {
        ebitda: 185, capex: 28, seniorDebt: 820, mezzDebt: 210,
        sofrPct: 4.60, seniorSpreadBps: 425, mezzCouponPct: 11.75,
        amortPct: 5, ebitdaHaircutPct: 5, rateShockBps: 0
      }
    },
    {
      name: "barbell_carry",
      description: "Deterministic Treasury barbell carry, duration, DV01, shock P&L, and breakeven shock calculation (65/35 or 75/25).",
      epistemicDefault: "LIVE_OBSERVED",
      sampleArgs: {
        notionalUsdM: 250, frontWeight: 0.65, longWeight: 0.35,
        frontYieldPct: 4.48, longYieldPct: 4.91, frontDuration: 0.25, longDuration: 7.65, shockBps: 25
      }
    },
    {
      name: "bsm_greeks",
      description: "Deterministic Black-Scholes-Merton call/put price and Delta/Gamma/Vega/Theta/Rho fallback when OPRA live feed is API_HYDRATE.",
      epistemicDefault: "API_HYDRATE",
      sampleArgs: {
        spot: 7046.57, strike: 7050, rate: 0.0425, vol: 0.2623, tenorYears: 0.25
      }
    },
    {
      name: "verify_l0_gate",
      description: "Evaluate ADAM OS Layer-0 multiplicative confidence gate: Final = L0 * (0.45*G + 0.35*R + 0.20*L).",
      epistemicDefault: "LIVE_OBSERVED",
      sampleArgs: {
        l0: 1, g: 0.92, r: 0.88, l: 0.91
      }
    }
  ];

  function verifyL0Gate(args) {
    var l0 = Number(args.l0);
    var g = Number(args.g);
    var r = Number(args.r);
    var l = Number(args.l);
    if (!isFinite(l0) || !isFinite(g) || !isFinite(r) || !isFinite(l)) {
      throw new TypeError("AdamAGUI.verify_l0_gate: l0, g, r, l must be finite numbers");
    }
    var score = Math.round(l0 * (0.45 * g + 0.35 * r + 0.20 * l) * 1e6) / 1e6;
    var tier = score >= 0.85 ? "AUTONOMOUS" : (score >= 0.50 ? "HITL_REQUIRED" : "HARD_ABORT");
    return {
      formula: "Final = L0 * (0.45*G + 0.35*R + 0.20*L)",
      l0: l0, G: g, R: r, L: l,
      finalScore: score,
      tier: tier
    };
  }

  function listTools() {
    return TOOLS.map(function (t) {
      return {
        name: t.name,
        description: t.description,
        epistemicDefault: t.epistemicDefault,
        sampleArgs: JSON.parse(JSON.stringify(t.sampleArgs))
      };
    });
  }

  function runTool(toolName, args, opts) {
    opts = opts || {};
    var math = opts.math || AdamMath || (typeof globalThis !== "undefined" ? globalThis.AdamMath : null);
    var prov = opts.prov || AdamProv || (typeof globalThis !== "undefined" ? globalThis.AdamProv : null);
    var toolSpec = TOOLS.filter(function (t) { return t.name === toolName; })[0];
    if (!toolSpec) throw new Error("AdamAGUI: unknown tool '" + toolName + "'");
    var input = args && typeof args === "object" ? args : toolSpec.sampleArgs;
    var tag = opts.epistemicTag || toolSpec.epistemicDefault || "LIVE_OBSERVED";
    var ts = opts.deterministic ? "2026-12-25T00:00:00.000Z" : new Date().toISOString();
    var jsonLogicVer = opts.jsonLogicVersion || "pdil_v30.next.2026-12-11";

    var result;
    if (toolName === "credit_waterfall") {
      if (!math) throw new Error("AdamAGUI: AdamMath not loaded");
      result = math.creditWaterfall(input);
    } else if (toolName === "barbell_carry") {
      if (!math) throw new Error("AdamAGUI: AdamMath not loaded");
      result = math.barbellCarry(input);
    } else if (toolName === "bsm_greeks") {
      if (!math) throw new Error("AdamAGUI: AdamMath not loaded");
      result = math.bsmGreeks(input);
    } else if (toolName === "verify_l0_gate") {
      result = verifyL0Gate(input);
    }

    var trace = null;
    var verified = false;
    if (prov && typeof prov.emitTrace === "function") {
      trace = prov.emitTrace({
        activity: "ag-ui:" + toolName,
        agent: "adam-ag-ui-client",
        inputs: input,
        outputs: result,
        epistemicTag: tag,
        jsonLogicVersion: jsonLogicVer,
        deterministic: Boolean(opts.deterministic)
      });
      verified = typeof prov.verifyTrace === "function" ? prov.verifyTrace(trace) : false;
    }

    var sha = trace && trace["adam:traceSha256"] ? String(trace["adam:traceSha256"]) : "no-prov";
    var runId = "run-" + toolName + "-" + sha.slice(0, 8);
    var callId = "call-" + sha.slice(0, 10);

    var messageId = "msg-" + callId;
    var events = [
      { type: "RUN_STARTED", protocol: PROTOCOL, timestamp: ts, threadId: "adam-static-pages", runId: runId, epistemic: tag },
      { type: "TOOL_CALL_START", protocol: PROTOCOL, timestamp: ts, toolCallId: callId, toolCallName: toolName, args: input },
      { type: "TOOL_CALL_RESULT", protocol: PROTOCOL, timestamp: ts, messageId: messageId, toolCallId: callId, toolCallName: toolName, role: "tool", content: JSON.stringify(result), result: result, provSha256: sha, provVerified: verified },
      { type: "STATE_SNAPSHOT", protocol: PROTOCOL, timestamp: ts, snapshot: { tool: toolName, epistemic: tag, jsonLogicVersion: jsonLogicVer, provSha256: sha, result: result } },
      { type: "RUN_FINISHED", protocol: PROTOCOL, timestamp: ts, threadId: "adam-static-pages", runId: runId, verdict: (result && result.breach) ? "HITL_REQUIRED" : "PASS" }
    ];

    return {
      protocol: PROTOCOL,
      version: VERSION,
      tool: toolName,
      epistemic: tag,
      result: result,
      trace: trace,
      verified: verified,
      events: events
    };
  }

  return {
    PROTOCOL: PROTOCOL,
    VERSION: VERSION,
    listTools: listTools,
    runTool: runTool,
    verifyL0Gate: verifyL0Gate
  };
});
