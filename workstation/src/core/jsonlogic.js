/**
 * AFOS Tier 0 Deterministic JSONLogic Evaluator (Zero eval/Function).
 * Executes pdil_v30_next.json rules deterministically across browser & Node.js.
 */

function getVar(data, pathExpr, defaultVal = null) {
  if (pathExpr === '' || pathExpr === null || pathExpr === undefined) return data;
  const parts = String(pathExpr).split('.');
  let cur = data;
  for (const p of parts) {
    if (cur === null || cur === undefined || typeof cur !== 'object' || !(p in cur)) {
      return defaultVal;
    }
    cur = cur[p];
  }
  return cur;
}

function truthy(v) {
  if (Array.isArray(v)) return v.length > 0;
  return Boolean(v);
}

export function applyJsonLogic(rule, data = {}) {
  if (rule === null || rule === undefined || typeof rule !== 'object') {
    return rule;
  }
  if (Array.isArray(rule)) {
    return rule.map((item) => applyJsonLogic(item, data));
  }
  const keys = Object.keys(rule);
  if (keys.length === 0) return rule;
  const op = keys[0];
  const rawArgs = rule[op];
  const args = Array.isArray(rawArgs) ? rawArgs : [rawArgs];

  switch (op) {
    case 'var': {
      const varName = applyJsonLogic(args[0], data);
      const fallback = args.length > 1 ? applyJsonLogic(args[1], data) : null;
      return getVar(data, varName, fallback);
    }
    case 'missing': {
      const keysToCheck = Array.isArray(rawArgs)
        ? rawArgs.map((k) => applyJsonLogic(k, data))
        : [applyJsonLogic(rawArgs, data)];
      const flat = keysToCheck.flat();
      return flat.filter((k) => {
        const val = getVar(data, k, undefined);
        return val === undefined || val === null || val === '';
      });
    }
    case 'if':
    case '?:': {
      let i = 0;
      while (i < args.length - 1) {
        if (truthy(applyJsonLogic(args[i], data))) {
          return applyJsonLogic(args[i + 1], data);
        }
        i += 2;
      }
      return i < args.length ? applyJsonLogic(args[i], data) : null;
    }
    case 'and': {
      let last = true;
      for (const a of args) {
        last = applyJsonLogic(a, data);
        if (!truthy(last)) return last;
      }
      return last;
    }
    case 'or': {
      let last = false;
      for (const a of args) {
        last = applyJsonLogic(a, data);
        if (truthy(last)) return last;
      }
      return last;
    }
    case '!':
      return !truthy(applyJsonLogic(args[0], data));
    case '!!':
      return truthy(applyJsonLogic(args[0], data));
    case '==':
      // eslint-disable-next-line eqeqeq
      return applyJsonLogic(args[0], data) == applyJsonLogic(args[1], data);
    case '===':
      return applyJsonLogic(args[0], data) === applyJsonLogic(args[1], data);
    case '!=':
      // eslint-disable-next-line eqeqeq
      return applyJsonLogic(args[0], data) != applyJsonLogic(args[1], data);
    case '!==':
      return applyJsonLogic(args[0], data) !== applyJsonLogic(args[1], data);
    case '>': {
      const vals = args.map((a) => Number(applyJsonLogic(a, data)));
      return vals.length === 3 ? vals[0] > vals[1] && vals[1] > vals[2] : vals[0] > vals[1];
    }
    case '>=': {
      const vals = args.map((a) => Number(applyJsonLogic(a, data)));
      return vals.length === 3 ? vals[0] >= vals[1] && vals[1] >= vals[2] : vals[0] >= vals[1];
    }
    case '<': {
      const vals = args.map((a) => Number(applyJsonLogic(a, data)));
      return vals.length === 3 ? vals[0] < vals[1] && vals[1] < vals[2] : vals[0] < vals[1];
    }
    case '<=': {
      const vals = args.map((a) => Number(applyJsonLogic(a, data)));
      return vals.length === 3 ? vals[0] <= vals[1] && vals[1] <= vals[2] : vals[0] <= vals[1];
    }
    case '+':
      return args.reduce((acc, a) => acc + Number(applyJsonLogic(a, data)), 0);
    case '-': {
      const vals = args.map((a) => Number(applyJsonLogic(a, data)));
      return vals.length === 1 ? -vals[0] : vals[0] - vals[1];
    }
    case '*':
      return args.reduce((acc, a) => acc * Number(applyJsonLogic(a, data)), 1);
    case '/': {
      const num = Number(applyJsonLogic(args[0], data));
      const den = Number(applyJsonLogic(args[1], data));
      return den === 0 ? 0 : num / den;
    }
    case 'min':
      return Math.min(...args.map((a) => Number(applyJsonLogic(a, data))));
    case 'max':
      return Math.max(...args.map((a) => Number(applyJsonLogic(a, data))));
    case 'in': {
      const needle = applyJsonLogic(args[0], data);
      const haystack = applyJsonLogic(args[1], data);
      if (Array.isArray(haystack)) return haystack.includes(needle);
      if (typeof haystack === 'string') return haystack.includes(String(needle));
      return false;
    }
    default:
      throw new Error(`Unsupported JSONLogic operator: ${op}`);
  }
}

export function evaluatePdilRule(pdilBundle, ruleName, inputs) {
  const version = pdilBundle?.jsonLogic_version;
  if (!version) {
    return {
      ok: false,
      layer0_status: 'FAIL',
      error: 'MISSING_JSONLOGIC_VERSION',
      result: null,
      jsonLogic_version: null,
    };
  }
  const rule = pdilBundle?.rules?.[ruleName];
  if (!rule) {
    return {
      ok: false,
      layer0_status: 'FAIL',
      error: `UNKNOWN_PDIL_RULE:${ruleName}`,
      result: null,
      jsonLogic_version: version,
    };
  }
  const result = applyJsonLogic(rule, inputs);
  return {
    ok: true,
    layer0_status: 'PASS',
    rule_name: ruleName,
    result,
    jsonLogic_version: version,
  };
}
