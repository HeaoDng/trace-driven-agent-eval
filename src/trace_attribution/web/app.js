/* trace-attribution live experiment notebook UI (vanilla JS, zero build deps, safe DOM rendering). */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const SECRET_KEY_RE =
    /(?:^|[-_])(?:api[-_]?key|apikey|bearer|authorization|access[-_]?token|refresh[-_]?token|id[-_]?token|auth[-_]?token|token|password|passwd|pwd|client[-_]?secret|secret[-_]?key|access[-_]?key|private[-_]?key|secret|credential|process[-_]?env)(?:$|[-_])|password|passwd|secret|api[-_]?key|bearer/i;
  const PRIVATE_REASONING_KEYS = new Set([
    "reasoning",
    "reasoning_content",
    "thinking",
    "chain_of_thought",
    "thought_signature",
    "private_thought",
    "internal_reasoning",
    "hidden_reasoning",
    "cot",
  ]);
  const NUMERIC_NON_SECRET_KEYS = new Set(["time_to_first_token"]);

  const BEARER_RE = /((?:bearer|basic)\s+)([A-Za-z0-9._~+/=-]{6,})/gi;
  const KNOWN_KEY_RE =
    /\b(sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|gho_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{12,}|AIza[0-9A-Za-z_-]{12,}|xox[baprs]-[A-Za-z0-9-]{8,})\b/g;
  const KV_SECRET_RE =
    /((?:"?(?:api[-_]?key|bearer|authorization|access[-_]?token|refresh[-_]?token|id[-_]?token|auth[-_]?token|password|passwd|client[-_]?secret|secret[-_]?key|private[-_]?key|secret|credential)"?)\s*[:=]\s*)("[^"]*"|'[^']*'|\[REDACTED\]|[^\s,}\]]+)/gi;

  const EXP_STATUS_LABEL = {
    running: "运行中",
    completed: "已完成",
    failed: "失败",
    error: "格式错误",
  };

  const TASK_STATUS_LABEL = {
    improved: "提升",
    regressed: "回归",
    stable: "持平",
    flaky: "波动",
  };

  const SPLIT_LABEL = {
    challenge: "challenge（挑战）",
    regression: "regression（回归）",
    holdout: "holdout（留出）",
  };

  const CATEGORY_LABEL = {
    prompt: "prompt（提示词）",
    skill: "skill（技能）",
    action: "action（动作/工具调用）",
    tool_routing: "tool_routing（工具路由）",
    context: "context（上下文/记忆）",
    environment: "environment（环境）",
    infra_noise: "infra_noise（基础设施噪声）",
    unknown: "unknown（未知）",
  };

  const DIFF_KIND_LABEL = {
    equal: "一致",
    changed: "变更",
    added: "新增",
    removed: "缺失",
    base_only: "仅基线",
    cand_only: "仅候选",
    final_state: "仅终态",
  };

  const REASON_CODE_LABEL = {
    PROMOTED: "已晋升为行为回归样本",
    DUPLICATE_DIGEST_SKIPPED: "相同摘要已存在（跳过重复晋升）",
    BASELINE_ALREADY_PASSES: "基线 pass^k 已通过",
    CANDIDATE_NOT_PASS_POW_K: "候选 pass^k 未通过",
    DISALLOWED_ATTRIBUTION_INFRA_NOISE: "归因为基础设施噪声，禁止晋升",
    DISALLOWED_ATTRIBUTION_UNKNOWN: "归因为未知，禁止晋升",
    CONFIDENCE_BELOW_THRESHOLD: "规则匹配置信度低于阈值",
    REGRESSION_GATE_FAILED: "回归门禁未通过",
    INCOMPLETE_TASK_RUNS: "任务基线/候选运行或配对缺失",
    INCOMPLETE_MATRIX: "实验运行矩阵不完整",
  };

  const GRADING_KIND_LABEL = {
    initial: "原始评分",
    regrade: "离线重评",
  };

  const EVIDENCE_SOURCE_LABEL = {
    independent_runtime_audit: "独立运行审计",
    reconstructed_from_trace_events: "轨迹事件重建",
    original_run_unarchived: "原始运行未归档",
  };

  const INPUT_KEYS = ["input", "args", "arguments", "prompt", "messages", "request"];
  const OUTPUT_KEYS = ["output", "result", "content", "response", "final_response", "text", "plan", "message"];
  const ERROR_KEYS = ["error", "stderr", "exception", "detail"];

  /* --------------------------------------------------------------------------
   * Security & Redaction Helpers
   * -------------------------------------------------------------------------- */

  function safeHref(raw) {
    if (typeof raw !== "string") return null;
    const trimmed = raw.trim();
    if (!trimmed) return null;
    if (trimmed.startsWith("#") || trimmed.startsWith("./") || trimmed.startsWith("/")) {
      return trimmed;
    }
    try {
      const base =
        typeof location !== "undefined" && location.href ? location.href : "http://127.0.0.1/";
      const parsed = new URL(trimmed, base);
      if (parsed.protocol === "https:" || parsed.protocol === "http:") {
        return parsed.href;
      }
      return null;
    } catch (_err) {
      return null;
    }
  }

  function scrubText(text) {
    if (typeof text !== "string" || !text) return text;
    let cleaned = text.replace(BEARER_RE, "$1[REDACTED]");
    cleaned = cleaned.replace(KNOWN_KEY_RE, "[REDACTED]");
    cleaned = cleaned.replace(KV_SECRET_RE, function (match, prefix, rawVal) {
      const unquoted =
        rawVal.length >= 2 && (rawVal[0] === '"' || rawVal[0] === "'") && rawVal[0] === rawVal[rawVal.length - 1]
          ? rawVal.slice(1, -1)
          : rawVal;
      if (!unquoted || unquoted === "[REDACTED]" || /^(bearer|basic)$/i.test(unquoted)) {
        return match;
      }
      if (rawVal.startsWith('"') && rawVal.endsWith('"')) return prefix + '"[REDACTED]"';
      if (rawVal.startsWith("'") && rawVal.endsWith("'")) return prefix + "'[REDACTED]'";
      return prefix + "[REDACTED]";
    });
    return cleaned;
  }

  function jsonHasDuplicateKeys(text, startDepth) {
    let pos = 0;
    const len = text.length;

    function skipWs() {
      while (pos < len) {
        const ch = text.charCodeAt(pos);
        if (ch === 32 || ch === 9 || ch === 10 || ch === 13) pos++;
        else break;
      }
    }

    function readJsonString(decode) {
      if (pos >= len || text.charCodeAt(pos) !== 34) return null;
      const start = pos;
      pos++;
      while (pos < len) {
        const ch = text.charCodeAt(pos);
        if (ch === 92) {
          pos += 2;
          continue;
        }
        if (ch === 34) {
          pos++;
          return decode ? JSON.parse(text.slice(start, pos)) : true;
        }
        pos++;
      }
      return null;
    }

    function scan(depth) {
      if (depth > 32) return true;
      skipWs();
      if (pos >= len) return true;
      const ch = text.charCodeAt(pos);
      if (ch === 123) {
        pos++;
        skipWs();
        if (pos < len && text.charCodeAt(pos) === 125) {
          pos++;
          return false;
        }
        const seenKeys = new Set();
        while (pos < len) {
          skipWs();
          const key = readJsonString(true);
          if (key === null) return true;
          if (seenKeys.has(key)) return true;
          seenKeys.add(key);
          skipWs();
          if (pos >= len || text.charCodeAt(pos) !== 58) return true;
          pos++;
          if (scan(depth + 1)) return true;
          skipWs();
          if (pos >= len) return true;
          const sep = text.charCodeAt(pos);
          if (sep === 44) {
            pos++;
            continue;
          }
          if (sep === 125) {
            pos++;
            return false;
          }
          return true;
        }
        return true;
      }
      if (ch === 91) {
        pos++;
        skipWs();
        if (pos < len && text.charCodeAt(pos) === 93) {
          pos++;
          return false;
        }
        while (pos < len) {
          if (scan(depth + 1)) return true;
          skipWs();
          if (pos >= len) return true;
          const sep = text.charCodeAt(pos);
          if (sep === 44) {
            pos++;
            continue;
          }
          if (sep === 93) {
            pos++;
            return false;
          }
          return true;
        }
        return true;
      }
      if (ch === 34) {
        return readJsonString(false) === null;
      }
      const start = pos;
      while (pos < len) {
        const c = text.charCodeAt(pos);
        if (
          c === 32 || c === 9 || c === 10 || c === 13 ||
          c === 44 || c === 93 || c === 125
        ) {
          break;
        }
        pos++;
      }
      return pos === start;
    }

    if (scan(startDepth)) return true;
    skipWs();
    return pos !== len;
  }

  function scrubForDisplay(value, stats, seen, depth, changeState) {
    if (depth === undefined) depth = 0;
    if (seen === undefined) seen = new WeakSet();
    if (depth > 32) {
      if (changeState) changeState.changed = true;
      return "[TRUNCATED_DEPTH]";
    }
    if (value === null || value === undefined) return value;
    if (typeof value === "string") {
      const trimmed = value.trim();
      if (
        (trimmed.startsWith("{") && trimmed.endsWith("}")) ||
        (trimmed.startsWith("[") && trimmed.endsWith("]"))
      ) {
        try {
          const parsed = JSON.parse(value);
          const nestedChange = { changed: false };
          const scrubbed = scrubForDisplay(parsed, stats, seen, depth + 1, nestedChange);
          if (!nestedChange.changed && !jsonHasDuplicateKeys(value, depth + 1)) {
            return value;
          }
          if (changeState) changeState.changed = true;
          return JSON.stringify(scrubbed, null, 2);
        } catch (_err) {
          const cleaned = scrubText(value);
          if (cleaned !== value && changeState) changeState.changed = true;
          return cleaned;
        }
      }
      const cleaned = scrubText(value);
      if (cleaned !== value && changeState) changeState.changed = true;
      return cleaned;
    }
    if (typeof value !== "object") return value;
    if (seen.has(value)) {
      if (changeState) changeState.changed = true;
      return "[CIRCULAR]";
    }
    seen.add(value);
    if (Array.isArray(value)) {
      return value.map(function (item) {
        return scrubForDisplay(item, stats, seen, depth + 1, changeState);
      });
    }
    const out = {};
    const keys = Object.keys(value);
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i];
      const lower = key.toLowerCase();
      const val = value[key];
      if (PRIVATE_REASONING_KEYS.has(lower)) {
        if (val !== null && val !== undefined && val !== "") {
          if (stats) stats.hiddenReasoningCount = (stats.hiddenReasoningCount || 0) + 1;
          if (val !== "[已隐藏内部推理字段]" && changeState) changeState.changed = true;
          out[key] = "[已隐藏内部推理字段]";
        } else {
          out[key] = val;
        }
        continue;
      }
      if (
        NUMERIC_NON_SECRET_KEYS.has(lower) &&
        typeof val === "number" &&
        Number.isFinite(val)
      ) {
        out[key] = val;
        continue;
      }
      if (SECRET_KEY_RE.test(key) && val !== null && val !== undefined && val !== "") {
        if (stats) stats.redactedSecretCount = (stats.redactedSecretCount || 0) + 1;
        if (val !== "[REDACTED]" && changeState) changeState.changed = true;
        out[key] = "[REDACTED]";
        continue;
      }
      out[key] = scrubForDisplay(val, stats, seen, depth + 1, changeState);
    }
    return out;
  }

  function safeJsonString(value, indent) {
    const scrubbed = scrubForDisplay(value);
    try {
      return JSON.stringify(scrubbed, null, indent === undefined ? 2 : indent);
    } catch (_err) {
      return String(scrubbed);
    }
  }

  function sanitizeFilename(name) {
    return String(name || "data")
      .replace(/[^a-zA-Z0-9._-]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 80) || "data";
  }

  /* --------------------------------------------------------------------------
   * Safe DOM Builders (zero innerHTML anywhere)
   * -------------------------------------------------------------------------- */

  function el(tag, opts, children) {
    const node = document.createElement(tag);
    if (opts) {
      if (opts.className) node.className = opts.className;
      if (opts.id) node.id = opts.id;
      if (opts.text !== undefined && opts.text !== null) node.textContent = String(opts.text);
      if (opts.type) node.type = opts.type;
      if (opts.value !== undefined && opts.value !== null) node.value = String(opts.value);
      if (opts.title) node.title = String(opts.title);
      if (opts.attrs) {
        const attrKeys = Object.keys(opts.attrs);
        for (let i = 0; i < attrKeys.length; i++) {
          const k = attrKeys[i];
          const v = opts.attrs[k];
          if (v === undefined || v === null || v === false) continue;
          if (k === "href") {
            const safe = safeHref(String(v));
            if (safe !== null) node.setAttribute("href", safe);
            continue;
          }
          if (v === true) node.setAttribute(k, "");
          else node.setAttribute(k, String(v));
        }
      }
      if (opts.dataset) {
        const dKeys = Object.keys(opts.dataset);
        for (let i = 0; i < dKeys.length; i++) {
          const k = dKeys[i];
          if (opts.dataset[k] !== undefined && opts.dataset[k] !== null) {
            node.dataset[k] = String(opts.dataset[k]);
          }
        }
      }
      if (opts.on) {
        const eKeys = Object.keys(opts.on);
        for (let i = 0; i < eKeys.length; i++) {
          node.addEventListener(eKeys[i], opts.on[eKeys[i]]);
        }
      }
    }
    appendChildren(node, children);
    return node;
  }

  function svgEl(tag, attrs, children) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        const v = attrs[k];
        if (v !== undefined && v !== null) node.setAttribute(k, String(v));
      }
    }
    appendChildren(node, children);
    return node;
  }

  function appendChildren(parent, children) {
    if (children === undefined || children === null || children === false) return;
    if (Array.isArray(children)) {
      for (let i = 0; i < children.length; i++) {
        appendChildren(parent, children[i]);
      }
      return;
    }
    if (typeof children === "object" && typeof children.nodeType === "number") {
      parent.appendChild(children);
    } else {
      parent.appendChild(document.createTextNode(String(children)));
    }
  }

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  /* --------------------------------------------------------------------------
   * Formatters & Pure Data Helpers
   * -------------------------------------------------------------------------- */

  function formatUtc(iso) {
    if (!iso || typeof iso !== "string") return "未记录";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const pad = function (n) {
      return String(n).padStart(2, "0");
    };
    return (
      d.getUTCFullYear() +
      "-" +
      pad(d.getUTCMonth() + 1) +
      "-" +
      pad(d.getUTCDate()) +
      " " +
      pad(d.getUTCHours()) +
      ":" +
      pad(d.getUTCMinutes()) +
      ":" +
      pad(d.getUTCSeconds()) +
      " UTC"
    );
  }

  function formatShortDate(iso) {
    if (!iso || typeof iso !== "string") return "----/--/--";
    const m = iso.match(/^(\d{4}-\d{2}-\d{2})/);
    return m ? m[1] : iso.slice(0, 10);
  }

  function formatDuration(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms)) return "未记录";
    if (ms < 1000) return Math.round(ms) + " ms";
    return (ms / 1000).toFixed(2) + " s";
  }

  function formatUsage(usage) {
    if (!usage || typeof usage !== "object") return "无";
    const keys = Object.keys(usage).filter(function (k) {
      return typeof usage[k] === "number" && Number.isFinite(usage[k]);
    });
    if (!keys.length) return "无";
    return keys
      .map(function (k) {
        return k + "=" + usage[k];
      })
      .join(", ");
  }

  function sumTraceUsage(trace) {
    if (!trace || !Array.isArray(trace.events)) return null;
    const totals = {};
    let hasAny = false;
    for (let i = 0; i < trace.events.length; i++) {
      const u = trace.events[i] && trace.events[i].usage;
      if (!u || typeof u !== "object") continue;
      const keys = Object.keys(u);
      for (let j = 0; j < keys.length; j++) {
        const k = keys[j];
        if (typeof u[k] === "number" && Number.isFinite(u[k])) {
          totals[k] = (totals[k] || 0) + u[k];
          hasAny = true;
        }
      }
    }
    return hasAny ? totals : null;
  }

  function formatValueCompact(val, maxLen) {
    const limit = maxLen === undefined ? 110 : maxLen;
    if (val === undefined) return "—";
    if (val === null) return "null";
    const scrubbed = scrubForDisplay(val);
    let str;
    if (typeof scrubbed === "string") {
      str = scrubbed.replace(/\s+/g, " ").trim();
    } else {
      try {
        str = JSON.stringify(scrubbed);
      } catch (_err) {
        str = String(scrubbed);
      }
    }
    if (str.length > limit) return str.slice(0, limit - 1) + "…";
    return str;
  }

  function formatValueFull(val) {
    if (val === undefined) return "（未设置）";
    if (val === null) return "null";
    const scrubbed = scrubForDisplay(val);
    if (typeof scrubbed === "string") return scrubbed;
    return safeJsonString(scrubbed, 2);
  }

  function summarizeEventPayload(ev) {
    if (!ev || typeof ev !== "object") return "";
    const p = ev.payload;
    if (!p || typeof p !== "object") return "";
    const parts = [];
    const toolName = p.tool || p.name || p.tool_name;
    if (toolName) parts.push(String(toolName));
    if (p.args !== undefined) parts.push("args=" + formatValueCompact(p.args, 68));
    else if (p.arguments !== undefined) parts.push("args=" + formatValueCompact(p.arguments, 68));
    else if (p.input !== undefined) parts.push("in=" + formatValueCompact(p.input, 68));
    if (p.status !== undefined) parts.push("status=" + formatValueCompact(p.status, 28));
    if (p.error !== undefined && p.error) parts.push("err=" + formatValueCompact(p.error, 58));
    else if (p.stderr !== undefined && p.stderr) parts.push("stderr=" + formatValueCompact(p.stderr, 58));
    if (parts.length) return parts.join(" · ");
    const candidateKeys = ["text", "message", "final_response", "response", "content", "result", "output", "plan", "summary"];
    for (let i = 0; i < candidateKeys.length; i++) {
      const k = candidateKeys[i];
      if (p[k] !== undefined && p[k] !== null && p[k] !== "") {
        return formatValueCompact(p[k], 96);
      }
    }
    const keys = Object.keys(p);
    if (!keys.length) return "";
    return keys
      .slice(0, 3)
      .map(function (k) {
        return k + "=" + formatValueCompact(p[k], 32);
      })
      .join(" · ");
  }

  function evaluateTraceStatus(trace) {
    if (!trace) {
      return {
        exists: false,
        effectivePassed: null,
        rawPassed: null,
        isUngraded: false,
        isContradicted: false,
        hasError: false,
        graderPassed: null,
        assertionFailed: false,
        failedAssertionCount: 0,
        contradictions: [],
        symbol: "○",
        text: "缺失",
        cls: "ink-muted",
      };
    }
    const rawPassed = trace.passed;
    const hasError = Boolean(trace.error);
    const grader =
      trace.metadata &&
      typeof trace.metadata.grader === "object" &&
      trace.metadata.grader !== null
        ? trace.metadata.grader
        : null;
    const graderPassed =
      grader && typeof grader.passed === "boolean" ? grader.passed : null;
    const assertions =
      grader && Array.isArray(grader.assertions) ? grader.assertions : [];
    let failedAssertionCount = 0;
    for (let i = 0; i < assertions.length; i++) {
      const a = assertions[i];
      if (a && typeof a === "object" && a.passed === false) {
        failedAssertionCount++;
      }
    }
    const assertionFailed = failedAssertionCount > 0;
    const isUngraded = rawPassed !== true && rawPassed !== false;
    const contradictions = [];

    if (rawPassed === true) {
      if (hasError) contradictions.push("存在 trace.error");
      if (graderPassed === false) contradictions.push("grader.passed 为 false");
      if (assertionFailed) contradictions.push(failedAssertionCount + " 条断言失败");
    } else if (rawPassed === false && graderPassed === true) {
      contradictions.push("grader.passed 为 true");
    }
    if (graderPassed === true && assertionFailed) {
      contradictions.push("grader.passed 为 true 但有 " + failedAssertionCount + " 条断言失败");
    }

    const effectivePassed =
      rawPassed === true && !hasError && graderPassed !== false && !assertionFailed;
    const isContradicted = contradictions.length > 0;

    let symbol = "—";
    let text = "未评分（按失败计）";
    let cls = "ink-warn";
    if (effectivePassed) {
      symbol = "✓";
      text = "通过";
      cls = "ink-ok";
    } else if (isUngraded) {
      if (hasError || graderPassed === false || assertionFailed) {
        symbol = "✗";
        text = hasError ? "失败/错误（未评分）" : "未通过（未评分）";
        cls = "ink-bad";
      }
    } else if (rawPassed === true) {
      symbol = "✗";
      text = hasError ? "失败/错误（原标通过）" : "未通过（原标通过）";
      cls = "ink-bad";
    } else {
      symbol = "✗";
      text = hasError ? "失败/错误" : graderPassed === true ? "未通过（原标失败）" : "未通过";
      cls = "ink-bad";
    }

    return {
      exists: true,
      effectivePassed: effectivePassed,
      rawPassed: rawPassed,
      isUngraded: isUngraded,
      isContradicted: isContradicted,
      hasError: hasError,
      graderPassed: graderPassed,
      assertionFailed: assertionFailed,
      failedAssertionCount: failedAssertionCount,
      contradictions: contradictions,
      symbol: symbol,
      text: text,
      cls: cls,
    };
  }

  function formatRawFlagSummary(status) {
    if (!status || !status.exists) return "";
    const parts = ["trace.passed=" + String(status.rawPassed)];
    if (status.graderPassed !== null) {
      parts.push("grader.passed=" + String(status.graderPassed));
    }
    if (status.failedAssertionCount > 0) {
      parts.push("失败断言 " + status.failedAssertionCount);
    }
    return parts.join(" · ");
  }

  function classifyTaskComparison(mc, taskEntry) {
    let partialSingleSided = false;
    let singleSidedTrialCount = 0;
    if (taskEntry && Array.isArray(taskEntry.trials)) {
      for (let i = 0; i < taskEntry.trials.length; i++) {
        const tr = taskEntry.trials[i];
        if ((tr.baseline && !tr.candidate) || (!tr.baseline && tr.candidate)) {
          singleSidedTrialCount++;
        }
      }
      if (singleSidedTrialCount > 0) partialSingleSided = true;
    }
    if (mc && mc.baseline && mc.candidate && mc.baseline.k !== mc.candidate.k) {
      partialSingleSided = true;
    }
    if (!mc) {
      const hasOnlyBase =
        taskEntry &&
        taskEntry.trials.length > 0 &&
        taskEntry.trials.every(function (tr) {
          return tr.baseline && !tr.candidate;
        });
      const hasOnlyCand =
        taskEntry &&
        taskEntry.trials.length > 0 &&
        taskEntry.trials.every(function (tr) {
          return tr.candidate && !tr.baseline;
        });
      if (hasOnlyBase) {
        return {
          label: "仅基线（缺候选）",
          shortLabel: "缺候选",
          cls: "ink-warn",
          singleSided: true,
          partialSingleSided: true,
          singleSidedTrialCount: singleSidedTrialCount,
          backendStatus: "",
        };
      }
      if (hasOnlyCand) {
        return {
          label: "仅候选（缺基线）",
          shortLabel: "缺基线",
          cls: "ink-warn",
          singleSided: true,
          partialSingleSided: true,
          singleSidedTrialCount: singleSidedTrialCount,
          backendStatus: "",
        };
      }
      return {
        label: "未对比",
        shortLabel: "未对比",
        cls: "ink-muted",
        singleSided: false,
        partialSingleSided: partialSingleSided,
        singleSidedTrialCount: singleSidedTrialCount,
        backendStatus: "",
      };
    }
    const hasBase = Boolean(mc.baseline);
    const hasCand = Boolean(mc.candidate);
    if (!hasBase && hasCand) {
      return {
        label: mc.candidate.is_flaky ? "仅候选（缺基线，波动）" : "仅候选（缺基线）",
        shortLabel: "缺基线",
        cls: "ink-warn",
        singleSided: true,
        partialSingleSided: true,
        singleSidedTrialCount: singleSidedTrialCount,
        backendStatus: mc.status || "",
      };
    }
    if (hasBase && !hasCand) {
      const isReg = mc.status === "regressed";
      return {
        label: isReg
          ? "仅基线（缺候选，回归）"
          : mc.baseline.is_flaky
            ? "仅基线（缺候选，波动）"
            : "仅基线（缺候选）",
        shortLabel: "缺候选",
        cls: isReg ? "ink-bad" : "ink-warn",
        singleSided: true,
        partialSingleSided: true,
        singleSidedTrialCount: singleSidedTrialCount,
        backendStatus: mc.status || "",
      };
    }
    if (!hasBase && !hasCand) {
      return {
        label: "双侧缺失",
        shortLabel: "双侧缺失",
        cls: "ink-warn",
        singleSided: false,
        partialSingleSided: false,
        singleSidedTrialCount: 0,
        backendStatus: mc.status || "",
      };
    }
    const label = TASK_STATUS_LABEL[mc.status] || mc.status || "未对比";
    const cls =
      mc.status === "improved"
        ? "ink-ok"
        : mc.status === "regressed"
          ? "ink-bad"
          : mc.status === "flaky"
            ? "ink-warn"
            : "ink-muted";
    return {
      label: label,
      shortLabel: label,
      cls: cls,
      singleSided: false,
      partialSingleSided: partialSingleSided,
      singleSidedTrialCount: singleSidedTrialCount,
      backendStatus: mc.status || "",
    };
  }

  function computeCompleteness(bundle) {
    const metrics = (bundle && bundle.metrics) || {};
    const config = (bundle && bundle.config) || {};
    const tasks = Array.isArray(bundle && bundle.tasks) ? bundle.tasks : [];
    const runs = Array.isArray(bundle && bundle.runs) ? bundle.runs : [];
    const missingRuns = Array.isArray(metrics.missing_runs) ? metrics.missing_runs : [];
    const trialsCfg =
      typeof config.trials === "number" && config.trials > 0 ? config.trials : null;
    const expectedCount =
      typeof metrics.expected_run_count === "number"
        ? metrics.expected_run_count
        : trialsCfg !== null && tasks.length > 0
          ? tasks.length * trialsCfg * 2
          : null;
    const runCount = runs.length;
    const explicitComplete = typeof metrics.complete === "boolean" ? metrics.complete : null;
    const inferredComplete =
      explicitComplete !== null
        ? explicitComplete && missingRuns.length === 0
        : missingRuns.length === 0 && (expectedCount === null ? runCount > 0 : runCount >= expectedCount);
    let infraErrorCount = 0;
    let contradictedCount = 0;
    for (let i = 0; i < runs.length; i++) {
      const r = runs[i];
      if (!r) continue;
      if (r.error) infraErrorCount++;
      if (evaluateTraceStatus(r).isContradicted) contradictedCount++;
    }
    const baseVer = config.baseline_version || "";
    const candVer = config.candidate_version || "";
    let pairedTrialCount = 0;
    const singleSidedTrials = [];
    if (baseVer && candVer && baseVer !== candVer) {
      const slotMap = new Map();
      for (let i = 0; i < runs.length; i++) {
        const r = runs[i];
        if (!r || !r.task_id) continue;
        const trialIdx = typeof r.trial_index === "number" ? r.trial_index : 0;
        const key = r.task_id + "\0" + trialIdx;
        if (!slotMap.has(key)) {
          slotMap.set(key, { task_id: r.task_id, trial_index: trialIdx, hasBase: false, hasCand: false });
        }
        const entry = slotMap.get(key);
        if (r.agent_version === baseVer) entry.hasBase = true;
        else if (r.agent_version === candVer) entry.hasCand = true;
      }
      slotMap.forEach(function (entry) {
        if (entry.hasBase && entry.hasCand) {
          pairedTrialCount++;
        } else if (entry.hasBase || entry.hasCand) {
          singleSidedTrials.push({
            task_id: entry.task_id,
            trial_index: entry.trial_index,
            presentSide: entry.hasBase ? "baseline" : "candidate",
            missingSide: entry.hasBase ? "candidate" : "baseline",
          });
        }
      });
      singleSidedTrials.sort(function (a, b) {
        if (a.task_id !== b.task_id) return a.task_id < b.task_id ? -1 : 1;
        return a.trial_index - b.trial_index;
      });
    }
    return {
      runCount: runCount,
      expectedCount: expectedCount,
      missingRuns: missingRuns,
      complete: inferredComplete,
      explicitComplete: explicitComplete,
      hasInfraErrors: infraErrorCount > 0,
      infraErrorCount: infraErrorCount,
      contradictedCount: contradictedCount,
      pairedTrialCount: pairedTrialCount,
      singleSidedTrials: singleSidedTrials,
      singleSidedTrialCount: singleSidedTrials.length,
    };
  }

  function formatMissingRun(entry) {
    if (typeof entry === "string") return entry;
    if (!entry || typeof entry !== "object") return String(entry);
    const pieces = [];
    if (entry.task_id) pieces.push(entry.task_id);
    if (entry.agent_version) pieces.push(entry.agent_version);
    if (entry.trial_index !== undefined && entry.trial_index !== null) {
      pieces.push("trial " + entry.trial_index);
    }
    if (entry.role) pieces.push(entry.role);
    if (entry.reason) pieces.push("(" + entry.reason + ")");
    return pieces.length ? pieces.join(" · ") : safeJsonString(entry, 0);
  }

  /* --------------------------------------------------------------------------
   * Task / Trial Indexer (never drops failed, incomplete, or unpaired runs)
   * -------------------------------------------------------------------------- */

  function buildTrialIndex(bundle) {
    const config = (bundle && bundle.config) || {};
    const baseVer = config.baseline_version || null;
    const candVer = config.candidate_version || null;
    const tasksMeta = Array.isArray(bundle && bundle.tasks) ? bundle.tasks : [];
    const runs = Array.isArray(bundle && bundle.runs) ? bundle.runs : [];
    const comparisons = Array.isArray(bundle && bundle.comparisons) ? bundle.comparisons : [];
    const taskComparisons = Array.isArray(bundle && bundle.metrics && bundle.metrics.comparisons)
      ? bundle.metrics.comparisons
      : [];

    const traceById = new Map();
    for (let i = 0; i < runs.length; i++) {
      const t = runs[i];
      if (t && t.trace_id) traceById.set(t.trace_id, t);
    }

    const usedTraceIds = new Set();
    const usedRunObjs = new Set();
    const taskMap = new Map();

    function ensureTask(taskId) {
      if (!taskMap.has(taskId)) {
        taskMap.set(taskId, {
          task_id: taskId,
          title: "",
          description: "",
          split: "",
          metricsComparison: null,
          trials: new Map(),
        });
      }
      return taskMap.get(taskId);
    }

    for (let i = 0; i < tasksMeta.length; i++) {
      const tm = tasksMeta[i];
      if (!tm || !tm.id) continue;
      const entry = ensureTask(tm.id);
      entry.title = tm.title || "";
      entry.description = tm.description || "";
      entry.split = tm.split || "";
    }

    for (let i = 0; i < taskComparisons.length; i++) {
      const mc = taskComparisons[i];
      if (!mc || !mc.task_id) continue;
      const entry = ensureTask(mc.task_id);
      entry.metricsComparison = mc;
    }

    function findRunFallback(taskId, version, trialIndex) {
      for (let i = 0; i < runs.length; i++) {
        const r = runs[i];
        if (!r || usedRunObjs.has(r)) continue;
        if (r.task_id === taskId && r.trial_index === trialIndex && (!version || r.agent_version === version)) {
          return r;
        }
      }
      return null;
    }

    for (let i = 0; i < comparisons.length; i++) {
      const cmp = comparisons[i];
      if (!cmp || !cmp.task_id) continue;
      const trialIdx = typeof cmp.trial_index === "number" ? cmp.trial_index : 0;
      const taskEntry = ensureTask(cmp.task_id);
      let baseTrace = cmp.baseline_trace_id ? traceById.get(cmp.baseline_trace_id) || null : null;
      let candTrace = cmp.candidate_trace_id ? traceById.get(cmp.candidate_trace_id) || null : null;
      if (!baseTrace && baseVer) baseTrace = findRunFallback(cmp.task_id, baseVer, trialIdx);
      if (!candTrace && candVer) candTrace = findRunFallback(cmp.task_id, candVer, trialIdx);
      if (baseTrace) {
        usedRunObjs.add(baseTrace);
        if (baseTrace.trace_id) usedTraceIds.add(baseTrace.trace_id);
      }
      if (candTrace) {
        usedRunObjs.add(candTrace);
        if (candTrace.trace_id) usedTraceIds.add(candTrace.trace_id);
      }
      taskEntry.trials.set(trialIdx, {
        task_id: cmp.task_id,
        trial_index: trialIdx,
        baseline_trace_id: cmp.baseline_trace_id || (baseTrace && baseTrace.trace_id) || "",
        candidate_trace_id: cmp.candidate_trace_id || (candTrace && candTrace.trace_id) || "",
        baseline: baseTrace,
        candidate: candTrace,
        diff: cmp.diff || null,
        attribution: cmp.attribution || null,
        comparisonRecord: cmp,
      });
    }

    // Attach any remaining unpaired or uncompared runs honestly so nothing disappears.
    for (let i = 0; i < runs.length; i++) {
      const r = runs[i];
      if (!r || !r.task_id) continue;
      if (usedRunObjs.has(r) || (r.trace_id && usedTraceIds.has(r.trace_id))) continue;
      const trialIdx = typeof r.trial_index === "number" ? r.trial_index : 0;
      const taskEntry = ensureTask(r.task_id);
      if (!taskEntry.trials.has(trialIdx)) {
        taskEntry.trials.set(trialIdx, {
          task_id: r.task_id,
          trial_index: trialIdx,
          baseline_trace_id: "",
          candidate_trace_id: "",
          baseline: null,
          candidate: null,
          diff: null,
          attribution: null,
          comparisonRecord: null,
        });
      }
      const slot = taskEntry.trials.get(trialIdx);
      const isCand = candVer && r.agent_version === candVer && (!baseVer || r.agent_version !== baseVer);
      if (isCand && !slot.candidate) {
        slot.candidate = r;
        slot.candidate_trace_id = r.trace_id || "";
      } else if (!slot.baseline) {
        slot.baseline = r;
        slot.baseline_trace_id = r.trace_id || "";
      } else if (!slot.candidate) {
        slot.candidate = r;
        slot.candidate_trace_id = r.trace_id || "";
      }
      usedRunObjs.add(r);
      if (r.trace_id) usedTraceIds.add(r.trace_id);
    }

    const orderedTasks = [];
    taskMap.forEach(function (taskEntry) {
      const trialList = Array.from(taskEntry.trials.values()).sort(function (a, b) {
        return a.trial_index - b.trial_index;
      });
      if (!taskEntry.title) {
        for (let i = 0; i < trialList.length; i++) {
          const t = trialList[i].candidate || trialList[i].baseline;
          if (t && t.metadata && t.metadata.task_title) {
            taskEntry.title = String(t.metadata.task_title);
            break;
          }
        }
      }
      orderedTasks.push({
        task_id: taskEntry.task_id,
        title: taskEntry.title,
        description: taskEntry.description,
        split: taskEntry.split,
        metricsComparison: taskEntry.metricsComparison,
        trials: trialList,
      });
    });

    return orderedTasks;
  }

  /* --------------------------------------------------------------------------
   * Exact Event Sequence Alignment matching diff_engine.py EventDiff indices
   * -------------------------------------------------------------------------- */

  function sortTraceEvents(trace) {
    if (!trace || !Array.isArray(trace.events)) return [];
    return trace.events
      .map(function (ev, idx) {
        return { ev: ev, origIdx: idx };
      })
      .sort(function (a, b) {
        const sa = typeof a.ev.seq === "number" ? a.ev.seq : a.origIdx;
        const sb = typeof b.ev.seq === "number" ? b.ev.seq : b.origIdx;
        if (sa !== sb) return sa - sb;
        return a.origIdx - b.origIdx;
      })
      .map(function (item) {
        return item.ev;
      });
  }

  function alignTraceEvents(baseTrace, candTrace, diff, attribution) {
    const baseEvents = sortTraceEvents(baseTrace);
    const candEvents = sortTraceEvents(candTrace);
    const B = baseEvents.length;
    const C = candEvents.length;
    const allDiffs = diff && Array.isArray(diff.all_diffs) ? diff.all_diffs : [];
    const fd = diff && diff.first_divergence ? diff.first_divergence : null;
    const evidenceSet = new Set(
      attribution && Array.isArray(attribution.evidence_event_ids)
        ? attribution.evidence_event_ids
        : []
    );

    const hasBothTraces = Boolean(baseTrace && candTrace);
    const rows = [];

    if (!hasBothTraces) {
      const onlyBase = Boolean(baseTrace && !candTrace);
      const list = onlyBase ? baseEvents : candEvents;
      for (let i = 0; i < list.length; i++) {
        const ev = list[i];
        rows.push({
          step: i,
          key: "step-" + i,
          kind: onlyBase ? "base_only" : "cand_only",
          bi: onlyBase ? i : null,
          ci: onlyBase ? null : i,
          baseEv: onlyBase ? ev : null,
          candEv: onlyBase ? null : ev,
          diff: null,
          isFirstDiv: false,
          isEvidence: Boolean(ev && ev.event_id && evidenceSet.has(ev.event_id)),
        });
      }
      return rows;
    }

    const changedByB = new Map();
    const changedByC = new Map();
    const removedByB = new Map();
    const addedByC = new Map();

    for (let i = 0; i < allDiffs.length; i++) {
      const d = allDiffs[i];
      if (!d) continue;
      if (d.kind === "changed") {
        if (typeof d.baseline_index === "number") changedByB.set(d.baseline_index, d);
        if (typeof d.candidate_index === "number") changedByC.set(d.candidate_index, d);
      } else if (d.kind === "removed") {
        if (typeof d.baseline_index === "number") removedByB.set(d.baseline_index, d);
      } else if (d.kind === "added") {
        if (typeof d.candidate_index === "number") addedByC.set(d.candidate_index, d);
      }
    }

    const usedB = new Set();
    const usedC = new Set();
    let bi = 0;
    let ci = 0;

    function pushRow(kind, bIdx, cIdx, d) {
      const baseEv = bIdx !== null && bIdx >= 0 && bIdx < B ? baseEvents[bIdx] : null;
      const candEv = cIdx !== null && cIdx >= 0 && cIdx < C ? candEvents[cIdx] : null;
      const isEvidence = Boolean(
        (baseEv && baseEv.event_id && evidenceSet.has(baseEv.event_id)) ||
          (candEv && candEv.event_id && evidenceSet.has(candEv.event_id))
      );
      let isFirstDiv = false;
      if (fd && fd.kind !== "final_state") {
        const fed = fd.event_diff || null;
        if (fed && d && fed === d) {
          isFirstDiv = true;
        } else if (fd.kind === kind) {
          if (kind === "added" && fd.candidate_index === cIdx) isFirstDiv = true;
          else if (kind === "removed" && fd.baseline_index === bIdx) isFirstDiv = true;
          else if (
            kind === "changed" &&
            fd.baseline_index === bIdx &&
            fd.candidate_index === cIdx
          ) {
            isFirstDiv = true;
          }
        }
      }
      if (bIdx !== null) usedB.add(bIdx);
      if (cIdx !== null) usedC.add(cIdx);
      const step = rows.length;
      rows.push({
        step: step,
        key: "step-" + step,
        kind: kind,
        bi: bIdx,
        ci: cIdx,
        baseEv: baseEv,
        candEv: candEv,
        diff: d || null,
        isFirstDiv: isFirstDiv,
        isEvidence: isEvidence,
      });
    }

    let guard = 0;
    const maxIter = (B + C + 4) * 3;
    while ((bi < B || ci < C) && guard < maxIter) {
      guard++;
      while (bi < B && usedB.has(bi)) bi++;
      while (ci < C && usedC.has(ci)) ci++;
      if (bi >= B && ci >= C) break;

      if (bi < B && removedByB.has(bi)) {
        pushRow("removed", bi, null, removedByB.get(bi));
        continue;
      }
      if (ci < C && addedByC.has(ci)) {
        pushRow("added", null, ci, addedByC.get(ci));
        continue;
      }
      if (bi < B && changedByB.has(bi)) {
        const d = changedByB.get(bi);
        const tc = typeof d.candidate_index === "number" ? d.candidate_index : null;
        if (tc !== null && tc >= 0 && tc < C && !usedC.has(tc)) {
          if (ci < tc && !changedByC.has(ci)) {
            pushRow("added", null, ci, null);
            continue;
          }
          pushRow("changed", bi, tc, d);
          continue;
        }
        pushRow("changed", bi, null, d);
        continue;
      }
      if (ci < C && changedByC.has(ci)) {
        const d = changedByC.get(ci);
        const tb = typeof d.baseline_index === "number" ? d.baseline_index : null;
        if (tb !== null && tb >= 0 && tb < B && !usedB.has(tb)) {
          if (bi < tb && !changedByB.has(bi)) {
            pushRow("removed", bi, null, null);
            continue;
          }
          pushRow("changed", tb, ci, d);
          continue;
        }
        pushRow("added", null, ci, d);
        continue;
      }
      if (bi < B && ci < C) {
        pushRow("equal", bi, ci, null);
        continue;
      }
      if (bi < B) {
        pushRow("removed", bi, null, null);
        continue;
      }
      if (ci < C) {
        pushRow("added", null, ci, null);
      }
    }

    return rows;
  }

  /* --------------------------------------------------------------------------
   * Browser App State & Hash Routing
   * -------------------------------------------------------------------------- */

  const state = {
    view: "compare",
    compareEvidenceTab: "traces", // "traces" | "assertions" | "attribution" | "manifest"
    rawLayerOpen: false,
    sidebarCollapsed: false,
    sidebarMobileOpen: false,
    experiments: [],
    traces: [],
    listLoading: false,
    listError: null,
    traceLoading: false,
    traceError: null,
    selectedExpId: null,
    selectedTracePath: null,
    bundle: null,
    standaloneTrace: null,
    standaloneIndex: [],
    standaloneByKey: new Map(),
    standaloneTree: null,
    standaloneSummary: null,
    standaloneExpandedKeys: new Set(),
    standaloneSearch: "",
    standaloneCategoryFilter: "all",
    standaloneExactTypeFilter: null,
    standaloneHideNoise: false,
    standaloneDetailTab: "preview",
    standaloneLeftTab: "stream", // "stream" | "tree" (used in compact 2-pane mode < 1200px)
    standaloneTreeCollapsed: false, // wide-screen tree collapse toggle
    standaloneDrawerOpen: false,
    standaloneMetaOpen: false,
    bundleLoading: false,
    bundleError: null,
    tasksIndex: [],
    selectedTaskId: null,
    selectedTrialIndex: null,
    selectedRowKey: null,
    alignedRows: [],
    filterMode: "all", // "all" | "diff"
    rawCache: new Map(), // key: `${expId}:${traceId}` -> {loading, text, error}
    listAbort: null,
    bundleAbort: null,
    standaloneAbort: null,
    importFile: null,
    importLoading: false,
    importError: null,
    importResult: null,
    importTaskId: "",
    importAgentVersion: "",
    importTrialIndex: 0,
    annotations: [],
    annotationsSummary: null,
    annotationsLoading: false,
    annotationsError: null,
    annotationFilterCategory: "all",
    annotationFilterKind: "all",
    annotationFilterQuery: "",
    annotationOnlyUnresolved: false,
    annotationDraftFirstBad: null,
    annotationInlineOpen: false,
    annotationSaveStatus: null,
    annotationSaving: false,
  };

  function readHashState() {
    const raw = (typeof location !== "undefined" ? location.hash : "").replace(/^#/, "");
    if (!raw || raw.indexOf("=") === -1) return {};
    const params = new URLSearchParams(raw);
    const out = {};
    const view = params.get("view");
    if (view === "compare" || view === "trace" || view === "import" || view === "errors") out.view = view;
    if (params.get("exp")) out.exp = params.get("exp");
    if (params.get("trace")) out.trace = params.get("trace");
    if (params.get("task")) out.task = params.get("task");
    if (params.get("trial") !== null && params.get("trial") !== "") {
      const n = Number(params.get("trial"));
      if (Number.isInteger(n) && n >= 0) out.trial = n;
    }
    if (params.get("ev")) out.ev = params.get("ev");
    if (params.get("filter") === "diff" || params.get("filter") === "all") {
      out.filter = params.get("filter");
    }
    return out;
  }

  function buildHashHref(overrides) {
    const params = new URLSearchParams();
    const view = overrides.view !== undefined ? overrides.view : state.view;
    const exp = overrides.exp !== undefined ? overrides.exp : state.selectedExpId;
    const trace = overrides.trace !== undefined ? overrides.trace : state.selectedTracePath;
    const task = overrides.task !== undefined ? overrides.task : state.selectedTaskId;
    const trial = overrides.trial !== undefined ? overrides.trial : state.selectedTrialIndex;
    const ev = overrides.ev !== undefined ? overrides.ev : state.selectedRowKey;
    const filter = overrides.filter !== undefined ? overrides.filter : state.filterMode;
    if (view && view !== "compare") params.set("view", view);
    if (exp) params.set("exp", exp);
    if (trace) params.set("trace", trace);
    if (task) params.set("task", task);
    if (trial !== null && trial !== undefined) params.set("trial", String(trial));
    if (ev) params.set("ev", ev);
    if (filter && filter !== "all") params.set("filter", filter);
    const s = params.toString();
    return s ? "#" + s : "#top";
  }

  function syncHash() {
    if (typeof history === "undefined" || typeof location === "undefined") return;
    const next = buildHashHref({});
    if (location.hash !== next) {
      history.replaceState(null, "", next);
    }
  }

  function traceApiPath(tracePath) {
    return "./api/traces/" + String(tracePath || "").split("/").map(encodeURIComponent).join("/");
  }

  function getActiveTask() {
    for (let i = 0; i < state.tasksIndex.length; i++) {
      if (state.tasksIndex[i].task_id === state.selectedTaskId) return state.tasksIndex[i];
    }
    return state.tasksIndex[0] || null;
  }

  function getActiveTrial() {
    const task = getActiveTask();
    if (!task) return null;
    for (let i = 0; i < task.trials.length; i++) {
      if (task.trials[i].trial_index === state.selectedTrialIndex) return task.trials[i];
    }
    return task.trials[0] || null;
  }

  function ensureValidSelection(preferred) {
    const pref = preferred || {};
    if (!state.tasksIndex.length) {
      state.selectedTaskId = null;
      state.selectedTrialIndex = null;
      state.selectedRowKey = null;
      state.alignedRows = [];
      return;
    }
    const wantTask = pref.task !== undefined ? pref.task : state.selectedTaskId;
    let taskObj = null;
    for (let i = 0; i < state.tasksIndex.length; i++) {
      if (state.tasksIndex[i].task_id === wantTask) {
        taskObj = state.tasksIndex[i];
        break;
      }
    }
    if (!taskObj) taskObj = state.tasksIndex[0];
    state.selectedTaskId = taskObj.task_id;

    let wantTrial = pref.trial !== undefined ? pref.trial : state.selectedTrialIndex;
    if (pref.trial === undefined && pref.traceId && state.bundle && Array.isArray(state.bundle.runs)) {
      for (let i = 0; i < state.bundle.runs.length; i++) {
        const run = state.bundle.runs[i];
        if (run && run.trace_id === pref.traceId && typeof run.trial_index === "number") {
          wantTrial = run.trial_index;
          break;
        }
      }
    }
    let trialObj = null;
    for (let i = 0; i < taskObj.trials.length; i++) {
      if (taskObj.trials[i].trial_index === wantTrial) {
        trialObj = taskObj.trials[i];
        break;
      }
    }
    if (!trialObj) trialObj = taskObj.trials[0] || null;
    state.selectedTrialIndex = trialObj ? trialObj.trial_index : null;

    state.alignedRows = trialObj
      ? alignTraceEvents(trialObj.baseline, trialObj.candidate, trialObj.diff, trialObj.attribution)
      : [];

    const wantEv = pref.ev !== undefined ? pref.ev : state.selectedRowKey;
    let matchedRow = null;
    if (wantEv) {
      matchedRow = findRowByKeyOrEventId(wantEv);
    }
    if (!matchedRow) {
      matchedRow =
        state.alignedRows.find(function (r) {
          return r.isFirstDiv;
        }) ||
        state.alignedRows.find(function (r) {
          return r.kind !== "equal";
        }) ||
        state.alignedRows[0] ||
        null;
    }
    state.selectedRowKey = matchedRow ? matchedRow.key : null;
  }

  function findRowByKeyOrEventId(id) {
    if (!id) return null;
    for (let i = 0; i < state.alignedRows.length; i++) {
      const r = state.alignedRows[i];
      if (r.key === id) return r;
    }
    for (let i = 0; i < state.alignedRows.length; i++) {
      const r = state.alignedRows[i];
      if (
        (r.baseEv && r.baseEv.event_id === id) ||
        (r.candEv && r.candEv.event_id === id)
      ) {
        return r;
      }
    }
    return null;
  }

  function getSelectedRow() {
    if (!state.selectedRowKey) return null;
    for (let i = 0; i < state.alignedRows.length; i++) {
      if (state.alignedRows[i].key === state.selectedRowKey) return state.alignedRows[i];
    }
    return null;
  }

  function getVisibleRows() {
    if (state.filterMode === "diff") {
      return state.alignedRows.filter(function (r) {
        return r.kind !== "equal" || r.isFirstDiv || r.isEvidence;
      });
    }
    return state.alignedRows;
  }

  /* --------------------------------------------------------------------------
   * Network Layer (read-only localhost API)
   * -------------------------------------------------------------------------- */

  async function fetchJson(url, signal) {
    const res = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
      signal: signal,
    });
    const text = await res.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (_err) {
        throw new Error("接口返回了无效 JSON（HTTP " + res.status + "）");
      }
    }
    if (!res.ok) {
      const detail = data && (data.error || data.message || data.detail);
      throw new Error(
        "HTTP " + res.status + " " + (res.statusText || "") + (detail ? " " + detail : "")
      );
    }
    return data;
  }

  async function loadExperiments(opts) {
    const options = opts || {};
    if (state.listAbort) state.listAbort.abort();
    const controller = new AbortController();
    state.listAbort = controller;
    state.listLoading = true;
    state.listError = null;
    renderDirectory();
    renderStatusRegion();

    try {
      const data = await fetchJson("./api/experiments", controller.signal);
      if (controller.signal.aborted) return;
      const list = data && Array.isArray(data.experiments) ? data.experiments : [];
      state.experiments = list;
      state.listLoading = false;

      if (!list.length) {
        state.selectedExpId = null;
        state.bundle = null;
        state.bundleError = null;
        state.tasksIndex = [];
        state.alignedRows = [];
        renderAll();
        return;
      }

      const preferredExp = options.preferredExp || state.selectedExpId;
      if (options.preferredTrace || state.selectedTracePath || state.view === "import" || state.view === "trace") {
        state.bundleLoading = false;
        renderAll();
        return;
      }
      let target = list.find(function (item) {
        return item && item.id === preferredExp;
      });
      if (!target) target = list[0];
      await loadExperimentBundle(target.id, {
        preferredTask: options.preferredTask,
        preferredTrial: options.preferredTrial,
        preferredEv: options.preferredEv,
      });
    } catch (err) {
      if (err && err.name === "AbortError") return;
      state.listLoading = false;
      state.listError = err && err.message ? err.message : String(err);
      renderAll();
    }
  }

  async function loadTraces(preferredTrace, preferredEv) {
    state.traceLoading = true;
    state.traceError = null;
    renderDirectory();
    try {
      const data = await fetchJson("./api/traces");
      state.traces = data && Array.isArray(data.traces) ? data.traces : [];
      state.traceLoading = false;
      const targetPath = preferredTrace || state.selectedTracePath;
      if (targetPath && state.traces.some(function (item) { return item.path === targetPath; })) {
        await loadStandaloneTrace(targetPath, preferredEv);
      } else if (targetPath) {
        state.selectedTracePath = targetPath;
        state.traceError = "列表中未找到该 Trace 文件";
        renderAll();
      } else {
        renderAll();
      }
    } catch (err) {
      state.traceLoading = false;
      state.traceError = err && err.message ? err.message : String(err);
      renderAll();
    }
  }

  function resetStandaloneState() {
    state.standaloneTrace = null;
    state.standaloneIndex = [];
    state.standaloneByKey = new Map();
    state.standaloneTree = null;
    state.standaloneSummary = null;
    state.standaloneExpandedKeys = new Set();
    state.standaloneSearch = "";
    state.standaloneCategoryFilter = "all";
    state.standaloneExactTypeFilter = null;
    state.standaloneHideNoise = false;
    state.standaloneDetailTab = "preview";
    state.standaloneDrawerOpen = false;
    state.standaloneMetaOpen = false;
  }

  function syncStandaloneShellClass() {
    if (typeof document === "undefined" || !document.body) return;
    const isTraceRoute = state.view === "trace" || Boolean(state.standaloneTrace);
    const activeStandalone = Boolean(state.standaloneTrace);
    document.body.classList.toggle("is-standalone-trace", activeStandalone);
    const shell = document.getElementById("app-shell");
    if (shell) {
      shell.classList.toggle("is-trace-route", isTraceRoute);
      shell.classList.toggle("is-sidebar-collapsed", Boolean(state.sidebarCollapsed));
      shell.classList.toggle("is-sidebar-mobile-open", Boolean(state.sidebarMobileOpen));
    }
    const backdrop = document.getElementById("sidebar-backdrop");
    if (backdrop) {
      backdrop.hidden = !state.sidebarMobileOpen;
      backdrop.setAttribute("aria-hidden", state.sidebarMobileOpen ? "false" : "true");
    }
    const toggleBtn = document.getElementById("sidebar-toggle-btn");
    if (toggleBtn) {
      const isMobile = typeof window !== "undefined" && window.matchMedia("(max-width: 899px)").matches;
      toggleBtn.setAttribute("aria-expanded", (isMobile ? state.sidebarMobileOpen : !state.sidebarCollapsed) ? "true" : "false");
    }
    if (!activeStandalone) {
      state.standaloneDrawerOpen = false;
    }
    document.body.classList.toggle("is-standalone-rail-open", activeStandalone && Boolean(state.standaloneDrawerOpen));
  }

  async function loadStandaloneTrace(tracePath, preferredEv) {
    if (!tracePath) return;
    if (state.standaloneAbort) state.standaloneAbort.abort();
    const controller = new AbortController();
    state.standaloneAbort = controller;
    state.view = "trace";
    const prevTracePath = state.selectedTracePath;
    state.selectedTracePath = tracePath;
    state.selectedExpId = null;
    state.bundle = null;
    state.tasksIndex = [];
    state.alignedRows = [];
    resetStandaloneState();
    state.traceLoading = true;
    state.traceError = null;
    syncStandaloneShellClass();
    syncHash();
    renderDirectory();
    renderHeader();
    renderStatusRegion();
    try {
      const trace = await fetchJson(traceApiPath(tracePath), controller.signal);
      if (controller.signal.aborted) return;
      if (!trace || typeof trace !== "object" || !Array.isArray(trace.events)) {
        throw new Error("Trace JSON 缺少 events 数组");
      }
      state.standaloneTrace = trace;
      state.traceLoading = false;

      const built = buildStandaloneTraceModel(trace);
      state.standaloneIndex = built.entries;
      state.standaloneByKey = built.byKey;
      state.standaloneTree = built.tree;
      state.standaloneSummary = built.summary;
      state.standaloneExpandedKeys = defaultExpandedStandaloneKeys(built.entries, built.tree);
      state.alignedRows = built.entries.map(function (entry) {
        return {
          key: entry.key,
          step: entry.step,
          kind: "equal",
          baseEv: entry.ev,
          candEv: null,
          bi: entry.index,
          ci: null,
          diff: null,
          isFirstDiv: false,
          isEvidence: false,
        };
      });

      const wantEv = preferredEv !== undefined ? preferredEv : (prevTracePath === tracePath ? state.selectedRowKey : null);
      let initialEntry = wantEv ? findStandaloneEntry(wantEv) : null;
      if (!initialEntry && built.entries.length) {
        initialEntry =
          built.entries.find(function (e) { return e.kind === "user"; }) ||
          built.entries.find(function (e) { return e.isError; }) ||
          built.entries.find(function (e) { return !e.isNoise; }) ||
          built.entries[0];
      }
      state.selectedRowKey = initialEntry ? initialEntry.key : null;
      if (initialEntry) {
        expandStandaloneAncestors(initialEntry.key);
      }
      syncHash();
      renderAll();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      state.traceLoading = false;
      resetStandaloneState();
      state.traceError = err && err.message ? err.message : String(err);
      renderAll();
    }
  }

  async function loadExperimentBundle(expId, opts) {
    const options = opts || {};
    state.view = "compare";
    if (state.bundleAbort) state.bundleAbort.abort();
    const controller = new AbortController();
    state.bundleAbort = controller;

    state.selectedExpId = expId;
    state.selectedTracePath = null;
    resetStandaloneState();
    state.traceError = null;
    syncStandaloneShellClass();
    state.bundleLoading = true;
    state.bundleError = null;
    renderDirectory();
    renderHeader();
    renderStatusRegion();
    if (!state.bundle || state.bundle.id !== expId) {
      state.rawLayerOpen = false;
      const body = document.getElementById("article-body");
      if (body) {
        clearNode(body);
        body.appendChild(
          el("p", { className: "loading-line" }, [
            "正在读取实验 ",
            el("code", { text: expId }),
            "…",
          ])
        );
      }
    }

    try {
      const url = "./api/experiments/" + encodeURIComponent(expId);
      const bundle = await fetchJson(url, controller.signal);
      if (controller.signal.aborted) return;
      if (!bundle || typeof bundle !== "object") {
        throw new Error("实验 Bundle 为空或格式错误");
      }
      state.bundle = bundle;
      state.bundleLoading = false;
      state.tasksIndex = buildTrialIndex(bundle);
      ensureValidSelection({
        task: options.preferredTask,
        trial: options.preferredTrial,
        traceId: options.preferredTraceId,
        ev: options.preferredEv,
      });
      syncHash();
      renderAll();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      state.bundleLoading = false;
      state.bundle = null;
      state.tasksIndex = [];
      state.alignedRows = [];
      state.bundleError = err && err.message ? err.message : String(err);
      syncHash();
      renderAll();
    }
  }

  async function loadRawJsonl(expId, traceId, container) {
    const cacheKey = expId + ":" + traceId;
    const cached = state.rawCache.get(cacheKey);
    if (cached && !cached.loading && cached.text !== null) {
      renderRawJsonlContent(container, expId, traceId, cached.text, null);
      return;
    }
    clearNode(container);
    container.appendChild(el("p", { className: "muted-note", text: "正在读取原始 JSONL……" }));
    state.rawCache.set(cacheKey, { loading: true, text: null, error: null });
    try {
      const url =
        "./api/experiments/" +
        encodeURIComponent(expId) +
        "/raw/" +
        encodeURIComponent(traceId);
      const res = await fetch(url, { method: "GET", cache: "no-store" });
      const text = await res.text();
      if (!res.ok) {
        const msg =
          res.status === 404
            ? "未找到该运行的原始 JSONL 文件（HTTP 404）。"
            : "读取原始 JSONL 失败（HTTP " + res.status + " " + (res.statusText || "") + "）。";
        state.rawCache.set(cacheKey, { loading: false, text: null, error: msg });
        renderRawJsonlContent(container, expId, traceId, null, msg);
        return;
      }
      const scrubbed = scrubRawJsonl(text);
      state.rawCache.set(cacheKey, { loading: false, text: scrubbed, error: null });
      renderRawJsonlContent(container, expId, traceId, scrubbed, null);
    } catch (err) {
      const msg = "读取失败 " + (err && err.message ? err.message : String(err));
      state.rawCache.set(cacheKey, { loading: false, text: null, error: msg });
      renderRawJsonlContent(container, expId, traceId, null, msg);
    }
  }

  function scrubRawJsonl(rawText) {
    const lines = String(rawText || "").split(/\r?\n/);
    const out = [];
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (!line.trim()) continue;
      try {
        const obj = JSON.parse(line);
        out.push(JSON.stringify(scrubForDisplay(obj)));
      } catch (_err) {
        out.push(scrubText(line));
      }
    }
    return out.join("\n");
  }

  function downloadTextFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType || "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = sanitizeFilename(filename);
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () {
      URL.revokeObjectURL(url);
    }, 1500);
  }

  /* --------------------------------------------------------------------------
   * Renderers
   * -------------------------------------------------------------------------- */

  function renderAll() {
    syncWorkspaceRoute();
    syncStandaloneShellClass();
    renderDirectory();
    renderHeader();
    renderTopbarContext();
    renderStatusRegion();
    renderBody();
    renderSidenotes();
  }

  function syncWorkspaceRoute() {
    const view =
      state.view === "import"
        ? "import"
        : state.view === "errors"
          ? "errors"
          : state.view === "trace" || state.standaloneTrace
            ? "trace"
            : "compare";
    const route = document.getElementById("route-view");
    if (route) route.dataset.view = view;

    const cmpHost = document.getElementById("compare-workspace");
    const traceHost = document.getElementById("trace-workspace");
    const importHost = document.getElementById("import-workspace");
    const errorsHost = document.getElementById("errors-workspace");
    if (cmpHost) cmpHost.hidden = view !== "compare";
    if (traceHost) traceHost.hidden = view !== "trace";
    if (importHost) importHost.hidden = view !== "import";
    if (errorsHost) errorsHost.hidden = view !== "errors";

    const expSec = document.getElementById("exp-dir-section");
    const taskSec = document.getElementById("task-dir-section");
    const traceSec = document.getElementById("trace-dir-section");
    if (expSec) expSec.hidden = view !== "compare";
    if (taskSec) taskSec.hidden = view !== "compare" || !state.bundle || !state.tasksIndex.length;
    if (traceSec) traceSec.hidden = view === "compare" || view === "errors";

    const tabs = document.querySelectorAll("[data-workspace-link]");
    for (let i = 0; i < tabs.length; i++) {
      const tab = tabs[i];
      const target = tab.getAttribute("data-workspace-link");
      const active = target === view;
      tab.classList.toggle("is-active", active);
      if (active) tab.setAttribute("aria-current", "page");
      else tab.removeAttribute("aria-current");
    }
  }

  function renderTopbarContext() {
    const ctxEl = document.getElementById("topbar-context");
    if (!ctxEl) return;
    if (state.view === "import") {
      ctxEl.textContent = state.importFile ? "import · " + state.importFile.name : "import · Codex Session";
      return;
    }
    if (state.view === "errors") {
      const cnt = state.annotations.length;
      ctxEl.textContent = "errors · " + cnt + " 条标注";
      return;
    }
    if (state.view === "trace" || state.standaloneTrace) {
      if (state.standaloneTrace) {
        const count = Array.isArray(state.standaloneTrace.events) ? state.standaloneTrace.events.length : 0;
        ctxEl.textContent = "trace · " + (state.standaloneTrace.trace_id || state.selectedTracePath || "—") + " · " + count + " 事件";
      } else if (state.traceLoading && state.selectedTracePath) {
        ctxEl.textContent = "trace · 读取中…";
      } else {
        ctxEl.textContent = "trace · " + state.traces.length + " 条记录";
      }
      return;
    }
    if (state.bundle) {
      const trial = getActiveTrial();
      const parts = ["compare", state.bundle.id || "—"];
      if (trial) parts.push(trial.task_id + "/t" + trial.trial_index);
      ctxEl.textContent = parts.join(" · ");
      return;
    }
    ctxEl.textContent = state.listLoading ? "正在读取实验列表…" : "compare · 未选择实验";
  }

  function renderStatusRegion() {
    const region = document.getElementById("status-region");
    if (!region) return;
    clearNode(region);
    if (state.listLoading && state.view === "compare") {
      region.appendChild(el("p", { className: "muted-note", text: "正在刷新实验目录…" }));
    } else if (state.listError && state.view === "compare") {
      region.appendChild(
        el("div", { className: "note-strip is-bad" }, [
          "无法读取实验列表 ",
          state.listError,
          " ",
          el("button", {
            type: "button",
            className: "text-btn",
            text: "重试",
            on: {
              click: function () {
                loadExperiments();
              },
            },
          }),
        ])
      );
    } else if (state.bundleError && state.view === "compare") {
      region.appendChild(
        el("div", { className: "note-strip is-bad" }, [
          "无法读取实验 ",
          el("code", { text: state.selectedExpId || "" }),
          " ",
          state.bundleError,
          " ",
          el("button", {
            type: "button",
            className: "text-btn",
            text: "重试",
            on: {
              click: function () {
                if (state.selectedExpId) loadExperimentBundle(state.selectedExpId);
                else loadExperiments();
              },
            },
          }),
        ])
      );
    } else if (state.traceError && state.view !== "compare") {
      region.appendChild(
        el("div", { className: "note-strip is-bad" }, [
          "无法读取独立 Trace ",
          el("code", { text: state.selectedTracePath || "" }),
          " ",
          state.traceError,
          " ",
          el("button", {
            type: "button",
            className: "text-btn",
            text: "重试",
            on: {
              click: function () {
                if (state.selectedTracePath) loadStandaloneTrace(state.selectedTracePath);
                else loadTraces();
              },
            },
          }),
        ])
      );
    }
  }

  function renderHeader() {
    const titleEl = document.getElementById("page-title");
    const metaEl = document.getElementById("page-meta");
    const badgeEl = document.getElementById("cmp-header-badge");

    if (state.view === "import") {
      document.title = "导入 Codex Session · trace-attribution";
      if (badgeEl) badgeEl.hidden = true;
      return;
    }

    if (state.view === "trace" || state.standaloneTrace) {
      const trace = state.standaloneTrace;
      document.title = ((trace && trace.trace_id) || "Trace Explorer") + " · trace-attribution";
      if (badgeEl) badgeEl.hidden = true;
      return;
    }

    if (!titleEl || !metaEl) return;

    if (state.bundle) {
      const b = state.bundle;
      const comp = computeCompleteness(b);
      const prov = b.provenance || {};
      const gate = b.metrics && b.metrics.gate;
      const gateText =
        gate && typeof gate.passed === "boolean"
          ? gate.passed
            ? comp.complete
              ? "门禁通过"
              : "门禁通过（矩阵不完整）"
            : "门禁未通过"
          : "门禁未判定";
      const gateCls =
        gate && typeof gate.passed === "boolean"
          ? gate.passed && comp.complete
            ? "stx-status-ok"
            : gate.passed
              ? "stx-status-warn"
              : "stx-status-bad"
          : "stx-status-neutral";
      const countText =
        comp.expectedCount !== null
          ? comp.runCount + "/" + comp.expectedCount
          : String(comp.runCount);
      const statusText = EXP_STATUS_LABEL[b.status] || b.status || "未知状态";
      const heading = b.title || b.id || "未命名实验";
      titleEl.textContent = heading;
      document.title = heading + " · trace-attribution";
      if (badgeEl) {
        badgeEl.hidden = false;
        badgeEl.className = "stx-status-pill " + gateCls;
        badgeEl.textContent = gateText;
      }
      metaEl.textContent = [
        "ID " + (b.id || "—"),
        "创建于 " + formatUtc(b.created_at),
        "状态 " + statusText,
        "模型 " + (prov.model || "未记录"),
        "运行 " +
          countText +
          (comp.complete
            ? "（完整）"
            : comp.singleSidedTrialCount > 0
              ? "（不完整，含单侧试验）"
              : "（不完整）"),
      ].join(" · ");
      return;
    }

    titleEl.textContent = "实验对比工作台";
    document.title = "实验对比工作台 · trace-attribution";
    if (badgeEl) badgeEl.hidden = true;
    if (state.listLoading || state.bundleLoading) {
      metaEl.textContent = "正在读取本地实验档案…";
    } else if (state.listError || state.bundleError) {
      metaEl.textContent = "数据读取失败，请检查本地只读服务后重试";
    } else if (!state.experiments.length) {
      metaEl.textContent = "当前目录暂无实验记录";
    } else {
      metaEl.textContent = "请从左侧目录选择实验记录";
    }
  }

  function renderDirectory() {
    const expListEl = document.getElementById("experiment-list");
    const taskSecEl = document.getElementById("task-dir-section");
    const taskListEl = document.getElementById("task-nav-list");
    const traceListEl = document.getElementById("trace-nav-list");
    if (!expListEl || !taskSecEl || !taskListEl || !traceListEl) return;

    clearNode(expListEl);
    if (state.listLoading && !state.experiments.length) {
      expListEl.appendChild(el("p", { className: "muted-note", text: "正在读取实验列表……" }));
    } else if (state.listError && !state.experiments.length) {
      expListEl.appendChild(el("p", { className: "muted-note ink-bad", text: "列表加载失败" }));
    } else if (!state.experiments.length) {
      expListEl.appendChild(el("p", { className: "muted-note", text: "暂无实验记录。" }));
    } else {
      for (let i = 0; i < state.experiments.length; i++) {
        const item = state.experiments[i];
        const isActive = item.id === state.selectedExpId;
        const countLabel =
          typeof item.expected_run_count === "number"
            ? (item.run_count || 0) + "/" + item.expected_run_count
            : String(item.run_count || 0);
        const passLabel =
          typeof item.pass_count === "number" ? "通过 " + item.pass_count : "";
        const gateLabel =
          item.gate_passed === true
            ? "门禁过"
            : item.gate_passed === false
              ? "门禁拦"
              : "未判定";
        const gateCls =
          item.gate_passed === true
            ? "ink-ok"
            : item.gate_passed === false
              ? "ink-bad"
              : "ink-muted";
        const href = buildHashHref({ view: "compare", exp: item.id, trace: "", task: "", trial: null, ev: "" });
        const link = el("a", {
          className: "dir-entry-title",
          text: item.title || item.id,
          attrs: {
            href: href,
            "aria-current": isActive ? "page" : false,
          },
          on: {
            click: function (e) {
              e.preventDefault();
              loadExperimentBundle(item.id);
              collapseMobileDrawers();
            },
          },
        });
        const metaLine = el("span", { className: "dir-entry-meta" }, [
          formatShortDate(item.created_at),
          " · ",
          EXP_STATUS_LABEL[item.status] || item.status || "?",
          " · ",
          countLabel,
          passLabel ? " · " + passLabel : "",
          " · ",
          el("span", { className: gateCls, text: gateLabel }),
          item.model ? el("span", { text: " · " + item.model }) : null,
          item.error ? el("span", { className: "ink-bad", text: " · " + scrubText(item.error) }) : null,
        ]);
        expListEl.appendChild(
          el("div", { className: "dir-entry" + (isActive ? " is-active" : "") }, [
            link,
            metaLine,
          ])
        );
      }
    }

    clearNode(taskListEl);
    if (!state.bundle || !state.tasksIndex.length || state.view !== "compare") {
      taskSecEl.hidden = true;
    } else {
      taskSecEl.hidden = false;
      const activeTrial = getActiveTrial();
      for (let i = 0; i < state.tasksIndex.length; i++) {
        const task = state.tasksIndex[i];
        const mc = task.metricsComparison;
        const cmpMeta = classifyTaskComparison(mc, task);
        const statusTag = cmpMeta.shortLabel;
        const statusCls = cmpMeta.cls;

      const head = el("div", { className: "dir-task-head" }, [
        el("code", { text: task.task_id }),
        statusTag ? el("span", { className: "ink-tag " + statusCls, text: " · " + statusTag }) : null,
      ]);

      const trialsRow = el("div", { className: "dir-task-trials" });
      for (let j = 0; j < task.trials.length; j++) {
        const tr = task.trials[j];
        const isCurrent =
          activeTrial &&
          activeTrial.task_id === tr.task_id &&
          activeTrial.trial_index === tr.trial_index;
        const bSt = evaluateTraceStatus(tr.baseline);
        const cSt = evaluateTraceStatus(tr.candidate);
        const href = buildHashHref({
          task: tr.task_id,
          trial: tr.trial_index,
          ev: "",
        });
        trialsRow.appendChild(
          el("a", {
            className: "dir-trial-link" + (isCurrent ? " is-active" : ""),
            text: "t" + tr.trial_index + " [" + bSt.symbol + "→" + cSt.symbol + "]",
            title:
              tr.task_id +
              " trial " +
              tr.trial_index +
              " 基线 " +
              bSt.text +
              " → 候选 " +
              cSt.text,
            attrs: {
              href: href,
              "aria-current": isCurrent ? "true" : false,
            },
            on: {
              click: function (e) {
                e.preventDefault();
                selectTaskTrial(tr.task_id, tr.trial_index, true);
                collapseMobileDrawers();
              },
            },
          })
        );
      }
        taskListEl.appendChild(el("div", { className: "dir-task-group" }, [head, trialsRow]));
      }
    }

    clearNode(traceListEl);
    if (state.traceLoading && !state.traces.length) {
      traceListEl.appendChild(el("p", { className: "muted-note", text: "正在读取 Trace 列表……" }));
    } else if (state.traceError && !state.traces.length) {
      traceListEl.appendChild(el("p", { className: "muted-note ink-bad", text: "Trace 列表加载失败" }));
    } else if (!state.traces.length) {
      traceListEl.appendChild(el("p", { className: "muted-note", text: "暂无独立 Trace。" }));
    } else {
      for (let i = 0; i < state.traces.length; i++) {
        const item = state.traces[i] || {};
        const path = item.path || "";
        const isActive = path === state.selectedTracePath;
        const title = item.trace_id || path;
        const meta = [
          item.task_id || "未标注任务",
          item.agent_version || "未标注版本",
          typeof item.event_count === "number" ? item.event_count + " 事件" : "",
        ].filter(Boolean).join(" · ");
        traceListEl.appendChild(
          el("div", { className: "dir-entry" + (isActive ? " is-active" : "") }, [
            el("a", {
              className: "dir-entry-title",
              text: title,
              attrs: { href: buildHashHref({ view: "trace", trace: path, exp: "", task: "", trial: null, ev: "" }), "aria-current": isActive ? "page" : false },
              on: {
                click: function (e) {
                  e.preventDefault();
                  loadStandaloneTrace(path);
                  collapseMobileDrawers();
                },
              },
            }),
            el("span", { className: "dir-entry-meta", text: meta }),
          ])
        );
      }
    }
  }

  function formatFileSize(bytes) {
    if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function clearImportFile() {
    state.importFile = null;
    state.importError = null;
    state.importResult = null;
    renderTopbarContext();
    renderBody();
  }

  function setImportFile(file) {
    if (!file) return;
    state.importFile = file;
    state.importError = null;
    state.importResult = null;
    renderTopbarContext();
    renderBody();
  }

  async function submitCodexImport() {
    const file = state.importFile;
    if (!file || state.importLoading) return;
    state.importLoading = true;
    state.importError = null;
    state.importResult = null;
    renderBody();
    try {
      const content = await file.text();
      const trialValue = Number(state.importTrialIndex);
      const payload = {
        filename: file.name,
        content: content,
        task_id: state.importTaskId.trim() || undefined,
        agent_version: state.importAgentVersion.trim() || undefined,
        trial_index: Number.isInteger(trialValue) && trialValue >= 0 ? trialValue : 0,
      };
      const res = await fetch("./api/traces/import/codex", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(payload),
      });
      const text = await res.text();
      let data = null;
      try { data = text ? JSON.parse(text) : null; } catch (_err) { data = null; }
      if (!res.ok) {
        throw new Error((data && (data.error || data.message)) || ("HTTP " + res.status));
      }
      state.importResult = data || {};
      state.importLoading = false;
      const importedPath = data && data.path;
      if (importedPath && !state.traces.some(function (item) { return item.path === importedPath; })) {
        state.traces = state.traces.concat([{
          path: importedPath,
          trace_id: data.trace_id,
          task_id: data.task_id,
          agent_version: data.agent_version,
          event_count: data.event_count,
        }]);
      }
      renderDirectory();
      renderTopbarContext();
      renderBody();
    } catch (err) {
      state.importLoading = false;
      state.importError = scrubText(err && err.message ? err.message : String(err));
      renderBody();
    }
  }

  function renderImportWorkspace() {
    const file = state.importFile;
    const result = state.importResult || {};
    const done = Boolean(state.importResult && state.importResult.path);
    const step1Done = Boolean(file || done);
    const step2Done = Boolean(done);
    const step3Done = Boolean(done);
    const step1Cls = step1Done ? "is-done" : "is-current";
    const step2Cls = step2Done ? "is-done" : file ? "is-current" : "";
    const step3Cls = step3Done ? "is-done" : state.importLoading ? "is-current" : "";

    const stepper = el("div", { className: "import-stepper", attrs: { "aria-label": "导入步骤" } }, [
      el("div", { className: "import-step-pill " + step1Cls }, [
        el("span", { className: "import-step-num", text: step1Done ? "✓" : "1" }),
        el("span", { text: "选择文件" }),
      ]),
      el("div", { className: "import-step-pill " + step2Cls }, [
        el("span", { className: "import-step-num", text: step2Done ? "✓" : "2" }),
        el("span", { text: "填写元数据" }),
      ]),
      el("div", { className: "import-step-pill " + step3Cls }, [
        el("span", { className: "import-step-num", text: step3Done ? "✓" : "3" }),
        el("span", { text: "确认导入" }),
      ]),
    ]);

    const dropzone = el("div", {
      className: "import-dropzone",
      on: {
        dragover: function (e) { e.preventDefault(); dropzone.classList.add("is-dragover"); },
        dragleave: function () { dropzone.classList.remove("is-dragover"); },
        drop: function (e) {
          e.preventDefault();
          dropzone.classList.remove("is-dragover");
          if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) setImportFile(e.dataTransfer.files[0]);
        },
      },
    }, [
      el("strong", { text: "拖拽或选择 Codex rollout / session 文件" }),
      el("input", {
        type: "file",
        className: "import-file-input",
        attrs: { accept: ".jsonl,.ndjson,.json", "aria-label": "选择 Codex 会话文件" },
        on: { change: function (e) { setImportFile(e.target.files && e.target.files[0]); } },
      }),
      el("p", { className: "import-dropzone-hint", text: "支持 .jsonl、.ndjson、.json。文件仅在本机解析并脱敏写入 data-dir/imports。" }),
    ]);

    const step1Children = [
      el("div", { className: "import-step-head" }, [
        el("h2", { className: "import-step-title", text: "1. 选择文件" }),
        file
          ? el("span", { className: "stx-status-pill stx-status-ok", text: "已选择" })
          : el("span", { className: "stx-status-pill stx-status-neutral", text: "必选" }),
      ]),
      dropzone,
    ];
    if (file) {
      step1Children.push(
        el("div", { className: "import-file-meta" }, [
          el("span", { text: file.name + (file.size ? " · " + formatFileSize(file.size) : "") }),
          el("button", {
            type: "button",
            className: "stx-link-btn",
            text: "清除重选",
            on: { click: clearImportFile },
          }),
        ])
      );
    }

    const fields = el("div", { className: "import-fields" }, [
      el("div", { className: "import-field" }, [
        el("label", { attrs: { for: "import-task-id" }, text: "task_id（可选）" }),
        el("input", {
          id: "import-task-id",
          className: "import-input",
          value: state.importTaskId,
          attrs: { placeholder: "默认使用文件名" },
          on: {
            input: function (e) {
              state.importTaskId = e.target.value;
              const sum = document.getElementById("import-confirm-summary");
              if (sum) sum.textContent = formatImportConfirmText();
            },
          },
        }),
      ]),
      el("div", { className: "import-field" }, [
        el("label", { attrs: { for: "import-agent-version" }, text: "agent_version（可选）" }),
        el("input", {
          id: "import-agent-version",
          className: "import-input",
          value: state.importAgentVersion,
          attrs: { placeholder: "例如 codex-cli" },
          on: {
            input: function (e) {
              state.importAgentVersion = e.target.value;
              const sum = document.getElementById("import-confirm-summary");
              if (sum) sum.textContent = formatImportConfirmText();
            },
          },
        }),
      ]),
      el("div", { className: "import-field" }, [
        el("label", { attrs: { for: "import-trial-index" }, text: "trial_index" }),
        el("input", {
          id: "import-trial-index",
          className: "import-input",
          type: "number",
          value: String(state.importTrialIndex),
          attrs: { min: "0", step: "1" },
          on: {
            input: function (e) {
              state.importTrialIndex = e.target.value;
              const sum = document.getElementById("import-confirm-summary");
              if (sum) sum.textContent = formatImportConfirmText();
            },
          },
        }),
      ]),
    ]);

    function formatImportConfirmText() {
      const fName = state.importFile ? state.importFile.name : "未选文件";
      const tId = state.importTaskId.trim() || "默认（文件名）";
      const ver = state.importAgentVersion.trim() || "默认";
      const tr = Number.isInteger(Number(state.importTrialIndex)) && Number(state.importTrialIndex) >= 0 ? Number(state.importTrialIndex) : 0;
      return "文件 " + fName + " · task_id=" + tId + " · agent_version=" + ver + " · trial_index=" + tr;
    }

    const wizardCard = el("section", { className: "import-card", attrs: { "aria-label": "Codex 导入向导" } }, [
      stepper,
      el("div", { className: "import-step-section" }, step1Children),
      el("div", { className: "import-step-section" }, [
        el("div", { className: "import-step-head" }, [
          el("h2", { className: "import-step-title", text: "2. 填写元数据（可选）" }),
          el("span", { className: "stx-status-pill stx-status-neutral", text: "留空使用默认值" }),
        ]),
        fields,
      ]),
      el("div", { className: "import-step-section" }, [
        el("div", { className: "import-step-head" }, [
          el("h2", { className: "import-step-title", text: "3. 确认导入" }),
        ]),
        el("div", { className: "import-confirm-bar" }, [
          el("span", { id: "import-confirm-summary", className: "import-confirm-meta", text: formatImportConfirmText() }),
          el("button", {
            type: "button",
            className: "stx-btn stx-btn-primary",
            text: state.importLoading ? "正在解析与脱敏…" : "解析并保存 Trace",
            attrs: { disabled: !file || state.importLoading },
            on: { click: submitCodexImport },
          }),
        ]),
      ]),
    ]);

    const children = [
      el("header", { className: "import-header" }, [
        el("div", { className: "cmp-header-kicker-row" }, [
          el("span", { className: "stx-kicker", text: "CODEX IMPORT" }),
        ]),
        el("h1", { className: "import-title", text: "导入 Codex Session" }),
        el("p", { className: "import-sub", text: "将本地 Codex rollout 文件转换为脱敏后的单条 Trace JSON，完成后可在 Trace Explorer 中检索事件树、工具调用与上下文变化。" }),
      ]),
      wizardCard,
    ];

    if (state.importError) {
      children.push(
        el("div", { className: "import-error-panel", role: "alert" }, [
          el("strong", { text: "导入失败" }),
          el("pre", { text: state.importError }),
        ])
      );
    }

    if (done) {
      const openHref = buildHashHref({ view: "trace", trace: result.path, exp: "", task: "", trial: null, ev: "" });
      const redaction = result.redaction && typeof result.redaction === "object" ? result.redaction : null;
      const typeCounts = result.event_type_counts && typeof result.event_type_counts === "object" ? result.event_type_counts : null;
      const summaryChildren = [
        el("div", { className: "import-summary-head" }, [
          el("h2", { className: "import-summary-title", text: "导入完成" }),
          el("div", { className: "import-summary-actions" }, [
            el("button", {
              type: "button",
              className: "stx-btn",
              text: "继续导入",
              on: { click: clearImportFile },
            }),
            el("a", {
              className: "stx-btn stx-btn-primary",
              text: "打开 Trace Explorer",
              attrs: { href: openHref },
              on: {
                click: function (e) {
                  e.preventDefault();
                  loadStandaloneTrace(result.path);
                },
              },
            }),
          ]),
        ]),
        el("div", { className: "import-stat-grid" }, [
          el("div", { className: "import-stat" }, [el("div", { className: "import-stat-k", text: "trace_id" }), el("div", { className: "import-stat-v", text: result.trace_id || "—" })]),
          el("div", { className: "import-stat" }, [el("div", { className: "import-stat-k", text: "events" }), el("div", { className: "import-stat-v", text: String(result.event_count || 0) })]),
          el("div", { className: "import-stat" }, [el("div", { className: "import-stat-k", text: "format" }), el("div", { className: "import-stat-v", text: result.input_format || "—" })]),
          redaction
            ? el("div", { className: "import-stat" }, [el("div", { className: "import-stat-k", text: "redacted" }), el("div", { className: "import-stat-v", text: String(redaction.total || 0) + " 项" })])
            : null,
          el("div", { className: "import-stat" }, [el("div", { className: "import-stat-k", text: "saved path" }), el("div", { className: "import-stat-v", text: result.path })]),
        ]),
      ];
      if (typeCounts) {
        const typeKeys = Object.keys(typeCounts);
        if (typeKeys.length) {
          summaryChildren.push(
            el(
              "div",
              { className: "import-type-chips", attrs: { "aria-label": "事件类型分布" } },
              typeKeys.map(function (k) {
                return el("span", { className: "import-type-chip", text: k + ": " + typeCounts[k] });
              })
            )
          );
        }
      }
      children.push(el("section", { className: "import-summary-card" }, summaryChildren));
    }

    return el("div", { className: "import-workspace" }, children);
  }

  function renderTraceWorkspaceEmpty() {
    return el("div", { className: "stx-empty-state" }, [
      el("div", { className: "stx-empty-card" }, [
        el("h1", { text: "Trace Explorer" }),
        el("p", {
          text: state.traces.length
            ? "从左侧 Trace Library 选择一条独立 Trace 查看事件树、时间流与脱敏详情。"
            : "当前目录暂无独立 Trace JSON。可以先导入本地 Codex Session 文件。",
        }),
        el("div", { className: "stx-empty-card-actions" }, [
          el("a", {
            className: "stx-btn stx-btn-primary",
            text: "导入 Codex Session",
            attrs: { href: buildHashHref({ view: "import", trace: "", exp: "", task: "", trial: null, ev: "" }) },
            on: {
              click: function (e) {
                e.preventDefault();
                switchWorkspace("import");
              },
            },
          }),
          el("button", {
            type: "button",
            className: "stx-btn",
            text: "刷新 Trace Library",
            on: {
              click: function () {
                loadTraces(state.selectedTracePath, state.selectedRowKey);
              },
            },
          }),
        ]),
      ]),
    ]);
  }

  const EA_PRESET_CATEGORIES = [
    "unit_mismatch",
    "tool_routing",
    "tool_args",
    "context_missing",
    "loop_or_cost",
    "infra_noise",
    "prompt_instruction",
    "policy_violation",
    "other",
  ];

  const EA_SEVERITY_LABEL = { high: "高", medium: "中", low: "低" };

  function findAnnotationByTargetKey(targetKey) {
    for (let i = 0; i < state.annotations.length; i++) {
      if (state.annotations[i] && state.annotations[i].target_key === targetKey) {
        return state.annotations[i];
      }
    }
    return null;
  }

  async function loadAnnotations() {
    state.annotationsLoading = true;
    state.annotationsError = null;
    try {
      const resp = await fetch("./api/annotations", { cache: "no-store" });
      const data = await resp.json().catch(function () { return {}; });
      if (!resp.ok) {
        throw new Error((data && data.error) || "HTTP " + resp.status);
      }
      state.annotations = Array.isArray(data.annotations) ? data.annotations : [];
      state.annotationsSummary = data.summary || null;
    } catch (err) {
      state.annotationsError = err && err.message ? err.message : String(err);
    } finally {
      state.annotationsLoading = false;
      renderTopbarContext();
      if (state.view === "errors" || state.bundle || state.standaloneTrace) {
        renderBody();
      }
    }
  }

  async function saveAnnotation(payload) {
    const targetKey =
      payload.target_kind === "experiment_run"
        ? "exp:" + (payload.experiment_id || "") + ":" + (payload.trace_id || "")
        : "trace:" + (payload.trace_path || "");
    state.annotationSaving = true;
    state.annotationSaveStatus = null;
    try {
      const resp = await fetch("./api/annotations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(function () { return {}; });
      if (!resp.ok) {
        throw new Error((data && data.error) || "HTTP " + resp.status);
      }
      const saved = data.annotation;
      if (saved && saved.target_key) {
        state.annotations = state.annotations.filter(function (a) { return a.target_key !== saved.target_key; });
        state.annotations.unshift(saved);
        if (state.annotationDraftFirstBad && state.annotationDraftFirstBad.targetKey === saved.target_key) {
          state.annotationDraftFirstBad = null;
        }
      }
      if (data.summary) state.annotationsSummary = data.summary;
      state.annotationSaveStatus = {
        targetKey: (saved && saved.target_key) || targetKey,
        text: data.created ? "已新增标注（rev " + saved.revision + "）" : "已更新标注（rev " + saved.revision + "）",
        isError: false,
      };
      renderTopbarContext();
      renderBody();
      return saved;
    } catch (err) {
      state.annotationSaveStatus = {
        targetKey: targetKey,
        text: "保存失败：" + (err && err.message ? err.message : String(err)),
        isError: true,
      };
      renderBody();
      return null;
    } finally {
      state.annotationSaving = false;
    }
  }

  async function removeAnnotation(targetKey) {
    state.annotationSaving = true;
    state.annotationSaveStatus = null;
    try {
      const resp = await fetch("./api/annotations/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_key: targetKey }),
      });
      const data = await resp.json().catch(function () { return {}; });
      if (!resp.ok) {
        throw new Error((data && data.error) || "HTTP " + resp.status);
      }
      state.annotations = state.annotations.filter(function (a) { return a.target_key !== targetKey; });
      if (state.annotationDraftFirstBad && state.annotationDraftFirstBad.targetKey === targetKey) {
        state.annotationDraftFirstBad = null;
      }
      if (data.summary) state.annotationsSummary = data.summary;
      state.annotationSaveStatus = {
        targetKey: targetKey,
        text: "已删除标注（已写入删除修订）",
        isError: false,
      };
      renderTopbarContext();
      renderBody();
      return true;
    } catch (err) {
      state.annotationSaveStatus = {
        targetKey: targetKey,
        text: "删除失败：" + (err && err.message ? err.message : String(err)),
        isError: true,
      };
      renderBody();
      return false;
    } finally {
      state.annotationSaving = false;
    }
  }

  function renderAnnotationForm(opts) {
    const targetKey = opts.targetKey;
    const existing = findAnnotationByTargetKey(targetKey);
    const draft = state.annotationDraftFirstBad && state.annotationDraftFirstBad.targetKey === targetKey
      ? state.annotationDraftFirstBad
      : null;

    const listId = "ea-cat-presets-" + targetKey.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 40);
    const datalist = el("datalist", { id: listId }, EA_PRESET_CATEGORIES.map(function (c) {
      return el("option", { attrs: { value: c } });
    }));

    const catInput = el("input", {
      type: "text",
      className: "ea-input",
      attrs: { list: listId, placeholder: "如 unit_mismatch 或自定义", maxlength: "64" },
    });
    catInput.value = existing ? (existing.category || "") : "other";

    const sevSelect = el("select", { className: "ea-select" }, [
      el("option", { attrs: { value: "high" }, text: "高 (high)" }),
      el("option", { attrs: { value: "medium" }, text: "中 (medium)" }),
      el("option", { attrs: { value: "low" }, text: "低 (low)" }),
    ]);
    sevSelect.value = existing && existing.severity ? existing.severity : "medium";

    const eventInput = el("input", {
      type: "text",
      className: "ea-input mono",
      attrs: { placeholder: "可选，点选或填写首错事件 ID", maxlength: "256" },
    });
    eventInput.value = draft
      ? (draft.eventId || "")
      : (existing && existing.first_bad_event_id ? existing.first_bad_event_id : "");

    const noteInput = el("textarea", {
      className: "ea-textarea",
      attrs: { placeholder: "Open Coding 备注：具体哪里出错（如：把 12000 cents 写成 12000 CNY）", maxlength: "2000" },
    });
    noteInput.value = existing && existing.open_code ? existing.open_code : "";

    const resolvedCheck = el("input", { type: "checkbox" });
    resolvedCheck.checked = Boolean(existing && existing.resolved);

    const card = el("div", { className: "ea-card" }, [
      el("div", { className: "cmp-diag-head" }, [
        el("div", { className: "ea-ann-badges" }, [
          el("strong", { text: opts.title || "Open Coding 标注" }),
          existing
            ? el("span", { className: "stx-status-pill stx-status-ok", text: "已标注 · rev " + existing.revision })
            : el("span", { className: "stx-status-pill stx-status-neutral", text: "未标注" }),
          existing && existing.resolved
            ? el("span", { className: "stx-status-pill stx-status-ok", text: "已修复" })
            : null,
        ]),
        el("button", {
          type: "button",
          className: "stx-link-btn",
          text: "查看错误分析汇总 →",
          on: { click: function () { switchWorkspace("errors"); } },
        }),
      ]),
      datalist,
      el("div", { className: "ea-form-grid" }, [
        el("div", { className: "ea-field" }, [el("label", { text: "失败类别（支持自定义）" }), catInput]),
        el("div", { className: "ea-field" }, [el("label", { text: "严重级别" }), sevSelect]),
        el("div", { className: "ea-field" }, [el("label", { text: "首错事件 ID" }), eventInput]),
      ]),
      el("div", { className: "ea-field" }, [el("label", { text: "Open Coding 备注" }), noteInput]),
    ]);

    if (Array.isArray(opts.quickEvents) && opts.quickEvents.length > 0) {
      const quickSelect = el("select", { className: "ea-select" }, [
        el("option", { attrs: { value: "" }, text: "快速选择首错事件…" }),
      ]);
      for (let i = 0; i < opts.quickEvents.length; i++) {
        const qe = opts.quickEvents[i];
        quickSelect.appendChild(
          el("option", {
            attrs: { value: qe.event_id || "" },
            text: "#" + qe.seq + " · " + qe.type + " (" + qe.event_id + ")",
          })
        );
      }
      quickSelect.addEventListener("change", function () {
        if (quickSelect.value) eventInput.value = quickSelect.value;
      });
      card.appendChild(el("div", { className: "ea-field" }, [quickSelect]));
    }

    const saveStatus =
      state.annotationSaveStatus && state.annotationSaveStatus.targetKey === targetKey
        ? state.annotationSaveStatus
        : null;
    const actions = el("div", { className: "ea-form-actions" }, [
      el("div", { className: "ea-actions-left" }, [
        el("label", { className: "ea-check" }, [resolvedCheck, el("span", { text: "标记已在后续版本修复" })]),
        saveStatus && saveStatus.text
          ? el("span", {
              className: saveStatus.isError ? "ink-bad" : "ink-ok",
              text: saveStatus.text,
            })
          : null,
      ]),
      el("div", { className: "ea-actions-right" }, [
        existing
          ? el("button", {
              type: "button",
              className: "stx-btn stx-btn-xs",
              text: "删除标注",
              on: {
                click: function () {
                  removeAnnotation(targetKey);
                },
              },
            })
          : null,
        el("button", {
          type: "button",
          className: "stx-btn stx-btn-xs stx-btn-primary",
          text: state.annotationSaving ? "保存中…" : (existing ? "更新标注" : "保存标注"),
          on: {
            click: function () {
              const evId = eventInput.value.trim() || null;
              let evSeq = draft && draft.eventId === evId ? draft.seq : (existing && existing.first_bad_event_id === evId ? existing.first_bad_event_seq : null);
              let evType = draft && draft.eventId === evId ? draft.type : (existing && existing.first_bad_event_id === evId ? existing.first_bad_event_type : null);
              if (evId && Array.isArray(opts.quickEvents)) {
                for (let i = 0; i < opts.quickEvents.length; i++) {
                  if (opts.quickEvents[i].event_id === evId) {
                    evSeq = opts.quickEvents[i].seq;
                    evType = opts.quickEvents[i].type;
                    break;
                  }
                }
              }
              saveAnnotation({
                target_kind: opts.targetKind,
                experiment_id: opts.experimentId || null,
                task_id: opts.taskId || null,
                trace_id: opts.traceId || null,
                trace_path: opts.tracePath || null,
                agent_version: opts.agentVersion || null,
                first_bad_event_id: evId,
                first_bad_event_seq: typeof evSeq === "number" ? evSeq : null,
                first_bad_event_type: evType || null,
                category: catInput.value.trim(),
                open_code: noteInput.value.trim(),
                severity: sevSelect.value,
                resolved: resolvedCheck.checked,
              });
            },
          },
        }),
      ]),
    ]);
    card.appendChild(actions);
    return card;
  }

  function renderSubprojectBDiagnostics(b, task, trial) {
    const summary = b.diagnostics_summary || null;
    const mc = task ? task.metricsComparison : null;
    const fbd = trial && trial.diff ? trial.diff.first_behavioral_divergence : null;
    const fd = trial && trial.diff ? trial.diff.first_divergence : null;
    const invs = trial && Array.isArray(trial.invariants) ? trial.invariants : [];
    const spikes = trial && Array.isArray(trial.spike_alerts) ? trial.spike_alerts : [];
    const allChecks = invs.concat(spikes);

    const card = el("div", { className: "cmp-diag-card", attrs: { "aria-label": "过程诊断与小样本统计" } }, [
      el("div", { className: "cmp-diag-head" }, [
        el("h3", { className: "sub-heading", text: "行为分叉、不变量与小样本诊断" }),
        summary
          ? el("div", { className: "cmp-diag-pills" }, [
              el("span", { className: "stx-status-pill " + (summary.repeat_loop_count > 0 ? "stx-status-warn" : "stx-status-neutral"), text: "循环 " + summary.repeat_loop_count }),
              el("span", { className: "stx-status-pill " + (summary.step_spike_count > 0 ? "stx-status-warn" : "stx-status-neutral"), text: "步数突增 " + summary.step_spike_count }),
              el("span", { className: "stx-status-pill " + (summary.usage_spike_count > 0 ? "stx-status-warn" : "stx-status-neutral"), text: "用量突增 " + summary.usage_spike_count }),
              el("span", { className: "stx-status-pill " + (summary.invariant_blocking_failure_count > 0 ? "stx-status-bad" : (summary.invariant_warning_count > 0 ? "stx-status-warn" : "stx-status-ok")), text: "阻断 " + summary.invariant_blocking_failure_count + " / 告警 " + summary.invariant_warning_count }),
            ])
          : null,
      ]),
    ]);

    if (mc) {
      const warnParts = [];
      if (mc.baseline && mc.baseline.sample_size_warning) warnParts.push("基线: " + mc.baseline.sample_size_warning);
      if (mc.candidate && mc.candidate.sample_size_warning) warnParts.push("候选: " + mc.candidate.sample_size_warning);
      if (warnParts.length) {
        card.appendChild(
          el("div", { className: "note-strip is-warn" }, [
            el("strong", { text: "小样本不确定性提示 " }),
            warnParts.join(" · "),
          ])
        );
      }
    }

    if (fbd || fd) {
      card.appendChild(
        el("div", { className: "muted-note" }, [
          el("strong", { text: "首个行为分歧：" }),
          fbd ? fbd.summary : "无非锚点事件差异（仅锚点或配置变更）",
        ])
      );
    }

    if (allChecks.length) {
      const grid = el("div", { className: "cmp-diag-list" });
      for (let i = 0; i < allChecks.length; i++) {
        const chk = allChecks[i];
        const cls = chk.passed ? "" : (chk.blocking ? " is-err" : " is-warn");
        const pillCls = chk.passed ? "stx-status-ok" : (chk.blocking ? "stx-status-bad" : "stx-status-warn");
        const pillText = chk.passed ? "通过" : (chk.blocking ? "阻断" : "告警");
        grid.appendChild(
          el("div", { className: "cmp-diag-item" + cls }, [
            el("div", { className: "cmp-diag-item-head" }, [
              el("span", { className: "mono", text: chk.name }),
              el("span", { className: "stx-status-pill " + pillCls, text: pillText }),
            ]),
            el("div", { className: "muted-note", text: chk.message || "" }),
          ])
        );
      }
      card.appendChild(grid);
    }

    return card;
  }

  function renderErrorsWorkspace() {
    const summary = state.annotationsSummary || {
      total_count: 0,
      unresolved_count: 0,
      resolved_count: 0,
      category_count: 0,
      categories: [],
      by_target_kind: { experiment_run: 0, standalone_trace: 0 },
    };

    const host = el("div", { className: "ea-root" }, [
      el("div", { className: "ea-header" }, [
        el("div", {}, [
          el("span", { className: "stx-kicker", text: "ERROR ANALYSIS" }),
          el("h1", { className: "cmp-title", text: "错误分析与失败分类汇总" }),
          el("p", { className: "cmp-meta mono", text: "数据源：<data-dir>/annotations.jsonl（追加式脱敏日志，同时聚合实验运行与独立非 MCP Trace）" }),
        ]),
        el("div", { className: "ea-actions-right" }, [
          el("button", {
            type: "button",
            className: "stx-btn",
            text: state.annotationsLoading ? "刷新中…" : "刷新标注",
            on: { click: function () { loadAnnotations(); } },
          }),
          el("a", {
            className: "stx-btn",
            href: "./api/annotations/export",
            text: "导出 JSONL",
            attrs: { download: "annotations.jsonl" },
          }),
        ]),
      ]),
    ]);

    if (state.annotationsError) {
      host.appendChild(el("div", { className: "note-strip is-bad", text: "读取标注失败：" + state.annotationsError }));
    }

    host.appendChild(el("div", { className: "ea-kpi-grid" }, [
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "已标注总数" }),
        el("span", { className: "cmp-kpi-value", text: String(summary.total_count || 0) }),
        el("span", { className: "cmp-kpi-sub", text: "已修复 " + (summary.resolved_count || 0) }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "未修复" }),
        el("span", { className: "cmp-kpi-value " + ((summary.unresolved_count || 0) > 0 ? "ink-warn" : "ink-ok"), text: String(summary.unresolved_count || 0) }),
        el("span", { className: "cmp-kpi-sub", text: "待跟进或回归验证" }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "失败类别数" }),
        el("span", { className: "cmp-kpi-value", text: String(summary.category_count || 0) }),
        el("span", { className: "cmp-kpi-sub", text: "Axial Coding 聚类" }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "来源构成" }),
        el("span", { className: "cmp-kpi-value", text: (summary.by_target_kind.experiment_run || 0) + " / " + (summary.by_target_kind.standalone_trace || 0) }),
        el("span", { className: "cmp-kpi-sub", text: "实验运行 / 独立 Trace" }),
      ]),
    ]));

    // Axial Coding bar chart
    const distCard = el("div", { className: "ea-card" }, [
      el("div", { className: "cmp-diag-head" }, [
        el("h2", { className: "sub-heading", text: "失败分类分布（点击类别筛选）" }),
        state.annotationFilterCategory !== "all"
          ? el("button", {
              type: "button",
              className: "stx-link-btn",
              text: "清除类别筛选",
              on: { click: function () { state.annotationFilterCategory = "all"; renderBody(); } },
            })
          : null,
      ]),
    ]);
    const cats = Array.isArray(summary.categories) ? summary.categories : [];
    if (!cats.length) {
      distCard.appendChild(el("p", { className: "muted-note", text: "暂无标注数据。你可以在「实验对比」或「Trace Explorer」中对任意运行写下 Open Coding 备注并分类。" }));
    } else {
      const list = el("div", { className: "ea-dist-list" });
      for (let i = 0; i < cats.length; i++) {
        const c = cats[i];
        const pct = Math.round((c.ratio || 0) * 100);
        const active = state.annotationFilterCategory === c.category;
        const fill = el("div", { className: "ea-dist-fill" });
        fill.style.width = Math.max(4, pct) + "%";
        list.appendChild(
          el("button", {
            type: "button",
            className: "ea-dist-row" + (active ? " is-active" : ""),
            on: {
              click: function () {
                state.annotationFilterCategory = active ? "all" : c.category;
                renderBody();
              },
            },
          }, [
            el("span", { className: "mono", text: c.category }),
            el("div", { className: "ea-dist-track" }, [fill]),
            el("span", { className: "ea-dist-count mono", text: c.count + " (" + pct + "%)" }),
          ])
        );
      }
      distCard.appendChild(list);
    }
    host.appendChild(distCard);

    // Filter bar
    const kindSel = el("select", { className: "ea-select" }, [
      el("option", { attrs: { value: "all" }, text: "全部来源" }),
      el("option", { attrs: { value: "experiment_run" }, text: "实验运行" }),
      el("option", { attrs: { value: "standalone_trace" }, text: "独立 Trace" }),
    ]);
    kindSel.value = state.annotationFilterKind;
    kindSel.addEventListener("change", function () {
      state.annotationFilterKind = kindSel.value;
      renderBody();
    });

    const catSel = el("select", { className: "ea-select" }, [
      el("option", { attrs: { value: "all" }, text: "全部类别" }),
    ]);
    for (let i = 0; i < cats.length; i++) {
      catSel.appendChild(el("option", { attrs: { value: cats[i].category }, text: cats[i].category + " (" + cats[i].count + ")" }));
    }
    catSel.value = state.annotationFilterCategory;
    catSel.addEventListener("change", function () {
      state.annotationFilterCategory = catSel.value;
      renderBody();
    });

    const listWrap = el("div", { className: "ea-ann-list" });
    function fillFilteredList() {
      clearNode(listWrap);
      const q = state.annotationFilterQuery.trim().toLowerCase();
      const filtered = state.annotations.filter(function (a) {
        if (state.annotationFilterKind !== "all" && a.target_kind !== state.annotationFilterKind) return false;
        if (state.annotationFilterCategory !== "all" && a.category !== state.annotationFilterCategory) return false;
        if (state.annotationOnlyUnresolved && a.resolved) return false;
        if (q) {
          const hay = [a.open_code, a.category, a.task_id, a.trace_id, a.experiment_id, a.trace_path, a.first_bad_event_id].join(" ").toLowerCase();
          if (hay.indexOf(q) === -1) return false;
        }
        return true;
      });

      if (!filtered.length) {
        listWrap.appendChild(el("p", { className: "muted-note", text: state.annotations.length ? "当前筛选条件下无匹配标注。" : "还没有任何错误分析标注。" }));
        return;
      }
      for (let i = 0; i < filtered.length; i++) {
        const a = filtered[i];
        const sevCls = a.severity === "high" ? "stx-status-bad" : (a.severity === "low" ? "stx-status-neutral" : "stx-status-warn");
        const jumpBtn = el("button", {
          type: "button",
          className: "stx-btn stx-btn-xs",
          text: a.target_kind === "experiment_run" ? "打开实验" : "打开 Trace",
          on: {
            click: function () {
              if (a.target_kind === "experiment_run" && a.experiment_id) {
                state.view = "compare";
                loadExperimentBundle(a.experiment_id, {
                  preferredTask: a.task_id || undefined,
                  preferredTraceId: a.trace_id || undefined,
                  preferredEv: a.first_bad_event_id || undefined,
                });
              } else if (a.trace_path) {
                state.view = "trace";
                loadStandaloneTrace(a.trace_path, a.first_bad_event_id || undefined);
              }
            },
          },
        });
        const toggleResolvedBtn = el("button", {
          type: "button",
          className: "stx-btn stx-btn-xs",
          text: a.resolved ? "标为未修复" : "标为已修复",
          on: {
            click: function () {
              saveAnnotation({
                target_kind: a.target_kind,
                experiment_id: a.experiment_id || null,
                task_id: a.task_id || null,
                trace_id: a.trace_id || null,
                trace_path: a.trace_path || null,
                agent_version: a.agent_version || null,
                first_bad_event_id: a.first_bad_event_id || null,
                first_bad_event_seq: typeof a.first_bad_event_seq === "number" ? a.first_bad_event_seq : null,
                first_bad_event_type: a.first_bad_event_type || null,
                category: a.category,
                open_code: a.open_code,
                severity: a.severity || "medium",
                resolved: !a.resolved,
              });
            },
          },
        });
        listWrap.appendChild(
          el("article", { className: "ea-ann-item" + (a.resolved ? " is-resolved" : "") }, [
            el("div", { className: "ea-ann-top" }, [
              el("div", { className: "ea-ann-badges" }, [
                el("span", { className: "stx-status-pill stx-status-neutral mono", text: a.category }),
                el("span", { className: "stx-status-pill " + sevCls, text: "级别 " + (EA_SEVERITY_LABEL[a.severity] || a.severity || "中") }),
                el("span", { className: "stx-status-pill " + (a.resolved ? "stx-status-ok" : "stx-status-neutral"), text: a.resolved ? "已修复" : "未修复" }),
                el("span", { className: "muted-note mono", text: a.target_kind === "experiment_run" ? "实验运行" : "独立 Trace" }),
              ]),
              el("div", { className: "ea-actions-right" }, [
                jumpBtn,
                toggleResolvedBtn,
                el("button", {
                  type: "button",
                  className: "stx-btn stx-btn-xs",
                  text: "删除",
                  on: { click: function () { removeAnnotation(a.target_key); } },
                }),
              ]),
            ]),
            el("p", { className: "ea-ann-code", text: a.open_code || "" }),
            el("div", { className: "ea-ann-meta mono" }, [
              a.experiment_id ? el("span", { text: "exp=" + a.experiment_id }) : null,
              a.task_id ? el("span", { text: "task=" + a.task_id }) : null,
              a.trace_id ? el("span", { text: "trace=" + a.trace_id }) : null,
              a.trace_path ? el("span", { text: "path=" + a.trace_path }) : null,
              a.first_bad_event_id ? el("span", { text: "首错=" + a.first_bad_event_id + (a.first_bad_event_type ? " (" + a.first_bad_event_type + ")" : "") }) : null,
              a.updated_at ? el("span", { text: a.updated_at }) : null,
            ]),
          ])
        );
      }
    }

    const searchInput = el("input", {
      type: "search",
      className: "ea-input",
      attrs: { placeholder: "搜索备注 / task_id / trace_id…" },
    });
    searchInput.value = state.annotationFilterQuery;
    searchInput.addEventListener("input", function () {
      state.annotationFilterQuery = searchInput.value;
      fillFilteredList();
    });

    const unresolvedCheck = el("input", { type: "checkbox" });
    unresolvedCheck.checked = state.annotationOnlyUnresolved;
    unresolvedCheck.addEventListener("change", function () {
      state.annotationOnlyUnresolved = unresolvedCheck.checked;
      fillFilteredList();
    });

    host.appendChild(el("div", { className: "ea-filter-bar" }, [
      kindSel,
      catSel,
      searchInput,
      el("label", { className: "ea-check" }, [unresolvedCheck, el("span", { text: "仅看未修复" })]),
    ]));

    fillFilteredList();
    host.appendChild(listWrap);
    return host;
  }

  function renderBody() {
    const view =
      state.view === "import"
        ? "import"
        : state.view === "errors"
          ? "errors"
          : state.view === "trace" || state.standaloneTrace
            ? "trace"
            : "compare";

    if (view === "errors") {
      const errorsHost = document.getElementById("errors-workspace");
      if (errorsHost) {
        clearNode(errorsHost);
        errorsHost.appendChild(renderErrorsWorkspace());
      }
      return;
    }

    if (view === "import") {
      const importHost = document.getElementById("import-workspace");
      if (importHost) {
        clearNode(importHost);
        importHost.appendChild(renderImportWorkspace());
      }
      return;
    }

    if (view === "trace") {
      const traceHost = document.getElementById("trace-workspace");
      if (!traceHost) return;
      clearNode(traceHost);
      if (state.traceLoading && !state.standaloneTrace && state.selectedTracePath) {
        traceHost.appendChild(
          el("div", { className: "stx-empty-state" }, [
            el("div", { className: "stx-empty-card" }, [
              el("h1", { text: "正在读取 Trace…" }),
              el("p", { className: "mono", text: state.selectedTracePath }),
            ]),
          ])
        );
        return;
      }
      if (state.standaloneTrace) {
        traceHost.appendChild(renderStandaloneTraceSection(state.standaloneTrace));
        return;
      }
      traceHost.appendChild(renderTraceWorkspaceEmpty());
      return;
    }

    const body = document.getElementById("article-body");
    if (!body) return;
    clearNode(body);

    if (state.listLoading && !state.experiments.length) {
      body.appendChild(
        el("div", { className: "cmp-layer" }, [
          el("p", { className: "loading-line" }, [
            "正在读取 ",
            el("code", { text: "GET /api/experiments" }),
            "…",
          ]),
        ])
      );
      return;
    }

    if (state.listError && !state.experiments.length) {
      body.appendChild(
        el("section", { className: "cmp-layer" }, [
          el("h2", { className: "section-heading", text: "无法连接实验接口" }),
          el("p", {
            className: "prose",
            text: "未能读取 GET /api/experiments，请确认本地只读服务已启动。",
          }),
          el("pre", { text: state.listError }),
          el("div", { className: "details-actions" }, [
            el("button", {
              type: "button",
              className: "stx-btn stx-btn-primary",
              text: "重新请求实验列表",
              on: {
                click: function () {
                  loadExperiments();
                },
              },
            }),
          ]),
        ])
      );
      return;
    }

    if (!state.experiments.length) {
      body.appendChild(
        el("section", { className: "cmp-layer" }, [
          el("h2", { className: "section-heading", text: "暂无实验记录" }),
          el("p", {
            className: "prose",
            text: "当前目录暂无实验记录。生成实验目录后点击刷新，或切换到 Trace Explorer / 导入 Codex 查看单条轨迹。",
          }),
          el("pre", {
            text: "python -m trace_attribution.cli serve --data-dir out --host 127.0.0.1 --port 8765",
          }),
          el("div", { className: "details-actions" }, [
            el("button", {
              type: "button",
              className: "stx-btn stx-btn-primary",
              text: "刷新目录",
              on: {
                click: function () {
                  loadExperiments();
                },
              },
            }),
            el("button", {
              type: "button",
              className: "stx-btn",
              text: "导入 Codex Session",
              on: {
                click: function () {
                  switchWorkspace("import");
                },
              },
            }),
          ]),
        ])
      );
      return;
    }

    if (state.bundleLoading && !state.bundle) {
      body.appendChild(
        el("div", { className: "cmp-layer" }, [
          el("p", { className: "loading-line" }, [
            "正在读取 ",
            el("code", { text: "GET /api/experiments/" + (state.selectedExpId || "") }),
            "…",
          ]),
        ])
      );
      return;
    }

    if (state.bundleError || !state.bundle) {
      body.appendChild(
        el("section", { className: "cmp-layer" }, [
          el("h2", { className: "section-heading", text: "实验数据加载失败" }),
          el("p", {
            className: "prose",
            text: "读取当前实验 Bundle 失败。",
          }),
          el("pre", { text: state.bundleError || "未知错误" }),
        ])
      );
      return;
    }

    const b = state.bundle;
    body.appendChild(renderConclusionLayer(b));
    body.appendChild(renderEvidenceLayer(b));
    body.appendChild(renderRawLayer(b));
  }

  /* --------------------------------------------------------------------------
   * Standalone Trace Explorer Helpers & Renderer (isolated from experiment UI)
   * -------------------------------------------------------------------------- */

  const STX_NOISE_TYPES = new Set([
    "agent.item_completed",
    "agent.token_count",
    "agent.token_usage_record",
    "agent.turn_context",
    "agent.world_state",
    "agent.thread_settings_applied",
    "agent.configuration_update",
    "agent.inter_agent_communication_metadata",
  ]);

  const STX_REASONING_TYPE_RE = /(?:^|[._/:-])(?:reasoning|agent_reasoning|thinking|thought|redacted_thinking|cot|chain_of_thought)(?:$|[._/:-])/i;
  const STX_REASONING_HIDDEN_TEXT = "[已隐藏私有推理字段]";
  const STX_REASONING_BLOCKED_KEYS = new Set([
    "text",
    "content",
    "summary",
    "message",
    "output",
    "response",
    "final_response",
    "result",
    "raw",
    "thought",
    "thinking",
    "reasoning",
    "reasoning_content",
    "chain_of_thought",
    "thought_signature",
    "private_thought",
    "internal_reasoning",
    "hidden_reasoning",
    "cot",
  ]);

  const STX_KIND_META = {
    user: { label: "USER", zh: "用户消息", category: "conversation", cls: "stx-kind-user" },
    assistant: { label: "ASSISTANT", zh: "助手消息", category: "conversation", cls: "stx-kind-assistant" },
    generation: { label: "MODEL", zh: "模型生成", category: "conversation", cls: "stx-kind-assistant" },
    tool_call: { label: "TOOL CALL", zh: "工具调用", category: "tool", cls: "stx-kind-tool-call" },
    tool_result: { label: "TOOL RESULT", zh: "工具结果", category: "tool", cls: "stx-kind-tool-result" },
    command: { label: "COMMAND", zh: "命令执行", category: "tool", cls: "stx-kind-command" },
    file_change: { label: "FILE CHANGE", zh: "文件变更", category: "tool", cls: "stx-kind-file" },
    reasoning: { label: "REASONING", zh: "私有推理", category: "reasoning", cls: "stx-kind-reasoning" },
    error: { label: "ERROR", zh: "错误", category: "error", cls: "stx-kind-error" },
    lifecycle: { label: "SPAN", zh: "生命周期", category: "lifecycle", cls: "stx-kind-lifecycle" },
    noise: { label: "META", zh: "运行元信息", category: "noise", cls: "stx-kind-noise" },
    other: { label: "EVENT", zh: "事件", category: "other", cls: "stx-kind-other" },
  };

  const STX_SUMMARY_ORDER = [
    { key: "user", label: "user" },
    { key: "assistant", label: "assistant" },
    { key: "generation", label: "model" },
    { key: "tool_call", label: "tool.call" },
    { key: "tool_result", label: "tool.result" },
    { key: "command", label: "command" },
    { key: "file_change", label: "file.change" },
    { key: "reasoning", label: "reasoning" },
    { key: "error", label: "error" },
  ];

  function classifyStandaloneEvent(ev) {
    const typeRaw = ev && typeof ev.type === "string" ? ev.type.trim() : "";
    const lower = typeRaw.toLowerCase();
    const outcome = ev && typeof ev.outcome === "string" ? ev.outcome.trim().toLowerCase() : "";
    const isErrOutcome = outcome === "error" || outcome === "timeout" || outcome === "failed" || outcome === "fail";

    let kind = "other";
    if (lower === "user.message" || lower === "user_message" || lower === "user/message") {
      kind = "user";
    } else if (
      lower === "assistant.message" ||
      lower === "assistant_message" ||
      lower === "assistant/message" ||
      lower === "agent.message" ||
      lower === "agent_message" ||
      lower === "model.message"
    ) {
      kind = "assistant";
    } else if (lower === "model.generation") {
      kind = "generation";
    } else if (lower === "tool.call" || lower === "tool_call" || lower === "mcp_tool_call" || lower === "function_call") {
      kind = "tool_call";
    } else if (lower === "tool.result" || lower === "tool_result" || lower === "mcp_tool_result" || lower === "function_call_output") {
      kind = "tool_result";
    } else if (lower === "command.execution" || lower === "command_execution" || lower === "shell_command" || lower === "exec_command") {
      kind = "command";
    } else if (lower === "file.change" || lower === "file_change" || lower === "patch_apply") {
      kind = "file_change";
    } else if (STX_REASONING_TYPE_RE.test(lower)) {
      kind = "reasoning";
    } else if (lower === "error" || lower === "agent.error" || lower === "runtime.error") {
      kind = "error";
    } else if (
      lower === "session.start" ||
      lower === "session.end" ||
      lower === "turn.start" ||
      lower === "turn.end" ||
      lower === "step.start" ||
      lower === "step.end"
    ) {
      kind = "lifecycle";
    } else if (STX_NOISE_TYPES.has(lower)) {
      kind = "noise";
    }

    const meta = STX_KIND_META[kind] || STX_KIND_META.other;
    const isError = kind === "error" || isErrOutcome;
    const isNoise = kind === "noise" && !isError;
    const isReasoning = kind === "reasoning";
    return {
      kind: kind,
      label: meta.label,
      zh: meta.zh,
      category: meta.category,
      cls: meta.cls,
      type: typeRaw || "event",
      isError: isError,
      isNoise: isNoise,
      isReasoning: isReasoning,
    };
  }

  function scrubReasoningPayloadValue(value, stats, depth) {
    if (depth === undefined) depth = 0;
    if (depth > 8) return value;
    if (!value || typeof value !== "object") return value;
    if (Array.isArray(value)) {
      return value.map(function (item) {
        return scrubReasoningPayloadValue(item, stats, depth + 1);
      });
    }
    const out = {};
    const keys = Object.keys(value);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const lower = k.toLowerCase();
      const v = value[k];
      if (STX_REASONING_BLOCKED_KEYS.has(lower) && v !== null && v !== undefined && v !== "") {
        if (stats) stats.hiddenReasoningCount = (stats.hiddenReasoningCount || 0) + 1;
        out[k] = STX_REASONING_HIDDEN_TEXT;
        continue;
      }
      out[k] = scrubReasoningPayloadValue(v, stats, depth + 1);
    }
    return out;
  }

  function scrubStandaloneEventPayload(ev, stats) {
    const rawPayload = ev && ev.payload && typeof ev.payload === "object" ? ev.payload : {};
    const localStats = stats || { hiddenReasoningCount: 0, redactedSecretCount: 0 };
    const cls = classifyStandaloneEvent(ev);
    let scrubbed = scrubForDisplay(rawPayload, localStats);
    if (cls.isReasoning) {
      scrubbed = scrubReasoningPayloadValue(scrubbed, localStats, 0);
      if (localStats.hiddenReasoningCount === 0 && rawPayload.redacted === true) {
        localStats.hiddenReasoningCount = 1;
      }
    }
    return scrubbed;
  }

  function scrubStandaloneTraceForExport(trace) {
    if (!trace || typeof trace !== "object") return scrubForDisplay(trace);
    const out = {};
    const keys = Object.keys(trace);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      if (k === "events" && Array.isArray(trace.events)) {
        out.events = trace.events.map(function (ev) {
          if (!ev || typeof ev !== "object") return scrubForDisplay(ev);
          const evCopy = scrubForDisplay(ev);
          evCopy.payload = scrubStandaloneEventPayload(ev);
          return evCopy;
        });
      } else {
        out[k] = scrubForDisplay(trace[k]);
      }
    }
    return out;
  }

  function parseEventTimestampMs(ev) {
    if (!ev || typeof ev.timestamp !== "string" || !ev.timestamp.trim()) return null;
    const ms = Date.parse(ev.timestamp);
    return Number.isFinite(ms) ? ms : null;
  }

  function formatRelOffset(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) return "—";
    if (ms < 1000) return "+" + Math.round(ms) + "ms";
    const totalSec = ms / 1000;
    if (totalSec < 60) return "+" + totalSec.toFixed(totalSec < 10 ? 2 : 1) + "s";
    const wholeSec = Math.floor(totalSec);
    const hrs = Math.floor(wholeSec / 3600);
    const mins = Math.floor((wholeSec % 3600) / 60);
    const secs = wholeSec % 60;
    const pad = function (n) { return String(n).padStart(2, "0"); };
    if (hrs > 0) return "+" + hrs + ":" + pad(mins) + ":" + pad(secs);
    return "+" + pad(mins) + ":" + pad(secs);
  }

  function formatSpanDuration(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) return "未记录";
    if (ms < 1000) return Math.round(ms) + " ms";
    const totalSec = ms / 1000;
    if (totalSec < 60) return totalSec.toFixed(2) + " s";
    const wholeSec = Math.round(totalSec);
    const hrs = Math.floor(wholeSec / 3600);
    const mins = Math.floor((wholeSec % 3600) / 60);
    const secs = wholeSec % 60;
    if (hrs > 0) return hrs + "h " + mins + "m " + secs + "s";
    return mins + "m " + secs + "s";
  }

  function formatCompactClock(iso) {
    if (!iso || typeof iso !== "string") return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const pad = function (n) { return String(n).padStart(2, "0"); };
    return (
      pad(d.getUTCHours()) + ":" + pad(d.getUTCMinutes()) + ":" + pad(d.getUTCSeconds()) +
      "." + String(d.getUTCMilliseconds()).padStart(3, "0")
    );
  }

  function stxCompactText(val, maxLen) {
    const limit = maxLen === undefined ? 120 : maxLen;
    if (val === undefined || val === null) return "";
    let str;
    if (typeof val === "string") {
      str = val.replace(/\s+/g, " ").trim();
    } else {
      try {
        str = JSON.stringify(val);
      } catch (_err) {
        str = String(val);
      }
    }
    if (str.length > limit) return str.slice(0, limit - 1) + "…";
    return str;
  }

  function stxExtractFilePaths(p) {
    const paths = [];
    if (!p || typeof p !== "object") return paths;
    if (Array.isArray(p.paths)) {
      for (let i = 0; i < p.paths.length; i++) {
        if (p.paths[i]) paths.push(String(p.paths[i]));
      }
    }
    if (!paths.length && Array.isArray(p.changes)) {
      for (let i = 0; i < p.changes.length; i++) {
        const c = p.changes[i];
        if (typeof c === "string" && c) paths.push(c);
        else if (c && typeof c === "object" && (c.path || c.file)) {
          paths.push(String(c.path || c.file));
        }
      }
    } else if (!paths.length && p.changes && typeof p.changes === "object") {
      Object.keys(p.changes).forEach(function (k) {
        if (k) paths.push(k);
      });
    }
    return paths;
  }

  function stxSumUsage(usage) {
    if (!usage || typeof usage !== "object") return null;
    if (typeof usage.total_tokens === "number" && Number.isFinite(usage.total_tokens)) {
      return usage.total_tokens;
    }
    let total = 0;
    let seen = false;
    const keys = ["input_tokens", "output_tokens", "prompt_tokens", "completion_tokens"];
    for (let i = 0; i < keys.length; i++) {
      const v = usage[keys[i]];
      if (typeof v === "number" && Number.isFinite(v)) {
        total += v;
        seen = true;
      }
    }
    return seen ? total : null;
  }

  function summarizeStandaloneEvent(ev, clsInput, cleanPayloadInput) {
    const cls = clsInput || classifyStandaloneEvent(ev);
    const p = cleanPayloadInput !== undefined ? cleanPayloadInput : scrubStandaloneEventPayload(ev);
    const payload = p && typeof p === "object" ? p : {};

    let title = cls.type;
    let subtype = "";
    let preview = "";

    if (cls.kind === "reasoning") {
      subtype = payload.phase ? String(payload.phase) : "";
      preview = "已隐藏私有推理内容" + (payload.reason ? " (" + String(payload.reason) + ")" : "");
      return { title: "reasoning", subtype: subtype, preview: preview };
    }

    if (cls.kind === "user") {
      const txt = payload.text || payload.message || payload.content || payload.input || "";
      preview = stxCompactText(txt, 140) || "（空用户消息）";
      return { title: cls.type, subtype: payload.phase ? String(payload.phase) : "", preview: preview };
    }

    if (cls.kind === "assistant" || cls.kind === "generation") {
      subtype = payload.model ? String(payload.model) : (payload.phase ? String(payload.phase) : "");
      const txt = payload.text || payload.output || payload.response || payload.content || payload.message || "";
      preview = stxCompactText(txt, 140) || (payload.input ? "in: " + stxCompactText(payload.input, 120) : "（空输出）");
      return { title: cls.type, subtype: subtype, preview: preview };
    }

    if (cls.kind === "command") {
      const cmd = payload.command || (payload.args && payload.args.command) || "";
      const exitPart = payload.exit_code !== undefined && payload.exit_code !== null ? "exit " + payload.exit_code : "";
      subtype = [payload.phase, exitPart].filter(Boolean).join(" · ");
      const out = payload.error || payload.stderr || payload.output || "";
      preview = cmd
        ? "$ " + stxCompactText(cmd, 110) + (out ? "  →  " + stxCompactText(out, 60) : "")
        : stxCompactText(out, 130) || "命令执行";
      return { title: "command", subtype: subtype, preview: preview };
    }

    if (cls.kind === "tool_call") {
      const toolName = payload.tool || payload.name || payload.tool_name || "tool";
      subtype = payload.server ? String(payload.server) + "/" + String(toolName) : String(toolName);
      const argsVal = payload.arguments !== undefined ? payload.arguments : (payload.args !== undefined ? payload.args : payload.input);
      preview = argsVal !== undefined ? stxCompactText(argsVal, 130) : (payload.call_id ? "call_id=" + String(payload.call_id) : "");
      return { title: String(toolName), subtype: payload.server ? String(payload.server) : "", preview: preview };
    }

    if (cls.kind === "tool_result") {
      const toolName = payload.tool || payload.name || "";
      subtype = toolName ? String(toolName) : (payload.phase ? String(payload.phase) : "");
      if (payload.error !== undefined && payload.error !== null && payload.error !== "") {
        preview = "error: " + stxCompactText(payload.error, 130);
      } else {
        const resVal = payload.result !== undefined ? payload.result : payload.output;
        preview = resVal !== undefined ? stxCompactText(resVal, 130) : "（无返回值）";
      }
      return { title: toolName ? String(toolName) + " result" : cls.type, subtype: payload.server ? String(payload.server) : "", preview: preview };
    }

    if (cls.kind === "file_change") {
      const paths = stxExtractFilePaths(payload);
      subtype = paths.length ? (paths.length === 1 ? paths[0] : paths.length + " 个文件") : (payload.phase ? String(payload.phase) : "");
      if (paths.length) {
        const kinds = Array.isArray(payload.changes)
          ? payload.changes.map(function (c) {
              if (c && typeof c === "object" && c.path) {
                return (c.kind ? String(c.kind) + " " : "") + String(c.path);
              }
              return "";
            }).filter(Boolean)
          : [];
        preview = stxCompactText(kinds.length ? kinds.join(", ") : paths.join(", "), 140);
      } else if (payload.diff || payload.patch) {
        preview = stxCompactText(payload.diff || payload.patch, 140);
      } else {
        preview = "文件变更";
      }
      return { title: "file.change", subtype: paths.length ? paths.length + " files" : "", preview: preview };
    }

    if (cls.kind === "error") {
      const code = payload.error_code || payload.code || payload.http_status || payload.status_code || "";
      subtype = code ? String(code) : (payload.phase ? String(payload.phase) : "");
      const errVal = payload.error !== undefined ? payload.error : payload.message;
      preview = stxCompactText(errVal, 140) || "错误事件";
      return { title: cls.type, subtype: subtype, preview: preview };
    }

    if (cls.kind === "lifecycle") {
      const parts = [];
      if (payload.model) parts.push("model=" + payload.model);
      if (payload.cli_version) parts.push(payload.cli_version);
      if (payload.turn !== undefined) parts.push("turn=" + payload.turn);
      if (payload.step !== undefined) parts.push("step=" + payload.step);
      if (payload.reason) parts.push("reason=" + payload.reason);
      const uValRaw = stxSumUsage(ev && ev.usage);
      const uVal = uValRaw !== null ? uValRaw : stxSumUsage(payload.usage);
      if (uVal !== null) parts.push(uVal + " tok");
      if (!parts.length && payload.session_id) parts.push("session=" + stxCompactText(payload.session_id, 24));
      return { title: cls.type, subtype: payload.codex_type && payload.codex_type !== cls.type ? String(payload.codex_type) : "", preview: parts.join(" · ") };
    }

    // Generic / noise / other events
    if (payload.codex_type) subtype = String(payload.codex_type);
    const rawFallback = payload.raw && typeof payload.raw === "object" ? payload.raw : payload;
    const keys = Object.keys(rawFallback).filter(function (k) {
      return k !== "codex_type" && k !== "item_type" && k !== "phase";
    });
    if (payload.text !== undefined) preview = stxCompactText(payload.text, 120);
    else if (payload.query !== undefined) preview = "query=" + stxCompactText(payload.query, 100);
    else if (rawFallback.query !== undefined) preview = "query=" + stxCompactText(rawFallback.query, 100);
    else if (keys.length) {
      preview = keys.slice(0, 3).map(function (k) {
        return k + "=" + stxCompactText(rawFallback[k], 34);
      }).join(" · ");
    }
    return { title: title, subtype: subtype, preview: preview || "无摘要" };
  }

  function buildStandaloneEventTree(entries) {
    const nodesByKey = new Map();
    const order = [];
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      nodesByKey.set(e.key, {
        key: e.key,
        entry: e,
        parentKey: null,
        children: [],
        depth: 0,
        descendantCount: 0,
        hasErrorInSubtree: e.isError,
      });
      order.push(e.key);
    }

    const roots = [];
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      const node = nodesByKey.get(e.key);
      const wantParentKey = e.parentKey;
      if (wantParentKey && wantParentKey !== e.key && nodesByKey.has(wantParentKey)) {
        // Guard against cycles in malformed parent_event_id chains.
        let cursor = wantParentKey;
        let createsCycle = false;
        const guard = new Set([e.key]);
        while (cursor) {
          if (guard.has(cursor)) {
            createsCycle = true;
            break;
          }
          guard.add(cursor);
          const pNode = nodesByKey.get(cursor);
          cursor = pNode ? pNode.parentKey : null;
        }
        if (!createsCycle) {
          const parentNode = nodesByKey.get(wantParentKey);
          node.parentKey = wantParentKey;
          parentNode.children.push(node);
          continue;
        }
      }
      roots.push(node);
    }

    // Compute depth, descendantCount, and hasErrorInSubtree iteratively (safe against deep chains).
    const flatStack = [];
    for (let i = roots.length - 1; i >= 0; i--) {
      flatStack.push({ node: roots[i], depth: 0 });
    }
    const postOrder = [];
    while (flatStack.length) {
      const item = flatStack.pop();
      item.node.depth = item.depth;
      postOrder.push(item.node);
      const kids = item.node.children;
      for (let i = kids.length - 1; i >= 0; i--) {
        flatStack.push({ node: kids[i], depth: item.depth + 1 });
      }
    }
    for (let i = postOrder.length - 1; i >= 0; i--) {
      const n = postOrder[i];
      let desc = 0;
      let err = n.entry.isError;
      for (let j = 0; j < n.children.length; j++) {
        desc += 1 + n.children[j].descendantCount;
        if (n.children[j].hasErrorInSubtree) err = true;
      }
      n.descendantCount = desc;
      n.hasErrorInSubtree = err;
    }

    return {
      roots: roots,
      nodesByKey: nodesByKey,
      order: order,
    };
  }

  function buildStandaloneTraceModel(trace) {
    const rawEvents = trace && Array.isArray(trace.events) ? trace.events : [];
    const seenKeys = new Set();
    const firstKeyByEventId = new Map();
    const rawKeys = [];

    for (let i = 0; i < rawEvents.length; i++) {
      const ev = rawEvents[i] || {};
      const baseKey = ev.event_id ? String(ev.event_id) : "standalone-" + i;
      let key = baseKey;
      if (seenKeys.has(key)) {
        let suffix = 2;
        while (seenKeys.has(baseKey + "#" + suffix)) suffix++;
        key = baseKey + "#" + suffix;
      }
      seenKeys.add(key);
      rawKeys.push(key);
      if (ev.event_id && !firstKeyByEventId.has(String(ev.event_id))) {
        firstKeyByEventId.set(String(ev.event_id), key);
      }
    }

    let minTs = null;
    let maxTs = null;
    const rawTs = [];
    for (let i = 0; i < rawEvents.length; i++) {
      const t = parseEventTimestampMs(rawEvents[i]);
      rawTs.push(t);
      if (t !== null) {
        if (minTs === null || t < minTs) minTs = t;
        if (maxTs === null || t > maxTs) maxTs = t;
      }
    }
    const spanMs = minTs !== null && maxTs !== null && maxTs >= minTs ? maxTs - minTs : null;

    const entries = [];
    const byKey = new Map();
    const kindCounts = {};
    let noiseCount = 0;
    let errorCount = 0;
    let reasoningCount = 0;
    let totalRedactedSecrets = 0;
    let totalHiddenReasoning = 0;

    for (let i = 0; i < rawEvents.length; i++) {
      const ev = rawEvents[i] || {};
      const key = rawKeys[i];
      const cls = classifyStandaloneEvent(ev);
      const localStats = { hiddenReasoningCount: 0, redactedSecretCount: 0 };
      const cleanPayload = scrubStandaloneEventPayload(ev, localStats);
      totalRedactedSecrets += localStats.redactedSecretCount;
      totalHiddenReasoning += localStats.hiddenReasoningCount;

      const summary = summarizeStandaloneEvent(ev, cls, cleanPayload);
      const parentKey = ev.parent_event_id ? (firstKeyByEventId.get(String(ev.parent_event_id)) || null) : null;
      const tsMs = rawTs[i];
      const relMs = tsMs !== null && minTs !== null ? tsMs - minTs : null;
      const timelinePct = relMs !== null && spanMs !== null && spanMs > 0 ? Math.min(100, Math.max(0, (relMs / spanMs) * 100)) : null;

      kindCounts[cls.kind] = (kindCounts[cls.kind] || 0) + 1;
      if (cls.isNoise) noiseCount++;
      if (cls.isError) errorCount++;
      if (cls.isReasoning) reasoningCount++;

      // Build search haystack exclusively from redacted/safe strings so probing cannot leak secrets or private reasoning.
      const searchParts = [
        key,
        ev.event_id || "",
        ev.source || "",
        cls.type,
        cls.label,
        cls.zh,
        ev.outcome || "",
        summary.title,
        summary.subtype,
        summary.preview,
      ];
      if (!cls.isReasoning && cleanPayload && typeof cleanPayload === "object") {
        if (cleanPayload.tool) searchParts.push(String(cleanPayload.tool));
        if (cleanPayload.server) searchParts.push(String(cleanPayload.server));
        if (cleanPayload.command) searchParts.push(String(cleanPayload.command));
        if (cleanPayload.call_id) searchParts.push(String(cleanPayload.call_id));
        if (cleanPayload.model) searchParts.push(String(cleanPayload.model));
        if (cleanPayload.paths && Array.isArray(cleanPayload.paths)) searchParts.push(cleanPayload.paths.join(" "));
      }

      const entry = {
        key: key,
        index: i,
        step: typeof ev.seq === "number" && Number.isFinite(ev.seq) ? ev.seq : i + 1,
        ev: ev,
        parentKey: parentKey,
        kind: cls.kind,
        cls: cls.cls,
        label: cls.label,
        zh: cls.zh,
        category: cls.category,
        type: cls.type,
        isError: cls.isError,
        isNoise: cls.isNoise,
        isReasoning: cls.isReasoning,
        title: summary.title,
        subtype: summary.subtype,
        preview: summary.preview,
        cleanPayload: cleanPayload,
        redactedSecretCount: localStats.redactedSecretCount,
        hiddenReasoningCount: localStats.hiddenReasoningCount,
        usageTokens: stxSumUsage(ev.usage),
        tsMs: tsMs,
        relMs: relMs,
        timelinePct: timelinePct,
        searchText: searchParts.join(" ").toLowerCase(),
      };
      entries.push(entry);
      byKey.set(key, entry);
    }

    const tree = buildStandaloneEventTree(entries);
    const meta = trace && trace.metadata && typeof trace.metadata === "object" ? trace.metadata : {};
    const prov = meta.provenance && typeof meta.provenance === "object" ? meta.provenance : {};
    const envCfg = trace && trace.environment_config && typeof trace.environment_config === "object" ? trace.environment_config : {};
    const codexMeta = meta.codex && typeof meta.codex === "object" ? meta.codex : {};
    const eventUsageTotals = sumTraceUsage(trace);
    const usageTotals = eventUsageTotals || (codexMeta.usage && typeof codexMeta.usage === "object" ? codexMeta.usage : null);
    const usageSource = eventUsageTotals ? "events" : (usageTotals ? "metadata" : "none");
    const durationMs = typeof meta.duration_ms === "number" && Number.isFinite(meta.duration_ms) ? meta.duration_ms : null;

    return {
      entries: entries,
      byKey: byKey,
      tree: tree,
      summary: {
        eventCount: entries.length,
        kindCounts: kindCounts,
        noiseCount: noiseCount,
        errorCount: errorCount,
        reasoningCount: reasoningCount,
        redactedSecretCount: totalRedactedSecrets,
        hiddenReasoningCount: totalHiddenReasoning,
        spanMs: spanMs,
        durationMs: durationMs,
        minTs: minTs,
        maxTs: maxTs,
        model: prov.model || envCfg.model || "",
        harness: prov.harness || (meta.adapter && meta.adapter.name) || envCfg.source || "",
        cliVersion: envCfg.cli_version || "",
        usageTotals: usageTotals,
        usageSource: usageSource,
        finalResponse: meta.final_response || (trace && trace.final_state && trace.final_state.final_response) || "",
      },
    };
  }

  function defaultExpandedStandaloneKeys(entries, tree) {
    const expanded = new Set();
    if (!tree || !entries.length) return expanded;
    if (entries.length <= 80) {
      tree.nodesByKey.forEach(function (node) {
        if (node.children.length) expanded.add(node.key);
      });
      return expanded;
    }
    // For long traces, expand root spans so turn structure is immediately readable without flooding the tree.
    tree.roots.forEach(function (root) {
      if (root.children.length) expanded.add(root.key);
      root.children.forEach(function (child) {
        if (child.children.length > 0 && child.children.length <= 12) {
          expanded.add(child.key);
        }
      });
    });
    return expanded;
  }

  function findStandaloneEntry(keyOrEventId) {
    if (!keyOrEventId) return null;
    if (state.standaloneByKey.has(keyOrEventId)) return state.standaloneByKey.get(keyOrEventId);
    for (let i = 0; i < state.standaloneIndex.length; i++) {
      const e = state.standaloneIndex[i];
      if (e.ev && e.ev.event_id === keyOrEventId) return e;
    }
    return null;
  }

  function expandStandaloneAncestors(key) {
    if (!state.standaloneTree || !key) return;
    let node = state.standaloneTree.nodesByKey.get(key);
    while (node && node.parentKey) {
      state.standaloneExpandedKeys.add(node.parentKey);
      node = state.standaloneTree.nodesByKey.get(node.parentKey);
    }
  }

  function filterStandaloneEvents(entries, opts) {
    const options = opts || {};
    const search = typeof options.search === "string" ? options.search.trim().toLowerCase() : "";
    const cat = options.category || "all";
    const exactType = options.exactType || null;
    const hideNoise = Boolean(options.hideNoise);

    return entries.filter(function (e) {
      if (exactType) {
        if (exactType === "error") {
          if (!e.isError) return false;
        } else if (e.kind !== exactType && e.type !== exactType) {
          return false;
        }
      } else {
        if (hideNoise && e.isNoise) return false;
        if (cat === "conversation" && e.category !== "conversation") return false;
        if (cat === "tool" && e.category !== "tool") return false;
        if (cat === "reasoning" && !e.isReasoning) return false;
        if (cat === "error" && !e.isError) return false;
      }
      if (search && e.searchText.indexOf(search) === -1) return false;
      return true;
    });
  }

  function getFilteredStandaloneEntries() {
    return filterStandaloneEvents(state.standaloneIndex, {
      search: state.standaloneSearch,
      category: state.standaloneCategoryFilter,
      exactType: state.standaloneExactTypeFilter,
      hideNoise: state.standaloneHideNoise,
    });
  }

  function stxIconSvg(kind, isError) {
    const attrs = {
      width: "13",
      height: "13",
      viewBox: "0 0 16 16",
      fill: "none",
      stroke: "currentColor",
      "stroke-width": "1.6",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true",
      class: "stx-ico",
    };
    if (isError && kind !== "command" && kind !== "tool_result") {
      return svgEl("svg", attrs, [
        svgEl("path", { d: "M8 2.2 14 13H2L8 2.2Z" }),
        svgEl("path", { d: "M8 6.5v3.2" }),
        svgEl("circle", { cx: "8", cy: "11.4", r: "0.4", fill: "currentColor" }),
      ]);
    }
    if (kind === "user") {
      return svgEl("svg", attrs, [
        svgEl("circle", { cx: "8", cy: "5.5", r: "2.5" }),
        svgEl("path", { d: "M3 13.5c0-2.4 2.2-4 5-4s5 1.6 5 4" }),
      ]);
    }
    if (kind === "assistant" || kind === "generation") {
      return svgEl("svg", attrs, [
        svgEl("path", { d: "M8 2l1.6 4.1L14 8l-4.4 1.9L8 14l-1.6-4.1L2 8l4.4-1.9L8 2Z" }),
      ]);
    }
    if (kind === "tool_call") {
      return svgEl("svg", attrs, [
        svgEl("path", { d: "M10.2 3.2a2.8 2.8 0 0 0-3.4 3.4L3 10.4 5.6 13l3.8-3.8a2.8 2.8 0 0 0 3.4-3.4l-1.8 1.8-2-2 1.2-2.4Z" }),
      ]);
    }
    if (kind === "tool_result") {
      return svgEl("svg", attrs, [
        svgEl("path", { d: "M3 8.5l3 3 7-7" }),
      ]);
    }
    if (kind === "command") {
      return svgEl("svg", attrs, [
        svgEl("path", { d: "M3 4.5l3.5 3.5L3 11.5" }),
        svgEl("path", { d: "M8 11.5h5" }),
      ]);
    }
    if (kind === "file_change") {
      return svgEl("svg", attrs, [
        svgEl("path", { d: "M4 2.5h5.5L12.5 5.5V13.5H4V2.5Z" }),
        svgEl("path", { d: "M9.5 2.5V5.5H12.5" }),
      ]);
    }
    if (kind === "reasoning") {
      return svgEl("svg", attrs, [
        svgEl("rect", { x: "3.5", y: "7", width: "9", height: "6.5", rx: "1" }),
        svgEl("path", { d: "M5.5 7V5a2.5 2.5 0 0 1 5 0v2" }),
      ]);
    }
    if (kind === "lifecycle") {
      return svgEl("svg", attrs, [
        svgEl("rect", { x: "3", y: "3", width: "10", height: "10", rx: "2" }),
        svgEl("path", { d: "M6 8h4" }),
      ]);
    }
    return svgEl("svg", attrs, [
      svgEl("circle", { cx: "8", cy: "8", r: "3" }),
    ]);
  }

  function copyTextWithFeedback(text, btn) {
    const original = btn ? btn.textContent : "";
    function mark(msg) {
      if (!btn) return;
      btn.textContent = msg;
      setTimeout(function () { btn.textContent = original; }, 1200);
    }
    if (typeof navigator !== "undefined" && navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(String(text || "")).then(
        function () { mark("已复制"); },
        function () { mark("复制失败"); }
      );
      return;
    }
    mark("不支持剪贴板");
  }

  function renderDiffLinesSafe(text) {
    const box = el("pre", { className: "stx-code stx-diff" });
    const lines = String(text || "").split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      let lineCls = "stx-diff-line";
      if (line.startsWith("+") && !line.startsWith("+++")) lineCls += " is-add";
      else if (line.startsWith("-") && !line.startsWith("---")) lineCls += " is-del";
      else if (line.startsWith("@@") || line.startsWith("diff ") || line.startsWith("---") || line.startsWith("+++")) {
        lineCls += " is-hunk";
      }
      box.appendChild(el("span", { className: lineCls, text: line || " " }));
    }
    return box;
  }

  function renderStandaloneTraceSection(trace) {
    if (!state.standaloneIndex.length && Array.isArray(trace.events) && trace.events.length) {
      const rebuilt = buildStandaloneTraceModel(trace);
      state.standaloneIndex = rebuilt.entries;
      state.standaloneByKey = rebuilt.byKey;
      state.standaloneTree = rebuilt.tree;
      state.standaloneSummary = rebuilt.summary;
      state.standaloneExpandedKeys = defaultExpandedStandaloneKeys(rebuilt.entries, rebuilt.tree);
    }

    const shell = el("section", {
      id: "sec-standalone-trace",
      className: "stx-shell",
      attrs: { "aria-label": "单条 Trace Explorer" },
    });

    if (state.standaloneDrawerOpen) {
      shell.appendChild(createStandaloneBackdrop());
    }

    shell.appendChild(renderStandaloneTopbar(trace));
    if (state.standaloneMetaOpen) {
      shell.appendChild(renderStandaloneMetaDrawer(trace));
    }

    if (state.selectedTracePath) {
      const standaloneKey = "trace:" + state.selectedTracePath;
      const existingAnn = findAnnotationByTargetKey(standaloneKey);
      const inlineDetails = el("details", {
        className: "ea-inline-details",
        attrs: state.annotationInlineOpen ? { open: "open" } : {},
      }, [
        el("summary", { className: "ea-inline-summary" }, [
          el("span", { text: existingAnn ? "Open Coding 标注（已标：" + existingAnn.category + "）" : "Open Coding 标注（点击展开，可写入错误分析汇总）" }),
          existingAnn ? el("span", { className: "stx-status-pill stx-status-ok", text: "rev " + existingAnn.revision }) : null,
        ]),
        renderAnnotationForm({
          title: "标注独立 Trace",
          targetKind: "standalone_trace",
          targetKey: standaloneKey,
          taskId: trace.task_id || null,
          traceId: trace.trace_id || null,
          tracePath: state.selectedTracePath,
          agentVersion: trace.agent_version || null,
          quickEvents: Array.isArray(trace.events) ? trace.events.slice(0, 80) : [],
        }),
      ]);
      inlineDetails.addEventListener("toggle", function () {
        state.annotationInlineOpen = inlineDetails.open;
      });
      shell.appendChild(inlineDetails);
    }

    const leftSwitcher = el("div", { className: "stx-left-switcher", attrs: { role: "tablist", "aria-label": "切换事件流与事件树" } }, [
      el("button", {
        type: "button",
        className: "stx-switch-btn" + (state.standaloneLeftTab !== "tree" ? " is-active" : ""),
        text: "事件流",
        attrs: { role: "tab", "aria-selected": state.standaloneLeftTab !== "tree" ? "true" : "false" },
        on: { click: function () { setStandaloneLeftTab("stream"); } },
      }),
      el("button", {
        type: "button",
        className: "stx-switch-btn" + (state.standaloneLeftTab === "tree" ? " is-active" : ""),
        text: "事件树",
        attrs: { role: "tab", "aria-selected": state.standaloneLeftTab === "tree" ? "true" : "false" },
        on: { click: function () { setStandaloneLeftTab("tree"); } },
      }),
    ]);
    shell.appendChild(leftSwitcher);

    const workspaceCls =
      "stx-workspace" +
      (state.standaloneTreeCollapsed ? " is-tree-collapsed" : "") +
      (state.standaloneLeftTab === "tree" ? " is-left-tree" : " is-left-stream");
    const workspace = el("div", { id: "stx-workspace", className: workspaceCls }, [
      renderStandaloneTreePane(),
      renderStandaloneStreamPane(),
      renderStandaloneDetailPane(trace),
    ]);
    shell.appendChild(workspace);
    return shell;
  }

  function setStandaloneLeftTab(tab) {
    state.standaloneLeftTab = tab === "tree" ? "tree" : "stream";
    const ws = document.getElementById("stx-workspace");
    if (ws) {
      ws.classList.toggle("is-left-tree", state.standaloneLeftTab === "tree");
      ws.classList.toggle("is-left-stream", state.standaloneLeftTab !== "tree");
    }
    const btns = document.querySelectorAll(".stx-left-switcher .stx-switch-btn");
    for (let i = 0; i < btns.length; i++) {
      const isTreeBtn = btns[i].textContent === "事件树";
      const active = isTreeBtn ? state.standaloneLeftTab === "tree" : state.standaloneLeftTab !== "tree";
      btns[i].classList.toggle("is-active", active);
      btns[i].setAttribute("aria-selected", active ? "true" : "false");
    }
  }

  function toggleStandaloneTreeCollapsed() {
    state.standaloneTreeCollapsed = !state.standaloneTreeCollapsed;
    const ws = document.getElementById("stx-workspace");
    if (ws) ws.classList.toggle("is-tree-collapsed", state.standaloneTreeCollapsed);
    const restoreBtn = document.getElementById("stx-tree-restore-btn");
    if (restoreBtn) restoreBtn.hidden = !state.standaloneTreeCollapsed;
  }

  function createStandaloneBackdrop() {
    return el("div", {
      className: "stx-backdrop",
      attrs: { "aria-hidden": "true" },
      on: {
        click: function () {
          setStandaloneDrawerOpen(false);
        },
      },
    });
  }

  function setStandaloneDrawerOpen(nextOpen) {
    state.standaloneDrawerOpen = Boolean(nextOpen && state.standaloneTrace);
    syncStandaloneShellClass();
    const existing = document.querySelector(".stx-backdrop");
    if (state.standaloneDrawerOpen) {
      if (!existing) {
        const shell = document.getElementById("sec-standalone-trace");
        if (shell) shell.insertBefore(createStandaloneBackdrop(), shell.firstChild);
      }
    } else if (existing && existing.parentNode) {
      existing.parentNode.removeChild(existing);
    }
  }

  function renderStandaloneTopbar(trace) {
    const sum = state.standaloneSummary || { eventCount: 0, kindCounts: {}, noiseCount: 0, errorCount: 0 };
    const status = evaluateTraceStatus(trace);
    const statusCls = status.effectivePassed
      ? "stx-status-ok"
      : (status.hasError || status.rawPassed === false || status.isContradicted)
        ? "stx-status-bad"
        : "stx-status-neutral";

    const bar = el("header", { className: "stx-topbar" });

    // Row 1: Identity & actions
    const topRow = el("div", { className: "stx-topbar-row" });
    const leftGroup = el("div", { className: "stx-topbar-group stx-topbar-identity" }, [
      el("span", { className: "stx-kicker", text: "TRACE" }),
      el("h1", {
        className: "stx-trace-id",
        text: trace.trace_id || state.selectedTracePath || "独立 Trace",
        title: trace.trace_id || state.selectedTracePath || "",
      }),
      el("button", {
        type: "button",
        className: "stx-btn stx-btn-xs",
        text: "复制 ID",
        on: {
          click: function (e) {
            copyTextWithFeedback(trace.trace_id || state.selectedTracePath || "", e.currentTarget);
          },
        },
      }),
      el("span", {
        className: "stx-status-pill " + statusCls,
        text: status.symbol + " " + status.text,
        title: status.isContradicted ? "冲突 " + status.contradictions.join("；") : formatRawFlagSummary(status),
      }),
      sum.errorCount > 0
        ? el("span", {
            className: "stx-status-pill stx-status-bad",
            text: sum.errorCount + " 错误事件",
          })
        : null,
      (sum.reasoningCount > 0 || sum.hiddenReasoningCount > 0 || sum.redactedSecretCount > 0)
        ? el("span", {
            className: "stx-status-pill stx-status-privacy",
            text:
              "已脱敏" +
              (sum.redactedSecretCount > 0 ? " · 字段 " + sum.redactedSecretCount : "") +
              (sum.reasoningCount > 0
                ? " · 推理 " + sum.reasoningCount
                : sum.hiddenReasoningCount > 0
                  ? " · 推理字段 " + sum.hiddenReasoningCount
                  : ""),
            title: "私有推理与敏感凭据不会在前端展示或进入搜索索引",
          })
        : null,
    ]);

    const rightGroup = el("div", { className: "stx-topbar-group stx-topbar-actions" }, [
      el("button", {
        type: "button",
        className: "stx-btn" + (state.standaloneMetaOpen ? " is-active" : ""),
        text: state.standaloneMetaOpen ? "收起元数据" : "元数据",
        attrs: { "aria-expanded": state.standaloneMetaOpen ? "true" : "false" },
        on: {
          click: function () {
            state.standaloneMetaOpen = !state.standaloneMetaOpen;
            renderBody();
          },
        },
      }),
      el("button", {
        type: "button",
        className: "stx-btn",
        text: "导出脱敏 JSON",
        on: {
          click: function () {
            const cleaned = scrubStandaloneTraceForExport(trace);
            downloadTextFile(
              (trace.trace_id || "trace") + ".redacted.json",
              JSON.stringify(cleaned, null, 2),
              "application/json;charset=utf-8"
            );
          },
        },
      }),
      el("button", {
        type: "button",
        className: "stx-btn",
        text: "刷新",
        on: {
          click: function () {
            if (state.selectedTracePath) loadStandaloneTrace(state.selectedTracePath, state.selectedRowKey);
          },
        },
      }),
    ]);

    topRow.appendChild(leftGroup);
    topRow.appendChild(rightGroup);
    bar.appendChild(topRow);

    // Row 2: Compact metric & event-type count strip
    const metaRow = el("div", { className: "stx-topbar-metrics" });
    const metrics = [
      { label: "task", value: trace.task_id || "未记录" },
      { label: "version", value: trace.agent_version || "未记录" },
      sum.model ? { label: "model", value: sum.model } : null,
      sum.harness ? { label: "harness", value: sum.harness } : null,
      { label: "events", value: String(sum.eventCount) },
      sum.durationMs !== null
        ? { label: "latency", value: formatSpanDuration(sum.durationMs) }
        : sum.spanMs !== null
          ? { label: "span", value: formatSpanDuration(sum.spanMs) }
          : null,
      sum.usageTotals ? { label: "usage", value: formatUsage(sum.usageTotals) } : null,
    ].filter(Boolean);

    for (let i = 0; i < metrics.length; i++) {
      metaRow.appendChild(
        el("span", { className: "stx-metric" }, [
          el("span", { className: "stx-metric-k", text: metrics[i].label }),
          el("span", { className: "stx-metric-v mono", text: metrics[i].value }),
        ])
      );
    }

    // Event type count pills (clickable quick filter)
    const countBar = el("div", { className: "stx-type-counts", attrs: { "aria-label": "按事件类型快速筛选" } });
    for (let i = 0; i < STX_SUMMARY_ORDER.length; i++) {
      const spec = STX_SUMMARY_ORDER[i];
      const count = spec.key === "error" ? sum.errorCount : (sum.kindCounts[spec.key] || 0);
      if (!count) continue;
      const meta = STX_KIND_META[spec.key] || STX_KIND_META.other;
      const active = state.standaloneExactTypeFilter === spec.key;
      countBar.appendChild(
        el("button", {
          type: "button",
          className: "stx-type-stat " + meta.cls + (active ? " is-active" : ""),
          text: spec.label + " " + count,
          dataset: { kind: spec.key },
          attrs: { "aria-pressed": active ? "true" : "false" },
          title: active ? "清除 " + spec.label + " 筛选" : "仅看 " + meta.zh + " (" + spec.label + ")",
          on: {
            click: function () {
              state.standaloneExactTypeFilter = active ? null : spec.key;
              if (!active) state.standaloneCategoryFilter = "all";
              refreshStandaloneViews();
            },
          },
        })
      );
    }
    if (countBar.childNodes.length) {
      metaRow.appendChild(countBar);
    }
    bar.appendChild(metaRow);

    if (trace.error) {
      bar.appendChild(
        el("div", { className: "stx-error-strip", role: "alert" }, [
          el("strong", { text: "Trace 错误" }),
          el("span", { className: "mono", text: scrubText(String(trace.error)) }),
        ])
      );
    }
    return bar;
  }

  function renderStandaloneMetaDrawer(trace) {
    const sum = state.standaloneSummary || {};
    const metadata = trace.metadata && typeof trace.metadata === "object" ? trace.metadata : {};
    const drawer = el("div", { className: "stx-meta-drawer", attrs: { "aria-label": "Trace 元数据与终态" } });

    const grid = el("div", { className: "stx-meta-grid" });
    const left = el("dl", { className: "stx-kv" }, [
      el("dt", { text: "session_id" }),
      el("dd", { className: "mono", text: trace.session_id || "—" }),
      el("dt", { text: "trial_index" }),
      el("dd", { className: "mono", text: String(trace.trial_index !== undefined ? trace.trial_index : 0) }),
      el("dt", { text: "时间范围" }),
      el("dd", {
        className: "mono",
        text: sum.minTs !== null ? formatUtc(new Date(sum.minTs).toISOString()) + " → " + formatCompactClock(new Date(sum.maxTs).toISOString()) : "未记录时间戳",
      }),
      el("dt", { text: "噪声事件" }),
      el("dd", { className: "mono", text: String(sum.noiseCount || 0) }),
      el("dt", { text: "脱敏统计" }),
      el("dd", {
        className: "mono",
        text: "敏感/受限字段 " + (sum.redactedSecretCount || 0) + " · 推理字段 " + (sum.hiddenReasoningCount || 0),
      }),
    ]);
    grid.appendChild(left);

    if (sum.finalResponse) {
      grid.appendChild(
        el("div", { className: "stx-meta-resp" }, [
          el("div", { className: "stx-section-label", text: "最终响应 (final_response)" }),
          el("div", { className: "stx-prose-box", text: formatValueFull(sum.finalResponse) }),
        ])
      );
    }
    drawer.appendChild(grid);

    drawer.appendChild(
      el("details", { className: "stx-details" }, [
        el("summary", { text: "展开 metadata & environment_config JSON（已脱敏）" }),
        el("pre", {
          className: "stx-code",
          text: safeJsonString({ metadata: metadata, environment_config: trace.environment_config || {} }, 2),
        }),
      ])
    );
    return drawer;
  }

  function buildStandaloneTreeVisibility(tree, matchedKeySet, hasActiveFilter, hideNoise) {
    const visibleNodeKeys = new Set();
    if (!tree) return visibleNodeKeys;
    if (!hasActiveFilter && !hideNoise) {
      tree.nodesByKey.forEach(function (_node, key) {
        visibleNodeKeys.add(key);
      });
      return visibleNodeKeys;
    }
    // Keep matching nodes AND their ancestors so tree hierarchy stays intact.
    tree.nodesByKey.forEach(function (node) {
      if (matchedKeySet.has(node.key)) {
        let cur = node;
        while (cur && !visibleNodeKeys.has(cur.key)) {
          visibleNodeKeys.add(cur.key);
          cur = cur.parentKey ? tree.nodesByKey.get(cur.parentKey) : null;
        }
      }
    });
    return visibleNodeKeys;
  }

  function renderStandaloneTreePane() {
    const pane = el("aside", {
      id: "stx-tree-pane",
      className: "stx-pane stx-pane-tree",
      attrs: { "aria-label": "事件与 Span 树" },
    });

    const filtered = getFilteredStandaloneEntries();
    const matchedKeys = new Set(filtered.map(function (e) { return e.key; }));
    const hasFilter = Boolean(
      state.standaloneSearch.trim() ||
      state.standaloneCategoryFilter !== "all" ||
      state.standaloneExactTypeFilter
    );
    const total = state.standaloneIndex.length;

    const header = el("div", { className: "stx-pane-head" }, [
      el("div", { className: "stx-pane-title-row" }, [
        el("span", { className: "stx-pane-title", text: "Span / 事件树" }),
        el("span", { className: "stx-pane-count mono", text: hasFilter || state.standaloneHideNoise ? filtered.length + "/" + total : String(total) }),
      ]),
      el("div", { className: "stx-pane-actions" }, [
        el("button", {
          type: "button",
          className: "stx-link-btn",
          text: "展开",
          title: "展开全部节点",
          on: {
            click: function () {
              if (!state.standaloneTree) return;
              state.standaloneTree.nodesByKey.forEach(function (n) {
                if (n.children.length) state.standaloneExpandedKeys.add(n.key);
              });
              rerenderStandaloneTreeBody();
            },
          },
        }),
        el("button", {
          type: "button",
          className: "stx-link-btn",
          text: "折叠",
          title: "仅保留根节点展开",
          on: {
            click: function () {
              state.standaloneExpandedKeys = new Set();
              if (state.standaloneTree) {
                state.standaloneTree.roots.forEach(function (r) {
                  if (r.children.length) state.standaloneExpandedKeys.add(r.key);
                });
              }
              rerenderStandaloneTreeBody();
            },
          },
        }),
        el("button", {
          type: "button",
          className: "stx-link-btn",
          text: "定位",
          title: "定位至当前选中事件",
          on: {
            click: function () {
              if (state.selectedRowKey) {
                expandStandaloneAncestors(state.selectedRowKey);
                rerenderStandaloneTreeBody();
                const nodeEl = document.getElementById("stx-tree-node-" + state.selectedRowKey);
                if (nodeEl) nodeEl.scrollIntoView({ block: "center" });
              }
            },
          },
        }),
        el("button", {
          type: "button",
          className: "stx-link-btn stx-tree-collapse-btn",
          text: "隐藏",
          title: "收起事件树为两栏视图",
          on: { click: toggleStandaloneTreeCollapsed },
        }),
      ]),
    ]);
    pane.appendChild(header);

    const body = el("div", { id: "stx-tree-body", className: "stx-pane-scroll stx-tree-list", attrs: { role: "tree" } });
    populateStandaloneTreeBody(body, matchedKeys, hasFilter);
    pane.appendChild(body);
    return pane;
  }

  function populateStandaloneTreeBody(container, matchedKeys, hasFilter) {
    clearNode(container);
    const tree = state.standaloneTree;
    if (!tree || !tree.roots.length) {
      container.appendChild(el("p", { className: "stx-empty", text: "无事件节点。" }));
      return;
    }

    const hideNoise = Boolean(state.standaloneHideNoise);
    const visibleKeys = buildStandaloneTreeVisibility(tree, matchedKeys, hasFilter, hideNoise);
    if (!visibleKeys.size) {
      container.appendChild(el("p", { className: "stx-empty", text: "当前筛选无匹配节点。" }));
      return;
    }

    const stack = [];
    for (let i = tree.roots.length - 1; i >= 0; i--) {
      stack.push(tree.roots[i]);
    }
    const forceExpandForFilter = hasFilter && matchedKeys.size <= 160;
    const frag = document.createDocumentFragment();

    while (stack.length) {
      const node = stack.pop();
      if (!visibleKeys.has(node.key)) continue;
      const e = node.entry;
      const hasVisibleChildren = node.children.some(function (c) { return visibleKeys.has(c.key); });
      const isExpanded = forceExpandForFilter || state.standaloneExpandedKeys.has(node.key);
      const isSelected = e.key === state.selectedRowKey;
      const isMatch = !hasFilter || matchedKeys.has(e.key);
      const visualDepth = Math.min(node.depth, 7);

      const row = el("div", {
        id: "stx-tree-node-" + e.key,
        className:
          "stx-tree-row" +
          (isSelected ? " is-selected" : "") +
          (!isMatch ? " is-context" : "") +
          (e.isError ? " is-error" : ""),
        dataset: { rowKey: e.key },
        attrs: {
          role: "treeitem",
          "aria-level": String(node.depth + 1),
          "aria-selected": isSelected ? "true" : "false",
          "aria-expanded": hasVisibleChildren ? (isExpanded ? "true" : "false") : false,
        },
      });
      row.style.setProperty("--stx-depth", String(visualDepth));

      if (hasVisibleChildren) {
        row.appendChild(
          el("button", {
            type: "button",
            className: "stx-tree-toggle",
            text: isExpanded ? "▾" : "▸",
            title: isExpanded ? "折叠子节点" : "展开子节点",
            attrs: { "aria-label": isExpanded ? "折叠" : "展开" },
            on: {
              click: function (ev) {
                ev.stopPropagation();
                if (state.standaloneExpandedKeys.has(node.key)) {
                  state.standaloneExpandedKeys.delete(node.key);
                } else {
                  state.standaloneExpandedKeys.add(node.key);
                }
                rerenderStandaloneTreeBody();
              },
            },
          })
        );
      } else {
        row.appendChild(el("span", { className: "stx-tree-spacer", attrs: { "aria-hidden": "true" } }));
      }

      const selectBtn = el("button", {
        type: "button",
        className: "stx-tree-btn",
        title: "#" + e.step + " " + e.type + (e.subtype ? " · " + e.subtype : "") + "\n" + e.preview,
        on: {
          click: function () {
            selectStandaloneEventByKey(e.key, { source: "tree" });
          },
        },
      }, [
        el("span", { className: "stx-tree-dot " + e.cls, attrs: { "aria-hidden": "true" } }),
        el("span", {
          className: "stx-tree-label",
          text: e.kind === "tool_call" && e.subtype
            ? e.title
            : e.kind === "file_change"
              ? "file.change"
              : e.kind === "command"
                ? "command"
                : e.title,
        }),
        node.depth >= 7 ? el("span", { className: "stx-tree-depth mono", text: "d" + node.depth }) : null,
        node.hasErrorInSubtree && !e.isError ? el("span", { className: "stx-tree-errdot", title: "子事件包含错误" }) : null,
        el("span", {
          className: "stx-tree-meta mono",
          text: hasVisibleChildren
            ? String(node.descendantCount)
            : e.relMs !== null
              ? formatRelOffset(e.relMs)
              : "#" + e.step,
        }),
      ]);

      row.appendChild(selectBtn);
      frag.appendChild(row);

      if (hasVisibleChildren && isExpanded) {
        for (let i = node.children.length - 1; i >= 0; i--) {
          stack.push(node.children[i]);
        }
      }
    }
    container.appendChild(frag);
  }

  function rerenderStandaloneTreeBody() {
    const body = document.getElementById("stx-tree-body");
    if (!body) return;
    const scrollTop = body.scrollTop;
    const filtered = getFilteredStandaloneEntries();
    const matchedKeys = new Set(filtered.map(function (e) { return e.key; }));
    const hasFilter = Boolean(
      state.standaloneSearch.trim() ||
      state.standaloneCategoryFilter !== "all" ||
      state.standaloneExactTypeFilter
    );
    populateStandaloneTreeBody(body, matchedKeys, hasFilter);
    body.scrollTop = scrollTop;
    const countEl = document.querySelector("#stx-tree-pane .stx-pane-count");
    if (countEl) {
      const total = state.standaloneIndex.length;
      countEl.textContent = hasFilter || state.standaloneHideNoise ? filtered.length + "/" + total : String(total);
    }
  }

  function renderStandaloneStreamPane() {
    const pane = el("section", {
      id: "stx-stream-pane",
      className: "stx-pane stx-pane-stream",
      attrs: { "aria-label": "按时间顺序的事件流" },
    });

    const sum = state.standaloneSummary || { noiseCount: 0 };
    const header = el("div", { className: "stx-pane-head stx-stream-head" });

    const searchRow = el("div", { className: "stx-search-row" });
    const restoreTreeBtn = el("button", {
      type: "button",
      id: "stx-tree-restore-btn",
      className: "stx-btn stx-btn-xs stx-tree-collapse-btn",
      text: "显示树",
      title: "展开左侧事件树",
      attrs: { hidden: !state.standaloneTreeCollapsed },
      on: { click: toggleStandaloneTreeCollapsed },
    });
    const searchInput = el("input", {
      id: "stx-search-input",
      type: "search",
      className: "stx-search-input",
      attrs: {
        placeholder: "搜索类型、工具名、命令、文本或 event_id（/）",
        value: state.standaloneSearch,
        "aria-label": "筛选事件流",
      },
      on: {
        input: function (e) {
          state.standaloneSearch = e.target.value || "";
          refreshStandaloneViews();
        },
      },
    });
    const streamCount = el("span", { id: "stx-stream-count", className: "stx-pane-count mono" });
    searchRow.appendChild(restoreTreeBtn);
    searchRow.appendChild(searchInput);
    searchRow.appendChild(streamCount);
    header.appendChild(searchRow);

    const filterRow = el("div", { id: "stx-filter-row", className: "stx-filter-row" });
    populateStandaloneFilterRow(filterRow, sum.noiseCount || 0);
    header.appendChild(filterRow);
    pane.appendChild(header);

    const list = el("div", {
      id: "stx-stream-list",
      className: "stx-pane-scroll stx-stream-list",
      attrs: { role: "list" },
    });
    populateStandaloneStreamList(list, streamCount);
    pane.appendChild(list);
    return pane;
  }

  function populateStandaloneFilterRow(container, noiseCount) {
    clearNode(container);
    const cats = [
      { id: "all", label: "全部" },
      { id: "conversation", label: "对话" },
      { id: "tool", label: "工具/命令/文件" },
      { id: "reasoning", label: "推理" },
      { id: "error", label: "错误" },
    ];
    for (let i = 0; i < cats.length; i++) {
      const c = cats[i];
      const active = !state.standaloneExactTypeFilter && state.standaloneCategoryFilter === c.id;
      container.appendChild(
        el("button", {
          type: "button",
          className: "stx-chip" + (active ? " is-active" : ""),
          text: c.label,
          attrs: { "aria-pressed": active ? "true" : "false" },
          on: {
            click: function () {
              state.standaloneExactTypeFilter = null;
              state.standaloneCategoryFilter = c.id;
              refreshStandaloneViews();
            },
          },
        })
      );
    }

    if (noiseCount > 0) {
      const active = state.standaloneHideNoise;
      container.appendChild(
        el("button", {
          type: "button",
          className: "stx-chip stx-chip-toggle" + (active ? " is-active" : ""),
          text: active ? "已隐藏元信息 (" + noiseCount + ")" : "隐藏元信息 (" + noiseCount + ")",
          attrs: { "aria-pressed": active ? "true" : "false" },
          title: "隐藏 token_count、item_completed、world_state 等低信号运行元信息事件",
          on: {
            click: function () {
              state.standaloneHideNoise = !state.standaloneHideNoise;
              refreshStandaloneViews();
            },
          },
        })
      );
    }

    if (state.standaloneExactTypeFilter) {
      const exactLabel = state.standaloneExactTypeFilter;
      container.appendChild(
        el("button", {
          type: "button",
          className: "stx-chip stx-chip-exact",
          text: "类型: " + exactLabel + " ×",
          title: "清除精确类型筛选",
          on: {
            click: function () {
              state.standaloneExactTypeFilter = null;
              refreshStandaloneViews();
            },
          },
        })
      );
    }

    const hasAnyFilter = Boolean(
      state.standaloneSearch.trim() ||
      state.standaloneCategoryFilter !== "all" ||
      state.standaloneExactTypeFilter ||
      state.standaloneHideNoise
    );
    if (hasAnyFilter) {
      container.appendChild(
        el("button", {
          type: "button",
          className: "stx-link-btn stx-reset-btn",
          text: "重置",
          on: {
            click: function () {
              state.standaloneSearch = "";
              state.standaloneCategoryFilter = "all";
              state.standaloneExactTypeFilter = null;
              state.standaloneHideNoise = false;
              const inp = document.getElementById("stx-search-input");
              if (inp) inp.value = "";
              refreshStandaloneViews();
            },
          },
        })
      );
    }
  }

  function populateStandaloneStreamList(container, countElOverride) {
    clearNode(container);
    const filtered = getFilteredStandaloneEntries();
    const total = state.standaloneIndex.length;
    const countEl = countElOverride || document.getElementById("stx-stream-count");
    if (countEl) {
      countEl.textContent = filtered.length === total ? total + " 条" : filtered.length + " / " + total;
    }

    if (!filtered.length) {
      container.appendChild(
        el("div", { className: "stx-empty-block" }, [
          el("p", { className: "stx-empty", text: "没有符合筛选条件的事件。" }),
          el("button", {
            type: "button",
            className: "stx-btn",
            text: "清除筛选",
            on: {
              click: function () {
                state.standaloneSearch = "";
                state.standaloneCategoryFilter = "all";
                state.standaloneExactTypeFilter = null;
                state.standaloneHideNoise = false;
                const inp = document.getElementById("stx-search-input");
                if (inp) inp.value = "";
                refreshStandaloneViews();
              },
            },
          }),
        ])
      );
      return;
    }

    const frag = document.createDocumentFragment();
    for (let i = 0; i < filtered.length; i++) {
      const e = filtered[i];
      const isSelected = e.key === state.selectedRowKey;
      const outcome = e.ev && e.ev.outcome ? String(e.ev.outcome) : "";
      const badOutcome = outcome && outcome !== "ok" && outcome !== "pass";
      const parentEntry = e.parentKey ? state.standaloneByKey.get(e.parentKey) : null;

      const row = el("button", {
        type: "button",
        id: "trace-row-" + e.key,
        className:
          "stx-event-row " +
          e.cls +
          (isSelected ? " is-selected" : "") +
          (e.isError ? " is-error" : "") +
          (e.isNoise ? " is-noise" : ""),
        dataset: { rowKey: e.key },
        attrs: {
          role: "listitem",
          "aria-pressed": isSelected ? "true" : "false",
        },
        on: {
          click: function () {
            selectStandaloneEventByKey(e.key, { source: "stream" });
          },
        },
      });

      const gutter = el("div", { className: "stx-ev-gutter mono" }, [
        el("span", { className: "stx-ev-seq", text: "#" + e.step }),
        el("span", {
          className: "stx-ev-time",
          text: e.relMs !== null ? formatRelOffset(e.relMs) : "—",
          title: e.ev && e.ev.timestamp ? formatUtc(e.ev.timestamp) : "无时间戳",
        }),
      ]);

      const headLeft = el("div", { className: "stx-ev-head-left" }, [
        el("span", { className: "stx-type-badge " + e.cls }, [
          stxIconSvg(e.kind, e.isError),
          el("span", { text: e.label }),
        ]),
        el("span", { className: "stx-ev-title", text: e.title }),
        e.subtype ? el("span", { className: "stx-ev-subtype mono", text: e.subtype }) : null,
      ]);

      const headRight = el("div", { className: "stx-ev-head-right mono" }, [
        parentEntry ? el("span", { className: "stx-ev-parent", text: "↳#" + parentEntry.step, title: "parent: " + parentEntry.key }) : null,
        e.usageTokens !== null ? el("span", { className: "stx-ev-usage", text: e.usageTokens + " tok" }) : null,
        badOutcome ? el("span", { className: "stx-outcome-bad", text: outcome }) : null,
        (e.isReasoning || e.hiddenReasoningCount > 0 || e.redactedSecretCount > 0)
          ? el("span", { className: "stx-redacted-tag", text: "已脱敏", title: "包含隐藏的推理字段或已脱敏敏感信息" })
          : null,
      ]);

      const main = el("div", { className: "stx-ev-main" }, [
        el("div", { className: "stx-ev-head" }, [headLeft, headRight]),
        el("div", { className: "stx-ev-preview", text: e.preview || "无摘要" }),
        e.timelinePct !== null
          ? el("div", { className: "stx-ev-rail", attrs: { "aria-hidden": "true" } }, [
              el("span", { className: "stx-ev-rail-dot" }),
            ])
          : null,
      ]);
      if (e.timelinePct !== null) {
        const dot = main.querySelector(".stx-ev-rail-dot");
        if (dot) dot.style.left = e.timelinePct.toFixed(2) + "%";
      }

      row.appendChild(gutter);
      row.appendChild(main);
      frag.appendChild(row);
    }
    container.appendChild(frag);
  }

  function refreshStandaloneViews() {
    const sum = state.standaloneSummary || { noiseCount: 0 };
    const filterRow = document.getElementById("stx-filter-row");
    if (filterRow) populateStandaloneFilterRow(filterRow, sum.noiseCount || 0);
    const list = document.getElementById("stx-stream-list");
    if (list) populateStandaloneStreamList(list);
    rerenderStandaloneTreeBody();
    const countBtns = document.querySelectorAll(".stx-type-stat");
    for (let i = 0; i < countBtns.length; i++) {
      const btn = countBtns[i];
      const isAct = Boolean(btn.dataset.kind && state.standaloneExactTypeFilter === btn.dataset.kind);
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-pressed", isAct ? "true" : "false");
    }
  }

  function renderStandaloneDetailPane(trace) {
    const panel = el("div", {
      id: "stx-event-inspector",
      className: "stx-pane stx-pane-detail",
      attrs: { tabindex: "-1", "aria-label": "独立 Trace 事件详情" },
    });

    const entry = state.selectedRowKey ? state.standaloneByKey.get(state.selectedRowKey) : null;
    if (!entry) {
      panel.appendChild(el("div", { className: "stx-pane-head" }, [
        el("span", { className: "stx-pane-title", text: "事件详情" }),
      ]));
      panel.appendChild(el("div", { className: "stx-pane-scroll" }, [
        el("p", { className: "stx-empty", text: "从左侧树或中间事件流选择一条事件查看详情。" }),
      ]));
      return panel;
    }

    const ev = entry.ev || {};
    const node = state.standaloneTree ? state.standaloneTree.nodesByKey.get(entry.key) : null;
    const parentEntry = entry.parentKey ? state.standaloneByKey.get(entry.parentKey) : null;
    const childNodes = node ? node.children : [];

    // Sticky detail header
    const head = el("div", { className: "stx-pane-head stx-detail-head" }, [
      el("div", { className: "stx-detail-head-top" }, [
        el("div", { className: "stx-detail-title-row" }, [
          el("span", { className: "stx-type-badge " + entry.cls }, [
            stxIconSvg(entry.kind, entry.isError),
            el("span", { text: entry.label }),
          ]),
          el("h2", { className: "stx-detail-title", text: "#" + entry.step + " · " + entry.title }),
        ]),
        el("div", { className: "stx-pane-actions" }, [
          el("button", {
            type: "button",
            className: "stx-btn stx-btn-xs",
            text: "上一条",
            on: { click: function () { selectStandaloneEvent(-1); } },
          }),
          el("button", {
            type: "button",
            className: "stx-btn stx-btn-xs",
            text: "下一条",
            on: { click: function () { selectStandaloneEvent(1); } },
          }),
        ]),
      ]),
    ]);

    const idRow = el("div", { className: "stx-detail-idrow mono" }, [
      el("span", { className: "stx-detail-id", text: ev.event_id || entry.key, title: ev.event_id || entry.key }),
      el("button", {
        type: "button",
        className: "stx-link-btn",
        text: "复制 ID",
        on: {
          click: function (e) {
            copyTextWithFeedback(ev.event_id || entry.key, e.currentTarget);
          },
        },
      }),
      state.selectedTracePath
        ? el("button", {
            type: "button",
            className: "stx-btn stx-btn-xs",
            text: "设为首错事件",
            on: {
              click: function () {
                state.annotationDraftFirstBad = {
                  targetKey: "trace:" + state.selectedTracePath,
                  eventId: ev.event_id || entry.key,
                  seq: typeof ev.seq === "number" ? ev.seq : null,
                  type: ev.type || null,
                };
                state.annotationInlineOpen = true;
                renderBody();
              },
            },
          })
        : null,
      ev.timestamp
        ? el("span", { className: "stx-detail-ts", text: formatCompactClock(ev.timestamp), title: formatUtc(ev.timestamp) })
        : null,
      entry.relMs !== null
        ? el("span", { className: "stx-detail-ts", text: "(" + formatRelOffset(entry.relMs) + ")" })
        : null,
    ]);
    head.appendChild(idRow);

    const tabs = el("div", { className: "stx-tabs", attrs: { role: "tablist" } });
    const tabDefs = [
      { id: "preview", label: "概览" },
      { id: "payload", label: "Payload JSON" },
      { id: "meta", label: "属性与原始" },
    ];
    for (let i = 0; i < tabDefs.length; i++) {
      const td = tabDefs[i];
      const active = state.standaloneDetailTab === td.id;
      tabs.appendChild(
        el("button", {
          type: "button",
          className: "stx-tab" + (active ? " is-active" : ""),
          text: td.label,
          attrs: { role: "tab", "aria-selected": active ? "true" : "false" },
          on: {
            click: function () {
              state.standaloneDetailTab = td.id;
              const oldDetail = document.getElementById("stx-event-inspector");
              if (oldDetail && oldDetail.parentNode) {
                oldDetail.parentNode.replaceChild(renderStandaloneDetailPane(trace), oldDetail);
              }
            },
          },
        })
      );
    }
    head.appendChild(tabs);
    panel.appendChild(head);

    const scroll = el("div", { className: "stx-pane-scroll stx-detail-body" });
    const cleanPayload = entry.cleanPayload && typeof entry.cleanPayload === "object" ? entry.cleanPayload : {};

    if (entry.isReasoning || entry.hiddenReasoningCount > 0 || entry.redactedSecretCount > 0) {
      const notices = [];
      if (entry.isReasoning) notices.push("私有推理事件，原始内容已剥离且不会展示。");
      else if (entry.hiddenReasoningCount > 0) notices.push("已隐藏 " + entry.hiddenReasoningCount + " 处内部推理字段。");
      if (entry.redactedSecretCount > 0) notices.push("已脱敏 " + entry.redactedSecretCount + " 处敏感/受限字段。");
      scroll.appendChild(
        el("div", { className: "stx-notice " + (entry.isReasoning ? "is-privacy" : "is-warn") }, [
          el("span", { text: notices.join(" ") }),
        ])
      );
    }

    if (state.standaloneDetailTab === "payload") {
      scroll.appendChild(
        el("div", { className: "stx-section-head" }, [
          el("span", { className: "stx-section-label", text: "脱敏后 Payload JSON" }),
          el("button", {
            type: "button",
            className: "stx-link-btn",
            text: "复制 JSON",
            on: {
              click: function (e) {
                copyTextWithFeedback(JSON.stringify(cleanPayload, null, 2), e.currentTarget);
              },
            },
          }),
        ])
      );
      scroll.appendChild(el("pre", { className: "stx-code stx-code-tall", text: JSON.stringify(cleanPayload, null, 2) }));
      panel.appendChild(scroll);
      return panel;
    }

    if (state.standaloneDetailTab === "meta") {
      scroll.appendChild(renderStandaloneEventMetaLedger(ev, entry, parentEntry, childNodes, trace));
      const fullClean = scrubForDisplay(ev);
      if (fullClean && typeof fullClean === "object") {
        fullClean.payload = cleanPayload;
      }
      scroll.appendChild(
        el("div", { className: "stx-section-head" }, [
          el("span", { className: "stx-section-label", text: "完整事件对象 JSON（已脱敏）" }),
          el("button", {
            type: "button",
            className: "stx-link-btn",
            text: "复制 JSON",
            on: {
              click: function (e) {
                copyTextWithFeedback(JSON.stringify(fullClean, null, 2), e.currentTarget);
              },
            },
          }),
        ])
      );
      scroll.appendChild(el("pre", { className: "stx-code stx-code-tall", text: JSON.stringify(fullClean, null, 2) }));
      panel.appendChild(scroll);
      return panel;
    }

    // Default tab: structured semantic preview
    const factStrip = el("div", { className: "stx-fact-strip mono" }, [
      el("span", { className: "stx-fact" }, [
        el("span", { className: "stx-fact-k", text: "type" }),
        el("span", { text: (ev.source || "agent") + ":" + entry.type }),
      ]),
      el("span", { className: "stx-fact" }, [
        el("span", { className: "stx-fact-k", text: "outcome" }),
        el("span", {
          className: entry.isError ? "stx-ink-bad" : "stx-ink-ok",
          text: ev.outcome || "ok",
        }),
      ]),
      entry.usageTokens !== null
        ? el("span", { className: "stx-fact" }, [
            el("span", { className: "stx-fact-k", text: "usage" }),
            el("span", { text: formatUsage(ev.usage) }),
          ])
        : null,
      parentEntry
        ? el("button", {
            type: "button",
            className: "stx-fact-link",
            text: "← 父节点 #" + parentEntry.step + " " + parentEntry.title,
            on: {
              click: function () {
                selectStandaloneEventByKey(parentEntry.key, { source: "detail" });
              },
            },
          })
        : el("span", { className: "stx-fact" }, [el("span", { className: "stx-fact-k", text: "parent" }), el("span", { text: "root" })]),
    ]);
    scroll.appendChild(factStrip);

    // Rich event-type-specific body
    scroll.appendChild(renderStandaloneRichContent(entry, cleanPayload, childNodes));

    // Direct child links (super useful for turn.start -> children, tool.call -> tool.result, command started -> completed)
    if (childNodes.length) {
      const shownKids = childNodes.slice(0, 12);
      const kidBox = el("div", { className: "stx-children-box" }, [
        el("div", { className: "stx-section-label", text: "直接子事件 (" + childNodes.length + ")" }),
      ]);
      const kidList = el("div", { className: "stx-children-list" });
      for (let i = 0; i < shownKids.length; i++) {
        const ce = shownKids[i].entry;
        kidList.appendChild(
          el("button", {
            type: "button",
            className: "stx-child-pill " + ce.cls,
            text: "#" + ce.step + " " + ce.title,
            title: ce.preview,
            on: {
              click: function () {
                selectStandaloneEventByKey(ce.key, { source: "detail" });
              },
            },
          })
        );
      }
      if (childNodes.length > shownKids.length) {
        kidList.appendChild(
          el("span", { className: "stx-more-note mono", text: "其余 " + (childNodes.length - shownKids.length) + " 项见左侧树" })
        );
      }
      kidBox.appendChild(kidList);
      scroll.appendChild(kidBox);
    }

    panel.appendChild(scroll);
    return panel;
  }

  function renderStandaloneRichContent(entry, p, childNodes) {
    const wrap = el("div", { className: "stx-rich-blocks" });

    if (entry.isReasoning) {
      const card = el("div", { className: "stx-block stx-block-privacy" }, [
        el("div", { className: "stx-block-head" }, [
          el("span", { className: "stx-section-label", text: "私有推理占位（已脱敏）" }),
          p.phase ? el("span", { className: "stx-inline-chip mono", text: String(p.phase) }) : null,
        ]),
        el("p", {
          className: "stx-privacy-text",
          text: "为避免泄露模型内部思维链，此事件中的私有推理内容已被剥离或隐藏。事件时序、父子关系、phase 与 usage 仍保持可追溯。",
        }),
        el("dl", { className: "stx-kv stx-kv-compact" }, [
          p.codex_type ? el("dt", { text: "codex_type" }) : null,
          p.codex_type ? el("dd", { className: "mono", text: String(p.codex_type) }) : null,
          p.item_type ? el("dt", { text: "item_type" }) : null,
          p.item_type ? el("dd", { className: "mono", text: String(p.item_type) }) : null,
          p.reason ? el("dt", { text: "reason" }) : null,
          p.reason ? el("dd", { className: "mono", text: String(p.reason) }) : null,
        ]),
      ]);
      wrap.appendChild(card);
      return wrap;
    }

    if (entry.kind === "user") {
      const txt = p.text !== undefined ? p.text : (p.message !== undefined ? p.message : (p.content !== undefined ? p.content : p.input));
      wrap.appendChild(
        el("div", { className: "stx-block stx-block-user" }, [
          el("div", { className: "stx-section-label", text: "用户输入" }),
          el("div", { className: "stx-prose-box", text: formatValueFull(txt) }),
        ])
      );
      return wrap;
    }

    if (entry.kind === "assistant" || entry.kind === "generation") {
      if (p.model) {
        wrap.appendChild(el("div", { className: "stx-inline-row" }, [
          el("span", { className: "stx-inline-chip mono", text: "model: " + String(p.model) }),
          p.phase ? el("span", { className: "stx-inline-chip mono", text: String(p.phase) }) : null,
        ]));
      }
      if (p.input !== undefined && p.input !== null && p.input !== "") {
        wrap.appendChild(
          el("div", { className: "stx-block" }, [
            el("div", { className: "stx-section-label", text: "输入 (input)" }),
            typeof p.input === "string"
              ? el("div", { className: "stx-prose-box", text: p.input })
              : el("pre", { className: "stx-code", text: JSON.stringify(p.input, null, 2) }),
          ])
        );
      }
      const out = p.text !== undefined ? p.text : (p.output !== undefined ? p.output : (p.response !== undefined ? p.response : (p.content !== undefined ? p.content : p.message)));
      wrap.appendChild(
        el("div", { className: "stx-block stx-block-assistant" }, [
          el("div", { className: "stx-section-label", text: entry.kind === "generation" ? "模型输出" : "助手回复" }),
          typeof out === "string"
            ? el("div", { className: "stx-prose-box", text: out || "（空）" })
            : el("pre", { className: "stx-code", text: formatValueFull(out) }),
        ])
      );
      return wrap;
    }

    if (entry.kind === "command") {
      const cmd = p.command || (p.args && p.args.command) || "";
      const exitOk = p.exit_code === 0;
      const exitBadge = p.exit_code !== undefined && p.exit_code !== null
        ? el("span", { className: "stx-inline-chip mono " + (exitOk ? "stx-chip-ok" : "stx-chip-bad"), text: "exit_code=" + p.exit_code })
        : null;
      wrap.appendChild(
        el("div", { className: "stx-block" }, [
          el("div", { className: "stx-block-head" }, [
            el("span", { className: "stx-section-label", text: "执行命令" }),
            el("div", { className: "stx-inline-row" }, [
              p.phase ? el("span", { className: "stx-inline-chip mono", text: String(p.phase) }) : null,
              p.status ? el("span", { className: "stx-inline-chip mono", text: String(p.status) }) : null,
              exitBadge,
            ]),
          ]),
          el("pre", { className: "stx-code stx-code-cmd", text: "$ " + String(cmd || "（未记录命令）") }),
        ])
      );
      if (p.output !== undefined && p.output !== null && p.output !== "") {
        wrap.appendChild(
          el("div", { className: "stx-block" }, [
            el("div", { className: "stx-section-label", text: "输出 (output)" }),
            el("pre", { className: "stx-code", text: formatValueFull(p.output) }),
          ])
        );
      }
      if (p.stderr !== undefined && p.stderr !== null && p.stderr !== "") {
        wrap.appendChild(
          el("div", { className: "stx-block stx-block-error" }, [
            el("div", { className: "stx-section-label", text: "stderr" }),
            el("pre", { className: "stx-code", text: formatValueFull(p.stderr) }),
          ])
        );
      }
      return wrap;
    }

    if (entry.kind === "tool_call") {
      const toolName = p.tool || p.name || "tool";
      const resultChild = childNodes.find(function (c) { return c.entry.kind === "tool_result"; });
      const argsVal = p.arguments !== undefined ? p.arguments : (p.args !== undefined ? p.args : p.input);
      wrap.appendChild(
        el("div", { className: "stx-inline-row" }, [
          p.server ? el("span", { className: "stx-inline-chip mono", text: "server: " + String(p.server) }) : null,
          el("span", { className: "stx-inline-chip mono", text: "tool: " + String(toolName) }),
          p.call_id ? el("span", { className: "stx-inline-chip mono", text: "call_id: " + String(p.call_id) }) : null,
          resultChild
            ? el("button", {
                type: "button",
                className: "stx-link-btn",
                text: "跳转结果 #" + resultChild.entry.step + " →",
                on: { click: function () { selectStandaloneEventByKey(resultChild.entry.key, { source: "detail" }); } },
              })
            : null,
        ])
      );
      wrap.appendChild(
        el("div", { className: "stx-block" }, [
          el("div", { className: "stx-block-head" }, [
            el("span", { className: "stx-section-label", text: "调用参数 (arguments)" }),
            el("button", {
              type: "button",
              className: "stx-link-btn",
              text: "复制",
              on: { click: function (e) { copyTextWithFeedback(formatValueFull(argsVal), e.currentTarget); } },
            }),
          ]),
          el("pre", { className: "stx-code", text: formatValueFull(argsVal) }),
        ])
      );
      return wrap;
    }

    if (entry.kind === "tool_result") {
      wrap.appendChild(
        el("div", { className: "stx-inline-row" }, [
          p.server ? el("span", { className: "stx-inline-chip mono", text: "server: " + String(p.server) }) : null,
          p.tool ? el("span", { className: "stx-inline-chip mono", text: "tool: " + String(p.tool) }) : null,
          p.call_id ? el("span", { className: "stx-inline-chip mono", text: "call_id: " + String(p.call_id) }) : null,
          p.status ? el("span", { className: "stx-inline-chip mono", text: String(p.status) }) : null,
        ])
      );
      if (p.error !== undefined && p.error !== null && p.error !== "") {
        wrap.appendChild(
          el("div", { className: "stx-block stx-block-error" }, [
            el("div", { className: "stx-section-label", text: "工具错误 (error)" }),
            el("pre", { className: "stx-code", text: formatValueFull(p.error) }),
          ])
        );
      }
      const resVal = p.result !== undefined ? p.result : p.output;
      wrap.appendChild(
        el("div", { className: "stx-block" }, [
          el("div", { className: "stx-block-head" }, [
            el("span", { className: "stx-section-label", text: "返回结果 (result)" }),
            el("button", {
              type: "button",
              className: "stx-link-btn",
              text: "复制",
              on: { click: function (e) { copyTextWithFeedback(formatValueFull(resVal), e.currentTarget); } },
            }),
          ]),
          el("pre", { className: "stx-code", text: formatValueFull(resVal) }),
        ])
      );
      return wrap;
    }

    if (entry.kind === "file_change") {
      const changes = Array.isArray(p.changes) ? p.changes : [];
      const paths = stxExtractFilePaths(p);
      const listBox = el("div", { className: "stx-block" }, [
        el("div", { className: "stx-section-label", text: "变更文件 (" + (changes.length || paths.length) + ")" }),
      ]);
      if (changes.length) {
        const ul = el("ul", { className: "stx-file-list" });
        for (let i = 0; i < changes.length; i++) {
          const c = changes[i];
          if (c && typeof c === "object") {
            ul.appendChild(
              el("li", { className: "stx-file-item mono" }, [
                c.kind ? el("span", { className: "stx-file-kind stx-fk-" + String(c.kind).toLowerCase(), text: String(c.kind) }) : null,
                el("span", { text: String(c.path || c.file || JSON.stringify(c)) }),
              ])
            );
          } else {
            ul.appendChild(el("li", { className: "stx-file-item mono", text: String(c) }));
          }
        }
        listBox.appendChild(ul);
      } else if (paths.length) {
        const ul = el("ul", { className: "stx-file-list" });
        paths.forEach(function (fp) {
          ul.appendChild(el("li", { className: "stx-file-item mono", text: fp }));
        });
        listBox.appendChild(ul);
      } else {
        listBox.appendChild(el("p", { className: "stx-empty", text: "未记录具体文件路径。" }));
      }
      wrap.appendChild(listBox);

      const diffText = p.diff || p.patch;
      if (diffText) {
        wrap.appendChild(
          el("div", { className: "stx-block" }, [
            el("div", { className: "stx-section-label", text: "Diff / Patch" }),
            renderDiffLinesSafe(String(diffText)),
          ])
        );
      }
      return wrap;
    }

    if (entry.kind === "error") {
      wrap.appendChild(
        el("div", { className: "stx-block stx-block-error" }, [
          el("div", { className: "stx-block-head" }, [
            el("span", { className: "stx-section-label", text: "错误详情" }),
            (p.error_code || p.code || p.http_status)
              ? el("span", { className: "stx-inline-chip mono stx-chip-bad", text: String(p.error_code || p.code || p.http_status) })
              : null,
          ]),
          el("pre", { className: "stx-code", text: formatValueFull(p.error !== undefined ? p.error : p) }),
        ])
      );
      return wrap;
    }

    // Generic / lifecycle / runtime events: show extracted input/output/error keys, then compact payload preview.
    let extractedAny = false;
    INPUT_KEYS.forEach(function (k) {
      if (p[k] !== undefined && p[k] !== null && p[k] !== "") {
        extractedAny = true;
        wrap.appendChild(el("div", { className: "stx-block" }, [
          el("div", { className: "stx-section-label", text: "输入 / " + k }),
          el("pre", { className: "stx-code", text: formatValueFull(p[k]) }),
        ]));
      }
    });
    OUTPUT_KEYS.forEach(function (k) {
      if (p[k] !== undefined && p[k] !== null && p[k] !== "") {
        extractedAny = true;
        wrap.appendChild(el("div", { className: "stx-block" }, [
          el("div", { className: "stx-section-label", text: "输出 / " + k }),
          el("pre", { className: "stx-code", text: formatValueFull(p[k]) }),
        ]));
      }
    });
    ERROR_KEYS.forEach(function (k) {
      if (p[k] !== undefined && p[k] !== null && p[k] !== "") {
        extractedAny = true;
        wrap.appendChild(el("div", { className: "stx-block stx-block-error" }, [
          el("div", { className: "stx-section-label", text: "错误 / " + k }),
          el("pre", { className: "stx-code", text: formatValueFull(p[k]) }),
        ]));
      }
    });

    if (!extractedAny || Object.keys(p).length > 0) {
      wrap.appendChild(
        el("div", { className: "stx-block" }, [
          el("div", { className: "stx-block-head" }, [
            el("span", { className: "stx-section-label", text: "事件数据 (payload)" }),
            el("button", {
              type: "button",
              className: "stx-link-btn",
              text: "复制 JSON",
              on: { click: function (e) { copyTextWithFeedback(JSON.stringify(p, null, 2), e.currentTarget); } },
            }),
          ]),
          el("pre", { className: "stx-code", text: JSON.stringify(p, null, 2) }),
        ])
      );
    }
    return wrap;
  }

  function renderStandaloneEventMetaLedger(ev, entry, parentEntry, childNodes, trace) {
    return el("dl", { className: "stx-kv" }, [
      el("dt", { text: "event_id" }),
      el("dd", { className: "mono", text: ev.event_id || entry.key }),
      el("dt", { text: "parent_event_id" }),
      el("dd", {}, [
        parentEntry
          ? el("button", {
              type: "button",
              className: "stx-link-btn mono",
              text: parentEntry.key + " (#" + parentEntry.step + ")",
              on: { click: function () { selectStandaloneEventByKey(parentEntry.key, { source: "detail" }); } },
            })
          : el("span", { className: "mono", text: ev.parent_event_id || "null（根节点）" }),
      ]),
      el("dt", { text: "seq / source / type" }),
      el("dd", { className: "mono", text: String(entry.step) + " · " + (ev.source || "agent") + " · " + entry.type }),
      el("dt", { text: "outcome" }),
      el("dd", { className: "mono " + (entry.isError ? "stx-ink-bad" : "stx-ink-ok"), text: ev.outcome || "ok" }),
      el("dt", { text: "timestamp" }),
      el("dd", { className: "mono", text: ev.timestamp ? formatUtc(ev.timestamp) : "未记录" }),
      el("dt", { text: "usage" }),
      el("dd", { className: "mono", text: formatUsage(ev.usage) }),
      el("dt", { text: "直接子事件" }),
      el("dd", { className: "mono", text: String(childNodes.length) }),
      el("dt", { text: "trace_id" }),
      el("dd", { className: "mono", text: (trace && trace.trace_id) || "—" }),
      el("dt", { text: "session_id" }),
      el("dd", { className: "mono", text: (trace && trace.session_id) || "—" }),
    ]);
  }

  function selectStandaloneEventByKey(key, opts) {
    const options = opts || {};
    const entry = findStandaloneEntry(key);
    if (!entry) return;
    const prevKey = state.selectedRowKey;
    state.selectedRowKey = entry.key;
    syncHash();

    // Update stream row selection in place.
    if (prevKey && prevKey !== entry.key) {
      const oldStreamRow = document.getElementById("trace-row-" + prevKey);
      if (oldStreamRow) {
        oldStreamRow.classList.remove("is-selected");
        oldStreamRow.setAttribute("aria-pressed", "false");
      }
      const oldTreeRow = document.getElementById("stx-tree-node-" + prevKey);
      if (oldTreeRow) {
        oldTreeRow.classList.remove("is-selected");
        oldTreeRow.setAttribute("aria-selected", "false");
      }
    }

    const hadMissingAncestor = !document.getElementById("stx-tree-node-" + entry.key);
    expandStandaloneAncestors(entry.key);
    if (hadMissingAncestor) {
      rerenderStandaloneTreeBody();
    } else {
      const newTreeRow = document.getElementById("stx-tree-node-" + entry.key);
      if (newTreeRow) {
        newTreeRow.classList.add("is-selected");
        newTreeRow.setAttribute("aria-selected", "true");
      }
    }

    const newStreamRow = document.getElementById("trace-row-" + entry.key);
    if (newStreamRow) {
      newStreamRow.classList.add("is-selected");
      newStreamRow.setAttribute("aria-pressed", "true");
    }

    const oldDetail = document.getElementById("stx-event-inspector");
    if (oldDetail && oldDetail.parentNode && state.standaloneTrace) {
      oldDetail.parentNode.replaceChild(renderStandaloneDetailPane(state.standaloneTrace), oldDetail);
    } else {
      renderAll();
    }

    if (options.source !== "tree") {
      const tRow = document.getElementById("stx-tree-node-" + entry.key);
      if (tRow) tRow.scrollIntoView({ block: "nearest" });
    }
    if (options.source !== "stream") {
      const sRow = document.getElementById("trace-row-" + entry.key);
      if (sRow) sRow.scrollIntoView({ block: "nearest" });
    }
  }

  function selectStandaloneEvent(delta) {
    const visible = getFilteredStandaloneEntries();
    const pool = visible.length ? visible : state.standaloneIndex;
    if (!pool.length) return;
    const current = pool.findIndex(function (item) {
      return item.key === state.selectedRowKey;
    });
    const next = current < 0 ? 0 : Math.max(0, Math.min(pool.length - 1, current + delta));
    if (pool[next]) {
      selectStandaloneEventByKey(pool[next].key, { source: "nav" });
    }
  }

  function renderCompareKpiStrip(b, comp, task, trial) {
    const metrics = b.metrics || {};
    const gate = metrics.gate || null;
    const mc = task ? task.metricsComparison : null;
    const fd = trial && trial.diff ? trial.diff.first_divergence : null;
    const attr = trial && trial.attribution ? trial.attribution : null;

    const gateVal =
      gate && typeof gate.passed === "boolean"
        ? gate.passed
          ? comp.complete
            ? "通过"
            : "通过（不完整）"
          : "未通过"
        : "未判定";
    const gateCls =
      gate && typeof gate.passed === "boolean"
        ? gate.passed && comp.complete
          ? "ink-ok"
          : gate.passed
            ? "ink-warn"
            : "ink-bad"
        : "ink-muted";

    const runVal =
      comp.expectedCount !== null ? comp.runCount + " / " + comp.expectedCount : String(comp.runCount);
    const runSub = comp.complete
      ? (comp.pairedTrialCount > 0 ? "已配对 " + comp.pairedTrialCount + " 组" : "运行矩阵完整")
      : "缺失 " + comp.missingRuns.length + " 项" + (comp.singleSidedTrialCount > 0 ? " · 单侧 " + comp.singleSidedTrialCount + " 组" : "");

    let passKVal = "—";
    let passKSub = "无任务对比指标";
    if (mc) {
      const bStr = mc.baseline ? (mc.baseline.pass_pow_k ? "✓" : "✗") + " " + mc.baseline.pass_count + "/" + mc.baseline.k : "缺失";
      const cStr = mc.candidate ? (mc.candidate.pass_pow_k ? "✓" : "✗") + " " + mc.candidate.pass_count + "/" + mc.candidate.k : "缺失";
      passKVal = bStr + " → " + cStr;
      passKSub = "当前任务 " + (task ? task.task_id : "");
      if (mc.candidate && Array.isArray(mc.candidate.wilson_ci_95) && mc.candidate.wilson_ci_95.length === 2) {
        passKSub += " · CI [" + mc.candidate.wilson_ci_95[0].toFixed(2) + ", " + mc.candidate.wilson_ci_95[1].toFixed(2) + "]";
      }
    }

    let divVal = "无分歧";
    let divCls = "ink-ok";
    let divSub = "当前试验序列一致";
    const fbd = trial && trial.diff ? trial.diff.first_behavioral_divergence : null;
    if (!trial || !trial.baseline || !trial.candidate) {
      divVal = "未配对";
      divCls = "ink-warn";
      divSub = "缺少基线或候选轨迹";
    } else if (fd) {
      divVal = DIFF_KIND_LABEL[fd.kind] || fd.kind;
      divCls = "ink-div";
      divSub = fd.kind === "final_state"
        ? "仅终态差异"
        : "B[" + (fd.baseline_index !== null && fd.baseline_index !== undefined ? fd.baseline_index : "—") + "] / C[" + (fd.candidate_index !== null && fd.candidate_index !== undefined ? fd.candidate_index : "—") + "]";
      if (fbd && fbd.event_diff && (fbd.baseline_index !== fd.baseline_index || fbd.candidate_index !== fd.candidate_index)) {
        const bEv = fbd.event_diff.baseline_event || fbd.event_diff.candidate_event || {};
        divSub += " · 行为 B[" + (fbd.baseline_index !== null && fbd.baseline_index !== undefined ? fbd.baseline_index : "—") + "] " + (bEv.type || fbd.kind);
      }
    }

    const attrVal = attr ? (CATEGORY_LABEL[attr.category] || attr.category || "unknown") : "无归因";
    const attrSub = attr
      ? "规则分 " + (typeof attr.confidence === "number" ? attr.confidence.toFixed(2) : "—") + " · " + (attr.causal_status || "unverified")
      : "需要配对轨迹";

    const bEvents = trial && trial.baseline && Array.isArray(trial.baseline.events) ? trial.baseline.events.length : null;
    const cEvents = trial && trial.candidate && Array.isArray(trial.candidate.events) ? trial.candidate.events.length : null;
    const cDur = trial && trial.candidate && trial.candidate.metadata ? trial.candidate.metadata.duration_ms : null;
    const bDur = trial && trial.baseline && trial.baseline.metadata ? trial.baseline.metadata.duration_ms : null;
    const evVal = (bEvents !== null ? bEvents : "—") + " → " + (cEvents !== null ? cEvents : "—") + " 事件";
    const evSubParts = [];
    if (typeof bDur === "number" || typeof cDur === "number") {
      evSubParts.push(formatDuration(bDur) + " → " + formatDuration(cDur));
    }
    const cUsage = trial && trial.candidate ? sumTraceUsage(trial.candidate) : null;
    if (cUsage && typeof cUsage.total_tokens === "number") {
      evSubParts.push("候选 " + cUsage.total_tokens + " tok");
    }

    return el("div", { className: "cmp-kpi-grid" }, [
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "回归门禁" }),
        el("span", { className: "cmp-kpi-value " + gateCls, text: gateVal }),
        el("span", { className: "cmp-kpi-sub", text: comp.complete ? "矩阵完整" : "矩阵不完整" }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "运行计数" }),
        el("span", { className: "cmp-kpi-value", text: runVal }),
        el("span", { className: "cmp-kpi-sub", text: runSub }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "pass^k（基线 → 候选）" }),
        el("span", { className: "cmp-kpi-value", text: passKVal }),
        el("span", { className: "cmp-kpi-sub", text: passKSub }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "首个分歧" }),
        el("span", { className: "cmp-kpi-value " + divCls, text: divVal }),
        el("span", { className: "cmp-kpi-sub", text: divSub }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "观察性归因" }),
        el("span", { className: "cmp-kpi-value", text: attrVal }),
        el("span", { className: "cmp-kpi-sub", text: attrSub }),
      ]),
      el("div", { className: "cmp-kpi-card" }, [
        el("span", { className: "cmp-kpi-label", text: "轨迹规模 / 耗时" }),
        el("span", { className: "cmp-kpi-value", text: evVal }),
        el("span", { className: "cmp-kpi-sub", text: evSubParts.join(" · ") || "无耗时/usage 记录" }),
      ]),
    ]);
  }

  function renderVerdictCard(b) {
    void b;
    if (!state.tasksIndex.length) {
      return el("div", { className: "cmp-verdict-card" }, [
        el("p", { className: "muted-note", text: "当前实验无任务或运行记录。" }),
      ]);
    }
    const task = getActiveTask();
    const trial = getActiveTrial();
    const cmpMeta = task ? classifyTaskComparison(task.metricsComparison, task) : null;
    const statusPillCls = cmpMeta
      ? cmpMeta.cls === "ink-ok"
        ? "stx-status-ok"
        : cmpMeta.cls === "ink-bad"
          ? "stx-status-bad"
          : cmpMeta.cls === "ink-warn"
            ? "stx-status-warn"
            : "stx-status-neutral"
      : "stx-status-neutral";

    const taskSelect = el("select", {
      className: "plain-select",
      id: "task-select",
      attrs: { "aria-label": "选择任务" },
      on: {
        change: function (e) {
          selectTaskTrial(e.target.value, null, false);
        },
      },
    });
    for (let i = 0; i < state.tasksIndex.length; i++) {
      const t = state.tasksIndex[i];
      taskSelect.appendChild(
        el("option", {
          text: t.task_id + (t.title ? " — " + t.title : ""),
          attrs: { value: t.task_id, selected: task && task.task_id === t.task_id },
        })
      );
    }

    const trialGroup = el("div", { className: "control-group" }, [
      el("span", { className: "control-label", text: "试验" }),
    ]);
    if (task) {
      for (let i = 0; i < task.trials.length; i++) {
        const tr = task.trials[i];
        const isCurrent = trial && trial.trial_index === tr.trial_index;
        const bSt = evaluateTraceStatus(tr.baseline);
        const cSt = evaluateTraceStatus(tr.candidate);
        trialGroup.appendChild(
          el("button", {
            type: "button",
            className: "text-btn" + (isCurrent ? " is-active" : ""),
            text: "t" + tr.trial_index + " [" + bSt.symbol + "→" + cSt.symbol + "]",
            title: "基线 " + bSt.text + " → 候选 " + cSt.text,
            attrs: { "aria-pressed": isCurrent ? "true" : "false" },
            on: {
              click: function () {
                selectTaskTrial(task.task_id, tr.trial_index, false);
              },
            },
          })
        );
      }
    }

    const statsNodes = [];
    if (trial) {
      const bSt = evaluateTraceStatus(trial.baseline);
      const cSt = evaluateTraceStatus(trial.candidate);
      statsNodes.push(el("span", {}, ["基线 ", el("span", { className: bSt.cls, text: bSt.symbol + " " + bSt.text })]));
      statsNodes.push(el("span", {}, ["候选 ", el("span", { className: cSt.cls, text: cSt.symbol + " " + cSt.text })]));
      const totalFailed = bSt.failedAssertionCount + cSt.failedAssertionCount;
      statsNodes.push(el("span", { className: totalFailed > 0 ? "ink-bad" : "ink-muted", text: "失败断言 " + totalFailed }));
    }

    const fdRow = state.alignedRows.find(function (r) { return r.isFirstDiv; });
    const actions = el("div", { className: "cmp-verdict-actions" }, [
      fdRow
        ? el("button", {
            type: "button",
            className: "stx-btn stx-btn-xs",
            text: "跳至首个分歧",
            on: { click: function () { selectEventRow(fdRow.key, true); } },
          })
        : null,
      el("button", {
        type: "button",
        className: "stx-btn stx-btn-xs",
        text: "查看配对轨迹",
        on: { click: function () { switchCompareEvidenceTab("traces", "layer-evidence"); } },
      }),
      el("button", {
        type: "button",
        className: "stx-btn stx-btn-xs",
        text: "查看断言与终态",
        on: { click: function () { switchCompareEvidenceTab("assertions", "layer-evidence"); } },
      }),
    ]);

    return el("div", { className: "cmp-verdict-card" }, [
      el("div", { className: "cmp-verdict-head" }, [
        el("h3", { className: "cmp-verdict-title" }, [
          el("span", { text: (task && (task.title || task.task_id)) || "任务对比" }),
          task ? el("code", { text: task.task_id }) : null,
          cmpMeta ? el("span", { className: "stx-status-pill " + statusPillCls, text: cmpMeta.label }) : null,
        ]),
        actions,
      ]),
      el("div", { className: "control-strip" }, [
        el("div", { className: "control-group" }, [
          el("label", { className: "control-label", text: "任务", attrs: { for: "task-select" } }),
          taskSelect,
        ]),
        trialGroup,
      ]),
      task && task.description ? el("p", { className: "muted-note", text: task.description }) : null,
      el("div", { className: "cmp-verdict-stats" }, statsNodes),
    ]);
  }

  function renderConclusionLayer(b) {
    const comp = computeCompleteness(b);
    const task = getActiveTask();
    const trial = getActiveTrial();
    const layer = el("section", { id: "layer-conclusion", className: "cmp-layer", attrs: { "aria-label": "结论层" } }, [
      el("div", { className: "cmp-layer-head" }, [
        el("div", { className: "cmp-layer-title-group" }, [
          el("span", { className: "cmp-layer-num", text: "01" }),
          el("h2", { className: "section-heading", text: "结论" }),
        ]),
        el("span", { className: "muted-note mono", text: "默认展开 · 汇总指标与当前试验判定" }),
      ]),
    ]);

    // Surface critical integrity/error alerts first.
    if (!comp.complete || comp.missingRuns.length > 0 || comp.singleSidedTrialCount > 0) {
      const box = el("div", { className: "note-strip is-warn" }, [
        el("strong", { text: "运行矩阵不完整" }),
        " 当前记录 ",
        el("code", { text: String(comp.runCount) }),
        comp.expectedCount !== null ? " / 预期 " + comp.expectedCount + " 次运行" : " 次运行",
        comp.singleSidedTrialCount > 0
          ? "，含 " + comp.singleSidedTrialCount + " 组单侧未配对试验"
          : "",
        comp.missingRuns.length ? "，缺失 " + comp.missingRuns.length + " 项" : "",
        "。",
      ]);
      if (comp.missingRuns.length) {
        const list = el("ul", { className: "plain-list" });
        for (let i = 0; i < comp.missingRuns.length; i++) {
          list.appendChild(el("li", { text: formatMissingRun(comp.missingRuns[i]) }));
        }
        box.appendChild(list);
      }
      layer.appendChild(box);
    }

    if (comp.hasInfraErrors) {
      layer.appendChild(
        el("div", { className: "note-strip is-infra" }, [
          el("strong", { text: "存在运行时错误" }),
          " ",
          String(comp.infraErrorCount),
          " 次运行记录了 ",
          el("code", { text: "error" }),
          " 字段。",
        ])
      );
    }

    if (comp.contradictedCount > 0) {
      layer.appendChild(
        el("div", { className: "note-strip is-bad" }, [
          el("strong", { text: "存在状态冲突" }),
          " ",
          String(comp.contradictedCount),
          " 次运行的原始 ",
          el("code", { text: "passed" }),
          " 与 ",
          el("code", { text: "error" }),
          " 或 grader 断言冲突，界面按失败判定并保留原始字段。",
        ])
      );
    }

    layer.appendChild(renderCompareKpiStrip(b, comp, task, trial));
    layer.appendChild(renderSubprojectBDiagnostics(b, task, trial));
    const annTrace = trial ? (trial.candidate || trial.baseline) : null;
    if (annTrace && b.id && annTrace.trace_id) {
      layer.appendChild(
        renderAnnotationForm({
          title: "标注当前试验（" + annTrace.task_id + " / t" + annTrace.trial_index + "）",
          targetKind: "experiment_run",
          targetKey: "exp:" + b.id + ":" + annTrace.trace_id,
          experimentId: b.id,
          taskId: annTrace.task_id || null,
          traceId: annTrace.trace_id,
          agentVersion: annTrace.agent_version || null,
          quickEvents: Array.isArray(annTrace.events) ? annTrace.events.slice(0, 80) : [],
        })
      );
    }
    layer.appendChild(renderVerdictCard(b));
    layer.appendChild(renderMetricsSection(b));
    layer.appendChild(renderOverviewSection(b));
    return layer;
  }

  function renderEvidenceLayer(b) {
    const trial = getActiveTrial();
    const diffCount = state.alignedRows.filter(function (r) { return r.kind !== "equal"; }).length;
    const finalDiffCount = trial && trial.diff && trial.diff.final_state_diffs ? Object.keys(trial.diff.final_state_diffs).length : 0;
    const attrCat = trial && trial.attribution && trial.attribution.category ? trial.attribution.category : "";
    const manifestItems = b.manifest && Array.isArray(b.manifest.items) ? b.manifest.items.length : 0;

    const tabs = [
      { id: "traces", label: "配对轨迹", count: state.alignedRows.length ? state.alignedRows.length + (diffCount ? " / " + diffCount + " 差异" : "") : "0" },
      { id: "assertions", label: "断言与终态", count: finalDiffCount ? finalDiffCount + " 差异" : "已核对" },
      { id: "attribution", label: "归因证据", count: attrCat || "无" },
      { id: "manifest", label: "变更清单", count: String(manifestItems) },
    ];

    const tabBar = el("div", { className: "cmp-evidence-tabs", attrs: { role: "tablist", "aria-label": "证据分类切换" } });
    for (let i = 0; i < tabs.length; i++) {
      const td = tabs[i];
      const active = state.compareEvidenceTab === td.id;
      tabBar.appendChild(
        el("button", {
          type: "button",
          className: "cmp-ev-tab" + (active ? " is-active" : ""),
          attrs: { role: "tab", "aria-selected": active ? "true" : "false" },
          on: {
            click: function () {
              switchCompareEvidenceTab(td.id);
            },
          },
        }, [
          el("span", { text: td.label }),
          el("span", { className: "cmp-ev-tab-count", text: td.count }),
        ])
      );
    }

    let panel;
    if (state.compareEvidenceTab === "assertions") panel = renderAssertionsSection(b);
    else if (state.compareEvidenceTab === "attribution") panel = renderAttributionSection(b);
    else if (state.compareEvidenceTab === "manifest") panel = renderManifestSection(b);
    else panel = renderPairedTraceSection(b);

    return el("section", { id: "layer-evidence", className: "cmp-layer", attrs: { "aria-label": "证据层" } }, [
      el("div", { className: "cmp-layer-head" }, [
        el("div", { className: "cmp-layer-title-group" }, [
          el("span", { className: "cmp-layer-num", text: "02" }),
          el("h2", { className: "section-heading", text: "证据" }),
        ]),
        el("span", { className: "muted-note mono", text: "配对轨迹 · 断言与终态 · 归因证据 · 变更清单" }),
      ]),
      tabBar,
      panel,
    ]);
  }

  function renderRawLayer(b) {
    const details = el("details", {
      id: "layer-raw",
      className: "cmp-layer cmp-raw-layer",
      attrs: { open: Boolean(state.rawLayerOpen) },
    });
    const ctaSpan = el("span", { className: "cmp-raw-cta", text: state.rawLayerOpen ? "收起原始数据" : "加载原始数据" });
    const summary = el("summary", { className: "cmp-raw-summary" }, [
      el("div", { className: "cmp-layer-title-group" }, [
        el("span", { className: "cmp-layer-num", text: "03" }),
        el("h2", { className: "section-heading", text: "原始数据" }),
        el("span", { className: "muted-note mono", text: "默认折叠 · 按需加载 JSONL 与 Bundle JSON" }),
      ]),
      ctaSpan,
    ]);
    details.addEventListener("toggle", function () {
      state.rawLayerOpen = details.open;
      ctaSpan.textContent = details.open ? "收起原始数据" : "加载原始数据";
    });
    details.appendChild(summary);
    details.appendChild(el("div", { className: "cmp-raw-body" }, [renderRawSection(b)]));
    return details;
  }

  function renderOverviewSection(b) {
    const prov = b.provenance || {};
    const cfg = b.config || {};
    const comp = computeCompleteness(b);
    const lf = b.langfuse || {};
    const warnings = Array.isArray(b.warnings) ? b.warnings : [];

    const sec = el("div", { id: "sec-overview", className: "cmp-sub-section" }, [
      el("h3", { className: "sub-heading", text: "运行来源与配置" }),
    ]);

    const lfText =
      typeof lf.uploaded_count === "number" ||
      typeof lf.failed_count === "number" ||
      typeof lf.pending_count === "number"
        ? "已上传 " +
          (lf.uploaded_count || 0) +
          " 条 / 失败 " +
          (lf.failed_count || 0) +
          " 条" +
          (typeof lf.pending_count === "number" ? " / 未上传或未记录 " + lf.pending_count + " 条" : "")
        : "无汇总信息";

    const ledger = el("dl", { className: "kv-ledger" }, [
      el("dt", { text: "运行类型" }),
      el("dd", { text: prov.kind || "未记录" }),
      el("dt", { text: "Harness" }),
      el("dd", {}, [
        prov.harness || "未记录",
        prov.harness_version ? el("span", { className: "ink-muted", text: " (" + prov.harness_version + ")" }) : null,
      ]),
      el("dt", { text: "精确模型路由" }),
      el("dd", {}, [
        el("code", { text: prov.model || "未记录" }),
        prov.provider ? el("span", { className: "ink-muted", text: " · " + prov.provider }) : null,
      ]),
      el("dt", { text: "执行环境" }),
      el("dd", { text: prov.environment_kind || "未记录" }),
      el("dt", { text: "版本对比" }),
      el("dd", {}, [
        el("code", { text: cfg.baseline_version || "未记录" }),
        " → ",
        el("code", { text: cfg.candidate_version || "未记录" }),
        typeof cfg.trials === "number" ? " · 每任务 " + cfg.trials + " 次试验" : "",
      ]),
      el("dt", { text: "运行数 / 完整性" }),
      el("dd", {}, [
        el("code", {
          text:
            comp.expectedCount !== null
              ? comp.runCount + " / " + comp.expectedCount
              : String(comp.runCount),
        }),
        " · ",
        el("span", {
          className: comp.complete ? "ink-ok" : "ink-warn",
          text: comp.complete ? "矩阵完整" : "矩阵不完整",
        }),
        comp.singleSidedTrialCount > 0
          ? el("span", {
              className: "ink-warn",
              text: " · 单侧未配对 " + comp.singleSidedTrialCount + " 组",
            })
          : comp.pairedTrialCount > 0
            ? el("span", {
                className: "ink-muted",
                text: " · 已配对 " + comp.pairedTrialCount + " 组",
              })
            : null,
      ]),
      el("dt", { text: "Langfuse 同步" }),
      el("dd", {}, [
        el("span", {
          className: (lf.failed_count || 0) > 0 ? "ink-warn" : "ink-muted",
          text: lfText,
        }),
      ]),
      el("dt", { text: "Schema / 状态" }),
      el("dd", {}, [
        el("code", { text: "v" + (b.schema_version !== undefined ? b.schema_version : "?") }),
        " · ",
        EXP_STATUS_LABEL[b.status] || b.status || "未知",
        " · ",
        el("span", { className: "mono", text: formatUtc(b.created_at) }),
      ]),
    ]);
    sec.appendChild(ledger);

    if (warnings.length) {
      const warnWrap = el("div", { className: "note-strip is-warn" }, [
        el("strong", { text: "实验警告（" + warnings.length + "）" }),
      ]);
      const ul = el("ul", { className: "plain-list" });
      for (let i = 0; i < warnings.length; i++) {
        ul.appendChild(
          el("li", {
            text: typeof warnings[i] === "string" ? warnings[i] : safeJsonString(warnings[i], 0),
          })
        );
      }
      warnWrap.appendChild(ul);
      sec.appendChild(warnWrap);
    }

    return sec;
  }

  function renderMetricsSection(b) {
    const metrics = b.metrics || {};
    const gate = metrics.gate || null;
    const comp = computeCompleteness(b);
    const taskComparisons = Array.isArray(metrics.comparisons) ? metrics.comparisons : [];
    const baseMetricsByTask = new Map();
    const candMetricsByTask = new Map();
    if (Array.isArray(metrics.baseline)) {
      metrics.baseline.forEach(function (m) {
        if (m && m.task_id) baseMetricsByTask.set(m.task_id, m);
      });
    }
    if (Array.isArray(metrics.candidate)) {
      metrics.candidate.forEach(function (m) {
        if (m && m.task_id) candMetricsByTask.set(m.task_id, m);
      });
    }
    const taskMetaById = new Map();
    if (Array.isArray(b.tasks)) {
      b.tasks.forEach(function (t) {
        if (t && t.id) taskMetaById.set(t.id, t);
      });
    }

    const sec = el("div", { id: "sec-metrics", className: "cmp-sub-section" }, [
      el("h3", { className: "sub-heading", text: "任务通过率与回归门禁" }),
    ]);

    if (!gate) {
      sec.appendChild(
        el("div", { className: "note-strip is-warn", text: "未提供 regression gate 判定结果。" })
      );
    } else {
      const gateStripClass = gate.passed && comp.complete ? "is-ok" : "is-bad";
      const gateHeadline = gate.passed
        ? comp.complete
          ? "门禁通过（gate.passed = true）"
          : "门禁字段为通过，但运行矩阵不完整"
        : "门禁未通过（gate.passed = false）";
      const gateBox = el("div", { className: "note-strip " + gateStripClass }, [
        el("strong", { text: gateHeadline }),
      ]);
      const summaryParts = [];
      if (comp.singleSidedTrialCount > 0) {
        summaryParts.push("单侧未配对 " + comp.singleSidedTrialCount + " 组");
      }
      if (Array.isArray(gate.improved_tasks) && gate.improved_tasks.length) {
        summaryParts.push("提升 " + gate.improved_tasks.join(", "));
      }
      if (Array.isArray(gate.regressed_promoted_tasks) && gate.regressed_promoted_tasks.length) {
        summaryParts.push("回归任务失败 " + gate.regressed_promoted_tasks.join(", "));
      }
      if (Array.isArray(gate.other_regressed_tasks) && gate.other_regressed_tasks.length) {
        summaryParts.push("其他回归任务 " + gate.other_regressed_tasks.join(", "));
      }
      if (Array.isArray(gate.flaky_tasks) && gate.flaky_tasks.length) {
        summaryParts.push("波动任务 " + gate.flaky_tasks.join(", "));
      }
      if (summaryParts.length) {
        gateBox.appendChild(el("div", { className: "muted-note", text: summaryParts.join(" · ") }));
      }
      if (Array.isArray(gate.reasons) && gate.reasons.length) {
        const ul = el("ul", { className: "plain-list" });
        for (let i = 0; i < gate.reasons.length; i++) {
          ul.appendChild(el("li", { text: String(gate.reasons[i]) }));
        }
        gateBox.appendChild(ul);
      }
      sec.appendChild(gateBox);
    }

    const allTaskIds = [];
    const seen = new Set();
    taskComparisons.forEach(function (mc) {
      if (mc && mc.task_id && !seen.has(mc.task_id)) {
        seen.add(mc.task_id);
        allTaskIds.push(mc.task_id);
      }
    });
    state.tasksIndex.forEach(function (t) {
      if (!seen.has(t.task_id)) {
        seen.add(t.task_id);
        allTaskIds.push(t.task_id);
      }
    });

    if (!allTaskIds.length) {
      sec.appendChild(el("p", { className: "muted-note", text: "暂无任务指标数据。" }));
    } else {
      const compById = new Map();
      taskComparisons.forEach(function (mc) {
        if (mc && mc.task_id) compById.set(mc.task_id, mc);
      });
      const taskEntryById = new Map();
      state.tasksIndex.forEach(function (t) {
        taskEntryById.set(t.task_id, t);
      });

      const table = el("table", { className: "ledger-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "任务" }),
            el("th", { text: "分集" }),
            el("th", { text: "基线 通过/k" }),
            el("th", { text: "基线 pass^k" }),
            el("th", { text: "候选 通过/k" }),
            el("th", { text: "候选 pass^k" }),
            el("th", { text: "状态与说明" }),
          ]),
        ]),
      ]);
      const tbody = el("tbody");

      for (let i = 0; i < allTaskIds.length; i++) {
        const taskId = allTaskIds[i];
        const mc = compById.get(taskId) || null;
        const tEntry = taskEntryById.get(taskId) || null;
        const cmpMeta = classifyTaskComparison(mc, tEntry);
        const bm = (mc && mc.baseline) || baseMetricsByTask.get(taskId) || null;
        const cm = (mc && mc.candidate) || candMetricsByTask.get(taskId) || null;
        const tMeta = taskMetaById.get(taskId) || null;
        const isCurrent = state.selectedTaskId === taskId;
        let baseHasConflict = false;
        let candHasConflict = false;
        if (tEntry && Array.isArray(tEntry.trials)) {
          for (let j = 0; j < tEntry.trials.length; j++) {
            const trItem = tEntry.trials[j];
            if (trItem.baseline && evaluateTraceStatus(trItem.baseline).isContradicted) {
              baseHasConflict = true;
            }
            if (trItem.candidate && evaluateTraceStatus(trItem.candidate).isContradicted) {
              candHasConflict = true;
            }
          }
        }

        const noteText = cmpMeta.singleSided
          ? mc && mc.note
            ? "单侧未配对（" + mc.note + "）"
            : "单侧未配对"
          : mc && mc.note
            ? mc.note
            : "";

        const tr = el("tr", {
          className: "is-clickable" + (isCurrent ? " is-selected" : ""),
          on: {
            click: function (e) {
              if (e.target && e.target.closest("a, button")) return;
              selectTaskTrial(taskId, null, true);
            },
          },
        }, [
          el("td", {}, [
            el("a", {
              text: taskId,
              attrs: {
                href: buildHashHref({ task: taskId, trial: null, ev: "" }),
              },
              on: {
                click: function (e) {
                  e.preventDefault();
                  selectTaskTrial(taskId, null, true);
                },
              },
            }),
            tMeta && tMeta.title
              ? el("div", { className: "muted-note", text: tMeta.title })
              : null,
            mc && mc.is_promoted_regression
              ? el("div", { className: "ink-tag ink-warn", text: "[回归集任务]" })
              : null,
          ]),
          el("td", {
            className: "num",
            text: tMeta && tMeta.split ? tMeta.split : "—",
          }),
          el("td", { className: "num" }, [
            bm
              ? bm.pass_count +
                "/" +
                bm.k +
                " (" +
                (bm.pass_rate * 100).toFixed(0) +
                "%)"
              : el("span", { className: "ink-warn", text: "缺失" }),
            baseHasConflict
              ? el("div", { className: "ink-tag ink-bad", text: "原标冲突" })
              : null,
          ]),
          el("td", { className: "num" }, [
            bm
              ? el("span", {
                  className: bm.pass_pow_k ? "ink-ok" : "ink-bad",
                  text: (bm.pass_pow_k ? "✓ 是" : "✗ 否") + (bm.is_flaky ? " (flaky)" : ""),
                })
              : "—",
          ]),
          el("td", { className: "num" }, [
            cm
              ? cm.pass_count +
                "/" +
                cm.k +
                " (" +
                (cm.pass_rate * 100).toFixed(0) +
                "%)"
              : el("span", { className: "ink-warn", text: "缺失" }),
            candHasConflict
              ? el("div", { className: "ink-tag ink-bad", text: "原标冲突" })
              : null,
          ]),
          el("td", { className: "num" }, [
            cm
              ? el("span", {
                  className: cm.pass_pow_k ? "ink-ok" : "ink-bad",
                  text: (cm.pass_pow_k ? "✓ 是" : "✗ 否") + (cm.is_flaky ? " (flaky)" : ""),
                })
              : "—",
          ]),
          el("td", {}, [
            el("span", {
              className: "ink-tag " + cmpMeta.cls,
              text: cmpMeta.label,
            }),
            !cmpMeta.singleSided && cmpMeta.partialSingleSided
              ? el("div", {
                  className: "ink-tag ink-warn",
                  text:
                    cmpMeta.singleSidedTrialCount > 0
                      ? "含 " + cmpMeta.singleSidedTrialCount + " 组单侧试验"
                      : "基线与候选 k 不一致",
                })
              : null,
            noteText
              ? el("div", { className: "muted-note", text: noteText })
              : null,
          ]),
        ]);
        tbody.appendChild(tr);
      }

      table.appendChild(tbody);
      sec.appendChild(el("div", { className: "table-wrap" }, [table]));
    }

    // Promotions eligibility / records
    const promotions = Array.isArray(b.promotions) ? b.promotions : [];
    sec.appendChild(el("h3", { className: "sub-heading", text: "回归样本晋升评估" }));
    if (!promotions.length) {
      sec.appendChild(
        el("p", {
          className: "muted-note",
          text: "当前实验未记录晋升样本（promotions 为空）。",
        })
      );
    } else {
      const pList = el("ul", { className: "plain-list" });
      for (let i = 0; i < promotions.length; i++) {
        const p = promotions[i] || {};
        const taskId = p.task_id || (p.case && p.case.task_id) || "未指定任务";
        const codes = Array.isArray(p.reason_codes) ? p.reason_codes : [];
        const reasons = Array.isArray(p.reasons) ? p.reasons : [];
        const promoStatus = p.promoted
          ? { text: "已晋升", cls: "ink-ok" }
          : p.eligible === true
            ? { text: "符合晋升条件（未写入）", cls: "ink-warn" }
            : { text: p.status === "blocked" ? "被阻止/不符合" : "未晋升", cls: "ink-muted" };
        const item = el("li", {}, [
          el("code", { text: taskId }),
          " · ",
          el("span", {
            className: promoStatus.cls,
            text: promoStatus.text,
          }),
          " · 因果状态 ",
          el("code", { text: p.causal_status || "unverified" }),
          p.attribution_category
            ? el("span", {
                className: "ink-muted",
                text:
                  " · " +
                  p.attribution_category +
                  (typeof p.attribution_confidence === "number"
                    ? " (" + p.attribution_confidence.toFixed(2) + " rule)"
                    : ""),
              })
            : null,
          p.digest ? el("span", { className: "ink-muted", text: " · " + p.digest.slice(0, 18) + "…" }) : null,
        ]);
        if (codes.length) {
          item.appendChild(
            el("div", {
              className: "muted-note",
              text: codes
                .map(function (c) {
                  return c + (REASON_CODE_LABEL[c] ? "（" + REASON_CODE_LABEL[c] + "）" : "");
                })
                .join(" · "),
            })
          );
        }
        if (reasons.length) {
          item.appendChild(
            el("div", { className: "muted-note", text: reasons.join(" · ") })
          );
        }
        pList.appendChild(item);
      }
      sec.appendChild(pList);
    }

    return sec;
  }

  function renderAlignmentSvg(rows, fd) {
    const count = rows.length;
    if (!count) return null;
    const padX = 28;
    const width = 760;
    const height = 112;
    const plotW = width - padX * 2;
    const stepW = Math.max(8, Math.min(34, plotW / Math.max(count, 1)));
    const actualW = stepW * count;
    const startX = Math.max(padX, (width - actualW) / 2);
    const baseY = 34;
    const candY = 74;

    const svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "基线与候选事件对齐草图，共 " + count + " 个对齐步骤",
    });

    svg.appendChild(
      svgEl("text", {
        x: 6,
        y: baseY + 4,
        fill: "#64635e",
        "font-family": "Cascadia Mono, Consolas, monospace",
        "font-size": 10,
      }, ["B"])
    );
    svg.appendChild(
      svgEl("text", {
        x: 6,
        y: candY + 4,
        fill: "#64635e",
        "font-family": "Cascadia Mono, Consolas, monospace",
        "font-size": 10,
      }, ["C"])
    );

    // Baseline horizontal ink line
    svg.appendChild(
      svgEl("line", {
        x1: startX,
        y1: baseY,
        x2: startX + actualW,
        y2: baseY,
        stroke: "#c8c3b8",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      svgEl("line", {
        x1: startX,
        y1: candY,
        x2: startX + actualW,
        y2: candY,
        stroke: "#c8c3b8",
        "stroke-width": 1,
      })
    );

    let eq = 0;
    let chg = 0;
    let add = 0;
    let rem = 0;

    for (let i = 0; i < count; i++) {
      const r = rows[i];
      const cx = startX + i * stepW + stepW / 2;
      if (r.kind === "equal") eq++;
      else if (r.kind === "changed") chg++;
      else if (r.kind === "added" || r.kind === "cand_only") add++;
      else if (r.kind === "removed" || r.kind === "base_only") rem++;

      const isSelected = r.key === state.selectedRowKey;

      if (r.isFirstDiv) {
        svg.appendChild(
          svgEl("rect", {
            x: cx - Math.max(5, stepW * 0.42),
            y: 14,
            width: Math.max(10, stepW * 0.84),
            height: 78,
            rx: 4,
            fill: "#fef3c7",
            stroke: "#d97706",
            "stroke-width": 1.2,
          })
        );
        svg.appendChild(
          svgEl("text", {
            x: cx,
            y: 10,
            "text-anchor": "middle",
            fill: "#92400e",
            "font-family": "Cascadia Mono, Consolas, monospace",
            "font-size": 9,
          }, ["首个分歧"])
        );
      }

      if (r.baseEv && r.candEv) {
        svg.appendChild(
          svgEl("line", {
            x1: cx,
            y1: baseY,
            x2: cx,
            y2: candY,
            stroke: r.kind === "changed" ? "#d97706" : "#18181b",
            "stroke-width": r.kind === "changed" ? 1.5 : 0.9,
            "stroke-dasharray": r.kind === "changed" ? "2,2" : "",
          })
        );
      }

      const clickHandler = function () {
        selectEventRow(r.key, true);
      };

      if (r.baseEv) {
        const bNode = svgEl("circle", {
          cx: cx,
          cy: baseY,
          r: isSelected ? 5 : 3.6,
          fill: r.kind === "removed" ? "#b91c1c" : r.kind === "changed" ? "#d97706" : "#18181b",
          stroke: isSelected ? "#1d4ed8" : "#ffffff",
          "stroke-width": isSelected ? 1.8 : 0.9,
          style: "cursor:pointer",
        }, [svgEl("title", {}, ["#" + r.step + " B[" + r.bi + "] " + r.baseEv.source + ":" + r.baseEv.type])]);
        bNode.addEventListener("click", clickHandler);
        svg.appendChild(bNode);
      }

      if (r.candEv) {
        const cNode = svgEl("circle", {
          cx: cx,
          cy: candY,
          r: isSelected ? 5 : 3.6,
          fill: r.kind === "added" ? "#15803d" : r.kind === "changed" ? "#d97706" : "#18181b",
          stroke: isSelected ? "#1d4ed8" : "#ffffff",
          "stroke-width": isSelected ? 1.8 : 0.9,
          style: "cursor:pointer",
        }, [svgEl("title", {}, ["#" + r.step + " C[" + r.ci + "] " + r.candEv.source + ":" + r.candEv.type])]);
        cNode.addEventListener("click", clickHandler);
        svg.appendChild(cNode);
      }

      if (r.isEvidence) {
        svg.appendChild(
          svgEl("text", {
            x: cx,
            y: 99,
            "text-anchor": "middle",
            fill: "#1d4ed8",
            "font-family": "Cascadia Mono, Consolas, monospace",
            "font-size": 9,
          }, ["证"])
        );
      }
    }

    const captionParts = [
      "对齐草图（点击节点跳转）",
      "一致 " + eq,
      "变更 " + chg,
      "新增 " + add,
      "缺失 " + rem,
    ];
    if (fd && fd.kind === "final_state") captionParts.push("· 事件序列一致，分歧在终态 final_state");

    return el("figure", { className: "alignment-figure" }, [
      svg,
      el("figcaption", { className: "alignment-figcaption", text: captionParts.join(" · ") }),
    ]);
  }

  function renderTraceSideMeta(label, trace) {
    const col = el("div", { className: "pair-col" }, [
      el("h4", { className: "pair-col-title", text: label }),
    ]);
    if (!trace) {
      col.appendChild(el("p", { className: "muted-note ink-bad", text: "未记录该侧运行轨迹。" }));
      return col;
    }
    const md = trace.metadata || {};
    const status = evaluateTraceStatus(trace);
    const lf = md.langfuse || null;
    const lfUrl = lf && lf.url ? safeHref(lf.url) : null;
    const totalUsage = sumTraceUsage(trace);

    const dl = el("dl", { className: "kv-ledger" }, [
      el("dt", { text: "结果" }),
      el("dd", {}, [
        el("span", { className: "ink-tag " + status.cls, text: status.text }),
        el("div", {
          className: "mono " + (status.isContradicted ? "ink-bad" : "ink-muted"),
          text: formatRawFlagSummary(status),
        }),
        status.contradictions.length
          ? el("div", {
              className: "ink-bad mono",
              text: "冲突 " + status.contradictions.join(" · "),
            })
          : null,
        trace.error ? el("div", { className: "ink-bad mono", text: "error " + scrubText(trace.error) }) : null,
      ]),
      el("dt", { text: "版本 / Trace ID" }),
      el("dd", {}, [
        el("code", { text: trace.agent_version || "—" }),
        " · ",
        el("code", { text: trace.trace_id || "（无 ID）" }),
      ]),
      el("dt", { text: "Session / 耗时" }),
      el("dd", {}, [
        el("code", { text: trace.session_id || "无" }),
        " · ",
        el("span", { className: "mono", text: formatDuration(md.duration_ms) }),
      ]),
      el("dt", { text: "Token Usage" }),
      el("dd", { className: "mono", text: formatUsage(totalUsage) }),
      el("dt", { text: "Langfuse" }),
      el("dd", {}, [
        lfUrl
          ? el("a", {
              text: "查看云端轨迹 (" + (lf.trace_id || "trace") + ")",
              attrs: { href: lfUrl, target: "_blank", rel: "noopener noreferrer" },
            })
          : lf && lf.error
            ? el("span", { className: "ink-bad", text: "上传失败 " + scrubText(lf.error) })
            : lf && lf.uploaded === false
              ? el("span", { className: "ink-muted", text: "未上传" })
              : lf && lf.uploaded === true
                ? el("span", { className: "ink-ok", text: "已上传（未提供 URL）" })
                : el("span", { className: "ink-muted", text: "无 Langfuse 记录" }),
      ]),
    ]);
    col.appendChild(dl);

    col.appendChild(el("div", { className: "muted-note mono", text: "可见最终输出（metadata.final_response）" }));
    if (md.final_response !== undefined && md.final_response !== null && md.final_response !== "") {
      col.appendChild(el("div", { className: "text-block", text: formatValueFull(md.final_response) }));
    } else {
      col.appendChild(el("p", { className: "muted-note", text: "未记录可见最终输出。" }));
    }

    return col;
  }

  function renderPairedTraceSection(b) {
    void b;
    const sec = el("div", { id: "sec-traces", className: "cmp-ev-panel" });

    if (!state.tasksIndex.length) {
      sec.appendChild(el("p", { className: "muted-note", text: "当前实验无任务或运行记录。" }));
      return sec;
    }

    const task = getActiveTask();
    const trial = getActiveTrial();

    const filterGroup = el("div", { className: "control-group" }, [
      el("span", { className: "control-label", text: "过滤" }),
      el("button", {
        type: "button",
        className: "text-btn" + (state.filterMode === "all" ? " is-active" : ""),
        text: "全部事件",
        attrs: { "aria-pressed": state.filterMode === "all" ? "true" : "false" },
        on: {
          click: function () {
            setFilterMode("all");
          },
        },
      }),
      el("button", {
        type: "button",
        className: "text-btn" + (state.filterMode === "diff" ? " is-active" : ""),
        text: "仅分歧/证据",
        attrs: { "aria-pressed": state.filterMode === "diff" ? "true" : "false" },
        on: {
          click: function () {
            setFilterMode("diff");
          },
        },
      }),
    ]);

    const trialNavGroup = el("div", { className: "control-group" }, [
      el("span", { className: "control-label mono", text: trial ? task.task_id + " · trial " + trial.trial_index : "" }),
      el("button", {
        type: "button",
        className: "stx-btn stx-btn-xs",
        text: "上一试验",
        on: { click: function () { moveTrialSelection(-1); } },
      }),
      el("button", {
        type: "button",
        className: "stx-btn stx-btn-xs",
        text: "下一试验",
        on: { click: function () { moveTrialSelection(1); } },
      }),
    ]);

    sec.appendChild(el("div", { className: "control-strip" }, [trialNavGroup, filterGroup]));

    if (!trial) {
      sec.appendChild(el("p", { className: "muted-note", text: "该任务下暂无试验轨迹。" }));
      return sec;
    }

    // Task description & actual input
    const refMeta = (trial.candidate && trial.candidate.metadata) || (trial.baseline && trial.baseline.metadata) || {};
    const taskTitle = task.title || refMeta.task_title || task.task_id;
    sec.appendChild(
      el("h3", { className: "sub-heading" }, [
        taskTitle,
        " ",
        el("code", { text: task.task_id }),
        task.split ? el("span", { className: "muted-note mono", text: " · " + (SPLIT_LABEL[task.split] || task.split) }) : null,
      ])
    );
    if (task.description) {
      sec.appendChild(el("p", { className: "prose", text: task.description }));
    }

    const baseInput = trial.baseline && trial.baseline.metadata ? trial.baseline.metadata.input : undefined;
    const candInput = trial.candidate && trial.candidate.metadata ? trial.candidate.metadata.input : undefined;
    const inputsDiffer =
      baseInput !== undefined &&
      candInput !== undefined &&
      safeJsonString(baseInput, 0) !== safeJsonString(candInput, 0);

    if (inputsDiffer) {
      sec.appendChild(
        el("div", { className: "pair-grid" }, [
          el("div", { className: "pair-col" }, [
            el("div", { className: "muted-note mono ink-warn", text: "基线输入（metadata.input，与候选不同）" }),
            el("div", { className: "text-block", text: formatValueFull(baseInput) }),
          ]),
          el("div", { className: "pair-col" }, [
            el("div", { className: "muted-note mono ink-warn", text: "候选输入（metadata.input，与基线不同）" }),
            el("div", { className: "text-block", text: formatValueFull(candInput) }),
          ]),
        ])
      );
    } else if (candInput !== undefined || baseInput !== undefined) {
      sec.appendChild(el("div", { className: "muted-note mono", text: "实际任务输入（metadata.input）" }));
      sec.appendChild(
        el("div", {
          className: "text-block",
          text: formatValueFull(candInput !== undefined ? candInput : baseInput),
        })
      );
    }

    // Side-by-side metadata & visible model final_response
    const baseLabel =
      "基线 Baseline" +
      (trial.baseline ? " (" + trial.baseline.agent_version + ")" : "（缺失）");
    const candLabel =
      "候选 Candidate" +
      (trial.candidate ? " (" + trial.candidate.agent_version + ")" : "（缺失）");
    sec.appendChild(
      el("div", { className: "pair-grid" }, [
        renderTraceSideMeta(baseLabel, trial.baseline),
        renderTraceSideMeta(candLabel, trial.candidate),
      ])
    );

    // First divergence summary banner
    const diff = trial.diff;
    const fd = diff && diff.first_divergence ? diff.first_divergence : null;
    if (!trial.baseline || !trial.candidate) {
      sec.appendChild(
        el("div", { className: "note-strip is-warn" }, [
          el("strong", { text: "单侧轨迹未配对" }),
          " 当前试验仅有",
          trial.baseline ? "基线" : "候选",
          "运行，缺少配对侧，无法计算序列分歧。",
        ])
      );
    } else if (fd) {
      const fdRow = state.alignedRows.find(function (r) {
        return r.isFirstDiv;
      });
      const fdBox = el("div", { className: "note-strip is-div" }, [
        el("strong", { text: "首个分歧（" + (DIFF_KIND_LABEL[fd.kind] || fd.kind) + "）" }),
        " ",
        scrubText(fd.summary || ""),
        " ",
        fdRow
          ? el("button", {
              type: "button",
              className: "text-btn",
              text: "跳至首个分歧行",
              on: {
                click: function () {
                  selectEventRow(fdRow.key, true);
                },
              },
            })
          : fd.kind === "final_state"
            ? el("button", {
                type: "button",
                className: "text-btn",
                text: "查看终态差异",
                on: {
                  click: function () {
                    switchCompareEvidenceTab("assertions", "layer-evidence");
                  },
                },
              })
            : null,
      ]);
      const fdMeta = [];
      if (fd.baseline_index !== null && fd.baseline_index !== undefined) {
        fdMeta.push("baseline[" + fd.baseline_index + "]");
      }
      if (fd.candidate_index !== null && fd.candidate_index !== undefined) {
        fdMeta.push("candidate[" + fd.candidate_index + "]");
      }
      if (diff && typeof diff.added !== "undefined") {
        fdMeta.push(
          "变更 " +
            ((diff.changed && diff.changed.length) || 0) +
            " · 新增 " +
            ((diff.added && diff.added.length) || 0) +
            " · 缺失 " +
            ((diff.removed && diff.removed.length) || 0)
        );
      }
      if (fdMeta.length) {
        fdBox.appendChild(el("div", { className: "muted-note mono", text: fdMeta.join(" · ") }));
      }
      sec.appendChild(fdBox);
    } else if (diff && diff.identical) {
      sec.appendChild(
        el("div", { className: "note-strip is-ok", text: "归一化后，基线与候选事件序列及终态完全一致。" })
      );
    }

    // Minimalist monochrome alignment diagram
    const diagram = renderAlignmentSvg(state.alignedRows, fd);
    if (diagram) {
      diagram.id = "alignment-figure";
      sec.appendChild(diagram);
    }

    // Keyboard hints
    sec.appendChild(
      el("p", { className: "muted-note mono" }, [
        "快捷键 ",
        el("kbd", { text: "↑" }),
        "/",
        el("kbd", { text: "↓" }),
        " 或 ",
        el("kbd", { text: "j" }),
        "/",
        el("kbd", { text: "k" }),
        " 切换事件 · ",
        el("kbd", { text: "d" }),
        " 定位首个分歧 · ",
        el("kbd", { text: "[" }),
        "/",
        el("kbd", { text: "]" }),
        " 切换试验 · ",
        el("kbd", { text: "Enter" }),
        " 跳至详情",
      ])
    );

    const visibleRows = getVisibleRows();
    if (!state.alignedRows.length) {
      sec.appendChild(el("p", { className: "muted-note", text: "当前试验没有记录事件（events: []）。" }));
    } else if (!visibleRows.length) {
      sec.appendChild(
        el("p", { className: "muted-note" }, [
          "当前筛选下无分歧事件。",
          " ",
          el("button", {
            type: "button",
            className: "text-btn",
            text: "显示全部事件",
            on: {
              click: function () {
                setFilterMode("all");
              },
            },
          }),
        ])
      );
    } else {
      const table = el("table", { className: "trace-table", attrs: { "aria-label": "配对事件轨迹" } }, [
        el("colgroup", {}, [
          el("col", { className: "col-idx" }),
          el("col", { className: "col-side" }),
          el("col", { className: "col-side" }),
        ]),
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "步骤" }),
            el("th", { text: "基线事件（Baseline）" }),
            el("th", { text: "候选事件（Candidate）" }),
          ]),
        ]),
      ]);
      const tbody = el("tbody");

      for (let i = 0; i < visibleRows.length; i++) {
        const row = visibleRows[i];
        const clsList = ["ev-" + row.kind];
        if (row.isFirstDiv) clsList.push("ev-first-div");
        if (row.isEvidence) clsList.push("ev-evidence");
        if (row.key === state.selectedRowKey) clsList.push("is-selected");

        const flagLabel = row.isFirstDiv
          ? "★ 首分歧"
          : DIFF_KIND_LABEL[row.kind] || row.kind;
        const flagCls = row.isFirstDiv
          ? "ink-div"
          : row.kind === "added"
            ? "ink-ok"
            : row.kind === "removed"
              ? "ink-bad"
              : row.kind === "changed"
                ? "ink-warn"
                : "ink-muted";

        const tr = el("tr", {
          id: "trace-row-" + row.key,
          className: clsList.join(" "),
          dataset: { rowKey: row.key },
        }, [
          el("td", {}, [
            el("span", { className: "ev-step-num", text: "#" + row.step }),
            el("span", { className: "ev-flag " + flagCls, text: flagLabel }),
            row.isEvidence
              ? el("span", { className: "ev-flag ink-evidence", text: "[证据]" })
              : null,
          ]),
          renderTraceCell(row, "base"),
          renderTraceCell(row, "cand"),
        ]);
        tbody.appendChild(tr);
      }

      table.appendChild(tbody);
      sec.appendChild(el("div", { className: "table-wrap" }, [table]));
    }

    // Selected Event Detail Inspector
    sec.appendChild(renderEventInspector(trial));

    return sec;
  }

  function renderTraceCell(row, side) {
    const ev = side === "base" ? row.baseEv : row.candEv;
    const idx = side === "base" ? row.bi : row.ci;
    const td = el("td", { className: side === "base" ? "cell-base" : "cell-cand" });
    if (!ev) {
      td.appendChild(el("span", { className: "trace-empty-side", text: "（无对应事件）" }));
      return td;
    }
    const outcomeCls =
      ev.outcome && ev.outcome !== "ok" && ev.outcome !== "pass" ? "ink-bad" : "ink-muted";
    const preview = summarizeEventPayload(ev);
    const btn = el("button", {
      type: "button",
      className: "trace-row-btn",
      attrs: { "aria-pressed": row.key === state.selectedRowKey ? "true" : "false" },
      on: {
        click: function () {
          selectEventRow(row.key, false);
        },
        keydown: function (e) {
          if (e.key === "Enter") {
            const insp = document.getElementById("event-inspector");
            if (insp) insp.focus();
          }
        },
      },
    }, [
      el("div", { className: "ev-head-line" }, [
        el("span", { className: "ink-muted", text: "[" + idx + "] s" + ev.seq }),
        el("span", { className: "ev-head-sig", text: ev.source + ":" + ev.type }),
        ev.outcome ? el("span", { className: outcomeCls, text: ev.outcome }) : null,
      ]),
      preview ? el("div", { className: "ev-preview", text: preview }) : null,
    ]);
    td.appendChild(btn);
    return td;
  }

  function renderEventInspector(trial) {
    const row = getSelectedRow();
    const panel = el("div", {
      id: "event-inspector",
      className: "inspector-panel",
      attrs: { tabindex: "-1", "aria-label": "选中事件详情" },
    });
    if (!row) {
      panel.appendChild(el("p", { className: "muted-note", text: "点击上方任意事件行查看实际输入、输出与字段差异。" }));
      return panel;
    }

    const head = el("div", { className: "inspector-head" }, [
      el("h3", { className: "inspector-title" }, [
        "事件详情 · #" + row.step + " · " + (DIFF_KIND_LABEL[row.kind] || row.kind),
        row.isFirstDiv ? el("span", { className: "ink-div", text: " ★ 首个分歧" }) : null,
        row.isEvidence ? el("span", { className: "ink-muted", text: " · 归因证据事件" }) : null,
      ]),
      el("div", { className: "control-group" }, [
        el("button", {
          type: "button",
          className: "text-btn",
          text: "上一条",
          on: {
            click: function () {
              moveEventSelection(-1);
            },
          },
        }),
        el("button", {
          type: "button",
          className: "text-btn",
          text: "下一条",
          on: {
            click: function () {
              moveEventSelection(1);
            },
          },
        }),
      ]),
    ]);
    panel.appendChild(head);

    if (row.diff && row.diff.field_diffs && Object.keys(row.diff.field_diffs).length) {
      const fDiffs = row.diff.field_diffs;
      const fKeys = Object.keys(fDiffs).sort();
      const dt = el("table", { className: "ledger-table" }, [
        el("thead", {}, [
          el("tr", {}, [
            el("th", { text: "差异字段" }),
            el("th", { text: "变更" }),
            el("th", { text: "基线 (before)" }),
            el("th", { text: "候选 (after)" }),
          ]),
        ]),
      ]);
      const db = el("tbody");
      for (let i = 0; i < fKeys.length; i++) {
        const k = fKeys[i];
        const entry = fDiffs[k] || {};
        db.appendChild(
          el("tr", {}, [
            el("td", {}, [el("code", { text: k })]),
            el("td", { className: "num", text: entry.change || "changed" }),
            el("td", { className: "diff-before", text: formatValueFull(entry.before) }),
            el("td", { className: "diff-after", text: formatValueFull(entry.after) }),
          ])
        );
      }
      dt.appendChild(db);
      panel.appendChild(el("div", { className: "table-wrap" }, [dt]));
    }

    panel.appendChild(
      el("div", { className: "pair-grid" }, [
        renderSingleEventDetail("基线事件", row.baseEv, row.bi, trial.baseline),
        renderSingleEventDetail("候选事件", row.candEv, row.ci, trial.candidate),
      ])
    );

    return panel;
  }

  function renderSingleEventDetail(label, ev, idx, trace) {
    const col = el("div", { className: "pair-col" }, [
      el("h4", { className: "pair-col-title", text: label + (idx !== null ? " [" + idx + "]" : "") }),
    ]);
    if (!ev) {
      col.appendChild(el("p", { className: "muted-note", text: "此侧无对应事件。" }));
      return col;
    }

    const parentRow = ev.parent_event_id ? findRowByKeyOrEventId(ev.parent_event_id) : null;
    const stats = { hiddenReasoningCount: 0, redactedSecretCount: 0 };
    const cleanPayload = scrubForDisplay(ev.payload || {}, stats);

    col.appendChild(
      el("dl", { className: "kv-ledger" }, [
        el("dt", { text: "event_id" }),
        el("dd", {}, [el("code", { text: ev.event_id || "—" })]),
        el("dt", { text: "parent_event_id" }),
        el("dd", {}, [
          ev.parent_event_id
            ? parentRow
              ? el("button", {
                  type: "button",
                  className: "text-btn",
                  text: ev.parent_event_id + " (跳至 #" + parentRow.step + ")",
                  on: {
                    click: function () {
                      if (state.standaloneTrace) {
                        state.selectedRowKey = parentRow.key;
                        renderAll();
                      } else {
                        selectEventRow(parentRow.key, true);
                      }
                    },
                  },
                })
              : el("code", { text: ev.parent_event_id })
            : el("span", { className: "ink-muted", text: "null（根事件）" }),
        ]),
        el("dt", { text: "类型 / 来源" }),
        el("dd", {}, [el("code", { text: ev.source + ":" + ev.type }), " · seq=", String(ev.seq)]),
        el("dt", { text: "结果 / 时间" }),
        el("dd", {}, [
          el("span", {
            className: ev.outcome && ev.outcome !== "ok" && ev.outcome !== "pass" ? "ink-bad" : "ink-ok",
            text: ev.outcome || "ok",
          }),
          ev.timestamp ? " · " + formatUtc(ev.timestamp) : "",
        ]),
        el("dt", { text: "Usage" }),
        el("dd", { className: "mono", text: formatUsage(ev.usage) }),
      ])
    );

    if (stats.hiddenReasoningCount > 0) {
      col.appendChild(
        el("p", {
          className: "muted-note ink-warn",
          text: "已隐藏 " + stats.hiddenReasoningCount + " 处内部推理字段。",
        })
      );
    }

    // Highlighted actual input / output / error sections
    if (cleanPayload && typeof cleanPayload === "object") {
      const shown = [];
      INPUT_KEYS.forEach(function (k) {
        if (cleanPayload[k] !== undefined && cleanPayload[k] !== null && cleanPayload[k] !== "") {
          shown.push({ label: "输入 / " + k, value: cleanPayload[k] });
        }
      });
      OUTPUT_KEYS.forEach(function (k) {
        if (cleanPayload[k] !== undefined && cleanPayload[k] !== null && cleanPayload[k] !== "") {
          shown.push({ label: "输出 / " + k, value: cleanPayload[k] });
        }
      });
      ERROR_KEYS.forEach(function (k) {
        if (cleanPayload[k] !== undefined && cleanPayload[k] !== null && cleanPayload[k] !== "") {
          shown.push({ label: "错误 / " + k, value: cleanPayload[k], isErr: true });
        }
      });

      for (let i = 0; i < shown.length; i++) {
        col.appendChild(
          el("div", {
            className: "muted-note mono" + (shown[i].isErr ? " ink-bad" : ""),
            text: shown[i].label,
          })
        );
        col.appendChild(
          el("div", {
            className: "text-block",
            text:
              typeof shown[i].value === "string"
                ? shown[i].value
                : JSON.stringify(shown[i].value, null, 2),
          })
        );
      }
    }

    const details = el("details", { className: "plain-details" }, [
      el("summary", { text: "展开完整 payload JSON" }),
      el("pre", { text: JSON.stringify(cleanPayload, null, 2) }),
    ]);
    col.appendChild(details);
    void trace;
    return col;
  }

  function renderAssertionsSection(b) {
    void b;
    const trial = getActiveTrial();
    const sec = el("div", { id: "sec-assertions", className: "cmp-ev-panel" }, [
      el("h3", { className: "sub-heading", text: "确定性断言与终态" }),
    ]);
    if (!trial) {
      sec.appendChild(el("p", { className: "muted-note", text: "当前未选择试验。" }));
      return sec;
    }

    sec.appendChild(
      el("div", { className: "pair-grid assertions-grid" }, [
        renderGraderColumn("基线断言（Baseline）", trial.baseline),
        renderGraderColumn("候选断言（Candidate）", trial.candidate),
      ])
    );

    const diff = trial.diff;
    const finalDiffs = diff && diff.final_state_diffs ? diff.final_state_diffs : {};
    const envDiffs = diff && diff.environment_diffs ? diff.environment_diffs : {};

    sec.appendChild(el("h3", { className: "sub-heading", text: "终态差异（final_state_diffs）" }));
    const fKeys = Object.keys(finalDiffs).sort();
    if (!fKeys.length) {
      sec.appendChild(
        el("p", {
          className: "muted-note",
          text:
            trial.baseline && trial.candidate
              ? "归一化后基线与候选 final_state 无差异。"
              : "单侧轨迹缺失，无法对比 final_state。",
        })
      );
    } else {
      sec.appendChild(renderMappingDiffTable(finalDiffs, fKeys));
    }

    const eKeys = Object.keys(envDiffs).sort();
    if (eKeys.length) {
      sec.appendChild(el("h3", { className: "sub-heading", text: "环境配置差异（environment_diffs）" }));
      sec.appendChild(renderMappingDiffTable(envDiffs, eKeys));
    }

    // Full final_state JSON expandable
    const fsDetails = el("details", { className: "plain-details" }, [
      el("summary", { text: "展开基线 / 候选完整 final_state JSON" }),
      el("div", { className: "pair-grid" }, [
        el("div", { className: "pair-col" }, [
          el("div", { className: "muted-note mono", text: "基线 final_state" }),
          el("pre", { text: trial.baseline ? safeJsonString(trial.baseline.final_state || {}, 2) : "（无轨迹）" }),
        ]),
        el("div", { className: "pair-col" }, [
          el("div", { className: "muted-note mono", text: "候选 final_state" }),
          el("pre", { text: trial.candidate ? safeJsonString(trial.candidate.final_state || {}, 2) : "（无轨迹）" }),
        ]),
      ]),
    ]);
    sec.appendChild(fsDetails);

    return sec;
  }

  function formatShortHash(raw) {
    if (typeof raw !== "string" || !raw.trim()) return "未记录";
    const trimmed = raw.trim();
    const prefix = "sha256:";
    if (trimmed.toLowerCase().startsWith(prefix)) {
      const hex = trimmed.slice(prefix.length);
      return hex.length > 12 ? "sha256:" + hex.slice(0, 12) + "…" : trimmed;
    }
    return trimmed.length > 16 ? trimmed.slice(0, 15) + "…" : trimmed;
  }

  function formatEvidenceSourceLabel(raw) {
    if (typeof raw !== "string" || !raw.trim()) return "未记录";
    const key = raw.trim();
    return EVIDENCE_SOURCE_LABEL[key] || key;
  }

  function formatGradingKindLabel(raw) {
    if (typeof raw !== "string" || !raw.trim()) return "未知";
    const key = raw.trim();
    return GRADING_KIND_LABEL[key] || key;
  }

  function formatGradingPassText(val) {
    if (val === true) return "通过";
    if (val === false) return "未通过";
    return "未记录";
  }

  function formatAssertionChangeValue(val) {
    if (val === true) return "通过";
    if (val === false) return "未通过";
    if (val === null || val === undefined) return "无";
    return String(val);
  }

  function extractGraderSummary(trace) {
    const md = trace && trace.metadata && typeof trace.metadata === "object" ? trace.metadata : {};
    const grading =
      md.grading && typeof md.grading === "object" && !Array.isArray(md.grading) ? md.grading : null;
    const grader =
      md.grader && typeof md.grader === "object" && !Array.isArray(md.grader) ? md.grader : null;
    const prov =
      md.provenance && typeof md.provenance === "object" && !Array.isArray(md.provenance)
        ? md.provenance
        : null;
    const history = Array.isArray(md.grading_history)
      ? md.grading_history.filter(function (item) {
          return item && typeof item === "object";
        })
      : [];

    function pickString(key) {
      const sources = [grading, grader, prov];
      for (let i = 0; i < sources.length; i++) {
        const src = sources[i];
        if (src && typeof src[key] === "string" && src[key].trim()) return src[key].trim();
      }
      return null;
    }

    const graderVersion = pickString("grader_version");
    const graderRevision = pickString("grader_revision");
    const graderSource = pickString("grader_source");
    const graderId = pickString("grader_id");
    const graderCodeSha256 = pickString("grader_code_sha256");
    const evidenceSource = pickString("evidence_source");
    const regradedAt =
      grading && typeof grading.regraded_at === "string" && grading.regraded_at.trim()
        ? grading.regraded_at.trim()
        : null;
    const hasInitialPassed = Boolean(grading && Object.prototype.hasOwnProperty.call(grading, "initial_passed"));
    const initialPassed = hasInitialPassed
      ? grading.initial_passed
      : history.length && Object.prototype.hasOwnProperty.call(history[0], "passed")
        ? history[0].passed
        : undefined;
    const initialGraderVersion =
      grading && typeof grading.initial_grader_version === "string" && grading.initial_grader_version.trim()
        ? grading.initial_grader_version.trim()
        : prov && typeof prov.initial_grader_version === "string" && prov.initial_grader_version.trim()
          ? prov.initial_grader_version.trim()
          : history.length && typeof history[0].grader_version === "string" && history[0].grader_version.trim()
            ? history[0].grader_version.trim()
            : null;
    const revisionCount =
      grading && typeof grading.revision_count === "number" && Number.isFinite(grading.revision_count)
        ? grading.revision_count
        : history.length || null;
    const hasIdentity = Boolean(
      graderVersion ||
        graderRevision ||
        graderSource ||
        graderId ||
        graderCodeSha256 ||
        evidenceSource ||
        regradedAt
    );

    return {
      hasGradingRecord: Boolean(grading),
      hasIdentity: hasIdentity,
      graderVersion: graderVersion,
      graderRevision: graderRevision,
      graderSource: graderSource,
      graderId: graderId,
      graderCodeSha256: graderCodeSha256,
      evidenceSource: evidenceSource,
      regradedAt: regradedAt,
      initialPassed: initialPassed,
      initialGraderVersion: initialGraderVersion,
      revisionCount: revisionCount,
      history: history,
    };
  }

  function renderAssertionsTable(assertions) {
    const table = el("table", { className: "ledger-table assertions-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "断言" }),
          el("th", { text: "结果" }),
          el("th", { text: "expected" }),
          el("th", { text: "actual" }),
        ]),
      ]),
    ]);
    const tbody = el("tbody");
    for (let i = 0; i < assertions.length; i++) {
      const a = assertions[i] || {};
      tbody.appendChild(
        el("tr", {}, [
          el("td", {}, [el("code", { text: a.name || "assertion_" + i })]),
          el("td", { className: "num" }, [
            el("span", {
              className: a.passed === true ? "ink-ok" : "ink-bad",
              text: a.passed === true ? "✓ 通过" : "✗ 失败",
            }),
          ]),
          el("td", { className: "mono", text: formatValueFull(a.expected) }),
          el("td", { className: "mono", text: formatValueFull(a.actual) }),
        ])
      );
    }
    table.appendChild(tbody);
    return el("div", { className: "table-wrap" }, [table]);
  }

  function renderGraderIdentityBlock(summary) {
    const wrap = el("div", { className: "grader-meta-block" });
    if (!summary.hasIdentity) {
      wrap.appendChild(el("p", { className: "muted-note", text: "未记录评分器标识信息。" }));
    } else {
      const versionNodes = [];
      if (summary.graderVersion) {
        versionNodes.push(el("code", { text: summary.graderVersion }));
      } else {
        versionNodes.push(el("span", { className: "ink-muted", text: "未记录" }));
      }
      if (summary.graderRevision) {
        versionNodes.push(
          el("span", {
            className: "ink-muted mono",
            text: " · rev " + summary.graderRevision,
          })
        );
      }

      const evNodes = [
        el("span", { text: formatEvidenceSourceLabel(summary.evidenceSource) }),
      ];
      if (summary.evidenceSource) {
        evNodes.push(
          el("div", {
            className: "mono ink-muted grader-sub-code",
            text: summary.evidenceSource,
          })
        );
      }

      const hashNodes = summary.graderCodeSha256
        ? [
            el("code", {
              text: formatShortHash(summary.graderCodeSha256),
              title: summary.graderCodeSha256,
            }),
          ]
        : [el("span", { className: "ink-muted", text: "未记录" })];

      const dlChildren = [
        el("dt", { text: "评分器" }),
        el("dd", {}, versionNodes),
        el("dt", { text: "证据来源" }),
        el("dd", {}, evNodes),
        el("dt", { text: "代码哈希" }),
        el("dd", {}, hashNodes),
      ];
      if (summary.regradedAt) {
        dlChildren.push(el("dt", { text: "最近重评" }));
        dlChildren.push(
          el("dd", {}, [
            el("span", { className: "mono", text: formatUtc(summary.regradedAt) }),
            summary.revisionCount !== null
              ? el("span", {
                  className: "ink-muted mono",
                  text: " · 修订 " + summary.revisionCount,
                })
              : null,
          ])
        );
      }
      wrap.appendChild(el("dl", { className: "kv-ledger grader-meta-ledger" }, dlChildren));

      const detailItems = [];
      if (summary.graderId) {
        detailItems.push(el("dt", { text: "grader_id" }));
        detailItems.push(el("dd", {}, [el("code", { text: summary.graderId })]));
      }
      if (summary.graderSource) {
        detailItems.push(el("dt", { text: "grader_source" }));
        detailItems.push(el("dd", {}, [el("code", { text: summary.graderSource })]));
      }
      if (summary.graderCodeSha256) {
        detailItems.push(el("dt", { text: "完整代码哈希" }));
        detailItems.push(el("dd", {}, [el("code", { text: summary.graderCodeSha256 })]));
      }
      if (summary.evidenceSource) {
        detailItems.push(el("dt", { text: "evidence_source" }));
        detailItems.push(el("dd", {}, [el("code", { text: summary.evidenceSource })]));
      }
      if (summary.hasGradingRecord || summary.initialGraderVersion) {
        detailItems.push(el("dt", { text: "原始评分器" }));
        detailItems.push(
          el("dd", {}, [
            summary.initialGraderVersion
              ? el("code", { text: summary.initialGraderVersion })
              : el("span", { className: "ink-muted", text: "未记录" }),
          ])
        );
      }
      if (summary.initialPassed !== undefined) {
        detailItems.push(el("dt", { text: "原始判定" }));
        detailItems.push(
          el("dd", {}, [
            el("span", {
              className:
                summary.initialPassed === true
                  ? "ink-ok"
                  : summary.initialPassed === false
                    ? "ink-bad"
                    : "ink-muted",
              text: formatGradingPassText(summary.initialPassed),
            }),
          ])
        );
      }
      if (detailItems.length) {
        wrap.appendChild(
          el("details", { className: "plain-details grader-entry-details" }, [
            el("summary", { text: "展开评分器完整标识" }),
            el("dl", { className: "kv-ledger grader-meta-ledger" }, detailItems),
          ])
        );
      }
    }

    if (!summary.history.length) {
      wrap.appendChild(
        el("p", {
          className: "muted-note",
          text: "当前仅含原始评分，暂无重评历史记录。",
        })
      );
      return wrap;
    }

    const first = summary.history[0];
    const last = summary.history[summary.history.length - 1];
    let summaryText = "展开评分历史（" + summary.history.length + " 条记录";
    if (
      summary.history.length > 1 &&
      typeof first.passed === "boolean" &&
      typeof last.passed === "boolean" &&
      first.passed !== last.passed
    ) {
      summaryText +=
        "，判定变更 " +
        formatGradingPassText(first.passed) +
        "→" +
        formatGradingPassText(last.passed);
    }
    summaryText += "）";

    const hTable = el("table", { className: "ledger-table grader-history-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "修订" }),
          el("th", { text: "版本与证据" }),
          el("th", { text: "时间" }),
          el("th", { text: "判定" }),
          el("th", { text: "断言变更" }),
        ]),
      ]),
    ]);
    const hBody = el("tbody");
    const snapshotDetailsList = [];

    for (let i = 0; i < summary.history.length; i++) {
      const entry = summary.history[i];
      const idx =
        typeof entry.entry_index === "number" && Number.isFinite(entry.entry_index)
          ? entry.entry_index
          : i;
      const kindText = formatGradingKindLabel(entry.kind);
      const kindCls = entry.kind === "initial" ? "ink-muted" : "ink-evidence";
      const timeRaw = entry.regraded_at || entry.recorded_at || null;
      const passCls =
        entry.passed === true ? "ink-ok" : entry.passed === false ? "ink-bad" : "ink-muted";
      const passSymbol = entry.passed === true ? "✓ " : entry.passed === false ? "✗ " : "— ";

      const verCellNodes = [];
      if (entry.grader_version) {
        verCellNodes.push(el("code", { text: entry.grader_version }));
      } else {
        verCellNodes.push(el("span", { className: "ink-muted", text: "未记录" }));
      }
      if (entry.grader_revision) {
        verCellNodes.push(
          el("div", { className: "mono ink-muted grader-sub-code", text: "rev " + entry.grader_revision })
        );
      }
      if (entry.grader_code_sha256) {
        verCellNodes.push(
          el("div", { className: "grader-sub-code" }, [
            el("code", {
              text: formatShortHash(entry.grader_code_sha256),
              title: entry.grader_code_sha256,
            }),
          ])
        );
      }
      if (entry.evidence_source) {
        verCellNodes.push(
          el("div", {
            className: "ink-muted grader-sub-code",
            text: formatEvidenceSourceLabel(entry.evidence_source),
            title: entry.evidence_source,
          })
        );
      }

      const passCellNodes = [
        el("span", { className: passCls, text: passSymbol + formatGradingPassText(entry.passed) }),
      ];
      if (
        typeof entry.previous_passed === "boolean" &&
        typeof entry.passed === "boolean" &&
        entry.previous_passed !== entry.passed
      ) {
        passCellNodes.push(
          el("div", {
            className: "mono ink-warn grader-sub-code",
            text:
              "原 " +
              formatGradingPassText(entry.previous_passed) +
              "→" +
              formatGradingPassText(entry.passed),
          })
        );
      }
      if (entry.is_infra_error === true) {
        passCellNodes.push(
          el("div", { className: "ink-infra grader-sub-code", text: "基础设施错误" })
        );
      }

      const changeCell = el("td");
      if (Array.isArray(entry.assertion_changes)) {
        if (!entry.assertion_changes.length) {
          changeCell.appendChild(el("span", { className: "ink-muted", text: "无断言变更" }));
        } else {
          for (let j = 0; j < entry.assertion_changes.length; j++) {
            const ch = entry.assertion_changes[j] || {};
            changeCell.appendChild(
              el("div", { className: "grader-change-item" }, [
                el("code", { text: ch.name || "assertion_" + j }),
                el("span", {
                  className: "mono ink-muted",
                  text:
                    " " +
                    formatAssertionChangeValue(ch.before) +
                    "→" +
                    formatAssertionChangeValue(ch.after),
                }),
              ])
            );
          }
        }
      } else if (entry.kind === "initial") {
        changeCell.appendChild(el("span", { className: "ink-muted", text: "原始记录" }));
      } else {
        changeCell.appendChild(el("span", { className: "ink-muted", text: "未记录" }));
      }

      hBody.appendChild(
        el("tr", {}, [
          el("td", { className: "num" }, [
            el("div", { className: "mono", text: "#" + idx }),
            el("div", { className: kindCls, text: kindText }),
          ]),
          el("td", {}, verCellNodes),
          el("td", { className: "mono", text: formatUtc(timeRaw) }),
          el("td", { className: "num" }, passCellNodes),
          changeCell,
        ])
      );

      if (
        entry.grader &&
        typeof entry.grader === "object" &&
        Array.isArray(entry.grader.assertions) &&
        entry.grader.assertions.length
      ) {
        snapshotDetailsList.push(
          el("details", { className: "plain-details grader-entry-details" }, [
            el("summary", {
              text:
                "展开 #" +
                idx +
                " " +
                kindText +
                "断言明细（" +
                entry.grader.assertions.length +
                " 条）",
            }),
            renderAssertionsTable(entry.grader.assertions),
          ])
        );
      }
    }

    hTable.appendChild(hBody);
    const historyChildren = [
      el("summary", { text: summaryText }),
      el("div", { className: "table-wrap" }, [hTable]),
    ];
    for (let i = 0; i < snapshotDetailsList.length; i++) {
      historyChildren.push(snapshotDetailsList[i]);
    }
    wrap.appendChild(
      el("details", { className: "plain-details grader-history-details" }, historyChildren)
    );
    return wrap;
  }

  function renderGraderColumn(label, trace) {
    const col = el("div", { className: "pair-col" }, [
      el("h4", { className: "pair-col-title", text: label }),
    ]);
    if (!trace) {
      col.appendChild(el("p", { className: "muted-note", text: "未记录该侧运行。" }));
      return col;
    }
    const status = evaluateTraceStatus(trace);
    const grader = trace.metadata && trace.metadata.grader;
    const summary = extractGraderSummary(trace);
    col.appendChild(
      el("p", { className: "muted-note mono" }, [
        "有效判定 ",
        el("span", { className: status.cls, text: status.text }),
        " · trace.passed=",
        el("span", {
          className:
            trace.passed === true
              ? status.isContradicted
                ? "ink-bad"
                : "ink-ok"
              : trace.passed === false
                ? "ink-bad"
                : "ink-warn",
          text: String(trace.passed),
        }),
      ])
    );
    if (status.contradictions.length) {
      col.appendChild(
        el("div", {
          className: "note-strip is-bad",
          text: "状态冲突 " + status.contradictions.join(" · ") + "，已按失败显示",
        })
      );
    }
    col.appendChild(renderGraderIdentityBlock(summary));
    if (!grader || typeof grader !== "object") {
      col.appendChild(el("p", { className: "muted-note", text: "未提供 metadata.grader 断言明细。" }));
      return col;
    }
    col.appendChild(
      el("p", { className: "muted-note mono" }, [
        "grader.passed = ",
        el("span", {
          className: grader.passed === true ? "ink-ok" : "ink-bad",
          text: String(grader.passed),
        }),
      ])
    );
    const assertions = Array.isArray(grader.assertions) ? grader.assertions : [];
    if (!assertions.length) {
      col.appendChild(el("p", { className: "muted-note", text: "assertions 列表为空。" }));
      return col;
    }
    col.appendChild(renderAssertionsTable(assertions));
    return col;
  }

  function renderMappingDiffTable(mapObj, keys) {
    const table = el("table", { className: "ledger-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "字段" }),
          el("th", { text: "变更" }),
          el("th", { text: "基线 (before)" }),
          el("th", { text: "候选 (after)" }),
        ]),
      ]),
    ]);
    const tbody = el("tbody");
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const entry = mapObj[k] || {};
      tbody.appendChild(
        el("tr", {}, [
          el("td", {}, [el("code", { text: k })]),
          el("td", { className: "num", text: entry.change || "changed" }),
          el("td", { className: "diff-before", text: formatValueFull(entry.before) }),
          el("td", { className: "diff-after", text: formatValueFull(entry.after) }),
        ])
      );
    }
    table.appendChild(tbody);
    return el("div", { className: "table-wrap" }, [table]);
  }

  function renderAttributionSection(b) {
    void b;
    const trial = getActiveTrial();
    const sec = el("div", { id: "sec-attribution", className: "cmp-ev-panel" }, [
      el("h3", { className: "sub-heading", text: "观察性归因证据" }),
    ]);

    sec.appendChild(
      el("div", { className: "note-strip is-warn" }, [
        "以下结果基于 TraceDiff 与 ChangeManifest 的观察性规则匹配生成。",
        el("code", { text: "confidence" }),
        " 衡量规则匹配强度，在完成反事实或消融验证前，",
        el("code", { text: "causal_status" }),
        " 保持 ",
        el("code", { text: "unverified" }),
        "。",
      ])
    );

    const attr = trial && trial.attribution ? trial.attribution : null;
    if (!attr) {
      sec.appendChild(
        el("p", { className: "muted-note", text: "当前试验无归因结果（可能缺少配对基线或候选轨迹）。" })
      );
      return sec;
    }

    const catText = CATEGORY_LABEL[attr.category] || attr.category || "unknown";
    const confStr =
      typeof attr.confidence === "number" && Number.isFinite(attr.confidence)
        ? attr.confidence.toFixed(2)
        : "未记录";
    const candCats = Array.isArray(attr.candidate_categories) ? attr.candidate_categories : [];
    const evIds = Array.isArray(attr.evidence_event_ids) ? attr.evidence_event_ids : [];
    const reasons = Array.isArray(attr.reasons) ? attr.reasons : [];

    const dl = el("dl", { className: "kv-ledger" }, [
      el("dt", { text: "规则归因类别" }),
      el("dd", {}, [
        el("code", {
          className: attr.category === "infra_noise" ? "ink-infra" : "",
          text: catText,
        }),
      ]),
      el("dt", { text: "规则匹配分数" }),
      el("dd", {}, [el("code", { text: confStr })]),
      el("dt", { text: "因果状态" }),
      el("dd", {}, [
        el("code", { className: "ink-warn", text: attr.causal_status || "unverified" }),
        el("span", {
          className: "ink-muted",
          text:
            attr.counterfactual_required === false
              ? " · counterfactual_required = false"
              : " · counterfactual_required = true",
        }),
      ]),
      el("dt", { text: "候选类别" }),
      el("dd", {
        text: candCats.length
          ? candCats
              .map(function (c) {
                return CATEGORY_LABEL[c] || c;
              })
              .join("，")
          : "无",
      }),
      el("dt", { text: "证据事件 ID" }),
      el("dd", {}, [
        evIds.length
          ? el(
              "div",
              { className: "evidence-links" },
              evIds.map(function (evId) {
                const matched = findRowByKeyOrEventId(evId);
                if (matched) {
                  return el("button", {
                    type: "button",
                    className: "text-btn",
                    text: evId + " (#" + matched.step + ")",
                    on: {
                      click: function () {
                        selectEventRow(matched.key, true);
                      },
                    },
                  });
                }
                return el("code", { text: evId });
              })
            )
          : el("span", { className: "ink-muted", text: "无" }),
      ]),
    ]);
    sec.appendChild(dl);

    if (reasons.length) {
      sec.appendChild(el("h3", { className: "sub-heading", text: "规则命中依据" }));
      const ul = el("ul", { className: "plain-list" });
      for (let i = 0; i < reasons.length; i++) {
        ul.appendChild(el("li", { text: String(reasons[i]) }));
      }
      sec.appendChild(ul);
    }

    return sec;
  }

  function renderManifestSection(b) {
    const manifest = b.manifest || null;
    const sec = el("div", { id: "sec-manifest", className: "cmp-ev-panel" }, [
      el("h3", { className: "sub-heading", text: "变更清单（ChangeManifest）" }),
    ]);

    if (!manifest) {
      sec.appendChild(el("p", { className: "muted-note", text: "当前实验未附带变更清单。" }));
      return sec;
    }

    sec.appendChild(
      el("p", { className: "muted-note mono" }, [
        "baseline ",
        el("code", { text: manifest.baseline_version || "—" }),
        " → candidate ",
        el("code", { text: manifest.candidate_version || "—" }),
      ])
    );

    const items = Array.isArray(manifest.items) ? manifest.items : [];
    if (!items.length) {
      sec.appendChild(
        el("p", { className: "muted-note", text: "变更条目为空（items: []）。" })
      );
      return sec;
    }

    const table = el("table", { className: "ledger-table" }, [
      el("thead", {}, [
        el("tr", {}, [
          el("th", { text: "类别" }),
          el("th", { text: "目标 (target)" }),
          el("th", { text: "说明与变更前后" }),
        ]),
      ]),
    ]);
    const tbody = el("tbody");
    for (let i = 0; i < items.length; i++) {
      const it = items[i] || {};
      const detailCell = el("td", {}, [
        el("div", { text: it.summary || "（无摘要）" }),
      ]);
      if (it.before !== undefined && it.before !== null || it.after !== undefined && it.after !== null) {
        detailCell.appendChild(
          el("details", { className: "plain-details" }, [
            el("summary", { text: "查看 before / after" }),
            el("div", { className: "pair-grid" }, [
              el("div", { className: "pair-col" }, [
                el("div", { className: "muted-note mono", text: "before" }),
                el("pre", { text: formatValueFull(it.before) }),
              ]),
              el("div", { className: "pair-col" }, [
                el("div", { className: "muted-note mono", text: "after" }),
                el("pre", { text: formatValueFull(it.after) }),
              ]),
            ]),
          ])
        );
      }
      tbody.appendChild(
        el("tr", {}, [
          el("td", {}, [el("code", { text: it.category || "—" })]),
          el("td", {}, [el("code", { text: it.target || "—" })]),
          detailCell,
        ])
      );
    }
    table.appendChild(tbody);
    sec.appendChild(el("div", { className: "table-wrap" }, [table]));

    if (manifest.metadata && Object.keys(manifest.metadata).length) {
      sec.appendChild(
        el("details", { className: "plain-details" }, [
          el("summary", { text: "展开 manifest.metadata" }),
          el("pre", { text: safeJsonString(manifest.metadata, 2) }),
        ])
      );
    }

    return sec;
  }

  function renderRawJsonlContent(container, expId, traceId, text, errorMsg) {
    clearNode(container);
    if (errorMsg) {
      container.appendChild(el("p", { className: "muted-note ink-bad", text: errorMsg }));
      return;
    }
    if (!text) {
      container.appendChild(el("p", { className: "muted-note", text: "原始 JSONL 内容为空。" }));
      return;
    }
    container.appendChild(
      el("div", { className: "details-actions" }, [
        el("button", {
          type: "button",
          className: "text-btn",
          text: "下载 JSONL",
          on: {
            click: function () {
              downloadTextFile(expId + "-" + traceId + ".jsonl", text, "text/plain;charset=utf-8");
            },
          },
        }),
      ])
    );
    container.appendChild(el("pre", { text: text }));
  }

  function renderRawSection(b) {
    const trial = getActiveTrial();
    const sec = el("div", { id: "sec-raw", className: "cmp-ev-panel" }, [
      el("p", {
        className: "muted-note",
        text: "以下内容按需展开或下载，原始 JSONL 会自动脱敏后展示。",
      }),
    ]);

    // 1. Full bundle JSON (lazy)
    const bundleContent = el("div");
    const bundleDetails = el("details", { className: "plain-details" }, [
      el("summary", { text: "展开当前实验 Bundle JSON（" + (b.id || "experiment") + ".json）" }),
      bundleContent,
    ]);
    let bundleLoaded = false;
    bundleDetails.addEventListener("toggle", function () {
      if (bundleDetails.open && !bundleLoaded) {
        bundleLoaded = true;
        const jsonStr = safeJsonString(b, 2);
        bundleContent.appendChild(
          el("div", { className: "details-actions" }, [
            el("button", {
              type: "button",
              className: "text-btn",
              text: "下载 experiment JSON",
              on: {
                click: function () {
                  downloadTextFile((b.id || "experiment") + ".json", jsonStr, "application/json;charset=utf-8");
                },
              },
            }),
          ])
        );
        bundleContent.appendChild(el("pre", { text: jsonStr }));
      }
    });
    sec.appendChild(bundleDetails);

    // 2. Quick download bundle even without expanding
    sec.appendChild(
      el("div", { className: "details-actions" }, [
        el("button", {
          type: "button",
          className: "text-btn",
          text: "下载 Bundle JSON",
          on: {
            click: function () {
              downloadTextFile(
                (b.id || "experiment") + ".json",
                safeJsonString(b, 2),
                "application/json;charset=utf-8"
              );
            },
          },
        }),
      ])
    );

    // 3. Baseline / Candidate trace JSON & raw JSONL
    if (trial) {
      [
        { label: "基线 Trace", trace: trial.baseline },
        { label: "候选 Trace", trace: trial.candidate },
      ].forEach(function (pair) {
        if (!pair.trace) return;
        const traceId = pair.trace.trace_id || "unknown-trace";
        const jsonContent = el("div");
        const jsonDetails = el("details", { className: "plain-details" }, [
          el("summary", { text: "展开 " + pair.label + " JSON（" + traceId + "）" }),
          jsonContent,
        ]);
        let traceLoaded = false;
        jsonDetails.addEventListener("toggle", function () {
          if (jsonDetails.open && !traceLoaded) {
            traceLoaded = true;
            const jsonStr = safeJsonString(pair.trace, 2);
            jsonContent.appendChild(
              el("div", { className: "details-actions" }, [
                el("button", {
                  type: "button",
                  className: "text-btn",
                  text: "下载 " + pair.label + " JSON",
                  on: {
                    click: function () {
                      downloadTextFile(traceId + ".json", jsonStr, "application/json;charset=utf-8");
                    },
                  },
                }),
              ])
            );
            jsonContent.appendChild(el("pre", { text: jsonStr }));
          }
        });
        sec.appendChild(jsonDetails);

        if (b.id && pair.trace.trace_id) {
          const rawContainer = el("div");
          const rawDetails = el("details", { className: "plain-details" }, [
            el("summary", {
              text: "读取 " + pair.label + " 原始 JSONL（/api/experiments/" + b.id + "/raw/" + traceId + "）",
            }),
            rawContainer,
          ]);
          let rawRequested = false;
          rawDetails.addEventListener("toggle", function () {
            if (rawDetails.open && !rawRequested) {
              rawRequested = true;
              loadRawJsonl(b.id, pair.trace.trace_id, rawContainer);
            }
          });
          sec.appendChild(rawDetails);
        }
      });
    }

    return sec;
  }

  function renderSidenotes() {
    const list = document.getElementById("sidenotes-list");
    if (!list) return;
    clearNode(list);

    // Note 1: Single pass^k definition
    list.appendChild(
      el("li", { className: "sidenote-item" }, [
        el("code", { text: "pass^k" }),
        " 要求该任务的 k 次试验全部通过，失败与基础设施错误都计入分母。",
      ])
    );

    if (!state.bundle && !state.standaloneTrace) return;
    if (state.standaloneTrace && !state.bundle) {
      const row = getSelectedRow();
      const trace = state.standaloneTrace;
      const note = el("li", { className: "sidenote-item" }, [
        el("strong", { text: "独立 Trace" }),
        " ",
        el("code", { text: trace.trace_id || state.selectedTracePath || "—" }),
        " · ",
        String(Array.isArray(trace.events) ? trace.events.length : 0),
        " 个事件",
      ]);
      if (row && row.baseEv) {
        note.appendChild(document.createTextNode(" · 当前 #" + row.step));
      }
      list.appendChild(note);
      return;
    }
    const b = state.bundle;
    const comp = computeCompleteness(b);
    const trial = getActiveTrial();
    const row = getSelectedRow();

    // Note 2: Active trial quick index
    if (trial) {
      const fd = trial.diff && trial.diff.first_divergence;
      const lfCand = trial.candidate && trial.candidate.metadata && trial.candidate.metadata.langfuse;
      const lfBase = trial.baseline && trial.baseline.metadata && trial.baseline.metadata.langfuse;
      const unpaired = !trial.baseline || !trial.candidate;
      const noteTrial = el("li", { className: "sidenote-item" }, [
        el("strong", { text: "当前试验" }),
        " ",
        el("code", { text: trial.task_id }),
        " / trial ",
        String(trial.trial_index),
        " ",
        fd
          ? "首分歧 " + (DIFF_KIND_LABEL[fd.kind] || fd.kind)
          : unpaired
            ? "单侧未配对"
            : "无记录分歧",
      ]);
      const fdRow = state.alignedRows.find(function (r) {
        return r.isFirstDiv;
      });
      if (fdRow) {
        noteTrial.appendChild(document.createTextNode(" "));
        noteTrial.appendChild(
          el("button", {
            type: "button",
            className: "text-btn",
            text: "跳至分歧",
            on: {
              click: function () {
                selectEventRow(fdRow.key, true);
              },
            },
          })
        );
      }
      const candUrl = lfCand && lfCand.url ? safeHref(lfCand.url) : null;
      const baseUrl = lfBase && lfBase.url ? safeHref(lfBase.url) : null;
      if (baseUrl || candUrl) {
        noteTrial.appendChild(el("div", {}, [
          "Langfuse ",
          baseUrl
            ? el("a", { text: "基线", attrs: { href: baseUrl, target: "_blank", rel: "noopener noreferrer" } })
            : null,
          baseUrl && candUrl ? " · " : null,
          candUrl
            ? el("a", { text: "候选", attrs: { href: candUrl, target: "_blank", rel: "noopener noreferrer" } })
            : null,
        ]));
      }
      list.appendChild(noteTrial);
    }

    // Note 3: Completeness / Warnings / Conflict note
    const warnings = Array.isArray(b.warnings) ? b.warnings : [];
    if (!comp.complete || comp.missingRuns.length || comp.singleSidedTrialCount > 0 || comp.contradictedCount > 0 || warnings.length) {
      const parts = [];
      if (!comp.complete) {
        parts.push("矩阵不完整，缺失 " + comp.missingRuns.length + " 项");
      }
      if (comp.singleSidedTrialCount > 0) {
        parts.push("单侧未配对 " + comp.singleSidedTrialCount + " 组");
      }
      if (comp.contradictedCount > 0) {
        parts.push("状态冲突 " + comp.contradictedCount + " 次");
      }
      if (warnings.length) {
        parts.push("警告 " + warnings.length + " 条");
      }
      list.appendChild(
        el("li", { className: "sidenote-item" }, [
          el("strong", { className: comp.contradictedCount > 0 ? "ink-bad" : "ink-warn", text: "完整性提示" }),
          " ",
          parts.join(" · "),
          " ",
          el("a", { text: "查看结论", attrs: { href: "#layer-conclusion" } }),
        ])
      );
    }

    // Note 4: Active selected event quick reference
    if (row) {
      const ev = row.candEv || row.baseEv;
      const evNote = el("li", { className: "sidenote-item" }, [
        el("strong", { text: "选定事件 #" + row.step }),
        " ",
        ev ? el("code", { text: ev.event_id || "—" }) : null,
        ev ? " (" + ev.source + ":" + ev.type + ")" : null,
        ev && ev.parent_event_id
          ? el("div", { className: "mono ink-muted", text: "parent: " + ev.parent_event_id })
          : null,
        ev && ev.usage && Object.keys(ev.usage).length
          ? el("div", { className: "mono ink-muted", text: "usage: " + formatUsage(ev.usage) })
          : null,
        el("div", {}, [
          el("button", {
            type: "button",
            className: "stx-link-btn",
            text: "定位至事件详情",
            on: {
              click: function () {
                switchCompareEvidenceTab("traces", "event-inspector");
              },
            },
          }),
        ]),
      ]);
      list.appendChild(evNote);
    }
  }

  /* --------------------------------------------------------------------------
   * Interactions & Keyboard Navigation
   * -------------------------------------------------------------------------- */

  function switchWorkspace(nextView) {
    const view =
      nextView === "import"
        ? "import"
        : nextView === "errors"
          ? "errors"
          : nextView === "trace"
            ? "trace"
            : "compare";
    state.view = view;
    if (view === "errors") {
      syncHash();
      renderAll();
      loadAnnotations();
      return;
    }
    if (view === "import") {
      syncHash();
      renderAll();
      return;
    }
    if (view === "trace") {
      if (state.selectedTracePath && !state.standaloneTrace) {
        loadStandaloneTrace(state.selectedTracePath, state.selectedRowKey);
      } else {
        syncHash();
        renderAll();
        if (!state.traces.length && !state.traceLoading) {
          loadTraces(state.selectedTracePath, state.selectedRowKey);
        }
      }
      return;
    }
    state.selectedTracePath = null;
    resetStandaloneState();
    syncStandaloneShellClass();
    if (state.bundle) {
      syncHash();
      renderAll();
    } else if (state.selectedExpId) {
      loadExperimentBundle(state.selectedExpId);
    } else {
      syncHash();
      renderAll();
      loadExperiments();
    }
  }

  function switchCompareEvidenceTab(tab, scrollToId) {
    const allowed = { traces: true, assertions: true, attribution: true, manifest: true };
    const next = allowed[tab] ? tab : "traces";
    if (state.compareEvidenceTab !== next) {
      state.compareEvidenceTab = next;
      if (state.bundle) {
        const body = document.getElementById("article-body");
        const oldEvidence = document.getElementById("layer-evidence");
        if (body && oldEvidence && oldEvidence.parentNode) {
          oldEvidence.parentNode.replaceChild(renderEvidenceLayer(state.bundle), oldEvidence);
        } else {
          renderBody();
        }
      }
    }
    if (scrollToId) {
      const target = document.getElementById(scrollToId);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function selectTaskTrial(taskId, trialIndex, scrollToTraces) {
    state.selectedTaskId = taskId;
    state.selectedTrialIndex = trialIndex;
    state.selectedRowKey = null;
    ensureValidSelection({ task: taskId, trial: trialIndex, ev: "" });
    syncHash();
    renderAll();
    if (scrollToTraces) {
      switchCompareEvidenceTab("traces", "layer-evidence");
    }
  }

  function selectEventRow(rowKey, scrollIntoView, restoreFocus) {
    state.selectedRowKey = rowKey;
    syncHash();

    if (state.compareEvidenceTab !== "traces" && state.bundle) {
      state.compareEvidenceTab = "traces";
      const oldEvidence = document.getElementById("layer-evidence");
      if (oldEvidence && oldEvidence.parentNode) {
        oldEvidence.parentNode.replaceChild(renderEvidenceLayer(state.bundle), oldEvidence);
      } else {
        renderBody();
      }
      renderSidenotes();
      const jumpedRow = document.getElementById("trace-row-" + rowKey);
      if (jumpedRow && scrollIntoView) {
        jumpedRow.scrollIntoView({ behavior: "smooth", block: "center" });
      }
      if (jumpedRow && restoreFocus) {
        const firstBtn = jumpedRow.querySelector(".trace-row-btn");
        if (firstBtn) firstBtn.focus({ preventScroll: true });
      }
      return;
    }

    const trial = getActiveTrial();
    const existingInspector = document.getElementById("event-inspector");
    if (trial && existingInspector && existingInspector.parentNode) {
      // Update row selection classes & aria-pressed in place so open <details> and scroll position stay intact.
      const rows = document.querySelectorAll("tr[data-row-key]");
      for (let i = 0; i < rows.length; i++) {
        const tr = rows[i];
        const isSel = tr.dataset.rowKey === rowKey;
        tr.classList.toggle("is-selected", isSel);
        const btns = tr.querySelectorAll(".trace-row-btn");
        for (let j = 0; j < btns.length; j++) {
          btns[j].setAttribute("aria-pressed", isSel ? "true" : "false");
        }
      }
      const oldDiagram = document.getElementById("alignment-figure");
      if (oldDiagram && oldDiagram.parentNode) {
        const newDiagram = renderAlignmentSvg(
          state.alignedRows,
          trial.diff && trial.diff.first_divergence ? trial.diff.first_divergence : null
        );
        if (newDiagram) {
          newDiagram.id = "alignment-figure";
          oldDiagram.parentNode.replaceChild(newDiagram, oldDiagram);
        }
      }
      const nextInspector = renderEventInspector(trial);
      existingInspector.parentNode.replaceChild(nextInspector, existingInspector);
      renderSidenotes();
    } else {
      renderAll();
    }

    const rowEl = document.getElementById("trace-row-" + rowKey);
    if (rowEl && scrollIntoView) {
      rowEl.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    if (rowEl && restoreFocus) {
      const firstBtn = rowEl.querySelector(".trace-row-btn");
      if (firstBtn) firstBtn.focus({ preventScroll: true });
    }
  }

  function setFilterMode(mode) {
    state.filterMode = mode === "diff" ? "diff" : "all";
    syncHash();
    renderAll();
  }

  function moveEventSelection(delta) {
    const visible = getVisibleRows();
    if (!visible.length) return;
    let idx = visible.findIndex(function (r) {
      return r.key === state.selectedRowKey;
    });
    if (idx === -1) idx = 0;
    else idx = Math.max(0, Math.min(visible.length - 1, idx + delta));
    selectEventRow(visible[idx].key, true, true);
  }

  function moveTrialSelection(delta) {
    const task = getActiveTask();
    if (!task || !task.trials.length) return;
    let idx = task.trials.findIndex(function (tr) {
      return tr.trial_index === state.selectedTrialIndex;
    });
    if (idx === -1) idx = 0;
    const next = idx + delta;
    if (next < 0 || next >= task.trials.length) return;
    selectTaskTrial(task.task_id, task.trials[next].trial_index, false);
  }

  function handleKeyDown(e) {
    const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : "";
    if (e.key === "Escape") {
      if (state.sidebarMobileOpen) {
        e.preventDefault();
        state.sidebarMobileOpen = false;
        syncStandaloneShellClass();
        return;
      }
      if (state.standaloneTrace && state.standaloneDrawerOpen) {
        e.preventDefault();
        setStandaloneDrawerOpen(false);
        return;
      }
      if (tag === "input" && e.target.id === "stx-search-input") {
        e.target.blur();
        return;
      }
    }
    if (tag === "input" || tag === "textarea" || tag === "select" || e.metaKey || e.ctrlKey || e.altKey) {
      return;
    }
    if (state.view === "trace" && state.standaloneTrace) {
      if (e.key === "/") {
        const searchEl = document.getElementById("stx-search-input");
        if (searchEl) {
          e.preventDefault();
          if (state.standaloneLeftTab === "tree" && window.matchMedia("(max-width: 1199px)").matches) {
            setStandaloneLeftTab("stream");
          }
          searchEl.focus();
        }
      } else if (e.key === "j" || e.key === "ArrowDown") {
        e.preventDefault();
        selectStandaloneEvent(1);
      } else if (e.key === "k" || e.key === "ArrowUp") {
        e.preventDefault();
        selectStandaloneEvent(-1);
      }
      return;
    }
    if (state.view !== "compare" || !state.bundle) return;
    if (e.key === "j" || (e.key === "ArrowDown" && e.target && e.target.closest("#sec-traces"))) {
      e.preventDefault();
      moveEventSelection(1);
    } else if (e.key === "k" || (e.key === "ArrowUp" && e.target && e.target.closest("#sec-traces"))) {
      e.preventDefault();
      moveEventSelection(-1);
    } else if (e.key === "d") {
      const fdRow = state.alignedRows.find(function (r) {
        return r.isFirstDiv;
      });
      if (fdRow) {
        e.preventDefault();
        selectEventRow(fdRow.key, true);
      }
    } else if (e.key === "[") {
      e.preventDefault();
      moveTrialSelection(-1);
    } else if (e.key === "]") {
      e.preventDefault();
      moveTrialSelection(1);
    }
  }

  function toggleSidebar() {
    const isMobile = window.matchMedia("(max-width: 899px)").matches;
    if (isMobile) {
      state.sidebarMobileOpen = !state.sidebarMobileOpen;
    } else {
      state.sidebarCollapsed = !state.sidebarCollapsed;
    }
    syncStandaloneShellClass();
  }

  function syncDrawerDefaults() {
    const isMobile = window.matchMedia("(max-width: 899px)").matches;
    if (!isMobile) {
      state.sidebarMobileOpen = false;
    }
    syncStandaloneShellClass();
  }

  function collapseMobileDrawers() {
    if (!window.matchMedia("(max-width: 899px)").matches) return;
    state.sidebarMobileOpen = false;
    syncStandaloneShellClass();
  }

  function handleRouteChange() {
    const raw = (typeof location !== "undefined" ? location.hash : "").replace(/^#/, "");
    if (raw === "layer-raw" || raw === "sec-raw") {
      state.rawLayerOpen = true;
      const d = document.getElementById("layer-raw");
      if (d) d.open = true;
      return;
    }
    if (raw === "sec-traces" || raw === "sec-assertions" || raw === "sec-attribution" || raw === "sec-manifest") {
      switchCompareEvidenceTab(raw.slice(4), "layer-evidence");
      return;
    }
    if (!raw || raw.indexOf("=") === -1) return;

    const h = readHashState();
    const nextView = h.view || (h.trace ? "trace" : "compare");
    if (nextView === "errors") {
      if (state.view !== "errors") {
        state.view = "errors";
        renderAll();
        loadAnnotations();
      }
      return;
    }
    if (nextView === "import") {
      if (state.view !== "import") {
        state.view = "import";
        renderAll();
      }
      return;
    }
    if (h.filter) state.filterMode = h.filter;
    if (h.trace && h.trace !== state.selectedTracePath) {
      loadStandaloneTrace(h.trace, h.ev);
    } else if (h.trace && state.standaloneTrace && h.ev !== undefined && h.ev !== state.selectedRowKey) {
      selectStandaloneEventByKey(h.ev, { source: "hash" });
    } else if (nextView === "trace" && !h.trace) {
      state.view = "trace";
      renderAll();
      if (!state.traces.length && !state.traceLoading) loadTraces();
    } else if (!h.trace && state.selectedTracePath) {
      state.selectedTracePath = null;
      resetStandaloneState();
      syncStandaloneShellClass();
      loadExperiments({ preferredExp: h.exp, preferredTask: h.task, preferredTrial: h.trial, preferredEv: h.ev });
    } else if (h.exp && h.exp !== state.selectedExpId) {
      loadExperimentBundle(h.exp, {
        preferredTask: h.task,
        preferredTrial: h.trial,
        preferredEv: h.ev,
      });
    } else if (state.bundle && (h.task !== undefined || h.trial !== undefined || h.ev !== undefined)) {
      ensureValidSelection({ task: h.task, trial: h.trial, ev: h.ev });
      renderAll();
    } else if (nextView === "compare" && state.view !== "compare") {
      switchWorkspace("compare");
    }
  }

  function boot() {
    syncDrawerDefaults();
    const mqMobile = window.matchMedia("(max-width: 899px)");
    if (mqMobile.addEventListener) mqMobile.addEventListener("change", syncDrawerDefaults);

    const sidebarToggle = document.getElementById("sidebar-toggle-btn");
    const sidebarClose = document.getElementById("sidebar-close-btn");
    const sidebarBackdrop = document.getElementById("sidebar-backdrop");
    if (sidebarToggle) sidebarToggle.addEventListener("click", toggleSidebar);
    if (sidebarClose) {
      sidebarClose.addEventListener("click", function () {
        state.sidebarMobileOpen = false;
        syncStandaloneShellClass();
      });
    }
    if (sidebarBackdrop) {
      sidebarBackdrop.addEventListener("click", function () {
        state.sidebarMobileOpen = false;
        syncStandaloneShellClass();
      });
    }

    const brandLink = document.getElementById("brand-link");
    if (brandLink) {
      brandLink.addEventListener("click", function (e) {
        e.preventDefault();
        switchWorkspace("compare");
        collapseMobileDrawers();
      });
    }

    const wsLinks = document.querySelectorAll("[data-workspace-link]");
    for (let i = 0; i < wsLinks.length; i++) {
      wsLinks[i].addEventListener("click", function (e) {
        const targetView = e.currentTarget.getAttribute("data-workspace-link");
        if (!targetView) return;
        e.preventDefault();
        switchWorkspace(targetView);
        collapseMobileDrawers();
      });
    }

    const rawLayerNav = document.querySelector('[data-layer-link="raw"]');
    if (rawLayerNav) {
      rawLayerNav.addEventListener("click", function () {
        state.rawLayerOpen = true;
        const rawDetails = document.getElementById("layer-raw");
        if (rawDetails) rawDetails.open = true;
      });
    }

    const railRefresh = document.getElementById("rail-refresh-btn");
    const topRefresh = document.getElementById("top-refresh-btn");
    const refreshHandler = function () {
      state.rawCache.clear();
      loadExperiments({
        preferredExp: state.selectedExpId,
        preferredTask: state.selectedTaskId,
        preferredTrial: state.selectedTrialIndex,
        preferredEv: state.selectedRowKey,
        preferredTrace: state.selectedTracePath,
      });
      loadTraces(state.selectedTracePath, state.selectedRowKey);
      loadAnnotations();
    };
    if (railRefresh) railRefresh.addEventListener("click", refreshHandler);
    if (topRefresh) topRefresh.addEventListener("click", refreshHandler);
    const traceRefresh = document.getElementById("trace-refresh-btn");
    if (traceRefresh) {
      traceRefresh.addEventListener("click", function () {
        loadTraces(state.selectedTracePath, state.selectedRowKey);
      });
    }

    document.addEventListener("keydown", handleKeyDown);
    window.addEventListener("hashchange", handleRouteChange);
    window.addEventListener("popstate", handleRouteChange);

    const initial = readHashState();
    if (initial.view) state.view = initial.view;
    else if (initial.trace) state.view = "trace";
    if (initial.filter) state.filterMode = initial.filter;
    state.selectedTracePath = initial.trace || null;
    syncWorkspaceRoute();
    renderHeader();
    renderTopbarContext();
    loadExperiments({
      preferredExp: initial.exp,
      preferredTask: initial.task,
      preferredTrial: initial.trial,
      preferredEv: initial.ev,
      preferredTrace: initial.trace,
    });
    loadAnnotations();
    loadTraces(initial.trace, initial.ev);
  }

  if (typeof document !== "undefined" && typeof window !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", boot);
    } else {
      boot();
    }
  }

  // Export pure helpers for Node-based isolated verification only.
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      safeHref: safeHref,
      scrubText: scrubText,
      scrubForDisplay: scrubForDisplay,
      scrubRawJsonl: scrubRawJsonl,
      evaluateTraceStatus: evaluateTraceStatus,
      extractGraderSummary: extractGraderSummary,
      formatShortHash: formatShortHash,
      classifyTaskComparison: classifyTaskComparison,
      computeCompleteness: computeCompleteness,
      buildTrialIndex: buildTrialIndex,
      alignTraceEvents: alignTraceEvents,
      summarizeEventPayload: summarizeEventPayload,
      classifyStandaloneEvent: classifyStandaloneEvent,
      scrubStandaloneEventPayload: scrubStandaloneEventPayload,
      scrubStandaloneTraceForExport: scrubStandaloneTraceForExport,
      summarizeStandaloneEvent: summarizeStandaloneEvent,
      buildStandaloneEventTree: buildStandaloneEventTree,
      buildStandaloneTraceModel: buildStandaloneTraceModel,
      filterStandaloneEvents: filterStandaloneEvents,
    };
  }
})();
