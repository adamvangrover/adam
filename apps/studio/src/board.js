// Presentation only: renders message_board.v1 and drafts posts/decisions as text for local CLI handoff.
const $ = (id) => document.getElementById(id);
const KINDS = ["source", "trend", "shadow_edit", "position", "recommendation", "target", "checkpoint", "strategy",
  "idea", "changelog", "shadow_run", "threshold", "comment"];
const STATUSES = ["open", "approved", "promoted", "rejected", "changes_requested"];
const STATUS_CLASS = { approved: "PASS", promoted: "PASS", rejected: "FAIL", changes_requested: "HOLD" };
const CLI = "scripts/message_board.py";
const state = { doc: null, selected: null };

const words = (value) => value.replace(/_/g, " ");
const splitList = (value) => value.split(",").map((v) => v.trim()).filter(Boolean);
const shellQuote = (value) => `'${value.replace(/'/g, `'\\''`)}'`;

function add(parent, tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  parent.appendChild(node);
  return node;
}

function options(select, values, first) {
  select.replaceChildren();
  if (first) add(select, "option", first).value = "";
  for (const value of values) add(select, "option", words(value)).value = value;
}

function visiblePosts() {
  const [kind, author, status] = ["board-kind", "board-author", "board-status"].map((id) => $(id).value);
  const query = $("board-search").value.trim().toLowerCase();
  return state.doc.posts.filter((p) => (!kind || p.kind === kind) && (!author || p.author_type === author)
    && (!status || p.status === status)
    && (!query || [p.title, p.body, p.author_id, ...p.refs, ...p.tags].join(" ").toLowerCase().includes(query))).reverse();
}

function addRef(parent, ref) {
  const li = add(parent, "li");
  const url = URL.canParse(ref) ? new URL(ref) : null;
  if (!url || !["http:", "https:"].includes(url.protocol)) return add(li, "code", ref);
  const link = add(li, "a", ref);
  link.href = url.href;
  link.rel = "noopener noreferrer";
  link.target = "_blank";
  return link;
}

function renderDecision(pane, post) {
  const bar = add(pane, "div", undefined, "action-bar");
  const operator = add(add(bar, "label", "Operator ID: "), "input");
  const rationale = add(add(bar, "label", "Rationale: "), "input");
  rationale.size = 36;
  const isEdit = post.kind === "shadow_edit";
  const message = add(pane, "p", undefined, "muted");
  const out = add(pane, "pre");
  out.hidden = true;
  for (const [action, label] of [isEdit ? ["PROMOTE_RULE", "Promote"] : ["APPROVE", "Approve"], ["REJECT", "Reject"],
    ["REQUEST_REPAIR", "Request changes"]]) {
    const button = add(bar, "button", label);
    button.type = "button";
    button.disabled = action === "PROMOTE_RULE" && post.readiness.status !== "PASS";
    button.onclick = () => {
      const ready = operator.value.trim() && rationale.value.trim();
      message.textContent = ready ? "Nothing is recorded until you run this from the repo root:" : "Enter an operator ID and a rationale.";
      message.className = ready ? "muted" : "error";
      out.hidden = !ready;
      out.textContent = `${CLI} decide ${shellQuote(post.post_id)} ${action} --operator ${shellQuote(operator.value.trim())} --rationale ${shellQuote(rationale.value.trim())}`;
    };
  }
}

function renderDetail(post) {
  const pane = $("board-detail");
  pane.replaceChildren();
  pane.hidden = !post;
  if (!post) return;
  add(pane, "h3", post.title);
  add(pane, "p", `${words(post.kind)} by ${post.author_id} (${post.author_type}), ${new Date(post.posted_at).toLocaleString()}`, "muted");
  if (post.body) add(pane, "p", post.body, "board-body");
  if (post.threshold) add(pane, "pre", JSON.stringify(post.threshold, null, 2));
  if (post.shadow_run) add(pane, "pre", JSON.stringify(post.shadow_run, null, 2));
  if (post.refs.length) {
    add(pane, "h4", "Sources");
    const list = add(pane, "ul");
    post.refs.forEach((ref) => addRef(list, ref));
  }
  if (post.readiness) {
    add(pane, "h4", "Promotion readiness");
    add(pane, "p", `${post.readiness.status}, ${post.readiness.runs} shadow run(s)`, post.readiness.status);
    const reasons = add(pane, "ul");
    post.readiness.reasons.forEach((reason) => add(reasons, "li", reason));
  }
  const replies = state.doc.posts.filter((p) => p.reply_to === post.post_id);
  if (replies.length) {
    add(pane, "h4", "Replies");
    const list = add(pane, "ul");
    replies.forEach((r) => add(list, "li", `${r.author_id} (${words(r.kind)}): ${r.title}${r.body ? `. ${r.body}` : ""}`));
  }
  add(pane, "h4", "Decision");
  if (post.decision) add(pane, "p", `${words(post.status)} by ${post.decision.operator_id}: ${post.decision.rationale}`, STATUS_CLASS[post.status]);
  renderDecision(pane, post);
}

function renderList() {
  const posts = visiblePosts();
  if (!posts.some((p) => p.post_id === state.selected)) state.selected = posts.length ? posts[0].post_id : null;
  $("board-count").textContent = `(${posts.length} of ${state.doc.posts.length})`;
  const tbody = $("board-rows");
  tbody.replaceChildren();
  for (const post of posts) {
    const row = tbody.insertRow();
    row.className = post.post_id === state.selected ? "inbox-row selected" : "inbox-row";
    row.insertCell().textContent = words(post.kind);
    const open = add(row.insertCell(), "button", post.title, "board-link");
    open.type = "button";
    row.insertCell().textContent = `${post.author_id} (${post.author_type})`;
    const status = row.insertCell();
    status.textContent = words(post.status);
    status.className = STATUS_CLASS[post.status] || "";
    row.insertCell().textContent = new Date(post.posted_at).toLocaleDateString();
    row.onclick = () => {
      state.selected = post.post_id;
      renderList();
    };
  }
  if (!posts.length) {
    const td = tbody.insertRow().insertCell();
    td.colSpan = 5;
    td.textContent = "No posts match these filters.";
  }
  renderDetail(posts.find((p) => p.post_id === state.selected));
}

function draftPost(event) {
  event.preventDefault();
  const kind = $("post-kind").value;
  const draft = { author_id: $("post-author").value.trim(), author_type: $("post-author-type").value, kind,
    title: $("post-title").value.trim(), body: $("post-body").value.trim(), refs: splitList($("post-refs").value),
    tags: splitList($("post-tags").value) };
  if ($("post-reply").value) draft.reply_to = $("post-reply").value;
  const fail = (text) => {
    $("post-msg").textContent = text;
    $("post-msg").className = "error";
    $("post-out").hidden = true;
  };
  if (["source", "shadow_run"].includes(kind) && !draft.refs.length) return fail(`A ${words(kind)} post needs at least one source.`);
  if (["comment", "shadow_run"].includes(kind) && !draft.reply_to) return fail(`A ${words(kind)} post needs a post to reply to.`);
  if (["threshold", "shadow_run"].includes(kind)) {
    try {
      draft[kind] = JSON.parse($("post-data").value);
    } catch {
      return fail(`The ${words(kind)} data is not valid JSON.`);
    }
  }
  $("post-msg").textContent = `Save this as post.json, then run ${CLI} post --json post.json from the repo root.`;
  $("post-msg").className = "muted";
  $("post-out").hidden = false;
  $("post-out").textContent = JSON.stringify(draft, null, 2);
}

function syncDataField() {
  const kind = $("post-kind").value;
  $("post-data-row").hidden = !["threshold", "shadow_run"].includes(kind);
  $("post-data").value = kind === "threshold" ? '{"metric": "calibration_n", "min": 30}'
    : kind === "shadow_run" ? JSON.stringify({ layer0_status: "HOLD", metrics: { composite_score: 0, evidence_attribution_rate: 0,
      pdil_math_rate: 0, auth_pass_rate: 0, calibration_n: 0, ece: 1, adversarial_bypass_count: 0, scope_creep_rate: 0 } }, null, 2) : "";
}

export function renderBoard(doc) {
  const first = !state.doc;
  state.doc = doc;
  state.selected = null;
  $("message-board").hidden = false;
  $("board-gates").textContent = JSON.stringify({ shadow_runs_required_in_a_row: doc.consecutive_passing_shadow_runs,
    stage_b_gates: doc.stage_b_gates, approved_extra_thresholds: doc.active_thresholds }, null, 2);
  options($("post-reply"), [], "Nothing");
  for (const post of doc.posts) add($("post-reply"), "option", post.title).value = post.post_id;
  if (first) {
    options($("board-kind"), KINDS, "All types");
    options($("board-author"), ["human", "agent"], "Everyone");
    options($("board-status"), STATUSES, "Any status");
    options($("post-kind"), KINDS);
    for (const id of ["board-kind", "board-author", "board-status", "board-search"]) $(id).addEventListener("input", renderList);
    $("post-kind").addEventListener("input", syncDataField);
    $("post-form").addEventListener("submit", draftPost);
    syncDataField();
  }
  renderList();
}
