/**
 * KaggleFleet web panel. Vanilla JS, no dependencies.
 */

const AUTO_ACCOUNT = "__auto__";
const ACTIVE_STATES = ["QUEUED", "RUNNING", "STAGING", "SUBMITTED", "UNKNOWN"];
const ACTIVE_JOB_BADGE_STATES = ["QUEUED", "RUNNING", "STAGING", "SUBMITTED"];

const S = {
  tab: "accounts",
  accounts: [],
  activeId: null,
  quotaResetAt: null,
  notebooks: [],
  selectedNb: null,
  jobs: [],
  logJobId: null,
  logSource: null,
  logText: "",
  queue: [],
  pipelines: [],
  openPipelines: new Set(),
  filesJobId: null,
  remoteOutputsJobId: null,
  remoteOutputsVersion: null,
  remoteOutputsDestination: null,
  remoteDownloadTaskId: null,
  launchMode: "run",
  notify: null,
  editId: null,
  manualAuth: "api_key",
  timers: {},
  pendingConfirmation: null,
  reconcileJobId: null,
};

const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ helpers
function esc(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#039;");
}

function icon(name, cls = "icon") {
  return `<svg class="${cls}"><use href="#i-${name}"/></svg>`;
}

function kaggleKernelUrl(kernelId) {
  const parts = String(kernelId || "").split("/");
  if (parts.length !== 2) return null;
  const [owner, slug] = parts;
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(owner) || !/^[A-Za-z0-9_-]{1,64}$/.test(slug)) {
    return null;
  }
  return `https://www.kaggle.com/code/${encodeURIComponent(owner)}/${encodeURIComponent(slug)}`;
}

async function api(path, options = {}) {
  const opts = { ...options };
  if (opts.body && typeof opts.body !== "string") {
    opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    opts.body = JSON.stringify(opts.body);
  }
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch (_) { /* empty body */ }
  if (!res.ok) {
    const err = new Error(data.error || `${res.status} ${res.statusText}`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function toast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toasts").appendChild(el);
  setTimeout(() => { el.classList.add("leaving"); setTimeout(() => el.remove(), 260); },
             type === "error" ? 7000 : 4000);
}

function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (isNaN(d)) return "—";
  const today = new Date().toDateString() === d.toDateString();
  return today
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : d.toLocaleDateString([], { month: "short", day: "numeric" }) + " " +
      d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function fmtDuration(startIso, endIso) {
  if (!startIso) return "—";
  const start = new Date(startIso);
  const end = endIso ? new Date(endIso) : new Date();
  let s = Math.max(0, Math.round((end - start) / 1000));
  const h = Math.floor(s / 3600); s -= h * 3600;
  const m = Math.floor(s / 60);
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m`;
}

function fmtResetIn(iso) {
  if (!iso) return "";
  let s = Math.max(0, Math.round((new Date(iso) - new Date()) / 1000));
  const d = Math.floor(s / 86400); s -= d * 86400;
  const h = Math.floor(s / 3600); s -= h * 3600;
  const m = Math.floor(s / 60);
  return d ? `${d}d ${h}h` : h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m`;
}

function resetLabel() {
  if (!S.quotaResetAt) return "";
  const at = new Date(S.quotaResetAt).toLocaleString([], {
    weekday: "short", hour: "2-digit", minute: "2-digit" });
  return `resets ${at} · in ${fmtResetIn(S.quotaResetAt)}`;
}

function quotaHours(acc) {
  const actual = acc.quota_actual && acc.quota_actual.resources
    && acc.quota_actual.resources.GPU;
  if (actual && Number.isFinite(actual.total_hours)) return actual.total_hours;
  const m = /(\d+(?:\.\d+)?)\s*h/i.exec(acc.quota_notes || "");
  return m ? parseFloat(m[1]) : 30;
}

function hoursLeft(acc) {
  const actual = acc.quota_actual && acc.quota_actual.resources
    && acc.quota_actual.resources.GPU;
  if (actual && Number.isFinite(actual.remaining_hours)) {
    return Math.max(0, actual.remaining_hours);
  }
  // Advisory fallback for launch hints only. The quota dashboard never
  // presents this estimate as an actual Kaggle quota reading.
  return Math.max(0, quotaHours(acc) - ((acc.usage && acc.usage.gpu_hours) || 0));
}

function fmtSize(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB"];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return i ? `${n.toFixed(1)} ${u[i]}` : `${n} B`;
}

function fmtNum(v) {
  if (typeof v !== "number") return String(v ?? "—");
  if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e6)) return v.toPrecision(4);
  return String(Math.round(v * 10000) / 10000);
}

function progressLabel(p) {
  if (!p) return "";
  const bits = [];
  if (p.kind === "epoch") bits.push(`epoch ${p.current}/${p.total}`);
  if (p.steps) bits.push(`step ${p.step}/${p.steps}`);
  if (!bits.length && p.percent != null) bits.push(`${Math.round(p.percent)}%`);
  return bits.join(" · ");
}

function statusBadge(status) {
  const map = {
    RUNNING: "info live", QUEUED: "violet live", STAGING: "violet", SUBMITTED: "violet",
    COMPLETE: "ok", DOWNLOADED: "ok", ERROR: "bad", CANCELLED: "warn",
  };
  return `<span class="badge ${map[status] || ""}">${esc((status || "unknown").toLowerCase())}</span>`;
}

// --------------------------------------------------------------- navigation
function switchTab(tab) {
  S.tab = tab;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("hidden", p.id !== `tab-${tab}`));
  if (location.hash !== "#" + tab) history.replaceState(null, "", "#" + tab);
  if (tab === "jobs") loadJobs({ refreshStatuses: true });
  if (tab === "launch") renderAccountSelect();
  if (tab === "queue") loadQueue();
  if (tab === "settings") loadSettings();
}

function openModal(id) { $(id).classList.remove("hidden"); }
function closeModal(id) {
  const el = $(id);
  if (!el || el.dataset.busy === "1") return;
  el.classList.add("hidden");
  if (id === "review-modal" && S.pendingConfirmation
      && !S.pendingConfirmation.confirmAttempted) {
    const pending = S.pendingConfirmation;
    S.pendingConfirmation = null;
    api(`/api/confirmations/${encodeURIComponent(pending.id)}/cancel`, {
      method: "POST", body: {},
    }).catch(() => {});
  }
  if (id === "logs-modal") { S.logJobId = null; clearInterval(S.timers.logs); stopLogStream(); }
  if (id === "files-modal") S.filesJobId = null;
  if (id === "login-modal") resetLoginModal();
}

// ------------------------------------------------------------------- status
async function loadStatus() {
  try {
    const d = await api("/api/status");
    const cli = d.kaggle_cli || {};
    $("cli-pill").innerHTML = cli.installed
      ? `<span class="dot ok"></span><span>${esc(cli.version)}</span>`
      : `<span class="dot bad"></span><span>Kaggle CLI not found</span>`;
    $("active-account-text").textContent = d.active_account ? "@" + d.active_account.username : "none";
  } catch (e) {
    $("cli-pill").innerHTML = `<span class="dot bad"></span><span>Server unreachable</span>`;
  }
}

// ----------------------------------------------------------------- accounts
async function loadAccounts() {
  try {
    const d = await api("/api/accounts");
    S.accounts = d.accounts || [];
    S.activeId = d.active_account_id;
    const actualReset = S.accounts
      .map((a) => a.quota_actual?.resources?.GPU?.refresh_at)
      .find(Boolean);
    S.quotaResetAt = actualReset || d.quota_reset_at || null;
    renderAccounts();
    renderAccountSelect();
    renderJobsFilter();
  } catch (e) {
    toast("Could not load accounts: " + e.message, "error");
  }
}

function renderAccounts() {
  const accs = S.accounts;
  const gpuRows = accs
    .map((a) => a.quota_actual?.resources?.GPU)
    .filter((q) => q && Number.isFinite(q.used_hours)
      && Number.isFinite(q.remaining_hours) && Number.isFinite(q.total_hours));

  const used = gpuRows.reduce((sum, q) => sum + q.used_hours, 0);
  const left = gpuRows.reduce((sum, q) => sum + q.remaining_hours, 0);
  const total = gpuRows.reduce((sum, q) => sum + q.total_hours, 0);
  const running = accs.reduce(
    (sum, a) => sum + ((a.usage && a.usage.active_jobs) || 0), 0
  );
  const valid = accs.filter((a) => a.status === "valid").length;
  const staleCount = accs.filter(
    (a) => a.quota_actual?.status === "stale"
  ).length;
  const unavailableCount = accs.filter(
    (a) => !a.quota_actual?.resources?.GPU
  ).length;

  $("stat-accounts").textContent = accs.length;
  $("stat-accounts-note").textContent = accs.length
    ? `${valid} verified` : "add one to start";
  $("stat-used").textContent = gpuRows.length ? used.toFixed(1) + " h" : "—";
  $("stat-left").textContent = gpuRows.length ? left.toFixed(1) + " h" : "—";
  $("stat-left-note").textContent = gpuRows.length
    ? `of ${total.toFixed(1)} h · ${gpuRows.length}/${accs.length} accounts`
    : "Kaggle quota unavailable";

  const quotaNotes = [];
  if (resetLabel()) quotaNotes.push(resetLabel());
  if (staleCount) quotaNotes.push(`${staleCount} stale`);
  if (unavailableCount) quotaNotes.push(`${unavailableCount} unavailable`);
  $("stat-used-note").textContent = quotaNotes.join(" · ")
    || (gpuRows.length ? "Live Kaggle quota" : "No quota data");
  $("stat-running").textContent = running;

  const grid = $("accounts-grid");
  if (!accs.length) {
    grid.innerHTML = `
      <div class="card empty" style="grid-column:1/-1">
        <h3>No Kaggle accounts yet</h3>
        <p>Sign in through the browser, or import the login already in ~/.kaggle.</p>
        <div class="actions">
          <button class="btn" data-action="import">${icon("import")}Import ~/.kaggle</button>
          <button class="btn btn-primary" data-open="login-modal">${icon("login")}Sign in with browser</button>
        </div>
      </div>`;
    return;
  }

  grid.innerHTML = accs.map((a) => {
    const active = a.id === S.activeId;
    const quotaActual = a.quota_actual || {};
    const gpu = quotaActual.resources?.GPU;
    const tpu = quotaActual.resources?.TPU;
    const usedH = gpu ? gpu.used_hours : null;
    const totalH = gpu ? gpu.total_hours : null;
    const leftH = gpu ? gpu.remaining_hours : null;
    const pct = gpu && totalH > 0
      ? Math.min(100, (usedH / totalH) * 100) : 0;
    const meterCls = pct >= 90 ? "bad" : pct >= 70 ? "warn" : "";
    const st = a.status || "untested";
    const stCls = st === "valid" ? "ok" : st === "invalid" ? "bad" : "";
    const usage = a.usage || {};
    const jobs = usage.active_jobs || 0;
    const acceleratorJobs = usage.active_accelerator_jobs ?? jobs;
    const unknownHardwareJobs = usage.active_unknown_hardware_jobs || 0;
    const quotaStatus = quotaActual.status || "unavailable";
    const quotaCls = quotaStatus === "fresh" ? "ok"
      : quotaStatus === "stale" ? "warn" : "bad";

    return `
      <article class="card acct ${active ? "is-active" : ""}">
        <div class="acct-head">
          <div class="avatar">${esc((a.username || "?")[0].toUpperCase())}</div>
          <div style="min-width:0">
            <div class="acct-name" title="${esc(a.label || a.username)}">${esc(a.label || a.username)}</div>
            <div class="acct-user">@${esc(a.username)}</div>
          </div>
          <div class="acct-badges">
            <span class="badge ${stCls}">${esc(st)}</span>
            ${active ? '<span class="badge info">active</span>' : ""}
            <span class="badge ${quotaCls}">quota ${esc(quotaStatus)}</span>
          </div>
        </div>

        <div>
          <div class="meter-row">
            <span class="muted">GPU · Kaggle weekly quota</span>
            <strong>${gpu
              ? `${usedH.toFixed(1)} / ${totalH.toFixed(1)} h · ${leftH.toFixed(1)} left`
              : "Unavailable"}</strong>
          </div>
          <div class="meter ${meterCls}">
            <span style="width:${pct.toFixed(1)}%"></span>
          </div>
        </div>

        <dl class="meta">
          <dt>GPU remaining</dt>
          <dd>${gpu ? `${leftH.toFixed(2)} / ${totalH.toFixed(2)} h` : "—"}</dd>
          <dt>GPU reset</dt>
          <dd>${gpu ? esc(fmtTime(gpu.refresh_at)) : "—"}</dd>
          <dt>TPU used / left</dt>
          <dd>${tpu
            ? `${tpu.used_hours.toFixed(2)} / ${tpu.remaining_hours.toFixed(2)} h`
            : "—"}</dd>
          <dt>Quota fetched</dt>
          <dd>${esc(fmtTime(quotaActual.fetched_at))}</dd>
          <dt>Running jobs</dt><dd>${jobs}</dd>
          <dt>Confirmed GPU/TPU sessions</dt><dd>${acceleratorJobs} / 2</dd>
          <dt>External hardware unknown</dt>
          <dd>${unknownHardwareJobs > 0
            ? `${unknownHardwareJobs} · not counted as confirmed GPU/TPU slots`
            : "0"}</dd>
          <dt>Sign-in</dt><dd>${a.auth_type === "oauth_token" ? "Browser (OAuth)" : "API key"}</dd>
          ${quotaActual.error ? `<dt>Quota note</dt><dd title="${esc(quotaActual.error)}">${esc(quotaActual.error)}</dd>` : ""}
          ${a.notes ? `<dt>Notes</dt><dd title="${esc(a.notes)}">${esc(a.notes)}</dd>` : ""}
        </dl>

        <div class="acct-foot">
          <button class="btn btn-sm" data-acc="quota-refresh" data-id="${esc(a.id)}">${icon("refresh")}Refresh quota</button>
          ${active ? "" : `<button class="btn btn-sm" data-acc="switch" data-id="${esc(a.id)}">${icon("star")}Make active</button>`}
          <button class="btn btn-sm" data-acc="test" data-id="${esc(a.id)}">${icon("check")}Test</button>
          <button class="btn btn-sm" data-acc="launch" data-id="${esc(a.id)}">${icon("rocket")}Launch</button>
          <button class="btn btn-sm btn-ghost" data-acc="edit" data-id="${esc(a.id)}" title="Edit label, quota and notes">${icon("edit")}</button>
          <span class="spacer"></span>
          <button class="btn btn-sm btn-ghost btn-danger" data-acc="delete" data-id="${esc(a.id)}" title="Remove account">${icon("trash")}</button>
        </div>
      </article>`;
  }).join("");
}

async function accountAction(action, id, btn) {
  const acc = S.accounts.find((a) => a.id === id);
  if (!acc) return;
  if (action === "launch") {
    switchTab("launch");
    $("f-account").value = id;
    updateAccountHint();
    return;
  }
  if (action === "edit") return openEdit(acc);
  if (action === "delete") {
    if (!confirm(`Remove @${acc.username} from KaggleFleet?\n\nThis deletes its stored sign-in on this machine only; the Kaggle account itself is not affected.`)) return;
  }
  const old = btn ? btn.innerHTML : "";
  if (btn) {
    btn.disabled = true;
    if (action === "test") btn.textContent = "Testing…";
    if (action === "quota-refresh") btn.textContent = "Refreshing…";
  }
  try {
    if (action === "switch") {
      await api(`/api/accounts/${encodeURIComponent(id)}/switch`, { method: "POST" });
      toast(`Active account: @${acc.username}`, "success");
    } else if (action === "test") {
      const d = await api(`/api/accounts/${encodeURIComponent(id)}/test`, { method: "POST" });
      toast(d.message, d.valid ? "success" : "error");
    } else if (action === "quota-refresh") {
      const d = await api(
        `/api/accounts/${encodeURIComponent(id)}/quota/refresh`,
        { method: "POST" },
      );
      const q = d.quota_actual || {};
      toast(
        q.status === "fresh"
          ? `Kaggle quota refreshed for @${acc.username}`
          : (q.error || `Quota status: ${q.status || "unavailable"}`),
        q.status === "fresh" ? "success" : q.status === "stale" ? "info" : "error",
      );
    } else if (action === "delete") {
      await api(`/api/accounts/${encodeURIComponent(id)}`, { method: "DELETE" });
      toast(`Removed @${acc.username}`, "info");
    }
  } catch (e) {
    toast(e.message, "error");
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = old; }
    loadAccounts();
    loadStatus();
  }
}

async function startLogin() {
  const modal = $("login-modal");
  const btn = $("btn-login-start");
  modal.dataset.busy = "1";
  btn.disabled = true;
  setLoginView("wait");
  try {
    const d = await api("/api/accounts/login", {
      method: "POST",
      body: { label: $("login-label").value.trim(), make_active: $("login-active").checked },
    });
    toast(`Added @${d.account.username}. ${d.message}`, d.valid ? "success" : "error");
    modal.dataset.busy = "0";
    closeModal("login-modal");
    $("login-label").value = "";
  } catch (e) {
    toast("Sign-in failed: " + e.message, "error");
  } finally {
    modal.dataset.busy = "0";
    btn.disabled = false;
    setLoginView("form");
    loadAccounts();
    loadStatus();
  }
}

// Sign in with a link: the server starts `kaggle auth login --no-launch-browser`
// and hands back its link; the user opens it in any browser window (a private
// one picks a different Kaggle account) and pastes the verification code back.
let loginSession = null;

function setLoginView(view) {
  $("login-form-view").classList.toggle("hidden", view !== "form");
  $("login-wait-view").classList.toggle("hidden", view !== "wait");
  $("login-link-view").classList.toggle("hidden", view !== "link");
  $("btn-login-start").classList.toggle("hidden", view !== "form");
  $("btn-login-link").classList.toggle("hidden", view !== "form");
  $("btn-login-finish").classList.toggle("hidden", view !== "link");
}

function resetLoginModal() {
  if (loginSession) {
    api("/api/accounts/login/cancel", { method: "POST", body: { session: loginSession } }).catch(() => {});
    loginSession = null;
  }
  $("login-url").value = "";
  $("login-code").value = "";
  setLoginView("form");
}

async function startLinkLogin() {
  const btn = $("btn-login-link");
  btn.disabled = true;
  try {
    const d = await api("/api/accounts/login/start", {
      method: "POST",
      body: { label: $("login-label").value.trim(), make_active: $("login-active").checked },
    });
    loginSession = d.session;
    $("login-url").value = d.url;
    setLoginView("link");
    $("login-code").focus();
  } catch (e) {
    toast("Could not start sign-in: " + e.message, "error");
  } finally {
    btn.disabled = false;
  }
}

async function copyLoginUrl() {
  const url = $("login-url").value;
  try {
    await navigator.clipboard.writeText(url);
    toast("Link copied. Open it in a private window.", "success");
  } catch {
    $("login-url").select();                // clipboard API blocked: let the user copy
    toast("Press Ctrl+C to copy the selected link.", "info");
  }
}

async function finishLinkLogin() {
  const code = $("login-code").value.trim();
  if (!code) { toast("Paste the verification code from Kaggle first.", "error"); return; }
  const modal = $("login-modal");
  const btn = $("btn-login-finish");
  modal.dataset.busy = "1";
  btn.disabled = true;
  const session = loginSession;
  loginSession = null;                      // the server consumes it, success or not
  try {
    const d = await api("/api/accounts/login/finish", { method: "POST", body: { session, code } });
    toast(`Added @${d.account.username}. ${d.message}`, d.valid ? "success" : "error");
    modal.dataset.busy = "0";
    closeModal("login-modal");
    $("login-label").value = "";
  } catch (e) {
    toast("Sign-in failed: " + e.message, "error");
    setLoginView("form");
  } finally {
    modal.dataset.busy = "0";
    btn.disabled = false;
    loadAccounts();
    loadStatus();
  }
}

function setManualAuth(type) {
  S.manualAuth = type;
  document.querySelectorAll("#manual-modal .seg button")
    .forEach((b) => b.classList.toggle("active", b.dataset.auth === type));
  $("m-key-field").classList.toggle("hidden", type !== "api_key");
  $("m-json-field").classList.toggle("hidden", type === "api_key");
}

async function submitManual(ev) {
  ev.preventDefault();
  const username = $("m-username").value.trim();
  const payload = {
    username,
    label: $("m-label").value.trim() || username,
    auth_type: S.manualAuth,
    quota_notes: $("m-quota").value.trim() || "30h weekly GPU",
    notes: $("m-notes").value.trim(),
    make_active: $("m-active").checked,
  };
  if (S.manualAuth === "api_key") {
    const key = $("m-key").value.trim();
    if (!key) return toast("Enter the API key", "error");
    payload.credentials = { key };
  } else {
    try { payload.credentials = JSON.parse($("m-json").value.trim()); }
    catch (_) { return toast("credentials.json is not valid JSON", "error"); }
  }
  try {
    await api("/api/accounts", { method: "POST", body: payload });
    toast(`Added @${username}. Use Test to verify it.`, "success");
    $("manual-form").reset();
    setManualAuth("api_key");
    closeModal("manual-modal");
    loadAccounts();
    loadStatus();
  } catch (e) {
    toast(e.message, "error");
  }
}

async function importCredentials() {
  try {
    const d = await api("/api/accounts/import", { method: "POST" });
    toast(d.imported_count ? `Imported ${d.imported_count} account(s)` : "Nothing new in ~/.kaggle",
          d.imported_count ? "success" : "info");
    loadAccounts();
    loadStatus();
  } catch (e) {
    toast("Import failed: " + e.message, "error");
  }
}

// ------------------------------------------------------------------- launch
async function loadNotebooks() {
  try {
    const d = await api("/api/notebooks");
    S.notebooks = d.notebooks || [];
    $("nb-dir").textContent = d.directory || "";
    if ($("nb-dir-input") && document.activeElement !== $("nb-dir-input")) {
      $("nb-dir-input").value = d.directory || "";
    }
    if (S.selectedNb && !S.notebooks.some((n) => n.path === S.selectedNb)) S.selectedNb = null;
    renderNotebooks();
  } catch (e) {
    toast("Could not load notebooks: " + e.message, "error");
  }
}

async function setNotebooksDirectory() {
  const input = $("nb-dir-input");
  const path = input ? input.value.trim() : "";
  if (!path) return toast("Enter an absolute notebook folder path", "error");
  const button = document.querySelector('[data-action="set-notebooks-dir"]');
  if (button) button.disabled = true;
  try {
    const d = await api("/api/notebooks/directory", { method: "POST", body: { path } });
    S.notebooks = d.notebooks || [];
    S.selectedNb = null;
    $("nb-dir").textContent = d.directory || path;
    input.value = d.directory || path;
    renderNotebooks();
    toast(`Notebook folder updated: ${d.count ?? S.notebooks.length} found`, "success");
  } catch (e) {
    toast("Could not change notebook folder: " + e.message, "error");
  } finally {
    if (button) button.disabled = false;
  }
}

function renderNotebooks() {
  const sel = $("f-notebook");
  sel.innerHTML = `<option value="" disabled ${S.selectedNb ? "" : "selected"}>Choose a notebook…</option>` +
    S.notebooks.map((n) => {
      const key = n.path || n.name;
      const label = n.relative_path || n.name;
      return `<option value="${esc(key)}" ${S.selectedNb === key ? "selected" : ""}>${esc(label)}</option>`;
    }).join("");

  const list = $("notebooks-list");
  if (!S.notebooks.length) {
    list.innerHTML = `<div class="card empty"><h3>No notebooks found</h3><p>Add .ipynb files to the notebooks folder and rescan.</p></div>`;
    return;
  }

  const query = ($("nb-search")?.value || "").trim().toLocaleLowerCase();
  const visibleNotebooks = query
    ? S.notebooks.filter((n) =>
        [n.title, n.name, n.relative_path, n.path].some((value) =>
          String(value || "").toLocaleLowerCase().includes(query)
        )
      )
    : S.notebooks;

  if (!visibleNotebooks.length) {
    list.innerHTML = `<div class="card empty"><h3>No matching notebooks</h3><p>Try another title or file name.</p></div>`;
    return;
  }

  list.innerHTML = visibleNotebooks.map((n) => {
    const num = (/^(\d+)/.exec(n.name) || [, "nb"])[1];
    return `
      <button type="button" class="card nb ${S.selectedNb === (n.path || n.name) ? "selected" : ""}" data-nb="${esc(n.path || n.name)}">
        <span class="nb-num">${esc(num)}</span>
        <span class="nb-body">
          <span class="nb-title">${esc(n.title)}</span>
          <span class="nb-sub mono">${esc(n.relative_path || n.name)} · ${n.code_cells} code cells · ${(n.file_size_bytes / 1024).toFixed(0)} KB</span>
        </span>
      </button>`;
  }).join("");
}

function deriveKernelSlug(title) {
  return String(title || "")
    .replace(/[^a-zA-Z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .toLowerCase()
    .slice(0, 50)
    .replace(/-+$/g, "");
}

function updateKernelSlugFromTitle() {
  $("f-slug").value = deriveKernelSlug($("f-title").value);
}

function selectNotebook(path) {
  const nb = S.notebooks.find((n) => (n.path || n.name) === path || n.name === path);
  if (!nb) return;
  const key = nb.path || nb.name;
  S.selectedNb = key;
  $("f-notebook").value = key;
  $("f-title").value = nb.title;
  updateKernelSlugFromTitle();
  $("launch-heading").textContent = nb.title;
  document.querySelectorAll(".nb").forEach((el) => el.classList.toggle("selected", el.dataset.nb === key));
}

// Preview of the server's `--account auto` choice (the server makes the real
// pick): valid, a confirmed free slot, fewest unknown-hardware runs, then the
// most GPU hours left.
function bestAccount() {
  const usable = S.accounts.filter((a) => {
    const usage = a.usage || {};
    const activeAcceleratorJobs = usage.active_accelerator_jobs ?? usage.active_jobs ?? 0;
    return a.status === "valid" && activeAcceleratorJobs < 2;
  });
  return usable.sort((a, b) => {
    const aUnknown = (a.usage && a.usage.active_unknown_hardware_jobs) || 0;
    const bUnknown = (b.usage && b.usage.active_unknown_hardware_jobs) || 0;
    return aUnknown - bUnknown || hoursLeft(b) - hoursLeft(a);
  })[0] || null;
}

function renderAccountSelect() {
  const sel = $("f-account");
  const prev = sel.value;
  const best = bestAccount();
  sel.innerHTML =
    (S.accounts.length > 1 && best
      ? `<option value="${AUTO_ACCOUNT}">Auto-pick best account (now @${esc(best.username)})</option>` : "") +
    S.accounts.map((a) => {
      const bad = a.status === "invalid";
      return `<option value="${esc(a.id)}" ${bad ? "disabled" : ""}>@${esc(a.username)} · ${hoursLeft(a).toFixed(1)} h left${a.id === S.activeId ? " · active" : ""}${bad ? " · sign-in invalid" : ""}</option>`;
    }).join("");
  if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  else if (S.accounts.length > 1 && best) sel.value = AUTO_ACCOUNT;
  else if (S.activeId) sel.value = S.activeId;
  updateAccountHint();
}

function resolveAccount() {
  const v = $("f-account").value;
  if (v === AUTO_ACCOUNT) return bestAccount();
  return S.accounts.find((a) => a.id === v) || null;
}

function updateAccountHint() {
  const acc = resolveAccount();
  const auto = $("f-account").value === AUTO_ACCOUNT;
  $("f-account-hint").textContent = acc
    ? `${auto ? "Picked at push time; currently" : "Runs as"} @${acc.username}: ${hoursLeft(acc).toFixed(1)} of ${quotaHours(acc)} GPU hours left this week (estimate).`
    : "Add an account first.";
}

function setLaunchMode(mode) {
  const previousMode = S.launchMode;
  S.launchMode = mode;

  // Save & Run All does not support automatic output downloads yet. Queue and
  // Sweep retain their historical default when entered from Run now, while a
  // user's choice is preserved when switching between Queue and Sweep.
  if (mode === "run") {
    $("f-download").checked = false;
  } else if (previousMode === "run") {
    $("f-download").checked = true;
  }

  document.querySelectorAll("#launch-mode button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  document.querySelectorAll(".mode-queue").forEach((el) => el.classList.toggle("hidden", mode !== "queue"));
  document.querySelectorAll(".mode-sweep").forEach((el) => el.classList.toggle("hidden", mode !== "sweep"));
  document.querySelectorAll(".mode-run-only").forEach((el) => el.classList.toggle("hidden", mode !== "run"));
  const label = { run: "Push &amp; run on Kaggle", queue: "Add to queue", sweep: "Plan sweep" }[mode];
  $("btn-launch").innerHTML = `${icon("rocket")}${label}`;
  if (mode !== "run") fillAfterOptions();
}

function fillAfterOptions() {
  const opts = [
    ...S.queue.filter((i) => ["PENDING", "DISPATCHING", "DISPATCHED"].includes(i.state))
      .map((i) => [i.id, `queued: ${(i.notebook || "").split(/[\\/]/).pop()}`]),
    ...S.jobs.slice(0, 30).map((j) => [j.kernel_slug, `${j.status.toLowerCase()} · @${j.username}`]),
  ];
  $("after-options").innerHTML = opts.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("");
}

const lines = (id) => $(id).value.split("\n").map((l) => l.trim()).filter(Boolean);
const csv = (id) => $(id).value.split(",").map((v) => v.trim()).filter(Boolean);

function launchBody(acc, auto) {
  const accel = $("f-accel").value;
  const maxRun = $("f-maxrun").value.trim();
  const chains = parseInt($("f-chains").value, 10) || 1;
  return {
    notebook: $("f-notebook").value,
    account_id: auto ? "auto" : acc.id,
    accelerator: accel,
    enable_gpu: accel !== "None" && !accel.startsWith("Tpu"),
    enable_internet: $("f-internet").checked,
    auto_download: $("f-download").checked,
    strip_outputs: $("f-strip").checked,
    title: $("f-title").value.trim() || undefined,
    version_label: S.launchMode === "run" ? ($("f-version-label").value.trim() || undefined) : undefined,
    // Save & Run All derives the kernel slug server-side. Omitting the
    // prefilled slug lets the controller distinguish a default title from
    // an intentional custom title and preserve automatic config fingerprints.
    slug: S.launchMode === "run" ? undefined : ($("f-slug").value.trim() || undefined),
    dataset_sources: csv("f-datasets"),
    competition_sources: csv("f-competitions"),
    kernel_sources: csv("f-kernels"),
    model_sources: csv("f-models"),
    params: lines("f-params"),
    max_runtime_hours: maxRun || null,
    max_chains: chains,
    stop_file: chains > 1 ? ($("f-stopfile").value.trim() || null) : null,
  };
}

// POST with the preflight dialog: a 409 means checks blocked it before any quota was used.
async function postWithPreflight(path, body) {
  try {
    return await api(path, { method: "POST", body });
  } catch (e) {
    if (e.status !== 409 || !e.data || !e.data.preflight) throw e;
    const msgs = e.data.preflight.map((c) => `• ${c.level}: ${c.message}`).join("\n");
    if (!confirm(`Preflight checks found problems:\n\n${msgs}\n\nContinue anyway?`)) return null;
    body.force = true;              // remembered by the caller (the sweep's second request)
    return api(path, { method: "POST", body });
  }
}

function reviewValue(value) {
  if (value === null || value === undefined || value === "") return "—";
  return esc(String(value));
}

function showReview(payload, requestBody) {
  const report = payload.preflight || {};
  const source = report.source || {};
  const checks = Array.isArray(report.checks) ? report.checks : [];
  const canConfirm = Boolean(
    payload.ok && payload.requires_confirmation
    && payload.confirmation_id && payload.token
  );

  S.pendingConfirmation = canConfirm ? {
    id: payload.confirmation_id,
    token: payload.token,
    confirmAttempted: false,
    jobId: null,
  } : null;

  const sourceHash = source.source_hash || source.sha256 || "";
  const parameterNames = Object.keys(
    Array.isArray(requestBody.params)
      ? Object.fromEntries(requestBody.params.map((v) => [String(v).split("=")[0], true]))
      : (requestBody.params || {})
  );

  $("review-summary").innerHTML = `
    <div class="review-grid">
      <div><span class="muted small">Notebook</span><strong>${reviewValue(report.notebook_id || requestBody.notebook)}</strong></div>
      <div><span class="muted small">Kernel target</span><strong class="mono">${reviewValue(report.kernel_id)}</strong></div>
      <div><span class="muted small">Accelerator</span><strong>${reviewValue(report.accelerator)}</strong></div>
      <div><span class="muted small">Selected account</span><strong>${reviewValue(report.account_id)}</strong></div>
      <div><span class="muted small">Source mode</span><strong>${reviewValue(report.source_mode)}</strong></div>
      <div><span class="muted small">Runtime cap</span><strong>${requestBody.max_runtime_hours
        ? `${esc(requestBody.max_runtime_hours)} hours`
        : requestBody.max_runtime
          ? `${esc(requestBody.max_runtime)} seconds`
          : "Kaggle session limit"}</strong></div>
      <div><span class="muted small">Dataset sources</span><strong>${(requestBody.dataset_sources || []).length}</strong></div>
      <div><span class="muted small">Other sources</span><strong>${(requestBody.competition_sources || []).length
        + (requestBody.kernel_sources || []).length
        + (requestBody.model_sources || []).length}</strong></div>
      <div><span class="muted small">Parameters</span><strong>${parameterNames.length
        ? esc(parameterNames.join(", ")) : "None"}</strong></div>
      <div><span class="muted small">Strip saved outputs</span><strong>${requestBody.strip_outputs ? "Yes" : "No"}</strong></div>
      <div><span class="muted small">Internet</span><strong>${requestBody.enable_internet ? "Enabled" : "Disabled"}</strong></div>
      <div><span class="muted small">Automatic output download</span><strong>Disabled</strong></div>
    </div>
    ${sourceHash ? `<div class="review-hash"><span class="muted small">Confirmed source SHA-256</span><code>${esc(sourceHash)}</code></div>` : ""}
  `;

  $("review-checks").innerHTML = checks.length
    ? checks.map((check) => {
      const status = String(check.status || "warn").toLowerCase();
      const cls = status === "pass" ? "ok" : status === "fail" ? "bad" : "warn";
      return `<div class="review-check">
        <span class="badge ${cls}">${esc(status)}</span>
        <span>${esc(check.name || "check")}: ${esc(check.detail || check.message || "")}</span>
      </div>`;
    }).join("")
    : `<p class="muted small">No individual preflight checks were returned.</p>`;

  $("review-result").classList.toggle("hidden", canConfirm);
  $("review-result").classList.toggle("warn", !canConfirm);
  $("review-result").textContent = canConfirm
    ? ""
    : (payload.error || "Preflight did not approve this run. Resolve the blocking checks and try again.");

  $("review-expiry").textContent = canConfirm
    ? `Confirmation expires ${fmtTime(payload.expires_at)}. The token is single-use.`
    : "No submission was created. No Kaggle run was started.";

  $("btn-review-confirm").classList.toggle("hidden", !canConfirm);
  $("btn-review-inspect").classList.add("hidden");
  $("btn-review-confirm").disabled = false;
  $("review-modal").dataset.busy = "0";
  openModal("review-modal");
}

function showConfirmationUncertain(message, jobId) {
  const pending = S.pendingConfirmation;
  if (pending) {
    pending.confirmAttempted = true;
    pending.jobId = jobId || pending.jobId || null;
  }

  $("review-modal").dataset.busy = "0";
  $("btn-review-confirm").disabled = true;
  $("btn-review-confirm").classList.add("hidden");
  $("btn-review-inspect").classList.remove("hidden");
  $("review-result").classList.remove("hidden");
  $("review-result").classList.add("warn");
  $("review-result").textContent =
    message || "The submission outcome is uncertain. Do not submit again until the run is checked.";
  $("review-expiry").textContent =
    "This confirmation will not be retried. Check its server-side state or inspect Kaggle before starting another run.";
}

async function confirmRun() {
  const pending = S.pendingConfirmation;
  if (!pending || pending.confirmAttempted) return;

  // Mark before network I/O. A lost response must never enable a second submit.
  pending.confirmAttempted = true;
  $("review-modal").dataset.busy = "1";
  $("btn-review-confirm").disabled = true;
  $("btn-review-confirm").textContent = "Submitting…";

  try {
    const result = await api(
      `/api/confirmations/${encodeURIComponent(pending.id)}/confirm`,
      { method: "POST", body: { token: pending.token } }
    );

    const job = result.job || null;
    const uncertain = Boolean(
      result.uncertain || !job
      || job.status === "UNKNOWN" || job.status_uncertain
    );

    if (uncertain) {
      showConfirmationUncertain(
        result.message || "Kaggle may have received the request. Do not retry this confirmation.",
        result.job_id || (job && job.id)
      );
      toast("Submission outcome is uncertain. Do not submit again.", "error");
      return;
    }

    const jobId = job.id;
    S.pendingConfirmation = null;
    $("review-modal").dataset.busy = "0";
    closeModal("review-modal");

    if (job.status === "ERROR") {
      toast("Kaggle rejected the run: " + (job.error_message || "unknown error"), "error");
    } else {
      toast(`Submitted ${job.kernel_id || job.id}`, "success");
    }

    switchTab("jobs");
    loadJobs();
    loadAccounts();
  } catch (error) {
    // Even a connection error may occur after the server has invoked Kaggle.
    showConfirmationUncertain(
      `The confirmation request did not return a reliable response (${error.message}). ` +
      "The server may already have submitted the run. Do not press Confirm again.",
      null
    );
    toast("Could not verify submission outcome. Do not retry.", "error");
  } finally {
    $("btn-review-confirm").textContent = "Confirm Save & Run All";
  }
}

async function inspectPendingConfirmation() {
  const pending = S.pendingConfirmation;
  if (!pending) return;

  const button = $("btn-review-inspect");
  button.disabled = true;
  button.textContent = "Checking…";
  try {
    const data = await api(
      `/api/confirmations/${encodeURIComponent(pending.id)}`
    );
    const record = data.confirmation || {};
    pending.jobId = record.job_id || pending.jobId || null;

    const state = record.status || "unknown";
    const jobText = pending.jobId ? ` Job ID: ${pending.jobId}.` : "";
    $("review-result").textContent =
      `Server confirmation state: ${state}.${jobText} ` +
      "This inspection does not submit or retry a run.";

    if (pending.jobId) {
      loadJobs();
    }
  } catch (error) {
    $("review-result").textContent =
      `Could not inspect the confirmation: ${error.message}. Do not retry the submission.`;
  } finally {
    button.disabled = false;
    button.textContent = "Check confirmation state";
  }
}

async function submitLaunch(ev) {
  ev.preventDefault();
  if (!$("f-notebook").value) return toast("Choose a notebook first", "error");
  const mode = S.launchMode;
  const auto = $("f-account").value === AUTO_ACCOUNT;
  const acc = resolveAccount();
  // Queued runs with "auto" pick their account at push time, so a busy fleet is fine.
  if (!acc && !(auto && mode !== "run")) return toast(auto ? "No valid account has a free session slot" : "Choose an account", "error");
  const body = launchBody(acc || {}, auto);

  const btn = $("btn-launch");
  const old = btn.innerHTML;
  btn.disabled = true;
  try {
    if (mode === "run") {
      const local = csv("f-localdata");
      const chains = parseInt($("f-chains").value, 10) || 1;

      if (local.length) {
        return toast(
          "Local data upload is not supported in Save & Run All yet. No data was uploaded.",
          "error"
        );
      }
      if (chains !== 1) {
        return toast(
          "Run now supports one confirmed run. Use Queue for chained runs.",
          "error"
        );
      }
      if ($("f-download").checked) {
        return toast(
          "Automatic output download is not available in this flow. Disable it; output selection will be added separately.",
          "error"
        );
      }

      body.local_data = [];
      body.auto_download = false;
      btn.innerHTML = `<span class="spinner"></span>Running preflight…`;

      let review;
      try {
        review = await api("/api/preflight", { method: "POST", body });
      } catch (error) {
        if (error.data && error.data.preflight) {
          review = error.data;
        } else {
          throw error;
        }
      }

      showReview(review, body);
      if (review.ok) {
        toast("Preflight passed. Review the details before confirming.", "success");
      } else {
        toast("Preflight found blocking checks. No run was submitted.", "error");
      }
      return;
    } else if (mode === "queue") {
      Object.assign(body, {
        depends_on: csv("f-after"),
        on_failure: $("f-onfail").value,
        priority: parseInt($("f-priority").value, 10) || 0,
        attach_outputs: $("f-attach").checked,
        bridge_outputs: $("f-bridge").checked,
      });
      btn.innerHTML = `<span class="spinner"></span>Adding to queue…`;
      const d = await postWithPreflight("/api/queue", body);
      if (!d) return toast("Not queued", "info");
      toast(`Queued ${d.item.id}`, "success");
      switchTab("queue");
    } else {
      const grid = {};
      for (const line of lines("f-grid")) {
        const i = line.indexOf("=");
        if (i < 1) return toast(`Grid line "${line}" must look like NAME=V1,V2`, "error");
        const raw = line.slice(i + 1).trim();
        let values;
        if (raw.startsWith("[")) {
          try { values = JSON.parse(raw); } catch { return toast(`Grid line "${line}" is not a valid JSON list`, "error"); }
        } else {
          values = raw.split(",").map((v) => v.trim()).filter(Boolean).map((v) => { try { return JSON.parse(v); } catch { return v; } });
        }
        grid[line.slice(0, i).trim()] = values;
      }
      if (!Object.keys(grid).length) return toast("Add at least one grid line", "error");
      Object.assign(body, { grid, max_runs: parseInt($("f-maxruns").value, 10) || 16,
                            priority: parseInt($("f-priority").value, 10) || 0 });
      btn.innerHTML = `<span class="spinner"></span>Planning sweep…`;
      body.dry_run = true;
      const plan = await postWithPreflight("/api/sweeps", body);
      if (!plan) return toast("Sweep cancelled", "info");
      const list = plan.runs.slice(0, 12).map((r) => `• ${r.slug}: ${JSON.stringify(r.params)}`).join("\n");
      if (!confirm(`This queues ${plan.count} Kaggle run(s), each using GPU quota:\n\n${list}${plan.count > 12 ? "\n…" : ""}\n\nQueue them?`)) {
        return toast("Sweep cancelled; nothing queued", "info");
      }
      const d = await api("/api/sweeps", { method: "POST", body: { ...body, dry_run: false } });
      toast(`Queued sweep ${d.sweep_id} (${d.count} runs)`, "success");
      switchTab("queue");
    }
    loadAccounts();
  } catch (e) {
    toast((mode === "run" ? "Push failed: " : "Failed: ") + e.message, "error");
  } finally {
    btn.disabled = false;
    btn.innerHTML = old;
  }
}

// ------------------------------------------------------------- edit account
function openEdit(acc) {
  S.editId = acc.id;
  $("e-user").textContent = "@" + acc.username;
  $("e-label").value = acc.label || acc.username;
  $("e-quota").value = acc.quota_notes || "";
  $("e-notes").value = acc.notes || "";
  openModal("edit-modal");
}

async function submitEdit(ev) {
  ev.preventDefault();
  try {
    await api(`/api/accounts/${encodeURIComponent(S.editId)}/update`, {
      method: "POST",
      body: { label: $("e-label").value.trim(), quota_notes: $("e-quota").value.trim(), notes: $("e-notes").value.trim() },
    });
    toast("Account saved", "success");
    closeModal("edit-modal");
    loadAccounts();
  } catch (e) {
    toast(e.message, "error");
  }
}

// ----------------------------------------------------------------- settings
const EVENT_HELP = {
  QUEUE_ADDED: "notebook added to KaggleFleet Queue",
  PUSHED: "Kaggle accepted the notebook push",
  SUBMISSION_UNKNOWN: "Kaggle could not confirm whether the push was accepted; inspect before retrying",
  EXTERNAL_RUN_DETECTED: "notebook run detected from a linked account on Kaggle.com",
  KAGGLE_QUEUED: "Kaggle placed the notebook in its execution queue",
  RUNNING: "notebook execution started on Kaggle",
  COMPLETE: "run finished", DOWNLOADED: "outputs downloaded", ERROR: "run failed", CANCELLED: "run cancelled",
  QUEUE_EMPTY: "queue drained", TOKEN_INVALID: "sign-in stopped working", PIPELINE_DONE: "pipeline finished",
  QUOTA_DIGEST: "weekly unused-quota digest", RUN_REPORT: "run summary after download",
};

async function loadSettings() {
  renderDatasetAccounts();
  try {
    const [n, wd] = await Promise.all([api("/api/notifications"), api("/api/watchdog")]);
    S.notify = n;
    renderNotify();
    renderWatchdogSettings(wd);
  } catch (e) {
    toast("Could not load settings: " + e.message, "error");
  }
}

function renderNotify() {
  const n = S.notify;
  const describe = (c) => c.type === "telegram" ? `chat ${c.chat_id} · token hidden${c.source === "env" ? " · from environment" : ""}`
    : c.type === "webhook" ? c.url : c.run;
  $("notify-channels").innerHTML = n.channels.length
    ? n.channels.map((c) => `
      <div class="channel"><span class="badge ok">${esc(c.type)}</span><span class="mono" title="${esc(describe(c))}">${esc(describe(c))}</span>
        ${c.type === "command" && !n.command_allowed ? "" : `<button class="btn btn-sm btn-ghost btn-danger" data-channel-rm="${esc(c.type)}" title="Remove">${icon("trash")}</button>`}</div>`).join("")
    : `<p class="muted small">No channels yet. Add one below; notifications are sent while a worker runs.</p>`;
  $("notify-events").innerHTML = n.available_events.map((e) => `
    <label title="${esc(EVENT_HELP[e] || "")}"><input type="checkbox" value="${esc(e)}" ${n.events.includes(e) ? "checked" : ""}>${esc(e)}</label>`).join("");
  $("n-command").disabled = $("n-command-save").disabled = !n.command_allowed;
  if (!n.command_allowed) $("n-command-hint").textContent = "Disabled because the panel listens beyond 127.0.0.1. Use `kfleet notify command` on the server instead.";
}

async function notifyPost(path, body, okMsg) {
  try {
    S.notify = await api(`/api/notifications/${path}`, { method: "POST", body });
    renderNotify();
    toast(okMsg, "success");
    return true;
  } catch (e) {
    toast(e.message, "error");
    return false;
  }
}

async function removeChannel(channel) {
  if (!confirm(`Remove the ${channel} notification channel?`)) return;
  try {
    S.notify = await api(`/api/notifications/${encodeURIComponent(channel)}`, { method: "DELETE" });
    renderNotify();
    toast(`Removed ${channel}`, "info");
  } catch (e) { toast(e.message, "error"); }
}

async function notifyTest(btn) {
  btn.disabled = true;
  try {
    const d = await api("/api/notifications/test", { method: "POST" });
    d.results.forEach((r) => toast(`${r.channel}: ${r.ok ? "sent" : r.error || "failed"}`, r.ok ? "success" : "error"));
  } catch (e) { toast(e.message, "error"); }
  finally { btn.disabled = false; }
}

function renderWatchdogSettings(wd) {
  $("w-auth").value = wd.settings.auth_check_hours;
  $("w-digest").value = wd.settings.digest_hours_before_reset;
  $("watchdog-accounts").innerHTML = wd.accounts.map((a) => `
    <div><strong>@${esc(a.username)}</strong><span class="badge ${a.status === "valid" ? "ok" : a.status === "invalid" ? "bad" : ""}">${esc(a.status)}</span>
    <span class="faint small">${a.last_checked_at ? "checked " + esc(fmtTime(a.last_checked_at)) + (a.last_result === "unknown" ? " · couldn't reach Kaggle" : "") : "not checked yet"}</span></div>`).join("");
}

async function saveWatchdog(ev) {
  ev.preventDefault();
  try {
    await api("/api/watchdog/config", { method: "POST", body: {
      auth_check_hours: $("w-auth").value, digest_hours_before_reset: $("w-digest").value } });
    toast("Watchdog settings saved", "success");
    loadSettings();
  } catch (e) { toast(e.message, "error"); }
}

async function digest(send, btn) {
  if (send && !confirm("Send the quota digest to every notification channel now?")) return;
  btn.disabled = true;
  try {
    const d = await api("/api/watchdog/digest", { method: "POST", body: { send } });
    const box = $("digest-preview");
    box.textContent = d.message;
    box.classList.remove("hidden");
    if (send) toast("Digest sent", "success");
  } catch (e) { toast(e.message, "error"); }
  finally { btn.disabled = false; }
}

function renderDatasetAccounts() {
  const sel = $("d-account");
  const prev = sel.value;
  sel.innerHTML = S.accounts.map((a) => `<option value="${esc(a.id)}">@${esc(a.username)}</option>`).join("");
  if (prev) sel.value = prev; else if (S.activeId) sel.value = S.activeId;
}

async function syncDataset(ev) {
  ev.preventDefault();
  const path = $("d-path").value.trim();
  const acc = S.accounts.find((a) => a.id === $("d-account").value);
  if (!path || !acc) return toast("Enter a folder and choose an account", "error");
  if (!confirm(`Upload ${path} to Kaggle as a private dataset of @${acc.username}?`)) return;
  const btn = $("d-submit");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span>Uploading…`;
  $("dataset-result").textContent = "Uploading and waiting for Kaggle to process it. Large folders take a while.";
  try {
    const d = await api("/api/datasets/sync", { method: "POST", body: {
      path, account_id: acc.id, slug: $("d-slug").value.trim() || undefined, message: $("d-message").value.trim() || undefined } });
    const ds = d.dataset;
    $("dataset-result").innerHTML = `${ds.created ? "Created" : "New version of"} <code>${esc(ds.ref)}</code> (${esc(ds.status)}). Attach it with Datasets: <code>${esc(ds.ref)}</code>.`;
    toast(`Uploaded ${ds.ref}`, "success");
  } catch (e) {
    $("dataset-result").textContent = e.message;
    toast(e.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Upload";
  }
}

async function datasetStatus() {
  const acc = S.accounts.find((a) => a.id === $("d-account").value);
  const slug = $("d-slug").value.trim() || ($("d-path").value.trim().split(/[\\/]/).filter(Boolean).pop() || "");
  if (!slug) return toast("Enter a dataset slug or folder", "error");
  try {
    const d = await api(`/api/datasets/status?ref=${encodeURIComponent(slug)}${acc ? "&account_id=" + encodeURIComponent(acc.id) : ""}`);
    $("dataset-result").innerHTML = `<code>${esc(d.ref)}</code>: ${esc(d.exists ? d.status : "not found (or not visible to @" + d.username + ")")}`;
  } catch (e) { toast(e.message, "error"); }
}

// ----------------------------------------------------------- queue extras
async function clearQueue() {
  if (!confirm("Remove finished items (pushed, failed, skipped, cancelled) from the queue list? Pending items stay; job history is kept.")) return;
  try {
    const d = await api("/api/queue", { method: "DELETE" });
    toast(`Removed ${d.removed} item(s)`, "info");
    loadQueue();
  } catch (e) { toast(e.message, "error"); }
}

const PIPELINE_EXAMPLE = {
  name: "my-pipeline",
  defaults: { account: "auto", accelerator: "NvidiaTeslaT4" },
  stages: [
    { id: "prep", notebook: "00_data_prep.ipynb" },
    { id: "train", notebook: "02_train.ipynb", after: ["prep"], params: { lr: 0.0003 } },
  ],
};

function pipelineDef() {
  try { return JSON.parse($("pl-def").value); }
  catch (e) { toast("Not valid JSON: " + e.message, "error"); return null; }
}

async function validatePipeline() {
  const definition = pipelineDef();
  if (!definition) return null;
  try {
    const d = await api("/api/pipelines", { method: "POST", body: { definition, validate_only: true } });
    const box = $("pl-plan");
    box.classList.remove("hidden");
    box.textContent = JSON.stringify(d, null, 2);
    return d;
  } catch (e) {
    const box = $("pl-plan");
    box.classList.remove("hidden");
    box.textContent = [e.message, ...((e.data && e.data.errors) || [])].join("\n");
    return null;
  }
}

async function runPipeline() {
  const plan = await validatePipeline();
  if (!plan) return;
  const n = (plan.plan || plan.stages || []).length || "its";
  if (!confirm(`Queue the pipeline? It starts ${n} Kaggle run(s) (more with chained stages), each using GPU quota, once a worker runs.`)) return;
  try {
    const d = await api("/api/pipelines", { method: "POST", body: { definition: pipelineDef() } });
    toast(`Queued pipeline ${d.pipeline.name} (${d.pipeline.id})`, "success");
    closeModal("pipeline-modal");
    loadQueue();
  } catch (e) {
    toast(e.message, "error");
  }
}

function openUsage() {
  window.open(`/api/reports/usage?format=html&since=${encodeURIComponent($("r-since").value)}`, "_blank", "noopener");
}

// --------------------------------------------------------------------- jobs
function renderJobsFilter() {
  const sel = $("jobs-filter");
  const prev = sel.value;
  sel.innerHTML = `<option value="">All accounts</option>` +
    S.accounts.map((a) => `<option value="${esc(a.id)}">@${esc(a.username)}</option>`).join("");
  sel.value = prev;
}

async function loadJobs({ refreshStatuses = false } = {}) {
  try {
    const filter = $("jobs-filter").value;
    const statusFilter = $("jobs-status-filter").value;
    const params = new URLSearchParams({ limit: "100" });
    if (filter) params.set("account", filter);
    if (statusFilter) params.set("status", statusFilter);
    const url = `/api/runs?${params.toString()}`;

    let d = await api(url);
    S.jobs = d.jobs || [];
    renderJobs();

    if (refreshStatuses) {
      const checked = await refreshLiveStatuses({ reload: false });
      if (checked > 0) {
        d = await api(url);
        S.jobs = d.jobs || [];
        renderJobs();
        loadAccounts();
      }
    }
  } catch (e) {
    console.error(e);
  }
}

function renderJobs() {
  const active = S.jobs.filter((j) =>
    ACTIVE_JOB_BADGE_STATES.includes(j.status) && !j.status_uncertain
  ).length;
  const count = $("active-jobs-count");
  count.textContent = active;
  count.classList.toggle("hidden", !active);

  const body = $("jobs-body");
  if (!S.jobs.length) {
    body.innerHTML = `<tr><td colspan="8" style="text-align:center;padding:40px" class="muted">No jobs yet. Launch a notebook to see it here.</td></tr>`;
    return;
  }
  body.innerHTML = S.jobs.map((j) => {
    const live = ACTIVE_STATES.includes(j.status);
    const lastLine = (j.status_poll_error || j.error_message || j.last_log_snippet || "").trim().split("\n").pop() || "—";
    const done = ["COMPLETE", "DOWNLOADED"].includes(j.status);
    const p = j.progress;
    const prog = live && p && (p.percent != null || p.metrics) ? `
        <div class="job-progress" title="${esc(p.metrics_line || "")}">
          ${p.percent != null ? `<div class="meter"><span style="width:${Math.min(100, p.percent).toFixed(1)}%"></span></div>` : ""}
          <span class="small faint">${esc([progressLabel(p), ...Object.entries(p.metrics || {}).slice(0, 2).map(([k, v]) => `${k}=${fmtNum(v)}`)].filter(Boolean).join(" · "))}</span>
        </div>` : "";
    const operatorPinned = j.remote_version_source === "operator_attestation";
    const pushAcknowledged = j.remote_version_source === "push_ack" && Boolean(j.remote_version_after);
    const externalRun = j.run_origin === "external";
    const unresolved = j.status === "UNKNOWN" || Boolean(j.status_uncertain);
    const cancellationUnconfirmed = ["cancel_requested", "cancel_unconfirmed"].includes(j.restart_state);
    const canReconcile = Boolean(j.reservation_id) && (unresolved || (operatorPinned && live));
    const versionLabelSuffix = j.version_label ? ` (${esc(j.version_label)})` : "";
    const versionLabel = j.remote_version_after
      ? `<div class="small faint">${operatorPinned ? "Operator-verified" : "Kaggle"} version ${esc(j.remote_version_after)}${versionLabelSuffix}</div>`
      : "";
    const restartStateLabels = {
      cancel_requested: "Restart: cancellation requested",
      cancel_unconfirmed: "Restart: cancellation not confirmed",
      queued_for_restart: "Restart: replacement queued",
      replaced: "Restart: replacement submitted",
      replacement_uncertain: "Restart: replacement outcome uncertain",
      failed: "Restart: failed",
    };
    const restartStateLine = j.restart_state
      ? `<div class="small faint" title="${esc(j.restart_error || "")}">${esc(restartStateLabels[j.restart_state] || `Restart: ${j.restart_state}`)}${j.restart_state === "cancel_unconfirmed" && Number.isFinite(Number(j.restart_cancel_attempts)) ? (Number(j.restart_cancel_attempts) > Number(j.restart_cancel_attempt_limit || 3) ? ` · ${esc(j.restart_cancel_attempts)} requests · auto limit ${esc(j.restart_cancel_attempt_limit || 3)}` : ` · cancel attempt ${esc(j.restart_cancel_attempts)}/${esc(j.restart_cancel_attempt_limit || 3)}`) : ""}</div>`
      : "";
    const statusObservationLine = j.status_observed_at
      && String(j.status_observed_version || "") === String(j.remote_version_after || "")
      ? `<div class="small faint" title="${esc(j.status_poll_error || "")}">Last verified ${j.status_observed_source === "operator" ? "by operator" : j.status_observed_source === "legacy" ? "from stored state" : "by Kaggle"} · ${esc(fmtTime(j.status_observed_at))}${j.status_uncertain ? " · refresh retry pending" : ""}</div>`
      : "";
    const exactVersionPinned = (pushAcknowledged || operatorPinned)
      && /^[1-9][0-9]*$/.test(String(j.remote_version_after || ""));
    const latestOnlyBlocked = (unresolved && !exactVersionPinned)
      || (externalRun && Boolean(j.external_run_superseded));
    const stopActionBlocked = unresolved || operatorPinned || externalRun || cancellationUnconfirmed;
    return `
      <tr>
        <td>${statusBadge(j.status)}${externalRun ? '<div class="small faint">External · Kaggle.com</div>' : ""}${operatorPinned ? '<div class="small faint">manual version attestation</div>' : ""}${restartStateLine}${statusObservationLine}${prog}</td>
        <td><div style="font-weight:600">${esc(j.title || j.kernel_slug)}</div><div class="kid mono small faint" title="${esc(j.kernel_id)}">${esc(j.kernel_id)}</div>${externalRun ? '<div class="small faint">Started outside KaggleFleet</div>' : ""}${versionLabel}</td>
        <td class="mono small">@${esc(j.username)}</td>
        <td class="small">${esc(j.accelerator === "None" ? "CPU" : j.accelerator.replace("NvidiaTesla", ""))}</td>
        <td class="num small">${esc(fmtTime(j.started_at || j.created_at))}</td>
        <td class="num small">${live || j.completed_at ? esc(fmtDuration(j.started_at, live ? null : j.completed_at)) : "—"}</td>
        <td><div class="snippet" title="${esc(lastLine)}">${esc(lastLine)}</div></td>
        <td class="right">
          <span class="row-actions">
            ${kaggleKernelUrl(j.kernel_id)
              ? `<a class="btn btn-sm btn-ghost" href="${esc(kaggleKernelUrl(j.kernel_id))}" target="_blank" rel="noopener noreferrer" title="Open ${esc(j.kernel_id)} on Kaggle">Kaggle ↗</a>`
              : `<button class="btn btn-sm btn-ghost" disabled title="Kaggle notebook URL is unavailable because kernel_id is invalid">Kaggle</button>`}
            <button class="btn btn-sm" data-job="logs" data-id="${esc(j.id)}" ${latestOnlyBlocked ? 'disabled title="This run has no safe version selector"' : ""}>${icon("terminal")}Logs</button>
            <button class="btn btn-sm btn-ghost" data-job="status" data-id="${esc(j.id)}" title="${latestOnlyBlocked ? "This run has no safe version selector" : exactVersionPinned ? `Check Kaggle version ${esc(j.remote_version_after)}` : "Check status on Kaggle"}" ${latestOnlyBlocked ? "disabled" : ""}>${icon("refresh")}</button>
            <button class="btn btn-sm btn-ghost" data-job="download" data-id="${esc(j.id)}" title="Download outputs${exactVersionPinned ? ` for version ${esc(j.remote_version_after)}` : ""}" ${done && !latestOnlyBlocked ? "" : "disabled"}>${icon("download")}</button>
            <button class="btn btn-sm btn-ghost" data-job="files" data-id="${esc(j.id)}" title="Browse downloaded outputs" ${j.output_dir ? "" : "disabled"}>${icon("folder")}</button>
            ${canReconcile ? `<button class="btn btn-sm btn-primary" data-job="reconcile" data-id="${esc(j.id)}">${pushAcknowledged ? "Verify status" : operatorPinned ? "Update verified status" : "Reconcile"}</button>` : ""}
            ${j.restart_available === true ? `<button class="btn btn-sm btn-primary" data-job="restart" data-id="${esc(j.id)}" title="${j.restart_state === "cancel_unconfirmed" ? "Re-check this exact version and retry cancellation. A replacement is queued only after Kaggle confirms cancellation." : "Cancel this exact queued version and submit the next version of the same notebook"}">${icon("refresh-cw")}${j.restart_state === "cancel_unconfirmed" ? "Retry cancel" : "Restart"}</button>` : ""}
            ${["SUBMITTED", "QUEUED", "RUNNING"].includes(j.status) && !stopActionBlocked ? `<button class="btn btn-sm btn-ghost btn-danger" data-job="stop" data-id="${esc(j.id)}" title="Stop this run (deletes the whole kernel on Kaggle)">${icon("stop")}</button>` : ""}
          </span>
        </td>
      </tr>`;
  }).join("");
}

function openReconcile(jobId) {
  const job = S.jobs.find((item) => item.id === jobId);
  if (!job || !job.reservation_id) {
    return toast("This job has no linked single-use confirmation; it cannot be reconciled here.", "error");
  }

  S.reconcileJobId = job.id;
  $("reconcile-form").reset();
  const pushAcknowledged = job.remote_version_source === "push_ack" && Boolean(job.remote_version_after);
  const operatorPinned = job.remote_version_source === "operator_attestation";
  const knownVersion = pushAcknowledged || operatorPinned;
  const versionInput = $("reconcile-version");
  versionInput.value = knownVersion ? (job.remote_version_after || "") : "";
  versionInput.readOnly = knownVersion;
  $("reconcile-version-label").textContent = pushAcknowledged
    ? "Kaggle version ID (locked by push acknowledgement)"
    : "Exact Kaggle version ID";
  const previousQueuedObservation = String(job.restart_error || "").includes("still reports QUEUED");
  $("reconcile-status").value = job.status === "UNKNOWN"
    ? (previousQueuedObservation ? "QUEUED" : "RUNNING")
    : job.status;
  $("reconcile-note").value = "";
  $("reconcile-ack").checked = false;
  $("reconcile-callout").textContent = pushAcknowledged
    ? "This job already has a Kaggle push acknowledgement. The version ID is locked. Verify the current session status for this exact notebook/version in Kaggle; this operation records status only and never resubmits or cancels the run."
    : "This is a manual evidence record, not a Kaggle lookup. Open the exact kernel on Kaggle, inspect its version history, and enter the version ID and state shown for that exact version. Do not use a newer or unrelated version.";
  const cancellationStillUnconfirmed = ["cancel_requested", "cancel_unconfirmed"].includes(job.restart_state);
  $("reconcile-hint").textContent = pushAcknowledged
    ? `The push acknowledgement and consumed confirmation remain preserved. A terminal status (COMPLETE, ERROR or CANCELLED) releases this job's active accelerator-session reservation; SUBMITTED, QUEUED or RUNNING continues to reserve a session. Only record a status you verified for this exact version.${cancellationStillUnconfirmed ? " The earlier cancellation remains unconfirmed; this does not cancel the run or submit a replacement." : " No run is submitted by this action."}`
    : operatorPinned
      ? "This version is pinned by operator evidence. Kaggle CLI status, logs and output commands can target the exact numeric version. A terminal status releases this job's active accelerator-session slot. Kernel deletion stays disabled because Kaggle delete removes the whole kernel, not one version."
      : "For manually attached versions, automatic status refresh, logs, output download and kernel deletion stay disabled until the version can be queried safely.";

  const kernelUrl = kaggleKernelUrl(job.kernel_id) || "https://www.kaggle.com/code";
  $("reconcile-target").innerHTML = `
    <div><span class="muted small">Local job</span><strong>${esc(job.id)}</strong></div>
    <div><span class="muted small">Exact kernel target</span><strong class="mono">${esc(job.kernel_id)}</strong></div>
    <div>${pushAcknowledged ? `<span class="muted small">Push-acknowledged version</span><strong>${esc(job.remote_version_after)}</strong>` : ""}</div>
    <div><a href="${esc(kernelUrl)}" target="_blank" rel="noopener noreferrer">Open this Kaggle kernel</a></div>
  `;
  openModal("reconcile-modal");
}

async function submitReconciliation(ev) {
  ev.preventDefault();
  const job = S.jobs.find((item) => item.id === S.reconcileJobId);
  if (!job || !job.reservation_id) {
    return toast("The linked job or confirmation is no longer available.", "error");
  }
  const button = $("btn-reconcile-submit");
  button.disabled = true;
  try {
    const result = await api(
      `/api/confirmations/${encodeURIComponent(job.reservation_id)}/reconcile`,
      {
        method: "POST",
        body: {
          resolution: job.remote_version_source === "push_ack"
            ? "acknowledged_status" : "submitted",
          acknowledgement: "I_VERIFIED_THIS_EXACT_KERNEL_VERSION_ON_KAGGLE",
          remote_version_id: $("reconcile-version").value.trim(),
          observed_status: $("reconcile-status").value,
          note: $("reconcile-note").value.trim(),
        },
      }
    );
    closeModal("reconcile-modal");
    S.reconcileJobId = null;
    toast(result.message || "Kaggle run reconciliation recorded.", "success");
    loadJobs();
  } catch (error) {
    toast(error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function jobAction(action, id, btn) {
  if (action === "reconcile") return openReconcile(id);
  if (action === "logs") return openLogs(id);
  if (action === "files") return openFiles(id);
  if (action === "download") return openRemoteOutputs(id);
  if (action === "restart") {
    const restartJob = S.jobs.find((j) => j.id === id);
    if (!restartJob || restartJob.restart_available !== true) return;
    const retryingUnconfirmed = restartJob.restart_state === "cancel_unconfirmed";
    const confirmed = window.confirm(retryingUnconfirmed
      ? `Retry cancellation for ${restartJob.username}/${restartJob.kernel_slug}?\n\n` +
        `KaggleFleet will first re-check that the latest version is still version ` +
        `${restartJob.remote_version_after} and still QUEUED. It will then send one more ` +
        `cancellation request for that exact version. No replacement is submitted unless ` +
        `Kaggle explicitly acknowledges cancellation. This does not delete the notebook.`
      : `Restart ${restartJob.username}/${restartJob.kernel_slug}?\n\n` +
        `Kaggle will be asked to cancel only queued version ${restartJob.remote_version_after}. ` +
        `After Kaggle confirms cancellation, KaggleFleet will submit the next version using ` +
        `the same account and notebook. The existing Job record and history will be retained.`
    );
    if (!confirmed) return;
  }
  let stopJob = null;
  if (action === "stop") {
    stopJob = S.jobs.find((j) => j.id === id);
    if (!stopJob) return;
    const typed = prompt(
      `Stop ${stopJob.kernel_id}?\n\nKaggle has no cancel command, so this DELETES the kernel on Kaggle, ` +
      `including its earlier versions and their outputs. Output Kaggle still has is downloaded first.\n\n` +
      `Type the kernel slug (${stopJob.kernel_slug}) to confirm:`);
    if (typed === null) return;
    if (typed.trim() !== stopJob.kernel_slug) return toast("Slug did not match; the run was not stopped", "info");
  }
  if (btn) btn.disabled = true;
  try {
    if (action === "stop") {
      toast(`Stopping ${stopJob.kernel_slug}…`, "info");
      const d = await api(`/api/runs/${encodeURIComponent(id)}/stop`, { method: "POST", body: { confirm: true } });
      if (!d.stopped) toast(d.warnings[0] || "The run had already ended", "info");
      else {
        toast(`Stopped: ${d.kernel_deleted} deleted on Kaggle` + (d.saved_outputs && d.saved_outputs.output_dir ? ` (outputs saved to ${d.saved_outputs.output_dir})` : ""), "success");
        (d.warnings || []).forEach((w) => toast(w, "info"));
      }
    } else if (action === "restart") {
      const d = await api(`/api/runs/${encodeURIComponent(id)}/restart`, {
        method: "POST", body: { confirm: true },
      });
      toast(d.message || "Kaggle cancellation requested; waiting for confirmation.", "success");
    } else if (action === "status") {
      const d = await api(`/api/runs/${encodeURIComponent(id)}?refresh=true`);
      toast(`${d.job.kernel_slug}: ${d.job.status.toLowerCase()}`, "info");
    }
  } catch (e) {
    toast(e.message, "error");
  } finally {
    if (btn) btn.disabled = false;
    loadJobs();
  }
}

// Kaggle status is only fetched for jobs still in flight, and less often than
// the local list, to stay well clear of API rate limits.
async function refreshLiveStatuses({ reload = true } = {}) {
  const live = S.jobs.filter((j) =>
    ACTIVE_STATES.includes(j.status)
    && j.status !== "UNKNOWN"
    && !j.status_uncertain
    && j.remote_version_source !== "operator_attestation"
  ).slice(0, 6);

  await Promise.all(
    live.map((j) =>
      api(`/api/runs/${encodeURIComponent(j.id)}`).catch(() => null)
    )
  );

  if (live.length && reload) {
    loadJobs();
    loadAccounts();
  }
  return live.length;
}

function jobById(id) { return S.jobs.find((j) => j.id === id); }

async function openLogs(id) {
  S.logJobId = id;
  S.logText = "";
  const job = jobById(id);
  $("log-job").textContent = job ? job.kernel_id : id;
  $("log-content").textContent = "Fetching logs from Kaggle…";
  renderProgress(null);
  openModal("logs-modal");
  // External runs can use Kaggle's --follow stream too; the server guards
  // every stream against a newer lastRunTime before forwarding log chunks.
  $("log-follow").disabled = false;
  if (job && ACTIVE_STATES.includes(job.status)
      && $("log-follow").checked && window.EventSource) {
    startLogStream(id);
  } else {
    await refreshLogs();
  }
}

function setLogStatus(status) {
  $("log-status").outerHTML = statusBadge(status).replace("<span ", '<span id="log-status" ');
}

function showLogText(text) {
  const box = $("log-content");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.textContent = (text || "").trim() || "(Kaggle has not returned any log output yet)";
  if ($("log-follow").checked || atBottom) box.scrollTop = box.scrollHeight;
  $("log-time").textContent = "Updated " + new Date().toLocaleTimeString();
}

function renderProgress(p) {
  const show = p && (p.percent != null || (p.metrics && Object.keys(p.metrics).length));
  $("log-progress").classList.toggle("hidden", !show);
  if (!show) return;
  $("log-progress-label").textContent = progressLabel(p) || "Latest metrics";
  $("log-progress-pct").textContent = p.percent != null ? `${Math.round(p.percent)}%` : "";
  $("log-progress-bar").style.width = `${Math.min(100, p.percent || 0)}%`;
  $("log-metrics").innerHTML = Object.entries(p.metrics || {})
    .map(([k, v]) => `<span>${esc(k)}=${esc(fmtNum(v))}</span>`).join("");
}

// Live logs over Server-Sent Events. The server checks Kaggle every 15 s and
// sends only new text; the stream ends by itself when the run finishes.
function startLogStream(id) {
  stopLogStream();
  S.logText = "";                 // a new stream starts with the full log
  const src = new EventSource(`/api/runs/${encodeURIComponent(id)}/logs/stream`);
  S.logSource = src;
  $("log-time").textContent = "Live: connecting…";
  src.addEventListener("log", (ev) => {
    if (S.logJobId !== id) return;
    const d = JSON.parse(ev.data);
    S.logText = d.reset != null ? d.reset : S.logText + (d.append || "");
    showLogText(S.logText);
    $("log-time").textContent = "Live · updated " + new Date().toLocaleTimeString();
  });
  src.addEventListener("status", (ev) => { if (S.logJobId === id) setLogStatus(JSON.parse(ev.data).status); });
  src.addEventListener("progress", (ev) => { if (S.logJobId === id) renderProgress(JSON.parse(ev.data)); });
  src.addEventListener("end", (ev) => {
    const d = JSON.parse(ev.data);
    stopLogStream();
    if (S.logJobId === id) $("log-time").textContent = d.reason === "finished"
      ? `Run ${String(d.status).toLowerCase()} · ${new Date().toLocaleTimeString()}`
      : d.reason === "error" ? "Live view stopped: " + (d.error || "error")
      : "Live view timed out; press Refresh or reopen.";
    loadJobs();
  });
  // Don't let the browser reconnect in a loop (each connection queries Kaggle).
  src.onerror = () => {
    if (S.logSource !== src) return;
    stopLogStream();
    if (S.logJobId === id) { $("log-time").textContent = "Live view disconnected"; refreshLogs(); }
  };
}

function stopLogStream() {
  if (S.logSource) { S.logSource.close(); S.logSource = null; }
}

async function refreshLogs() {
  const id = S.logJobId;
  if (!id) return;
  try {
    const d = await api(`/api/runs/${encodeURIComponent(id)}/logs`);
    if (id !== S.logJobId) return;
    S.logText = d.text != null ? d.text : (d.logs || "");
    showLogText(S.logText);
    setLogStatus(d.status);
    renderProgress(d.progress);
  } catch (e) {
    $("log-content").textContent = "Could not load logs: " + e.message;
  }
}

function toggleLive() {
  const id = S.logJobId;
  if (!id) return;
  const job = jobById(id);
  if ($("log-follow").checked && job && ACTIVE_STATES.includes(job.status) && window.EventSource) {
    startLogStream(id);
  } else {
    stopLogStream();
    $("log-time").textContent = "Live view off";
  }
}

// ----------------------------------------------------- remote Kaggle outputs
function renderRemoteOutputsListing(listing, jobId) {
  if (S.remoteOutputsJobId !== jobId) return;
  S.remoteOutputsVersion = listing.remote_version;
  S.remoteOutputsDestination = listing.destination_directory || "";
  $("remote-outputs-version-input").value = listing.remote_version || "";
  $("remote-outputs-version-fallback").classList.add("hidden");
  $("remote-outputs-meta").textContent =
    `Kaggle version ${listing.remote_version} · ${listing.outputs.length} output file(s)`;
  const destinationInput = $("remote-outputs-destination");
  if (!destinationInput.value.trim()) {
    destinationInput.value = S.remoteOutputsDestination || "";
  }
  $("remote-outputs-location").textContent =
    `Save location: ${destinationInput.value || S.remoteOutputsDestination || "enter a destination directory"}`;
  if (!listing.outputs.length) {
    $("remote-outputs-list").innerHTML = `<p class="muted" style="padding:10px">${esc(listing.listing_error || "No output files were returned.")}</p>`;
    return;
  }
  $("remote-outputs-list").innerHTML = listing.outputs.map((item) => {
    const downloadable = Boolean(item.is_downloadable && !item.is_checkpoint);
    const label = item.is_checkpoint ? "Checkpoint — excluded" :
      item.is_zip ? "ZIP archive" : "Individual file";
    const size = Number.isFinite(item.size_bytes) ? fmtSize(item.size_bytes) : "size unknown";
    return `
      <label class="remote-output-item ${downloadable ? "" : "disabled"}"
        title="${downloadable ? "Select this file from the exact Kaggle version" : esc(label)}">
        <input type="checkbox" data-output-select="${downloadable ? esc(item.name) : ""}"
          ${downloadable ? "" : "disabled"}>
        ${icon("file")}
        <span class="fname">${esc(item.name)}</span>
        <span class="fsize">${esc(size)} · ${esc(label)}</span>
      </label>`;
  }).join("");
  if (listing.note) {
    $("remote-outputs-meta").textContent += ` · ${listing.note}`;
  }
  if (!listing.outputs.some((item) => item.is_downloadable && !item.is_checkpoint)) {
    $("remote-outputs-list").insertAdjacentHTML(
      "afterbegin",
      `<p class="muted" style="padding:10px">No downloadable regular output files were found.</p>`
    );
  }
}

async function openRemoteOutputs(id) {
  S.remoteOutputsJobId = id;
  S.remoteOutputsVersion = null;
  S.remoteOutputsDestination = null;
  const job = jobById(id);
  $("remote-outputs-job").textContent = job ? job.kernel_id : id;
  $("remote-outputs-meta").textContent = "Loading the exact Kaggle version…";
  $("remote-outputs-list").innerHTML = `<p class="muted" style="padding:10px">Loading output files…</p>`;
  $("remote-outputs-location").textContent = "";
  $("remote-outputs-destination").value = "";
  $("remote-outputs-version-input").value = job?.remote_version_after || job?.output_version_selected || "";
  $("remote-outputs-version-fallback").classList.add("hidden");
  $("remote-download-progress").classList.add("hidden");
  S.remoteDownloadTaskId = null;
  openModal("remote-outputs-modal");
  try {
    const listing = await api(`/api/runs/${encodeURIComponent(id)}/outputs`);
    renderRemoteOutputsListing(listing, id);
  } catch (error) {
    if (S.remoteOutputsJobId !== id) return;
    $("remote-outputs-meta").textContent = error.message;
    $("remote-outputs-list").innerHTML = `<p class="muted" style="padding:10px">${esc(error.message)}</p>`;
    if (/exact Kaggle version is not recorded/i.test(error.message)) {
      $("remote-outputs-version-fallback").classList.remove("hidden");
      $("remote-outputs-location").textContent =
        "This older run has no recorded push version. Open the run on Kaggle and enter its exact version number; KaggleFleet will not guess the latest version.";
    }
  }
}

async function loadRemoteOutputsVersion(button) {
  const id = S.remoteOutputsJobId;
  const version = $("remote-outputs-version-input").value.trim();
  if (!id) return;
  if (!/^[1-9][0-9]*$/.test(version)) {
    return toast("Enter a positive exact Kaggle version number.", "error");
  }
  if (button) button.disabled = true;
  try {
    const listing = await api(
      `/api/runs/${encodeURIComponent(id)}/outputs?version=${encodeURIComponent(version)}`
    );
    renderRemoteOutputsListing(listing, id);
  } catch (error) {
    $("remote-outputs-meta").textContent = error.message;
    $("remote-outputs-list").innerHTML = `<p class="muted" style="padding:10px">${esc(error.message)}</p>`;
  } finally {
    if (button) button.disabled = false;
  }
}

function renderRemoteDownloadProgress(task) {
  const box = $("remote-download-progress");
  box.classList.remove("hidden");
  const total = Number(task.total_bytes);
  const done = Number(task.downloaded_bytes || 0);
  const percent = Number.isFinite(Number(task.percent))
    ? Math.max(0, Math.min(100, Number(task.percent))) : null;
  const terminal = ["complete", "partial", "failed"].includes(task.status);
  $("remote-download-status").textContent = terminal
    ? (task.status === "complete" ? "Download complete" : task.status === "partial" ? "Download partially complete" : "Download failed")
    : `${task.current_file || "Preparing files"} · ${task.file_index || 0}/${task.files_total || 0}`;
  $("remote-download-percent").textContent = percent === null ? "Progress unavailable" : `${percent.toFixed(1)}%`;
  $("remote-download-meter").style.width = `${percent === null ? 0 : percent}%`;
  const byteText = total > 0 ? `${fmtSize(done)} / ${fmtSize(total)}` : `${fmtSize(done)} downloaded`;
  $("remote-download-detail").textContent = `${byteText}${task.error ? ` · ${task.error}` : ""}`;
  if (task.result) {
    const result = task.result;
    const failed = result.failed_files || [];
    const downloaded = result.downloaded_files || [];
    $("remote-outputs-location").textContent = `${downloaded.length} file(s) downloaded to ${result.destination_directory || "the selected folder"}${failed.length ? `. Failed: ${failed.map((item) => `${item.name}: ${item.error || item.status}`).join("; ")}` : ""}`;
  }
}

async function pollRemoteDownloadTask(taskId) {
  try {
    const response = await api(`/api/downloads/${encodeURIComponent(taskId)}`);
    const task = response.task;
    if (S.remoteDownloadTaskId !== taskId) return;
    renderRemoteDownloadProgress(task);
    if (["complete", "partial", "failed"].includes(task.status)) {
      const ok = task.status === "complete";
      toast(ok ? "Output download complete" : "Output download finished with errors", ok ? "success" : "info");
      return;
    }
    window.setTimeout(() => pollRemoteDownloadTask(taskId), 500);
  } catch (error) {
    if (S.remoteDownloadTaskId === taskId) {
      $("remote-download-status").textContent = "Could not read download progress";
      $("remote-download-detail").textContent = error.message;
    }
  }
}

async function downloadRemoteZips(button) {
  const id = S.remoteOutputsJobId;
  const version = S.remoteOutputsVersion;
  const destination = $("remote-outputs-destination").value.trim();
  const names = Array.from(
    document.querySelectorAll("#remote-outputs-list input[data-output-select]:checked")
  ).map((input) => input.dataset.outputSelect).filter(Boolean);

  if (!id || !version) return;
  if (!names.length) return toast("Select at least one output file.", "error");
  if (!destination) return toast("Enter a destination folder under KaggleFleet outputs.", "error");

  if (button) button.disabled = true;
  $("remote-download-progress").classList.remove("hidden");
  $("remote-download-status").textContent = "Starting download…";
  $("remote-download-percent").textContent = "—";
  $("remote-download-meter").style.width = "0%";
  $("remote-download-detail").textContent = "The server will download the selected files in the background.";
  try {
    const response = await api(`/api/runs/${encodeURIComponent(id)}/download`, {
      method: "POST",
      body: { files: names, destination, version },
    });
    const task = response.task;
    S.remoteDownloadTaskId = task.id;
    renderRemoteDownloadProgress(task);
    pollRemoteDownloadTask(task.id);
  } catch (error) {
    $("remote-download-status").textContent = "Could not start download";
    $("remote-download-detail").textContent = error.message;
    toast(error.message, "error");
  } finally {
    if (button) button.disabled = false;
  }
}

async function downloadRemoteZip(name, button) {
  const id = S.remoteOutputsJobId;
  const version = S.remoteOutputsVersion;
  if (!id || !version || !name) return;
  if (button) button.disabled = true;
  try {
    const result = await api(`/api/runs/${encodeURIComponent(id)}/download-zip`, {
      method: "POST",
      body: { zip: name, version },
    });
    const record = result.record || {};
    const localPath = record.local_file_path || name;
    toast(`Downloaded ${name} to ${localPath}`, "success");
    $("remote-outputs-location").textContent = `Saved: ${localPath}`;
  } catch (error) {
    toast(error.message, "error");
  } finally {
    if (button) button.disabled = false;
  }
}

// ------------------------------------------------------------ artifact browser
async function openFiles(id) {
  S.filesJobId = id;
  const job = jobById(id);
  $("files-job").textContent = job ? job.kernel_id : id;
  $("files-list").innerHTML = `<p class="muted" style="padding:10px">Loading…</p>`;
  $("files-preview").innerHTML = `<p class="muted">Pick a file to preview it.</p>`;
  $("files-dir").textContent = "";
  $("files-report").href = `/api/runs/${encodeURIComponent(id)}/report?format=html`;
  openModal("files-modal");
  try {
    const d = await api(`/api/runs/${encodeURIComponent(id)}/files`);
    if (S.filesJobId !== id) return;
    $("files-dir").textContent = d.output_dir || "";
    if (!d.files.length) {
      $("files-list").innerHTML = `<p class="muted" style="padding:10px">${d.output_dir ? "The output folder is empty." : "No outputs downloaded yet."}</p>`;
      return;
    }
    $("files-list").innerHTML = d.files.map((f) => `
      <button type="button" data-file="${esc(f.path)}">
        ${icon(f.kind === "image" ? "report" : "file")}
        <span class="fname">${esc(f.path)}</span><span class="fsize">${esc(fmtSize(f.size))}</span>
      </button>`).join("") + (d.truncated ? `<p class="muted small" style="padding:8px">List truncated.</p>` : "");
    const first = d.files.find((f) => /(^|\/)metrics\.json$/i.test(f.path)) || d.files.find((f) => f.kind === "image");
    if (first) previewFile(first.path);
  } catch (e) {
    $("files-list").innerHTML = `<p class="muted" style="padding:10px">${esc(e.message)}</p>`;
  }
}

async function previewFile(path) {
  const id = S.filesJobId;
  if (!id) return;
  document.querySelectorAll("#files-list button").forEach((b) => b.classList.toggle("selected", b.dataset.file === path));
  const box = $("files-preview");
  box.innerHTML = `<p class="muted">Loading…</p>`;
  try {
    const d = await api(`/api/runs/${encodeURIComponent(id)}/files?path=${encodeURIComponent(path)}`);
    if (S.filesJobId !== id) return;
    const head = `<div class="mono small faint" style="margin-bottom:8px">${esc(path)} · ${esc(fmtSize(d.size))}</div>`;
    if (d.kind === "image" && d.data_uri && d.data_uri.startsWith("data:image/")) {
      box.innerHTML = head;
      const img = document.createElement("img");      // set via property, never parsed as HTML
      img.alt = path;
      img.src = d.data_uri;
      box.appendChild(img);
    } else if (d.kind === "table") {
      const cols = d.columns || [];
      box.innerHTML = head + `<div class="table-wrap"><table class="table"><thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${
        (d.rows || []).map((r) => `<tr>${r.map((c) => `<td class="mono small">${esc(c)}</td>`).join("")}</tr>`).join("")
      }</tbody></table></div>` + (d.truncated ? `<p class="muted small">Showing the first rows only.</p>` : "");
    } else if (d.kind === "text") {
      box.innerHTML = head + `<pre class="logbox"></pre>` + (d.truncated ? `<p class="muted small">Showing the first 64 KB.</p>` : "");
      box.querySelector("pre").textContent = d.text;
    } else {
      box.innerHTML = head + `<p class="muted">${esc(d.note || "No preview for this file type.")}</p>`;
    }
  } catch (e) {
    box.innerHTML = `<p class="muted">${esc(e.message)}</p>`;
  }
}

// -------------------------------------------------------------------- queue
const QUEUE_BADGE = { PENDING: "violet", DISPATCHING: "info live", DISPATCHED: "ok", FAILED: "bad", SKIPPED: "warn", CANCELLED: "" };

async function loadQueue() {
  try {
    const all = $("queue-all").checked;
    const [q, pl, wd] = await Promise.all([
      api("/api/queue" + (all ? "?all=true" : "")),
      api("/api/pipelines"),
      api("/api/watchdog").catch(() => null),
    ]);
    S.queue = q.items || [];
    S.pipelines = pl.pipelines || [];
    renderWorkerCard(q.worker, q.counts || {});
    renderWatchdogCard(wd);
    renderQueue();
    renderPipelines();
  } catch (e) {
    toast("Could not load the queue: " + e.message, "error");
  }
}

function renderWorkerCard(w, counts) {
  const pending = counts.PENDING || 0;
  const count = $("queue-count");
  count.textContent = pending;
  count.classList.toggle("hidden", !pending);
  const running = w && w.running;
  $("worker-card").className = "card card-pad ops-card";
  $("worker-card").innerHTML = `
    <h3>${icon("activity")}Worker <span class="badge ${running ? (w.stale ? "warn" : "ok") : "bad"}">${running ? (w.stale ? "stale" : "running") : "stopped"}</span></h3>
    <p>${running
      ? `Polls runs, downloads outputs and pushes queued runs every ${esc(w.interval)} s.`
      : "Queued runs will not start until a worker runs: start <code>kfleet worker</code> or <code>kfleet serve</code>."}</p>
    <dl class="meta">
      ${running ? `<dt>Process</dt><dd>${esc(w.owner)} · pid ${esc(w.pid)}</dd>` : ""}
      <dt>Last heartbeat</dt><dd>${w && w.heartbeat_age_seconds != null ? esc(w.heartbeat_age_seconds) + " s ago" : "—"}</dd>
      <dt>Queue</dt><dd>${Object.entries(counts).map(([k, v]) => `${v} ${k.toLowerCase()}`).join(", ") || "empty"}</dd>
    </dl>`;
}

function renderWatchdogCard(wd) {
  const el = $("watchdog-card");
  el.className = "card card-pad ops-card";
  if (!wd) { el.innerHTML = `<h3>${icon("check")}Watchdog</h3><p>Unavailable.</p>`; return; }
  const s = wd.settings;
  const bad = wd.accounts.filter((a) => a.status === "invalid");
  const next = wd.digest.next_digest_at ? fmtTime(wd.digest.next_digest_at) : "off";
  el.innerHTML = `
    <h3>${icon("check")}Watchdog ${bad.length ? `<span class="badge bad">${bad.length} sign-in invalid</span>` : `<span class="badge ok">sign-ins ok</span>`}</h3>
    <p>${wd.notifications_configured ? "Alerts go to your notification channels." : "No notification channel is configured, so alerts go nowhere (see <code>kfleet notify</code>)."}</p>
    <dl class="meta">
      <dt>Sign-in checks</dt><dd>${s.auth_check_hours ? `every ${esc(s.auth_check_hours)} h` : "off"}</dd>
      <dt>Quota digest</dt><dd>${s.digest_hours_before_reset ? `${esc(s.digest_hours_before_reset)} h before reset · next ${esc(next)}` : "off"}</dd>
      ${bad.length ? `<dt>Invalid</dt><dd>${bad.map((a) => "@" + esc(a.username)).join(", ")}</dd>` : ""}
    </dl>
    <div class="actions" style="margin-top:10px"><button class="btn btn-sm" data-action="watchdog-check" title="One read-only Kaggle call per account">${icon("check")}Check sign-ins now</button></div>`;
}

function renderQueue() {
  const body = $("queue-body");
  if (!S.queue.length) {
    body.innerHTML = `<tr><td colspan="7" style="text-align:center;padding:32px" class="muted">Nothing queued. Add runs with <code>kfleet queue add</code>, <code>kfleet run sweep</code> or <code>kfleet pipeline run</code>.</td></tr>`;
    return;
  }
  const accName = (a) => {
    if (!a) return "active";
    if (a === "auto" || a === AUTO_ACCOUNT) return "auto";
    const acc = S.accounts.find((x) => x.id === a || x.username === a);
    return acc ? "@" + acc.username : a;
  };
  body.innerHTML = S.queue.map((it) => {
    const pending = it.state === "PENDING";
    const nb = it.long_run_guard ? "Long-Run limit guard" : (it.notebook || "").split(/[\\/]/).pop();
    const chain = it.long_run_guard
      ? ` <span class="badge">final manifest check · no Kaggle run</span>`
      : (it.max_chains > 1 ? ` <span class="badge">chunk ${it.chain_index}/${it.max_chains}</span>` : "");
    const group = it.stage ? `<div class="small faint">stage ${esc(it.stage)}</div>` : it.group ? `<div class="small faint mono">${esc(it.group)}</div>` : "";
    const job = it.job_id ? `${statusBadge(it.job_status)} <span class="small">@${esc(it.job_username || "")}</span>` : "—";
    return `
      <tr>
        <td><span class="badge ${QUEUE_BADGE[it.state] || ""}">${esc(it.state.toLowerCase())}</span></td>
        <td><div style="font-weight:600">${esc(nb)}${chain}</div>${group}<div class="mono small faint">${esc(it.id)}</div></td>
        <td class="mono small">${esc(accName(it.account || (it.options && it.options.account_id)))}</td>
        <td>${pending && !it.long_run_guard ? `<span class="prio">
              <button class="btn btn-sm btn-ghost" data-q="up" data-id="${esc(it.id)}" title="Raise priority">${icon("up")}</button>
              <span class="prio-val">${esc(it.priority)}</span>
              <button class="btn btn-sm btn-ghost" data-q="down" data-id="${esc(it.id)}" title="Lower priority">${icon("down")}</button>
            </span>` : `<span class="prio-val">${esc(it.priority)}</span>`}</td>
        <td><div class="snippet small" title="${esc(it.last_error || "")}">${esc(it.last_error || (it.depends_on || []).join(", ") || "—")}</div></td>
        <td>${job}</td>
        <td class="right">${pending && !it.long_run_guard ? `<button class="btn btn-sm btn-ghost btn-danger" data-q="cancel" data-id="${esc(it.id)}">${icon("x")}Cancel</button>` : ""}</td>
      </tr>`;
  }).join("");
}

async function queueAction(action, id, btn) {
  const item = S.queue.find((i) => i.id === id);
  if (!item) return;
  if (btn) btn.disabled = true;
  try {
    if (action === "cancel") {
      if (!confirm(`Cancel queue item ${id}? It has not been pushed, so no quota is used.`)) return;
      await api(`/api/queue/${encodeURIComponent(id)}`, { method: "DELETE" });
      toast("Cancelled " + id, "info");
    } else {
      const priority = item.priority + (action === "up" ? 1 : -1);
      await api(`/api/queue/${encodeURIComponent(id)}/priority`, { method: "POST", body: { priority } });
    }
  } catch (e) {
    toast(e.message, "error");
  } finally {
    if (btn) btn.disabled = false;
    loadQueue();
  }
}

async function renderPipelines() {
  const el = $("pipelines-list");
  if (!S.pipelines.length) {
    el.innerHTML = `<div class="card empty"><h3>No pipelines yet</h3><p>Start one with <code>kfleet pipeline run fleet.json</code>.</p></div>`;
    return;
  }
  const badge = { RUNNING: "info live", COMPLETE: "ok", FAILED: "bad" };
  el.innerHTML = S.pipelines.slice().reverse().map((p) => `
    <div class="card card-pad" id="pl-${esc(p.id)}">
      <div class="pl-head">
        <h3>${esc(p.name)}</h3><span class="badge ${badge[p.state] || ""}">${esc((p.state || "").toLowerCase())}</span>
        <span class="mono small faint">${esc(p.id)}</span>
        <span class="small faint">started ${esc(fmtTime(p.created_at))}</span>
        <span style="margin-left:auto"></span>
        <button class="btn btn-sm" data-pl="${esc(p.id)}">${S.openPipelines.has(p.id) ? "Hide stages" : "Stages"}</button>
      </div>
      <div class="pl-stages" data-stages="${esc(p.id)}"></div>
    </div>`).join("");
  for (const id of S.openPipelines) loadPipelineStages(id);
}

async function loadPipelineStages(id) {
  const box = document.querySelector(`[data-stages="${CSS.escape(id)}"]`);
  if (!box) return;
  try {
    const d = await api(`/api/pipelines/${encodeURIComponent(id)}`);
    const cls = { done: "ok", failed: "bad", waiting: "violet" };
    box.innerHTML = (d.pipeline.stages_detail || []).map((r) => `
      <span class="pl-stage" title="${esc(r.reason || "")}">
        <span class="badge ${cls[r.outcome] || ""}">${esc(r.outcome)}</span>
        <strong>${esc(r.stage)}</strong>
        ${r.job_status ? `<span class="small faint">${esc(r.job_status.toLowerCase())}${r.username ? " · @" + esc(r.username) : ""}</span>` : ""}
      </span>`).join("") || `<span class="muted small">No stages.</span>`;
  } catch (e) {
    box.innerHTML = `<span class="muted small">${esc(e.message)}</span>`;
  }
}

function togglePipeline(id) {
  if (S.openPipelines.has(id)) S.openPipelines.delete(id); else S.openPipelines.add(id);
  renderPipelines();
}

async function watchdogCheck(btn) {
  if (btn) { btn.disabled = true; btn.textContent = "Checking…"; }
  try {
    const d = await api("/api/watchdog/check", { method: "POST" });
    const bad = d.results.filter((r) => r.result === "invalid");
    const unknown = d.results.filter((r) => r.result === "unknown");
    toast(bad.length ? `Sign-in invalid: ${bad.map((r) => "@" + r.username).join(", ")}`
      : unknown.length ? `Could not reach Kaggle for ${unknown.length} account(s)` : "All sign-ins work",
      bad.length ? "error" : unknown.length ? "info" : "success");
  } catch (e) {
    toast(e.message, "error");
  } finally {
    loadQueue();
    loadAccounts();
  }
}

// --------------------------------------------------------------------- init
function refreshAll() {
  loadStatus();
  loadAccounts();
  loadNotebooks();
  loadJobs({ refreshStatuses: S.tab === "jobs" });
}

document.addEventListener("click", (ev) => {
  const t = ev.target.closest("button, [data-close], .modal-bg");
  if (!t) return;
  if (t.classList.contains("modal-bg")) {
    if (ev.target === t) closeModal(t.id);       // click on backdrop only
    return;
  }
  if (t.dataset.tab) return switchTab(t.dataset.tab);
  if (t.dataset.open) {
    if (t.dataset.open === "pipeline-modal" && !$("pl-def").value.trim()) $("pl-def").value = JSON.stringify(PIPELINE_EXAMPLE, null, 2);
    return openModal(t.dataset.open);
  }
  if (t.hasAttribute("data-close")) return closeModal(t.closest(".modal-bg").id);
  if (t.dataset.acc) return accountAction(t.dataset.acc, t.dataset.id, t);
  if (t.dataset.job) return jobAction(t.dataset.job, t.dataset.id, t);
  if (t.dataset.outputZip) return downloadRemoteZip(t.dataset.outputZip, t);
  if (t.dataset.q) return queueAction(t.dataset.q, t.dataset.id, t);
  if (t.dataset.pl) return togglePipeline(t.dataset.pl);
  if (t.dataset.file) return previewFile(t.dataset.file);
  if (t.dataset.mode) return setLaunchMode(t.dataset.mode);
  if (t.dataset.channelRm) return removeChannel(t.dataset.channelRm);
  if (t.dataset.nb) return selectNotebook(t.dataset.nb);
  if (t.dataset.auth) return setManualAuth(t.dataset.auth);
  switch (t.dataset.action) {
    case "remote-outputs-load-version": return loadRemoteOutputsVersion(t);
    case "remote-outputs-download-selected": return downloadRemoteZips(t);
    case "import": return importCredentials();
    case "rescan": return loadNotebooks();
    case "set-notebooks-dir": return setNotebooksDirectory();
    case "reload-jobs": return loadJobs({ refreshStatuses: true });
    case "reload-queue": return loadQueue();
    case "watchdog-check": return watchdogCheck(t).then(() => S.tab === "settings" && loadSettings());
    case "clear-queue": return clearQueue();
    case "save-events": return notifyPost("events", { events: [...document.querySelectorAll("#notify-events input:checked")].map((i) => i.value) }, "Events saved");
    case "notify-test": return notifyTest(t);
    case "digest-preview": return digest(false, t);
    case "digest-send": return digest(true, t);
    case "dataset-status": return datasetStatus();
    case "open-usage": return openUsage();
    case "confirm-run": return confirmRun();
    case "inspect-confirmation": return inspectPendingConfirmation();
  }
});

document.addEventListener("keydown", (ev) => {
  if (ev.key !== "Escape") return;
  document.querySelectorAll(".modal-bg:not(.hidden)").forEach((m) => closeModal(m.id));
});

document.addEventListener("DOMContentLoaded", () => {
  $("btn-refresh").addEventListener("click", refreshAll);
  $("btn-login-start").addEventListener("click", startLogin);
  $("btn-login-link").addEventListener("click", startLinkLogin);
  $("btn-login-copy").addEventListener("click", copyLoginUrl);
  $("btn-login-finish").addEventListener("click", finishLinkLogin);
  $("login-code").addEventListener("keydown", (e) => { if (e.key === "Enter") finishLinkLogin(); });
  $("btn-log-refresh").addEventListener("click", () => (S.logSource ? startLogStream(S.logJobId) : refreshLogs()));
  $("manual-form").addEventListener("submit", submitManual);
  $("launch-form").addEventListener("submit", submitLaunch);
  $("reconcile-form").addEventListener("submit", submitReconciliation);
  $("f-notebook").addEventListener("change", (e) => selectNotebook(e.target.value));
  $("f-title").addEventListener("input", updateKernelSlugFromTitle);
  $("f-account").addEventListener("change", updateAccountHint);
  $("f-accel").addEventListener("change", (e) =>
    $("p100-note").classList.toggle("hidden", e.target.value !== "NvidiaTeslaP100"));
  $("jobs-filter").addEventListener("change", () => loadJobs({ refreshStatuses: true }));
  $("jobs-status-filter").addEventListener("change", () => loadJobs({ refreshStatuses: true }));
  $("nb-search").addEventListener("input", renderNotebooks);
  $("queue-all").addEventListener("change", loadQueue);
  $("edit-form").addEventListener("submit", submitEdit);
  $("watchdog-form").addEventListener("submit", saveWatchdog);
  $("dataset-form").addEventListener("submit", syncDataset);
  $("btn-pl-validate").addEventListener("click", validatePipeline);
  $("btn-pl-run").addEventListener("click", runPipeline);
  $("notify-telegram-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (await notifyPost("telegram", { bot_token: $("n-tg-token").value.trim(), chat_id: $("n-tg-chat").value.trim() }, "Telegram saved")) {
      $("n-tg-token").value = "";
    }
  });
  $("notify-webhook-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (await notifyPost("webhook", { url: $("n-webhook").value.trim() }, "Webhook saved")) $("n-webhook").value = "";
  });
  $("notify-command-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (await notifyPost("command", { run: $("n-command").value.trim() }, "Command saved")) $("n-command").value = "";
  });
  $("log-follow").addEventListener("change", toggleLive);

  refreshAll();
  const fromHash = location.hash.slice(1);
  if (["accounts", "launch", "jobs", "queue", "settings"].includes(fromHash)) switchTab(fromHash);

  S.timers.jobs = setInterval(() => {
    if ($("jobs-auto").checked && !document.hidden) loadJobs();
  }, 10000);
  S.timers.queue = setInterval(() => {
    if (S.tab === "queue" && !document.hidden) loadQueue();
  }, 15000);
  S.timers.live = setInterval(() => {
    if ($("jobs-auto").checked && !document.hidden) refreshLiveStatuses();
  }, 30000);
});
