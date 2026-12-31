"use strict";

const byId = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const nav = all("[data-page]");
const sourceSearchHint = "To use Source search, choose a retrieval method in Answer settings or turn on Search the web.";
let token;
let capabilities = {};
let pending = false;
let ready = false;
let inventory;
let modelPoll;
let catalogRefresh;
let semanticPoll;
let semanticRequested = false;
let retrievalChosen = false;
let activePage = "chat";
let chatTopic = "";
let profile = null;
let trainingPoll;
let trainingBusy = false;
let trainingOwner;
let hubSelection;

function applyTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  byId("theme-toggle").setAttribute("aria-checked", String(dark));
}

let savedTheme;
try {
  savedTheme = localStorage.getItem("lawyer-ai-theme");
} catch {
  // The toggle still works when browser storage is unavailable.
}
applyTheme(savedTheme === "dark" || (!savedTheme && matchMedia("(prefers-color-scheme: dark)").matches));
byId("theme-toggle").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme !== "dark";
  applyTheme(dark);
  try {
    localStorage.setItem("lawyer-ai-theme", dark ? "dark" : "light");
  } catch {
    // The current tab retains the selected theme.
  }
});

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function setStatus(message) {
  for (const id of ["workspace-status", "document-status"]) {
    const status = byId(id);
    status.textContent = message;
    status.hidden = !message;
  }
}

async function api(path, options = {}) {
  const workspace = token;
  const headers = new Headers(options.headers);
  if (workspace) headers.set("X-Workspace", workspace);
  const response = await fetch(path, { ...options, headers, cache: "no-store" });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    if (response.status === 401 && token === workspace && path !== "/api/login") {
      ready = false;
      byId("connection").textContent = "Session expired";
    }
    if (typeof payload.detail === "string") throw Error(payload.detail);
    throw Error(response.status === 422 ? "Check your settings and try again." : "The local workspace could not complete the request.");
  }
  return response.json();
}

function updateActions() {
  for (const selector of ["#composer .primary", "#new-chat", "#attach", "#browse-files"]) {
    document.querySelector(selector).disabled = !ready || pending;
  }
}

async function run(task) {
  if (!ready || pending) return;
  pending = true;
  updateActions();
  try {
    await task();
  } catch (error) {
    setStatus(error.message);
  } finally {
    pending = false;
    updateActions();
  }
}

function updateHeader() {
  const chatting = activePage === "chat";
  const label = chatting ? chatTopic || "New research" :
    nav.find((tab) => tab.dataset.page === activePage).textContent.trim();
  byId("header-section").textContent = chatting ? "Research" : "Workspace";
  const title = byId("breadcrumb");
  title.textContent = label;
  title.title = label;
}

function setChatTopic(query) {
  const text = query.trim().replace(/\s+/g, " ");
  const followUp = /^(and |what about (that|it|this)\b|why\??$|(?:can you )?(explain|expand on|elaborate on) (it|that|this)\b)/i;
  if (!chatTopic || !followUp.test(text)) {
    const words = text.replace(/[?.!]+$/, "").split(" ");
    chatTopic = words.slice(0, 12).join(" ") + (words.length > 12 ? "…" : "");
    if (activePage === "chat") updateHeader();
  }
}

function showPage(page) {
  activePage = page;
  for (const tab of nav) {
    const active = tab.dataset.page === page;
    tab.classList.toggle("active", active);
    if (active) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
    byId(tab.dataset.page).hidden = !active;
  }
  updateHeader();
}

function showCollection(id) {
  for (const button of all("[data-collection]")) {
    const active = button.dataset.collection === id;
    button.setAttribute("aria-pressed", String(active));
    byId(button.dataset.collection).hidden = !active;
  }
}

function showDetail(title, ...contents) {
  byId("detail-title").textContent = title;
  byId("detail-body").replaceChildren(...contents);
  if (!byId("detail").open) byId("detail").showModal();
}

function button(text, onClick, style = "secondary") {
  const node = element("button", text, style);
  node.type = "button";
  node.addEventListener("click", onClick);
  return node;
}

function objectRow(title, summary) {
  const row = element("div", "", "object");
  const description = element("div");
  description.append(element("strong", title), element("small", summary));
  row.append(description);
  return row;
}

function sourceLink(url, label = "Open original source") {
  try {
    const target = new URL(url);
    if (!["https:", "http:"].includes(target.protocol)) return null;
    const link = element("a", label, "secondary");
    link.href = target.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  } catch {
    return null;
  }
}

function renderLibrary(records) {
  const library = byId("library");
  if (!records.length) {
    library.replaceChildren(element("p", "No legal corpus is indexed. You can search your uploads now. Index a corpus with ingest.py to enable library search.", "info"));
    return;
  }
  library.replaceChildren(...records.map((record) => {
    const row = objectRow(record.title, `${record.count} indexed passages · ${record.status.replaceAll("_", " ")}`);
    if (record.demo) row.append(element("span", "Demo source", "tag caution"));
    const original = sourceLink(record.source_url);
    if (original) row.append(original);
    return row;
  }));
}

function renderUploads(records) {
  const uploads = byId("uploads");
  const attachment = byId("attached-name");
  attachment.textContent = records.length ? `${records.length} indexed file${records.length === 1 ? "" : "s"}` : "";
  if (!records.length) {
    uploads.replaceChildren(element("p", "No documents indexed in this session.", "empty"));
    return;
  }
  uploads.replaceChildren(...records.map((record) => {
    const size = `${Math.max(1, Math.ceil(record.size / 1024))} KiB`;
    const ocr = record.ocr_pages.length ? ` · OCR pages ${record.ocr_pages.join(", ")}` : "";
    return objectRow(record.name, `${size} · ${record.chunks} indexed passages · ${record.chunk_words} words, ${record.chunk_overlap} overlap${ocr}`);
  }));
}

async function renderAudit() {
  const panel = byId("training-audit");
  if (!ready) return;
  try {
    const report = await api("/api/training/audit");
    if (!report.available) {
      panel.replaceChildren(element("p", "No dataset audit is available.", "info"));
      return;
    }
    const show = (value) => Number(value).toLocaleString();
    const row = objectRow(report.dataset, `${show(report.counts.rows)} rows · ${report.decision}`);
    row.append(element("span", `${show(report.approved_training_rows)} rows approved`, "tag caution"));
    panel.replaceChildren(row, element("p",
      `${show(report.counts.rows_with_official_source_url)} rows link to official source pages and contain ` +
      `${show(report.counts.distinct_official_url_responses)} distinct normalized responses. ` +
      `${show(report.counts.citation_required_without_official_url)} rows are marked citation-required without an official URL.`,
      "info",
    ));
  } catch (error) {
    panel.replaceChildren(element("p", error.message, "info"));
  }
}

function selectTrainingDataset(identifier) {
  byId("training-dataset").value = identifier;
  byId("training-dataset").focus();
}

function showDatasets(records, remote = false) {
  const list = byId("dataset-results");
  list.replaceChildren();
  byId("hub-import").hidden = true;
  if (!records.length) list.append(element("p", "No datasets match this search.", "info"));
  for (const dataset of records) {
    const note = [dataset.origin, dataset.license, dataset.rows && `${dataset.rows} rows`].filter(Boolean);
    const row = objectRow(dataset.title, note.join(" · "));
    const card = sourceLink(dataset.url, "Dataset card");
    if (card) row.append(card);
    if (dataset.status === "hold") {
      row.append(element("span", "Audit hold", "tag caution"));
    } else if (!remote) {
      row.append(button("Select dataset", () => selectTrainingDataset(dataset.id)));
    } else {
      row.append(button("Choose a file", () => trainingAction(async () => {
        const data = await trainingPost("/api/training/hub/files", { repo: dataset.id });
        if (!data.files.length) throw Error("This dataset has no eligible JSONL files up to 32 MiB.");
        hubSelection = { repo: dataset.id, revision: data.revision };
        byId("hub-dataset-name").textContent = [dataset.title, data.license].filter(Boolean).join(" · ");
        byId("hub-file").replaceChildren(...data.files.map(file => new Option(`${file.name} · ${size(file.bytes)}`, file.name)));
        byId("hub-reviewed").checked = false;
        byId("hub-import").hidden = false;
      })));
    }
    list.append(row);
  }
}

function showTrainingJobs(jobs) {
  const list = byId("training-jobs");
  list.replaceChildren();
  if (!jobs.length) list.append(element("p", "No training jobs yet.", "info"));
  const final = new Set(["completed", "failed", "cancelled", "interrupted"]);
  for (const job of jobs) {
    const progress = job.steps ? ` · ${job.step}/${job.steps} steps` : "";
    const row = objectRow(job.dataset.title, `${job.options.model} · ${job.phase}${progress}${job.device ? ` · ${job.device.toUpperCase()}` : ""}`);
    if (job.error) row.append(element("small", job.error));
    if (!final.has(job.phase)) {
      row.append(button("Cancel training", () => trainingAction(async () => {
        await trainingPost(`/api/training/jobs/${job.id}/cancel`, {});
      })));
    }
    if (job.metrics) {
      const metrics = job.metrics;
      row.append(element("small", `Held-out loss ${metrics.evaluation_loss_before} → ${metrics.evaluation_loss_after} · ${metrics.training_rows} train / ${metrics.evaluation_rows} evaluation rows${metrics.skipped_overlength ? ` · ${metrics.skipped_overlength} too long` : ""}`));
      if (metrics.verdict) {
        const { exam_before: was, exam_after: now } = metrics;
        row.append(element("small", `Reading exam ${was.reading} → ${now.reading} of ${now.reading_total} · Match with held-out answers ${Math.round(was.held_out * 100)}% → ${Math.round(now.held_out * 100)}%`));
        row.append(element("span", {
          better: "Better than the base model on this task",
          unchanged: "No clear change from the base model",
          guessing: "Reads clauses about as well as guessing. Do not rely on it",
          worse: "Reads clauses worse than the base model",
        }[metrics.verdict], metrics.verdict === "better" ? "tag" : "tag caution"));
      }
      row.append(button(["worse", "guessing"].includes(metrics.verdict) ? "Use anyway" : "Use in Chat", () => trainingAction(async () => {
        await refreshModels();
        const picker = byId("local-select");
        const identifier = `adapter-${job.id}`;
        if (![...picker.options].some(option => option.value === identifier)) throw Error("The adapter's base model is unavailable.");
        byId("mode").value = "local";
        picker.value = identifier;
        applySettings();
        showPage("chat");
      }), ["worse", "guessing"].includes(metrics.verdict) ? "secondary" : "primary"));
    }
    list.append(row);
  }
  return jobs.some(job => !final.has(job.phase));
}

function trainingPost(path, payload) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
}

async function trainingAction(task) {
  if (trainingBusy || !ready || !profile) return;
  trainingBusy = true;
  byId("training-status").textContent = "Working…";
  try {
    await task();
    byId("training-status").textContent = "";
  } catch (error) {
    byId("training-status").textContent = error.message;
  } finally {
    trainingBusy = false;
  }
}

async function refreshTraining(showLibrary = false) {
  clearTimeout(trainingPoll);
  const owner = profile;
  byId("training-sign-in").hidden = !!owner;
  byId("training-workspace").hidden = !owner;
  if (!owner || !ready) return;
  try {
    const data = await api("/api/training");
    if (profile !== owner) return;
    if (showLibrary || trainingOwner !== owner) showDatasets(data.datasets);
    trainingOwner = owner;
    const dataset = byId("training-dataset"), current = dataset.value;
    dataset.replaceChildren(...data.datasets.filter(item => item.status === "ready").map(item => new Option(item.title, item.id)));
    if ([...dataset.options].some(option => option.value === current)) dataset.value = current;
    const model = byId("training-model"), currentModel = model.value;
    model.replaceChildren(...data.models.map(item => {
      const option = new Option(item.label + (item.installed ? "" : " · download in Models"), item.id);
      option.disabled = !item.installed;
      return option;
    }));
    if ([...model.options].some(option => option.value === currentModel && !option.disabled)) model.value = currentModel;
    const active = showTrainingJobs(data.jobs);
    byId("training-runtime").textContent = data.runtime ?
      "Training uses a held-out split. Each run also sits a short reading exam before and after, because a lower loss can hide a model that reads clauses worse." :
      "Install the optional training dependencies to start a job.";
    byId("training-form").querySelector("button").disabled = !data.runtime || active || !model.value;
    if (active && !byId("training").hidden) trainingPoll = setTimeout(refreshTraining, 1500);
  } catch (error) {
    if (profile === owner) byId("training-status").textContent = error.message;
  }
}

byId("training-sign-in").addEventListener("click", () => {
  showPage("history");
  showHistory();
});
byId("dataset-search").addEventListener("submit", event => {
  event.preventDefault();
  trainingAction(async () => {
    const query = byId("dataset-query").value.trim();
    const hub = event.submitter?.value === "hub";
    if (hub && query.length < 2) throw Error("Enter a dataset name or topic for Hugging Face search.");
    const path = hub ? "/api/training/hub" : "/api/training/datasets";
    showDatasets((await api(`${path}?q=${encodeURIComponent(query)}`)).datasets, hub);
  });
});
byId("hub-import").addEventListener("submit", event => {
  event.preventDefault();
  trainingAction(async () => {
    const item = await trainingPost("/api/training/hub/import", {
      ...hubSelection, filename: byId("hub-file").value, reviewed: byId("hub-reviewed").checked,
    });
    await refreshTraining(true);
    selectTrainingDataset(item.id);
  });
});
byId("local-dataset-import").addEventListener("submit", event => {
  event.preventDefault();
  trainingAction(async () => {
    const body = new FormData();
    body.append("upload", byId("dataset-upload").files[0]);
    body.append("reviewed", byId("dataset-reviewed").checked);
    const item = await api("/api/training/datasets", { method: "POST", body });
    event.target.reset();
    await refreshTraining(true);
    selectTrainingDataset(item.id);
  });
});
byId("training-form").addEventListener("submit", event => {
  event.preventDefault();
  trainingAction(async () => {
    await trainingPost("/api/training/jobs", {
      dataset: byId("training-dataset").value, model: byId("training-model").value,
      device: byId("training-device").value, epochs: byId("training-epochs").valueAsNumber,
      max_steps: byId("training-steps").valueAsNumber, sequence_length: byId("training-length").valueAsNumber,
      learning_rate: byId("training-rate").valueAsNumber,
    });
    await refreshTraining();
  });
});

function applySettings() {
  const mode = byId("mode").value;
  const local = mode === "local";
  const online = mode === "online";
  const provider = byId("provider").selectedOptions[0];
  const sharing = online && byId("share-uploads").checked;
  if (ready) byId("connection").textContent = online ? "Online API" : "Local";
  const retrieval = byId("retrieval");
  const web = byId("web-enabled").checked;
  byId("web-options").hidden = !web;
  const off = retrieval.value === "off";
  byId("local-choice").hidden = !local;
  refreshRuntimeStatus();
  byId("online-choice").hidden = !online;
  byId("mode-help").textContent = {
    local: "Draft answers with a model on this device.",
    online: "Send your question to the selected provider. API charges may apply.",
    sources: "Read the passages that best match your question.",
  }[mode];
  byId("temperature").disabled = mode === "sources" || (online && provider.value !== "gemini");
  byId("max-tokens").disabled = mode === "sources";
  const scope = byId("sources");
  for (const option of scope.options) option.disabled = online && !sharing && option.value !== "legal";
  if (scope.selectedOptions[0].disabled) scope.value = "legal";
  for (const id of ["sources", "passages", "reranker", "min-confidence"]) byId(id).disabled = off;
  byId("keyword-candidates").disabled = !["keyword", "hybrid"].includes(retrieval.value);
  byId("semantic-candidates").disabled = !["semantic", "hybrid"].includes(retrieval.value);
  byId("legal-editions").disabled = off || scope.value === "uploads";
  byId("privacy-title").textContent = online ? `${provider.textContent} selected` : "Local workspace";
  byId("privacy-detail").textContent = sharing && !off && scope.value !== "legal" ? "Uploaded excerpts may be shared" : "Upload sharing is off";
  const privacyNote = online ?
    off ? "Your prompt goes to the provider. Retrieval is off." :
      sharing && scope.value !== "legal" ? "Your prompt and retrieved excerpts can go to the provider." :
        "Your prompt and any retrieved legal library excerpts go to the provider. Your uploads stay local." :
    "Queries and files stay on this device in local modes.";
  byId("privacy-note").textContent = web ?
    (online ? privacyNote + " " : "") + "LangSearch receives the web search terms, or your question if the terms are blank. Uploaded files stay out of the web search." :
    privacyNote;
  byId("retrieval-help").textContent = {
    keyword: "Match specific words and provision numbers.",
    semantic: "Rank passages by meaning using the local embedding model.",
    hybrid: "Combine keyword and semantic scores.",
    off: mode === "sources" && !web ? sourceSearchHint : "No indexed passages are consulted for this answer.",
  }[retrieval.value];
}

function renderSemantic({ phase, label, download_mb: downloadSize, device, completed, total, cache_hit: cacheHit }) {
  clearTimeout(semanticPoll);
  const button = byId("enable-semantic");
  const status = byId("semantic-status");
  const active = phase === "ready";
  const working = phase === "loading" || phase === "indexing";
  const methods = byId("retrieval");
  for (const method of ["semantic", "hybrid"]) {
    methods.querySelector(`[value="${method}"]`).disabled = !active;
  }
  if (active && !retrievalChosen && methods.value === "keyword") {
    methods.value = "hybrid";
    applySettings();
  }
  button.hidden = active || working;
  button.disabled = false;
  button.textContent = phase === "failed" ? "Retry semantic setup" : "Enable semantic search";
  status.hidden = false;
  status.textContent = {
    available: `${label} enables semantic and hybrid search. Setup downloads about ${downloadSize} MB once. Searches run locally.`,
    loading: `Preparing ${label}…`,
    indexing: `Indexing the legal library${device ? ` on ${device}` : ""} · ${completed ?? 0} of ${total ?? 0} passages`,
    ready: `Local embeddings ready · ${label}${device ? ` · ${device}` : ""}${cacheHit ? " · restored from cache" : ""}`,
    failed: "Setup failed. Check your internet connection and storage, then try again.",
  }[phase];
  if (working) semanticPoll = setTimeout(() => refreshSemantic(), 1500);
}

async function refreshSemantic(method = "GET") {
  const button = byId("enable-semantic");
  button.disabled = true;
  try {
    let state = await api("/api/retrieval/semantic", { method });
    // Weights already on disk need no download, so prepare the better search without asking.
    if (state.phase === "available" && state.weights_local && !semanticRequested) {
      semanticRequested = true;
      state = await api("/api/retrieval/semantic", { method: "POST" });
    }
    renderSemantic(state);
  } catch (error) {
    const status = byId("semantic-status");
    status.hidden = false;
    status.textContent = error.message;
    button.hidden = !ready;
    button.disabled = !ready;
    button.textContent = "Retry semantic setup";
  }
}

function size(bytes) {
  const gib = bytes / (1024 ** 3);
  return gib >= 1 ? `${gib.toFixed(1)} GiB` : `${Math.ceil(bytes / (1024 ** 2))} MiB`;
}

function renderModels() {
  if (!inventory) return;
  const { hardware, models } = inventory;
  if (inventory.models_dir) byId("models-dir").textContent = inventory.models_dir;
  const active = byId("local-select").value;
  const installed = models.filter((model) => model.installed && model.usable);
  byId("local-select").replaceChildren(new Option("Choose a model", ""));
  for (const model of installed) byId("local-select").add(new Option(model.label, model.id));
  byId("local-select").value = installed.some((model) => model.id === active) ? active :
    inventory.preferred_model || installed[0]?.id || "";
  refreshRuntimeStatus();
  const gpu = hardware.gpus[0];
  const cpu = `${hardware.platform} · ${hardware.architecture} · ${hardware.cpu_count ?? "?"} logical cores`;
  const ram = `${size(hardware.ram_available)} free / ${size(hardware.ram_total)} RAM · ${size(hardware.disk_free)} free storage`;
  const accelerator = gpu ? `${gpu.name} · ${size(gpu.free)} free / ${size(gpu.total)} VRAM` :
    hardware.apple_silicon ? "Apple Silicon · unified memory" : "CPU · no NVIDIA GPU detected";
  byId("hardware").replaceChildren(objectRow(accelerator, `${cpu} · ${ram}`));
  const filter = byId("model-search").value.trim().toLowerCase();
  const fitting = byId("fit-only").checked;
  const list = byId("model-list");
  list.replaceChildren();
  for (const model of models) {
    if (fitting && !(model.installed || model.usable || model.job?.state === "running")) continue;
    if (filter && !`${model.label} ${model.parameters || ""} ${model.license || ""} ${model.device || ""}`.toLowerCase().includes(filter)) continue;
    const description = [model.parameters, model.bytes && `${size(model.bytes)} weights`, model.license, model.fit].filter(Boolean);
    const row = objectRow(model.label, description.join(" · "));
    const downloading = model.job?.state === "running";
    const status = downloading ? "Downloading" : model.kind === "configured" ? "Configured" :
      model.installed ? "Installed" : model.usable ? "Estimated fit" : "Check fit";
    row.append(element("span", status, model.usable ? "tag" : "tag caution"));
    const link = sourceLink(model.url, "Model card");
    if (link) row.append(link);
    if (model.installed && model.usable) {
      row.append(button("Use model", () => {
        byId("mode").value = "local";
        byId("local-select").value = model.id;
        applySettings();
        showPage("chat");
        openMobileSettings();
      }, "primary"));
    } else if (model.downloadable && !model.installed && !downloading) {
      row.append(button(model.job?.state === "failed" ? "Retry download" : "Download", () => downloadModel(model.id)));
    } else if (model.download_issue && !model.installed) {
      row.append(element("small", model.download_issue, "model-progress"));
    }
    if (model.job) {
      const activity = element("div", "", "model-progress");
      if (downloading && model.job.total) {
        const bar = element("progress");
        bar.value = model.job.done;
        bar.max = model.job.total;
        bar.setAttribute("aria-label", `Files downloaded for ${model.label}`);
        activity.append(bar);
      }
      activity.append(element("small", model.job.message));
      row.append(activity);
    }
    list.append(row);
  }
  if (!list.children.length) list.append(element("p", "No models match these filters.", "empty"));
}

async function refreshModels() {
  if (!ready) return;
  if (catalogRefresh) return catalogRefresh;
  clearTimeout(modelPoll);
  catalogRefresh = (async () => {
    try {
      const initialCatalog = !inventory;
      inventory = await api("/api/models");
      if (initialCatalog && inventory.preferred_model && byId("mode").value === "sources") {
        byId("mode").value = "local";
        applySettings();
      }
      byId("model-status").textContent = "";
      renderModels();
      if (inventory.models.some((model) => model.job?.state === "running")) {
        modelPoll = setTimeout(refreshModels, 1700);
      }
    } catch (error) {
      byId("model-status").textContent = error.message;
    } finally {
      catalogRefresh = undefined;
    }
  })();
  return catalogRefresh;
}

async function downloadModel(identifier) {
  try {
    await api(`/api/models/${encodeURIComponent(identifier)}/download`, { method: "POST" });
    await refreshModels();
  } catch (error) {
    byId("model-status").textContent = error.message;
  }
}

function openMobileSettings() {
  if (matchMedia("(max-width: 850px)").matches && !byId("settings").classList.contains("open")) {
    byId("settings-toggle").click();
  }
}

function resetProvider() {
  byId("provider-key").value = "";
  byId("online-id").value = "";
  byId("online-select").replaceChildren(new Option("Choose a model", ""), new Option("Enter model ID…", "manual"));
  byId("manual-model").hidden = true;
  byId("share-uploads").checked = false;
  byId("provider-status").textContent = "";
  applySettings();
}

async function testProvider() {
  const provider = byId("provider").value;
  const key = byId("provider-key").value.trim();
  const status = byId("provider-status");
  if (!key) {
    status.textContent = "Enter your API key to test the connection.";
    byId("provider-key").focus();
    return;
  }
  const control = byId("test-provider");
  control.disabled = true;
  status.textContent = "Contacting provider…";
  const stillSelected = () => provider === byId("provider").value && key === byId("provider-key").value.trim();
  try {
    const data = await api("/api/providers/connection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, api_key: key }),
    });
    if (!stillSelected()) return;
    const picker = byId("online-select");
    picker.replaceChildren(new Option("Choose a model", ""));
    for (const model of data.models) picker.add(new Option(model.label, model.id));
    picker.add(new Option("Enter model ID…", "manual"));
    picker.value = "";
    byId("manual-model").hidden = true;
    status.textContent = data.models.length ?
      `Connected · ${data.models.length} text models found` : "Connected. Enter a model ID to continue.";
  } catch (error) {
    if (stillSelected()) status.textContent = error.message;
  } finally {
    control.disabled = false;
  }
}

function sourceName(source) {
  const title = source.title || source.source_filename || source.document_id;
  const marker = source.provision_kind === "article" ? "Art." : "§";
  const location = [source.section && `${marker} ${source.section}`, source.subsection, source.clause, source.page && `p. ${source.page}`]
    .filter(Boolean).join(" ");
  return location ? `${title} · ${location}` : title;
}

function showPassage(source) {
  const info = [];
  if (source.source_type === "legal") {
    info.push(element("p", `Indexed status: ${source.status.replaceAll("_", " ")}`));
    if (source.source) info.push(element("p", source.source));
    if (source.effective_from) info.push(element("p", `Effective from ${source.effective_from}`));
    if (source.effective_until) info.push(element("p", `Effective through ${source.effective_until}`));
    if (source.last_verified) info.push(element("p", `Reviewed ${source.last_verified}`));
  }
  const original = sourceLink(source.source_url);
  if (original) info.push(original);
  const passageTag = source.source?.startsWith("Reviewed summary") ? "p" : "blockquote";
  showDetail(sourceName(source), ...info, element(passageTag, source.text, "passage"));
}

function renderWebResults(reply, { hits, error }) {
  const section = element("section", "", "web-results");
  section.append(element("h3", "Web results · LangSearch"));
  if (error || !hits.length) {
    section.append(element("p", error || "No matching web links.", "help"));
  } else {
    for (const hit of hits) {
      const link = sourceLink(hit.url, hit.title);
      if (!link) continue;
      link.className = "web-link";
      const result = element("div", "", "web-result");
      result.append(link, element("small", new URL(hit.url).hostname));
      if (hit.snippet) result.append(element("p", hit.snippet));
      section.append(result);
    }
  }
  reply.append(section);
}

function addMessage(text, author) {
  const node = element("div", text, `message ${author}`);
  byId("messages").append(node);
  return node;
}

function renderReply(result, options, model) {
  const reply = addMessage(result.answer_html ? "" : result.answer, "assistant");
  if (result.answer_html) {
    const formatted = element("div", "", "formatted-answer");
    // The server disables raw HTML and images before rendering model Markdown.
    formatted.innerHTML = result.answer_html;
    for (const link of formatted.querySelectorAll("a")) {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    reply.append(formatted);
  }
  const strategy = options.mode === "sources" && options.retrieval === "off" ? "Web search only" : {
    keyword: "Keyword search", semantic: "Semantic search", hybrid: "Hybrid search", off: "Retrieval off",
  }[options.retrieval];
  const answerType = {
    reviewed: "Hand-written summary by the project author", excerpts: "Indexed source excerpts",
    draft: "Model draft", ungrounded: "Model draft without indexed sources", research_limit: "Library coverage",
  }[result.answer_kind];
  const caption = [answerType, result.answer_kind === "draft" || result.answer_kind === "ungrounded" || !answerType ? model : "",
    result.answer_kind === "reviewed" || result.answer_kind === "research_limit" ? "" : strategy].filter(Boolean);
  reply.append(element("p", caption.join(" · "), "fine left"));
  if (result.sources.length) reply.append(element("p", "Sources", "reply-sources-label"));
  for (const source of result.sources) {
    const title = sourceName(source);
    const demo = source.source?.toLowerCase().includes("sample_placeholder");
    reply.append(button(demo ? `${title} · demo source` : title, () => showPassage(source), "secondary citation"));
  }
  for (const citation of new Set(result.citations.filter((item) => !item.verified).map((item) => item.label))) {
    reply.append(element("p", `Unmatched model citation: ${citation}`, "help"));
  }
  if (result.web_search) renderWebResults(reply, result.web_search);
}

function profileStorage(conversation) {
  if (!profile) return null;
  const key = `lawyer-ai-active:${profile.name}`;
  try {
    if (conversation === undefined) return sessionStorage.getItem(key);
    if (conversation) sessionStorage.setItem(key, conversation);
    else sessionStorage.removeItem(key);
  } catch {
    // History is still available from the profile.
  }
  return null;
}

function rememberConversation(conversation) {
  profileStorage(conversation);
}

function clearChat() {
  chatTopic = "";
  updateHeader();
  byId("messages").replaceChildren();
  byId("messages").hidden = true;
  byId("welcome").hidden = false;
  byId("question").value = "";
  setStatus("");
}

async function openChat(identifier) {
  const timeline = await api(`/api/history/${encodeURIComponent(identifier)}/open`, { method: "POST" });
  clearChat();
  showPage("chat");
  renderUploads(timeline.documents);
  chatTopic = timeline.title;
  byId("welcome").hidden = timeline.turns.length > 0;
  byId("messages").hidden = timeline.turns.length === 0;
  for (const turn of timeline.turns) {
    setChatTopic(turn.question);
    addMessage(turn.question, "user");
    renderReply(turn.reply, turn.reply, turn.reply.model);
  }
  rememberConversation(timeline.id);
  scrollToLatest();
}

function updateProfile() {
  byId("profile-form").hidden = Boolean(profile);
  byId("sign-out").hidden = !profile;
  byId("history-list").hidden = !profile;
  byId("history-intro").textContent = profile ?
    `Signed in as ${profile.name}. Your conversations are saved on this device.` :
    "Sign in to save and reopen your conversations on this device.";
}

async function showHistory() {
  const list = byId("history-list");
  const owner = profile;
  updateProfile();
  list.replaceChildren();
  if (!owner) return;
  try {
    const { conversations } = await api("/api/history");
    if (profile !== owner) return;
    if (!conversations.length) {
      list.append(element("p", "Your saved chats will appear here after you send a question.", "info"));
      return;
    }
    for (const conversation of conversations) {
      const row = objectRow(conversation.title, new Date(conversation.updated * 1000).toLocaleString());
      row.append(button("Open chat", () => run(async () => {
        try {
          await openChat(conversation.id);
        } catch (error) {
          byId("profile-status").textContent = error.message;
        }
      })));
      list.append(row);
    }
  } catch (error) {
    if (profile === owner) byId("profile-status").textContent = error.message;
  }
}

async function refreshProfileSession() {
  try {
    localStorage.setItem("lawyer-ai-profile-change", crypto.randomUUID());
  } catch {
    // Server-side checks still protect saved conversations.
  }
  await api("/api/session", { method: "DELETE" });
  token = undefined;
  ready = false;
  profile = null;
  byId("history-list").replaceChildren();
  clearChat();
  resetProvider();
  byId("web-key").value = "";
  byId("web-query").value = "";
  byId("web-enabled").checked = false;
  byId("mode").value = "sources";
  byId("retrieval").value = "keyword";
  retrievalChosen = false;
  await start(false);
  await showHistory();
}

function scrollToAnswer() {
  if (byId("chat").hidden) return;
  // Start a long answer at its question. A short one still sits just above the composer.
  const question = [...byId("messages").querySelectorAll(".message.user")].at(-1);
  const header = document.querySelector("header")?.getBoundingClientRect().bottom ?? 0;
  const threadBottom = byId("chat-body").getBoundingClientRect().bottom;
  const toBottom = threadBottom - byId("composer-dock").getBoundingClientRect().top;
  const toQuestion = question ? question.getBoundingClientRect().top - Math.max(header, 0) - 16 : toBottom;
  window.scrollBy(0, Math.ceil(Math.min(toBottom, toQuestion)));
}

function scrollToLatest() {
  if (byId("chat").hidden) return;
  const threadBottom = byId("chat-body").getBoundingClientRect().bottom;
  const dockTop = byId("composer-dock").getBoundingClientRect().top;
  window.scrollBy(0, Math.ceil(threadBottom - dockTop));
}

function numeric(id) {
  const field = byId(id);
  if (!field.checkValidity() || !field.value) {
    openMobileSettings();
    field.closest("details").open = true;
    field.reportValidity();
    throw Error("Review the highlighted advanced setting.");
  }
  return Number(field.value);
}

function updateOverlapLimit() {
  const size = byId("chunk-words").valueAsNumber;
  byId("chunk-overlap").max = Number.isFinite(size) && size >= 50 && size <= 1000 ? size - 1 : 999;
}

function settings() {
  const mode = byId("mode").value;
  const retrieval = byId("retrieval").value;
  const choice = {
    mode, retrieval, sources: byId("sources").value, legal_editions: byId("legal-editions").value,
    temperature: byId("temperature").disabled ? capabilities.temperature : numeric("temperature"),
    max_new_tokens: mode === "sources" ? capabilities.max_new_tokens : numeric("max-tokens"),
    passages: retrieval === "off" ? capabilities.passages : numeric("passages"),
    reranker: retrieval !== "off" && byId("reranker").value === "on",
    handwritten_notes: byId("handwritten-notes").checked,
  };
  if (retrieval !== "off") choice.min_confidence = numeric("min-confidence");
  if (!byId("keyword-candidates").disabled) choice.keyword_candidates = numeric("keyword-candidates");
  if (!byId("semantic-candidates").disabled) choice.semantic_candidates = numeric("semantic-candidates");
  if (mode === "local") {
    choice.local_model = byId("local-select").value;
    if (!choice.local_model) throw Error("Select an installed model or browse the local catalog.");
  }
  if (mode === "online") {
    const apiKey = byId("provider-key").value.trim();
    const selected = byId("online-select").value;
    const model = selected === "manual" ? byId("online-id").value.trim() : selected;
    if (!apiKey || !model) throw Error("Enter the provider API key and select a model.");
    choice.online = { provider: byId("provider").value, api_key: apiKey, model, share_uploads: byId("share-uploads").checked };
  }
  if (byId("web-enabled").checked) {
    const apiKey = byId("web-key").value.trim();
    if (!apiKey && !capabilities.web_search_key_configured) {
      openMobileSettings();
      byId("web-key").focus();
      throw Error("Enter a LangSearch API key in Answer settings.");
    }
    choice.web_search = { api_key: apiKey || null, query: byId("web-query").value.trim() || null };
  }
  return choice;
}

for (const tab of nav) tab.addEventListener("click", () => {
  showPage(tab.dataset.page);
  if (tab.dataset.page === "models") refreshModels();
  if (tab.dataset.page === "training") {
    renderAudit();
    refreshTraining(true);
  }
  if (tab.dataset.page === "history") showHistory();
});
for (const tab of all("[data-collection]")) tab.addEventListener("click", () => showCollection(tab.dataset.collection));

byId("new-chat").addEventListener("click", () => run(async () => {
  await api("/api/conversation", { method: "DELETE" });
  rememberConversation(null);
  clearChat();
  if (profile) renderUploads([]);
  showPage("chat");
  byId("question").focus();
}));
byId("profile-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run(async () => {
    const status = byId("profile-status");
    status.textContent = "";
    const route = event.submitter?.value === "register" ? "/api/profiles" : "/api/login";
    try {
      await api(route, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: byId("profile-name").value, password: byId("profile-password").value }),
      });
      byId("profile-form").reset();
      await refreshProfileSession();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      byId("profile-password").value = "";
    }
  });
});
byId("sign-out").addEventListener("click", () => run(async () => {
  await api("/api/login", { method: "DELETE" });
  await refreshProfileSession();
}));
function positionSettings() {
  const settings = byId("settings");
  if (settings.classList.contains("open")) {
    settings.style.setProperty("--settings-top", `${document.querySelector(".topbar").getBoundingClientRect().bottom}px`);
  }
}

window.addEventListener("scroll", positionSettings, { passive: true });
window.addEventListener("resize", positionSettings);
byId("settings-toggle").addEventListener("click", () => {
  const open = byId("settings").classList.toggle("open");
  byId("settings-toggle").setAttribute("aria-expanded", String(open));
  if (open) {
    positionSettings();
    byId("mode").focus({ preventScroll: true });
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !byId("detail").open && byId("settings").classList.contains("open")) {
    byId("settings-toggle").click();
    byId("settings-toggle").focus();
  }
});
byId("mode").addEventListener("change", applySettings);
byId("retrieval").addEventListener("change", () => {
  retrievalChosen = true;
  applySettings();
});
byId("web-enabled").addEventListener("change", applySettings);
byId("chunk-words").addEventListener("input", updateOverlapLimit);
byId("enable-semantic").addEventListener("click", () => refreshSemantic("POST"));
byId("sources").addEventListener("change", applySettings);
byId("share-uploads").addEventListener("change", applySettings);
byId("provider").addEventListener("change", resetProvider);
byId("clear-provider").addEventListener("click", resetProvider);
byId("test-provider").addEventListener("click", testProvider);
byId("online-select").addEventListener("change", () => {
  byId("manual-model").hidden = byId("online-select").value !== "manual";
});
byId("refresh-models").addEventListener("click", refreshModels);
byId("model-search").addEventListener("input", renderModels);
byId("fit-only").addEventListener("change", renderModels);
byId("browse-models").addEventListener("click", () => {
  showPage("models");
  if (byId("settings").classList.contains("open")) byId("settings-toggle").click();
  refreshModels();
});
for (const tab of all("[data-model-tab]")) tab.addEventListener("click", () => {
  for (const other of all("[data-model-tab]")) {
    const selected = other === tab;
    other.setAttribute("aria-pressed", String(selected));
    byId(other.dataset.modelTab).hidden = !selected;
  }
});
for (const control of all("[data-provider]")) control.addEventListener("click", () => {
  byId("mode").value = "online";
  if (byId("provider").value !== control.dataset.provider) {
    byId("provider").value = control.dataset.provider;
    resetProvider();
  }
  applySettings();
  showPage("chat");
  openMobileSettings();
  byId("provider-key").focus();
});
byId("close-detail").addEventListener("click", () => byId("detail").close());
for (const suggestion of all("[data-example]")) {
  suggestion.addEventListener("click", () => {
    byId("question").value = suggestion.dataset.example;
    byId("question").focus();
  });
}

let runtimeTimer;
let runtimeVersion = 0;
async function refreshRuntimeStatus() {
  clearTimeout(runtimeTimer);
  const version = ++runtimeVersion;
  const model = byId("local-select").value;
  const label = byId("local-runtime");
  if (!ready || !model || byId("mode").value !== "local") {
    label.textContent = "";
    return;
  }
  try {
    const state = await api("/api/model-loading?model=" + encodeURIComponent(model));
    if (version !== runtimeVersion) return;
    const message = state.loading ? "Loading model…" : state.ready ? "Model ready" : "Loads when a question needs generation";
    if (label.textContent !== message) label.textContent = message;
  } catch {
    if (version === runtimeVersion) label.textContent = "Model status unavailable";
  } finally {
    if (version === runtimeVersion) runtimeTimer = setTimeout(refreshRuntimeStatus, pending ? 500 : 4000);
  }
}
byId("local-select").addEventListener("change", refreshRuntimeStatus);

function watchModelLoading() {
  refreshRuntimeStatus();
  const controller = new AbortController();
  const status = byId("workspace-status");
  let timer;
  let wasLoading = false;
  async function check() {
    try {
      const { loading } = await api("/api/model-loading", { signal: controller.signal });
      if (controller.signal.aborted || loading === wasLoading) return;
      wasLoading = loading;
      status.classList.toggle("model-loading", loading);
      setStatus(loading ? "Loading local model…" : "Generating locally…");
    } catch {
      // The answer request handles errors reported to the user.
    } finally {
      if (!controller.signal.aborted) timer = setTimeout(check, 400);
    }
  }
  timer = setTimeout(check, 200);
  return () => {
    refreshRuntimeStatus();
    controller.abort();
    clearTimeout(timer);
    status.classList.remove("model-loading");
  };
}

byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  run(async () => {
    const field = byId("question");
    const query = field.value.trim();
    if (!query) return;
    const options = settings();
    if (options.mode === "sources" && options.retrieval === "off" && !options.web_search) {
      setStatus(sourceSearchHint);
      return;
    }
    const model = options.online?.model || (options.local_model ? byId("local-select").selectedOptions[0]?.textContent : "");
    const working = { local: "Preparing local answer…", online: "Waiting for provider…", sources: "Searching local sources…" };
    setStatus(options.web_search ? "Searching the web…" : working[options.mode]);
    const stopWatching = options.mode === "local" ? watchModelLoading() : null;
    const result = await api("/api/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, ...options }),
    }).finally(() => stopWatching?.());
    setChatTopic(query);
    byId("welcome").hidden = true;
    byId("messages").hidden = false;
    addMessage(query, "user");
    renderReply(result, options, model);
    if (result.conversation_id) rememberConversation(result.conversation_id);
    if (field.value.trim() === query) field.value = "";
    setStatus("");
    if (!byId("chat").hidden) field.focus({ preventScroll: true });
    scrollToAnswer();
  });
});
byId("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});
for (const id of ["attach", "browse-files"]) byId(id).addEventListener("click", () => byId("file-input").click());
byId("file-input").addEventListener("change", () => run(async () => {
  const input = byId("file-input");
  const files = [...input.files];
  input.value = "";
  updateOverlapLimit();
  const words = numeric("chunk-words");
  const overlap = numeric("chunk-overlap");
  const failures = [];
  for (const file of files) {
    setStatus(`Indexing ${file.name}…`);
    const data = new FormData();
    data.append("upload", file);
    data.append("words", words);
    data.append("overlap", overlap);
    try {
      const response = await api("/api/documents", { method: "POST", body: data });
      renderUploads(response.documents);
    } catch (error) {
      failures.push(`${file.name}: ${error.message}`);
    }
  }
  if (!byId("documents").hidden) showCollection("uploads");
  setStatus(failures.length ? failures.join(" · ") : "Documents indexed for this workspace.");
}));

async function start(restoreConversation = true) {
  updateActions();
  renderUploads([]);
  try {
    const data = await api("/api/session", { method: "POST" });
    token = data.token;
    profile = data.profile;
    updateProfile();
    capabilities = data.capabilities;
    renderLibrary(data.library);
    for (const method of ["semantic", "hybrid"]) {
      byId("retrieval").querySelector(`[value="${method}"]`).disabled = !capabilities.semantic;
    }
    const reranker = byId("reranker").querySelector('[value="on"]');
    reranker.disabled = !capabilities.reranker;
    if (capabilities.reranker) {
      reranker.textContent = "On";
      byId("reranker").value = "on";
    }
    byId("temperature").value = capabilities.temperature;
    byId("max-tokens").value = capabilities.max_new_tokens;
    byId("passages").value = capabilities.passages;
    byId("chunk-words").value = capabilities.chunk_words;
    byId("chunk-overlap").value = capabilities.chunk_overlap;
    byId("keyword-candidates").value = capabilities.keyword_candidates;
    byId("semantic-candidates").value = capabilities.semantic_candidates;
    byId("min-confidence").value = capabilities.min_confidence;
    if (capabilities.web_search_key_configured) byId("web-key").placeholder = "Using server key if blank";
    updateOverlapLimit();
    ready = true;
    byId("connection").textContent = "Local";
    refreshSemantic();
    await refreshModels();
    if (!byId("training").hidden) {
      renderAudit();
      refreshTraining(true);
    }
    const savedConversation = restoreConversation && profileStorage();
    if (savedConversation) {
      try {
        await openChat(savedConversation);
      } catch (error) {
        rememberConversation(null);
        setStatus(error.message);
      }
    }
  } catch (error) {
    setStatus(error.message);
    byId("connection").textContent = "Unavailable";
  }
  applySettings();
  updateActions();
}
window.addEventListener("pagehide", (event) => {
  if (!event.persisted && token) {
    fetch("/api/session", { method: "DELETE", headers: { "X-Workspace": token }, keepalive: true }).catch(() => {});
  }
});
window.addEventListener("storage", (event) => {
  if (event.key === "lawyer-ai-profile-change") window.location.reload();
});
start();
