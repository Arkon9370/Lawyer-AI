"use strict";

const byId = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const nav = all("[data-page]");
let token;
let capabilities = {};
let pending = false;
let ready = false;
let inventory;
let modelPoll;
let catalogRefresh;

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
  const headers = new Headers(options.headers);
  if (token) headers.set("X-Workspace", token);
  const response = await fetch(path, { ...options, headers, cache: "no-store" });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    if (response.status === 401) {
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

function showPage(page) {
  for (const tab of nav) {
    const active = tab.dataset.page === page;
    tab.classList.toggle("active", active);
    if (active) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
    byId(tab.dataset.page).hidden = !active;
  }
  byId("breadcrumb").textContent = nav.find((tab) => tab.dataset.page === page).textContent.trim();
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
    return objectRow(record.name, `${size} · ${record.chunks} indexed passages${ocr}`);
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

function applySettings() {
  const mode = byId("mode").value;
  const local = mode === "local";
  const online = mode === "online";
  const provider = byId("provider").selectedOptions[0];
  const sharing = online && byId("share-uploads").checked;
  if (ready) byId("connection").textContent = online ? "Online API" : "Local";
  const retrieval = byId("retrieval");
  retrieval.querySelector('[value="off"]').disabled = mode === "sources";
  if (mode === "sources" && retrieval.value === "off") retrieval.value = "keyword";
  const off = retrieval.value === "off";
  byId("local-choice").hidden = !local;
  byId("online-choice").hidden = !online;
  byId("mode-help").textContent = {
    local: "Draft answers with a model on this device.",
    online: "Send your question to the selected provider. API charges may apply.",
    sources: "Find and display matching passages.",
  }[mode];
  byId("temperature").disabled = mode === "sources" || (online && provider.value === "openai");
  byId("temperature").max = online && provider.value === "anthropic" ? 1 : 2;
  if (Number(byId("temperature").value) > Number(byId("temperature").max)) {
    byId("temperature").value = byId("temperature").max;
  }
  byId("max-tokens").disabled = mode === "sources";
  const scope = byId("sources");
  for (const option of scope.options) option.disabled = online && !sharing && option.value !== "legal";
  if (scope.selectedOptions[0].disabled) scope.value = "legal";
  for (const id of ["sources", "passages", "reranker"]) byId(id).disabled = off;
  byId("legal-editions").disabled = off || scope.value === "uploads";
  byId("privacy-title").textContent = online ? `${provider.textContent} selected` : "Local workspace";
  byId("privacy-detail").textContent = sharing && !off && scope.value !== "legal" ? "Uploaded excerpts may be shared" : "Upload sharing is off";
  byId("privacy-note").textContent = online ?
    off ? "Your prompt goes to the provider. Retrieval is off." :
      sharing && scope.value !== "legal" ? "Your prompt and retrieved excerpts can go to the provider." :
        "Your prompt and any retrieved legal library excerpts go to the provider. Your uploads stay local." :
    "Queries and files stay on this device in local modes.";
  byId("retrieval-help").textContent = {
    keyword: capabilities.semantic ? "Match specific words and provision numbers." : "Configure a local embedding model to enable semantic and hybrid search.",
    semantic: "Rank passages by meaning using the configured embedding model.",
    hybrid: "Combine keyword and semantic rankings.",
    off: "No indexed passages are consulted for this answer.",
  }[retrieval.value];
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
  byId("local-select").value = installed.some((model) => model.id === active) ? active : installed[0]?.id || "";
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
      inventory = await api("/api/models");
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
  showDetail(sourceName(source), ...info, element("blockquote", source.text, "passage"));
}

function addMessage(text, author) {
  const node = element("div", text, `message ${author}`);
  byId("messages").append(node);
  return node;
}

function settings() {
  const numeric = (id) => {
    const field = byId(id);
    if (!field.checkValidity() || !field.value) {
      field.closest("details").open = true;
      field.reportValidity();
      throw Error("Review the highlighted advanced setting.");
    }
    return Number(field.value);
  };
  const mode = byId("mode").value;
  const retrieval = byId("retrieval").value;
  const choice = {
    mode, retrieval, sources: byId("sources").value, legal_editions: byId("legal-editions").value,
    temperature: byId("temperature").disabled ? capabilities.temperature : numeric("temperature"),
    max_new_tokens: mode === "sources" ? capabilities.max_new_tokens : numeric("max-tokens"),
    passages: retrieval === "off" ? capabilities.passages : numeric("passages"),
    reranker: retrieval !== "off" && byId("reranker").value === "on",
  };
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
  return choice;
}

for (const tab of nav) tab.addEventListener("click", () => {
  showPage(tab.dataset.page);
  if (tab.dataset.page === "models") refreshModels();
  if (tab.dataset.page === "training") renderAudit();
});
for (const tab of all("[data-collection]")) tab.addEventListener("click", () => showCollection(tab.dataset.collection));

byId("new-chat").addEventListener("click", () => run(async () => {
  await api("/api/conversation", { method: "DELETE" });
  showPage("chat");
  byId("messages").replaceChildren();
  byId("messages").hidden = true;
  byId("welcome").hidden = false;
  byId("question").value = "";
  setStatus("");
  byId("question").focus();
}));
byId("settings-toggle").addEventListener("click", () => {
  const open = byId("settings").classList.toggle("open");
  byId("settings-toggle").setAttribute("aria-expanded", String(open));
  if (open) byId("mode").focus();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !byId("detail").open && byId("settings").classList.contains("open")) {
    byId("settings-toggle").click();
    byId("settings-toggle").focus();
  }
});
byId("mode").addEventListener("change", applySettings);
byId("retrieval").addEventListener("change", applySettings);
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

byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  run(async () => {
    const field = byId("question");
    const query = field.value.trim();
    if (!query) return;
    const options = settings();
    const model = options.online?.model || (options.local_model ? byId("local-select").selectedOptions[0]?.textContent : "");
    const working = { local: "Generating locally…", online: "Waiting for provider…", sources: "Searching local sources…" };
    setStatus(working[options.mode]);
    const result = await api("/api/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, ...options }),
    });
    byId("welcome").hidden = true;
    byId("messages").hidden = false;
    addMessage(query, "user");
    const reply = addMessage(result.answer, "assistant");
    const strategy = {
      keyword: "Keyword search", semantic: "Semantic search", hybrid: "Hybrid search", off: "Retrieval off",
    }[options.retrieval];
    reply.append(element("p", (model ? `${model} · ` : "") + strategy + (options.retrieval !== "off" ?
      ` · Retrieval score ${result.retrieval_confidence.toFixed(2)}` : " · No sources consulted"), "fine left"));
    for (const source of result.sources) {
      const title = sourceName(source);
      const demo = source.source?.toLowerCase().includes("sample_placeholder");
      reply.append(button(demo ? `${title} · demo source` : title, () => showPassage(source), "secondary citation"));
    }
    for (const citation of new Set(result.citations.filter((item) => !item.verified).map((item) => item.label))) {
      reply.append(element("p", `Unmatched model citation: ${citation}`, "help"));
    }
    if (field.value.trim() === query) field.value = "";
    setStatus("");
    field.focus();
    reply.scrollIntoView({ block: "nearest" });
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
  const words = byId("chunk-words");
  if (!words.value || !words.checkValidity()) throw Error("Set a document chunk size between 50 and 1,000 in Advanced settings.");
  const failures = [];
  for (const file of files) {
    setStatus(`Indexing ${file.name}…`);
    const data = new FormData();
    data.append("upload", file);
    data.append("words", words.value);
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

async function start() {
  updateActions();
  renderUploads([]);
  try {
    const data = await api("/api/session", { method: "POST" });
    token = data.token;
    capabilities = data.capabilities;
    renderLibrary(data.library);
    for (const method of ["semantic", "hybrid"]) {
      byId("retrieval").querySelector(`[value="${method}"]`).disabled = !capabilities.semantic;
    }
    byId("reranker").querySelector('[value="on"]').disabled = !capabilities.reranker;
    byId("temperature").value = capabilities.temperature;
    byId("max-tokens").value = capabilities.max_new_tokens;
    byId("passages").value = capabilities.passages;
    byId("chunk-words").value = capabilities.chunk_words;
    ready = true;
    byId("connection").textContent = "Local";
    refreshModels();
    if (!byId("training").hidden) renderAudit();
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
start();
