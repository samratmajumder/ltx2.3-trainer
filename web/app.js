const state = {
  presets: null,
  datasets: [],
  selectedDataset: null,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: options.body instanceof FormData ? {} : { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || response.statusText);
  }
  return response.json();
}

function show(viewName) {
  $$(".view").forEach((view) => view.classList.toggle("active", view.id === viewName));
  $$(".nav").forEach((button) => button.classList.toggle("active", button.dataset.view === viewName));
  $("#viewTitle").textContent = $(`.nav[data-view="${viewName}"]`).textContent;
  refreshCurrent(viewName);
}

function setStatus(message) {
  $("#statusLine").textContent = message || "";
}

function row(title, meta, actions = "") {
  return `<div class="row"><div class="row-head"><strong>${escapeHtml(title)}</strong>${actions}</div><div class="meta">${escapeHtml(meta)}</div></div>`;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;",
  })[char]);
}

async function bootstrap() {
  const data = await api("/api/bootstrap");
  $("#loginView").classList.toggle("hidden", data.authenticated);
  $("#appView").classList.toggle("hidden", !data.authenticated);
  $("#dryRunBadge").classList.toggle("hidden", !data.dry_run);
  if (data.authenticated) {
    await loadPresets();
    await refreshCurrent("dashboard");
  }
}

async function loadPresets() {
  state.presets = await api("/api/presets");
  const inference = $("#inferencePreset");
  inference.innerHTML = Object.entries(state.presets.inference)
    .map(([id, preset]) => `<option value="${id}">${escapeHtml(preset.label)}</option>`)
    .join("");
  const modelVariant = $("#modelVariant");
  modelVariant.innerHTML = Object.entries(state.presets.models)
    .map(([id, model]) => `<option value="${id}">${escapeHtml(model.label)}</option>`)
    .join("");
  const training = $("#trainingPreset");
  training.innerHTML = Object.entries(state.presets.training)
    .map(([id, preset]) => `<option value="${id}">${escapeHtml(preset.label)}</option>`)
    .join("");
}

async function refreshCurrent(view = $(".view.active")?.id || "dashboard") {
  try {
    if (view === "dashboard") await loadSystem();
    if (view === "datasets") await loadDatasets();
    if (view === "training") await loadDatasets();
    if (view === "generate") await loadLoras();
    if (view === "models") await loadModels();
    if (view === "history") await Promise.all([loadHistory(), loadJobs()]);
  } catch (error) {
    setStatus(error.message);
  }
}

async function loadLoras() {
  const loras = await api("/api/loras");
  $("#loraSelect").innerHTML = `<option value="">No LoRA</option>` + loras
    .map((lora) => `<option value="${escapeHtml(lora.path)}">${escapeHtml(lora.name)}</option>`)
    .join("");
}

async function loadSystem() {
  const system = await api("/api/system");
  $("#gpuList").innerHTML = system.gpus.length
    ? system.gpus.map((gpu) => row(gpu.name, `${gpu.vram_gb} GB VRAM, driver ${gpu.driver}, CUDA ${gpu.cuda}`)).join("")
    : row("No NVIDIA GPU detected", `${system.os}, Python ${system.python}`);
  const rec = system.recommendation;
  $("#recommendation").innerHTML = [
    row(rec.inference.label, `${rec.inference.pipeline}, ${rec.inference.width}x${rec.inference.height}, ${rec.inference.quantization}. ${rec.inference.notes}`),
    row(rec.training.label, `${rec.training.method}, rank ${rec.training.rank}, lr ${rec.training.learning_rate}. ${rec.training.notes}`),
  ].join("");
}

async function loadModels() {
  const models = await api("/api/models");
  $("#modelList").innerHTML = models.map((model) => {
    const action = model.downloaded
      ? "<span class=\"meta\">Ready</span>"
      : `<button data-download-model="${model.id}">Download</button>`;
    return row(model.label, `${model.role}. Minimum target VRAM: ${model.min_vram_gb} GB. ${model.local_path}`, action);
  }).join("");
}

async function loadDatasets() {
  state.datasets = await api("/api/datasets");
  $("#datasetList").innerHTML = state.datasets.length
    ? state.datasets.map((dataset) => {
      const action = `<button data-dataset="${dataset.id}">Open</button>`;
      return row(dataset.name, `${dataset.asset_count || 0} assets, ${dataset.annotated_count || 0} annotated`, action);
    }).join("")
    : row("No datasets", "Upload image, video, and caption files together.");
  $("#trainingDataset").innerHTML = state.datasets
    .map((dataset) => `<option value="${dataset.id}">${escapeHtml(dataset.name)}</option>`)
    .join("");
}

async function openDataset(datasetId) {
  state.selectedDataset = datasetId;
  const assets = await api(`/api/datasets/${datasetId}/assets`);
  $("#assetPanel").classList.remove("hidden");
  $("#assetList").innerHTML = assets.map((asset) => `
    <div class="asset">
      <strong>${escapeHtml(asset.filename)}</strong>
      <textarea rows="3" data-caption="${asset.id}">${escapeHtml(asset.caption || "")}</textarea>
      <button data-save-caption="${asset.id}">Save</button>
    </div>
  `).join("");
}

async function loadJobs() {
  const jobs = await api("/api/jobs");
  $("#jobList").innerHTML = jobs.length
    ? jobs.map((job) => row(`${job.kind} #${job.id}: ${job.status}`, `${job.title}\n${job.command || ""}`)).join("")
    : row("No jobs", "Queued work appears here.");
}

async function loadHistory() {
  const history = await api("/api/history");
  $("#historyList").innerHTML = history.length
    ? history.map((item) => row(`${item.mode} #${item.id}`, `${item.prompt}\n${item.output_path || ""}`)).join("")
    : row("No generations", "Completed generations appear here.");
}

function formJson(form) {
  const data = new FormData(form);
  const object = {};
  for (const [key, value] of data.entries()) {
    if (value === "") continue;
    object[key] = value;
  }
  for (const key of ["width", "height", "fps", "steps", "seed", "dataset_id", "rank", "alpha", "epochs", "batch_size", "resolution"]) {
    if (object[key] !== undefined) object[key] = Number(object[key]);
  }
  for (const key of ["seconds", "lora_scale", "learning_rate"]) {
    if (object[key] !== undefined) object[key] = Number(object[key]);
  }
  return object;
}

$("#loginForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("#loginError").textContent = "";
  try {
    await api("/api/login", { method: "POST", body: JSON.stringify({ password: $("#password").value }) });
    await bootstrap();
  } catch {
    $("#loginError").textContent = "Invalid password";
  }
});

$("#logoutBtn").addEventListener("click", async () => {
  await api("/api/logout", { method: "POST", body: "{}" });
  await bootstrap();
});

$("#refreshBtn").addEventListener("click", () => refreshCurrent());

$("#inferencePreset").addEventListener("change", () => {
  const preset = state.presets?.inference?.[$("#inferencePreset").value];
  if (!preset) return;
  $("#modelVariant").value = preset.model_variant;
  const form = $("#generateForm");
  form.width.value = preset.width;
  form.height.value = preset.height;
  form.seconds.value = preset.seconds;
  form.fps.value = preset.fps;
  form.steps.value = preset.steps;
  form.quantization.value = preset.quantization;
});

$("#loraSelect").addEventListener("change", () => {
  $("#loraPath").value = $("#loraSelect").value;
});

$$(".nav").forEach((button) => button.addEventListener("click", () => show(button.dataset.view)));

document.addEventListener("click", async (event) => {
  const modelId = event.target.dataset?.downloadModel;
  if (modelId) {
    setStatus("Downloading model file");
    await api("/api/models/download", { method: "POST", body: JSON.stringify({ model_id: modelId }) });
    await loadModels();
    setStatus("Model ready");
  }
  const datasetId = event.target.dataset?.dataset;
  if (datasetId) await openDataset(datasetId);
  const assetId = event.target.dataset?.saveCaption;
  if (assetId) {
    const caption = $(`[data-caption="${assetId}"]`).value;
    await api(`/api/assets/${assetId}/caption`, { method: "PUT", body: JSON.stringify({ caption }) });
    setStatus("Caption saved");
  }
});

$("#datasetForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = new FormData(event.target);
  await api("/api/datasets", { method: "POST", body: data });
  event.target.reset();
  await loadDatasets();
});

$("#autoCaptionBtn").addEventListener("click", async () => {
  if (!state.selectedDataset) return;
  const result = await api(`/api/datasets/${state.selectedDataset}/auto-caption`, {
    method: "POST",
    body: JSON.stringify({ identity_token: $("#captionIdentity").value || "CHARACTER_TOKEN" }),
  });
  await openDataset(state.selectedDataset);
  setStatus(`Annotated ${result.updated} assets${result.errors?.length ? `, ${result.errors.length} fallback captions used` : ""}`);
});

$("#generateForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = formJson(event.target);
  const file = $("#referenceImage").files[0];
  if (payload.mode === "image_to_video" && file) {
    const upload = new FormData();
    upload.append("file", file);
    const result = await api("/api/uploads/reference-image", { method: "POST", body: upload });
    payload.image_path = result.path;
  }
  const result = await api("/api/inference", { method: "POST", body: JSON.stringify(payload) });
  setStatus(`Generation queued as job #${result.job_id}`);
});

$("#trainingForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const result = await api("/api/training", { method: "POST", body: JSON.stringify(formJson(event.target)) });
  setStatus(`Training queued as job #${result.job_id}`);
});

$("#clearHistoryBtn").addEventListener("click", async () => {
  await api("/api/history", { method: "DELETE", body: "{}" });
  await loadHistory();
});

bootstrap().catch((error) => setStatus(error.message));
