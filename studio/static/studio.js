const elements = Object.fromEntries(
  ["axes", "connection", "model", "backend", "profile", "profile-label", "evidence", "mode", "reset", "adopt-steering", "connect", "refresh", "count", "confirmed", "feedback"]
    .map(id => [id, document.getElementById(id)])
);
const rows = new Map();
const groups = new Map();
const statusLabels = {
  loaded: "Model loaded",
  unloaded: "Model unloaded",
  missing: "Model missing",
  unreachable: "Connection error",
  loading: "Model starting",
  available: "Ready to connect",
};

let state;
let profileId;
let entered = false;

function api(path) {
  return `/api/profiles/${encodeURIComponent(profileId)}/${path}`;
}

function backendLabel(name) {
  return {basalt: "Basalt", sensorybridge: "SensoryBridge", ik_llama: "ik_llama.cpp", gemma: "ik_llama.cpp"}[name] ?? "";
}
let draft = {};
let timer;
let busy = false;
let sending = false;
let error = "";
let queued = false;
let presets;
let presetMessage = "";
const presetFeedback = document.getElementById("preset-feedback");
const presetRows = [];

for (let slot = 1; slot <= 4; slot++) {
  const row = document.createElement("div");
  row.className = "preset";
  const name = document.createElement("span");
  name.className = "preset-name";
  name.textContent = `Preset ${slot}`;
  const description = document.createElement("small");
  name.append(description);
  row.append(name);
  for (const [label, action] of [["Save", savePreset], ["Load", loadPreset]]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.setAttribute("aria-label", `${label} preset ${slot}`);
    button.addEventListener("click", () => action(slot));
    row.append(button);
  }
  const [save, load] = row.querySelectorAll("button");
  presetRows.push({slot, save, load, description});
  document.getElementById("presets").append(row);
}

async function request(path, options) {
  const response = await fetch(path, {cache: "no-store", ...options});
  if (!response.ok) {
    const {detail} = await response.json().catch(() => ({}));
    throw new Error(typeof detail === "string" ? detail : `Request failed (HTTP ${response.status}).`);
  }
  return response.json();
}

function adopt(next, keepDraft = false) {
  state = next;
  if (!keepDraft) draft = {...next.strengths};
  const keys = new Set(next.axes.map(axis => axis.key));
  for (const [key, {row}] of rows) {
    if (!keys.has(key)) {
      row.remove();
      rows.delete(key);
    }
  }
  for (const axis of next.axes) {
    if (rows.has(axis.key)) continue;
    const row = document.querySelector("#axis-template").content.firstElementChild.cloneNode(true);
    const input = row.querySelector("input");
    const output = row.querySelector("output");
    input.id = `axis-${encodeURIComponent(axis.key)}`;
    output.setAttribute("for", input.id);
    row.querySelector("label").htmlFor = input.id;
    row.querySelector("label").textContent = axis.label;
    const [left, right] = row.querySelectorAll(".ends span");
    left.textContent = axis.left;
    right.textContent = axis.right;
    input.addEventListener("input", () => {
      const value = Number(input.value);
      if (value && !state.multi_axis) {
        for (const key of Object.keys(draft)) draft[key] = 0;
      }
      draft[axis.key] = value;
      schedule();
    });
    rows.set(axis.key, {row, input, output});
    if (!axis.group) {
      elements.axes.append(row);
      continue;
    }
    if (!groups.has(axis.group)) {
      const group = document.createElement("div");
      group.className = "axis-group";
      const advanced = document.createElement("details");
      const label = document.createElement("summary");
      label.textContent = "Debias and mean difference";
      advanced.append(label);
      group.append(advanced);
      elements.axes.append(group);
      groups.set(axis.group, {group, advanced});
    }
    const {group, advanced} = groups.get(axis.group);
    if (axis.advanced) advanced.append(row);
    else group.prepend(row);
  }
}

function render() {
  const loaded = state?.status === "loaded";
  const editable = loaded && !busy && !state.conflict && !state.uncertain;
  const pending = sending || queued;
  elements.model.textContent = state?.model ?? "";
  elements.backend.textContent = backendLabel(state?.backend);
  elements["profile"].disabled = busy || pending;
  elements.connection.dataset.state = state?.status ?? "offline";
  elements.connection.textContent = !entered && state?.status === "loaded"
    ? "Ready to connect" : statusLabels[state?.status] ?? "Checking model";
  elements.refresh.disabled = busy || pending;
  elements.connect.hidden = !["unloaded", "available", "loading"].includes(state?.status)
    && (entered || !["loaded", "unreachable"].includes(state?.status));
  elements.connect.disabled = busy || pending;
  elements.mode.textContent = state?.backend === "sensorybridge"
    ? "Ambient strengths persist across generations."
    : state?.multi_axis ? "Choose a direction and strength on any axis."
      : "One axis at a time until combined steering is verified.";
  const reset = state?.reset_strengths ?? Object.fromEntries(Object.keys(draft).map(key => [key, 0]));
  elements.reset.disabled = !editable || !Object.keys(draft).some(
    key => draft[key] !== reset[key] || state.strengths[key] !== reset[key]
  );

  const external = (state?.axes ?? []).filter(axis => axis.read_only && state.strengths[axis.key]);
  elements["adopt-steering"].hidden = state?.status !== "loaded" || external.length === 0;
  elements["adopt-steering"].disabled = busy || pending || !editable;

  const active = [];
  for (const axis of state?.axes ?? []) {
    const {row, input, output} = rows.get(axis.key);
    const value = draft[axis.key];
    const direction = value < 0 ? axis.left : axis.right;
    const strength = Math.abs(value).toString() + "%";
    input.min = axis.min ?? -100;
    input.max = axis.max ?? 100;
    input.value = value;
    input.disabled = !editable || axis.read_only || axis.missing.length > 0;
    input.setAttribute("aria-valuetext", value ? `${direction}, ${strength}` : "Off");
    output.textContent = value ? strength : "Off";
    row.dataset.side = value < 0 ? "left" : value > 0 ? "right" : "off";
    const missing = row.querySelector(".missing");
    missing.hidden = !axis.read_only && !axis.layers && axis.missing.length === 0;
    missing.textContent = axis.read_only ? "Managed outside Studio."
      : axis.layers ? `Layers ${axis.layers.join("–")}`
      : axis.missing.length ? `Vectors unavailable: ${axis.missing.join(", ")}` : "";
    if (state.strengths[axis.key]) active.push(axis);
  }
  elements.count.textContent = loaded && !state.conflict && !state.uncertain ? active.length : "—";
  elements.confirmed.replaceChildren();
  if (!loaded || state.conflict || state.uncertain || !active.length) {
    elements.confirmed.textContent = !loaded ? "Connect to view model steering."
      : state.conflict ? "An external vector configuration is active."
      : state.uncertain ? "Steering state needs confirmation."
      : "All steering axes are off.";
  } else {
    const list = document.createElement("ul");
    for (const axis of active) {
      const value = state.strengths[axis.key];
      const item = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = value < 0 ? axis.left : axis.right;
      const label = document.createElement("small");
      label.textContent = axis.label;
      name.append(label);
      const strength = document.createElement("span");
      strength.className = value > 0 ? "strength right" : "strength";
      strength.textContent = (Math.abs(value) / 100).toFixed(2);
      item.append(name, strength);
      list.append(item);
    }
    elements.confirmed.append(list);
  }

  elements.evidence.hidden = !state?.evidence;
  elements.evidence.textContent = state?.evidence ?? "";
  let message = error || state?.message || "";
  if (!message) {
    if (busy) message = "Checking llama-swap…";
    else if (pending) message = "Applying changes…";
    else if (state?.conflict) message = "Restore a studio-compatible vector configuration upstream, then refresh.";
    else if (state?.status === "missing") message = `${state.model} is absent from the llama-swap model list.`;
    else if (state?.status === "unloaded") message = "Connecting starts the model and may swap out another model.";
  }
  elements.feedback.textContent = message;
  elements.feedback.dataset.error = Boolean(error || state?.message || state?.conflict);
  for (const {slot, save, load, description} of presetRows) {
    const preset = presets?.[slot];
    const count = state?.axes.filter(axis => preset?.[axis.key]).length ?? 0;
    description.textContent = !presets ? "Unavailable"
      : !preset ? "Empty" : count === 1 ? "1 active control" : `${count} active controls`;
    save.disabled = !editable || pending || !presets;
    load.disabled = !editable || pending || !preset || (!state.multi_axis && count > 1);
  }
  presetFeedback.textContent = presetMessage;
}

async function savePreset(slot) {
  busy = true;
  presetMessage = "";
  render();
  try {
    presets = await request(api(`presets/${slot}`), {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({revision: state.revision}),
    });
    presetMessage = `Saved preset ${slot}.`;
  } catch (failure) {
    presetMessage = failure.message;
  } finally {
    busy = false;
    render();
  }
}

function loadPreset(slot) {
  const saved = presets[slot];
  draft = Object.fromEntries(state.axes.map(({key, read_only}) => [
    key, read_only ? state.strengths[key] : saved[key] ?? 0,
  ]));
  presetMessage = "";
  schedule(0);
}

async function refreshPresets() {
  try {
    presets = await request(api("presets"));
  } catch (failure) {
    presets = undefined;
    presetMessage = failure.message;
  }
  render();
}

async function refresh(connect = false) {
  if (busy || sending || queued) return;
  busy = true;
  error = "";
  presetMessage = "";
  render();
  try {
    if (connect || entered) {
      adopt(connect
        ? await request(api("connect"), {method: "POST", headers: {"X-Studio-Action": "connect"}})
        : await request(api("state")));
      entered = state.status === "loaded";
    } else {
      adopt({...await request(api("availability")), axes: [], strengths: {}});
    }
  } catch (failure) {
    error = failure.message;
    if (state) adopt({...state, status: "unreachable", strengths: Object.fromEntries(
      state.axes.map(axis => [axis.key, 0])
    )});
  } finally {
    await refreshPresets();
    busy = false;
    render();
  }
}

function schedule(delay = 220) {
  error = "";
  queued = true;
  clearTimeout(timer);
  timer = setTimeout(flush, delay);
  render();
}

async function flush() {
  if (sending || !queued) return;
  queued = false;
  sending = true;
  const strengths = {...draft};
  render();
  try {
    const next = await request(api("steering"), {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({strengths, revision: state.revision}),
    });
    adopt(next, queued);
  } catch (failure) {
    error = failure.message;
    busy = true;
    queued = false;
    clearTimeout(timer);
    try {
      adopt(await request(api("state")));
    } catch {
      adopt({...state, uncertain: true});
    }
  } finally {
    sending = false;
    busy = false;
    render();
    if (queued) schedule(0);
  }
}

elements.refresh.addEventListener("click", () => refresh());
elements.connect.addEventListener("click", () => refresh(true));
elements["adopt-steering"].addEventListener("click", async () => {
  if (busy || sending) return;
  const external = state.axes.filter(axis => axis.read_only && state.strengths[axis.key]);
  const names = external.map(axis => `${axis.label} ${state.strengths[axis.key]}%`).join(", ");
  if (!window.confirm(
    `Take over the steering set outside Studio (${names})? Studio will then be able to change or reset these values.`
  )) return;
  busy = true;
  error = "";
  render();
  try {
    adopt(await request(api("adopt"), {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Studio-Action": "adopt"},
      body: JSON.stringify({revision: state.revision}),
    }), true);
  } catch (failure) {
    error = failure.message;
  } finally {
    busy = false;
    render();
  }
});

elements.reset.addEventListener("click", () => {
  draft = state.reset_strengths ? {...state.reset_strengths}
    : Object.fromEntries(Object.keys(draft).map(key => [key, 0]));
  schedule(0);
});

async function selectProfile(id) {
  profileId = id;
  entered = false;
  state = undefined;
  draft = {};
  presets = undefined;
  rows.clear();
  groups.clear();
  elements.axes.replaceChildren();
  await refresh();
}

elements.profile.addEventListener("change", () => {
  if (!busy && !sending && !queued) selectProfile(elements.profile.value);
});

try {
  const config = await request("/api/profiles");
  for (const {id, label} of config.profiles) elements.profile.add(new Option(label, id));
  elements.profile.value = config.default_profile;
  elements["profile-label"].hidden = config.profiles.length < 2;
  await selectProfile(config.default_profile);
} catch (failure) {
  error = failure.message;
  render();
}
