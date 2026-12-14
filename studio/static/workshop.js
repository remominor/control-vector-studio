const element = id => document.getElementById(id);
const inspection = element("inspection");
const transfer = element("transfer");
const message = element("workshop-message");
const maskMessage = element("mask-messages");
let artifact;

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Invalid request.");
  return data;
}

function inspect(data) {
  const metadata = [
    ["SHA-256", data.sha256],
    ["Model hint", data.model_hint ?? "Unspecified"],
    ["Embedding width", data.width],
    ["Declared layers", data.declared_layers ?? "Unspecified"],
    ["Gaps in stored layers", data.gaps.map(([start, end]) => start === end ? start : `${start}–${end}`).join(", ") || "None"],
  ];
  element("metadata").replaceChildren(...metadata.flatMap(([label, value]) => {
    const term = document.createElement("dt");
    const definition = document.createElement("dd");
    term.textContent = label;
    definition.textContent = value;
    return [term, definition];
  }));
  element("layers").replaceChildren(...data.layers.map(layer => {
    const row = document.createElement("tr");
    for (const value of [layer.layer, layer.width, layer.type, layer.norm?.toPrecision(5) ?? "Unavailable"]) {
      row.insertCell().textContent = value;
    }
    return row;
  }));
  element("start").value = data.layers[0].layer;
  element("end").value = data.layers.at(-1).layer;
  element("export").disabled = !data.maskable;
  maskMessage.textContent = data.maskable ? "The export zeros all stored directions outside the selected range."
    : "Layer masking supports F32 and F16 direction tensors.";
  inspection.hidden = false;
}

element("inspect").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  inspection.hidden = true;
  transfer.hidden = true;
  artifact = undefined;
  message.textContent = "Inspecting vector…";
  try {
    artifact = await request("/api/workshop/import", {
      method: "POST",
      headers: {"Content-Type": "application/octet-stream", "X-Studio-Action": "import-vector"},
      body: element("source").files[0],
    });
    inspect(artifact);
    message.textContent = "GGUF inspected.";
  } catch (error) {
    message.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

element("mask").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  element("inspect").querySelector("button").disabled = true;
  transfer.hidden = true;
  maskMessage.textContent = "Exporting masked vector…";
  try {
    const result = await request(`/api/workshop/${artifact.sha256}/mask`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({start: element("start").valueAsNumber, end: element("end").valueAsNumber}),
    });
    element("download").href = result.download;
    transfer.hidden = false;
    maskMessage.textContent = `Exported layers ${result.start}–${result.end}. SHA-256 ${result.sha256}`;
  } catch (error) {
    maskMessage.textContent = error.message;
  } finally {
    button.disabled = false;
    element("inspect").querySelector("button").disabled = false;
  }
});
