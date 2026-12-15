import {messages} from "./i18n.js";
import {BANDS, makeComparison, makeGraph} from "./plots.js";

const byId = id => document.getElementById(id);
const language = byId("language");
const state = {locale: "en", step: 0, node: 0, layer: 0, edge: 0, playback: 0};
let data, comparison, graph;
const canvases = ["fem-view", "gnn-view", "error-view", "graph-view"].map(byId);
const [femView, gnnView, errorView, graphView] = canvases;
const stepButtons = [...document.querySelectorAll("[data-step]")];
const play = byId("play");
const morph = byId("morph");
const nodeSelect = byId("node");
const layerSelect = byId("layer");
const neighborSelect = byId("neighbor");
const previous = byId("previous");
const next = byId("next");
const status = byId("status");
const translation = () => messages[state.locale];

function number(value, digits = 0) {
  return new Intl.NumberFormat(state.locale, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

function applyLanguage() {
  const t = translation();
  document.documentElement.lang = state.locale;
  document.title = t.pageTitle;
  for (const element of document.querySelectorAll("[data-text]")) {
    element.textContent = t[element.dataset.text];
  }
  for (const element of document.querySelectorAll("[data-aria]")) {
    element.setAttribute("aria-label", t[element.dataset.aria]);
  }
  if (data) {
    renderSummary();
    fillSelect(nodeSelect, data.nodes.map(node => t.nodeOption(node.id)), state.node);
    fillSelect(layerSelect, Array.from({length: data.layers}, (_, i) => t.block(i + 1)), state.layer);
    renderInspector();
  }
  updatePlaybackLabel();
}

function renderSummary() {
  const t = translation();
  byId("pressure").textContent = `${number(data.pressureLv, 1)} ${t.pressureUnit}`;
  byId("relative-error").textContent = `${number(data.relativeError * 100, 1)}%`;
  byId("speed").textContent = `${number(data.speed[0] / data.speed[1])}×`;
  byId("volumes").textContent = t.volumes(...data.volumes.map(value => number(value, 1)));
  byId("benchmark").textContent = t.benchmark(number(data.speed[0], 1), number(data.speed[1], 2));
  byId("fem-scale").textContent = byId("gnn-scale").textContent = `${number(comparison.displacementMax)} ${t.mm}`;
  byId("error-scale").textContent = `${number(comparison.errorMax)} ${t.mm}`;
}

function fillSelect(select, labels, index) {
  select.replaceChildren(...labels.map((label, i) => new Option(label, i)));
  select.value = index;
}

function vector(values) {
  return values.map(value => number(value, 2)).join(" / ");
}

function renderDetails(rows) {
  const list = document.createElement("dl");
  for (const [label, value] of rows) {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = value;
    row.append(term, description);
    list.append(row);
  }
  byId("step-details").replaceChildren(list);
}

function renderInspector() {
  const t = translation();
  const node = data.nodes[state.node];
  const edge = node.neighbors[state.edge];
  const edgeStage = state.step === 1 || state.step === 2;
  byId("step-title").textContent = t.stageTitles[state.step];
  const description = t.stageText[state.step](state.step === 1 ? node.neighbors.length : data.heads);
  if (byId("step-description").textContent !== description) byId("step-description").textContent = description;
  byId("neighbor-control").hidden = !edgeStage;
  byId("layer-control").hidden = state.step !== 2;
  graphView.classList.toggle("inspectable", edgeStage);
  const bands = byId("bands");
  bands.hidden = !edgeStage;
  if (edgeStage) {
    const swatches = BANDS.map((color, band) => {
      const label = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.style.background = color;
      label.append(swatch, t.band(band + 1));
      return label;
    });
    bands.replaceChildren(...swatches);
    fillSelect(neighborSelect, node.neighbors.map((neighbor, index) => t.edgeOption(index + 1, neighbor.id)), state.edge);
  }
  for (const [i, button] of stepButtons.entries()) button.setAttribute("aria-pressed", i === state.step);
  previous.disabled = state.step === 0;
  next.disabled = state.step === stepButtons.length - 1;

  if (state.step === 0) {
    const {position, fiber, sheet, laplace} = node.features;
    const values = [position, fiber, sheet, laplace];
    renderDetails(t.featureRows.map((label, i) => [label, vector(values[i])]));
  } else if (edgeStage) {
    const rows = [
      [t.edgeNode, String(edge.id)],
      [t.edgeBand, t.band(edge.band + 1)],
      [t.edgeDistance, `${number(edge.distance, 2)} ${t.mm}`],
    ];
    if (state.step === 2) {
      rows.push([t.edgeWeight, `${number(edge.weights[state.layer] * 100, 2)}%`]);
      rows.push([t.load, `${number(data.pressureLv, 1)} / ${number(data.pressureRv, 1)} ${t.pressureUnit}`]);
    }
    renderDetails(rows);
  } else {
    renderDetails([
      [t.vector, `${vector(node.displacement)} ${t.mm}`],
      [t.magnitude, `${number(Math.hypot(...node.displacement), 2)} ${t.mm}`],
    ]);
  }
  drawGraph();
}

function drawGraph() {
  graph.draw(data.nodes[state.node], state.step, state.layer, state.edge);
}

function drawComparison() {
  byId("morph-value").textContent = `${number(Number(morph.value))}%`;
  comparison.draw(Number(morph.value) / 100);
}

function updatePlaybackLabel() {
  const key = state.playback ? "pause" : "play";
  play.dataset.text = key;
  play.textContent = translation()[key];
}

function pause() {
  cancelAnimationFrame(state.playback);
  state.playback = 0;
  updatePlaybackLabel();
}

function animate(timestamp, start, initial) {
  const progress = Math.min(1, (timestamp - start) / 2100);
  const current = Math.round(initial + progress * (100 - initial));
  if (current !== Number(morph.value)) {
    morph.value = current;
    drawComparison();
  }
  if (progress < 1) {
    state.playback = requestAnimationFrame(time => animate(time, start, initial));
  } else {
    pause();
  }
}

function setStep(step) {
  state.step = Math.max(0, Math.min(step, stepButtons.length - 1));
  renderInspector();
}

function setEdge(edge) {
  state.edge = edge;
  renderInspector();
}

try {
  language.checked = localStorage.getItem("heart-demo-lang") === "ru";
} catch {
  // The language toggle still works when storage is unavailable.
}
state.locale = language.checked ? "ru" : "en";
language.addEventListener("change", () => {
  state.locale = language.checked ? "ru" : "en";
  try {
    localStorage.setItem("heart-demo-lang", state.locale);
  } catch {
    // The in-page choice remains active.
  }
  applyLanguage();
});
applyLanguage();

async function start() {
  const response = await fetch("./data/heart-10.json");
  if (!response.ok) throw new Error(`Heart data: HTTP ${response.status}`);
  const payload = await response.json();
  comparison = makeComparison(payload.slice, [femView, gnnView, errorView]);
  graph = makeGraph(graphView, payload.slice, payload.nodes);
  data = payload;
  applyLanguage();
  status.hidden = true;
  for (const control of [play, morph, nodeSelect, ...stepButtons]) control.disabled = false;
  drawComparison();

  const observer = new ResizeObserver(() => {
    drawComparison();
    drawGraph();
  });
  for (const canvas of canvases) observer.observe(canvas);

  play.addEventListener("click", () => {
    if (state.playback) {
      pause();
      return;
    }
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      morph.value = Number(morph.value) === 100 ? 0 : 100;
      drawComparison();
      return;
    }
    if (Number(morph.value) === 100) morph.value = 0;
    drawComparison();
    const initial = Number(morph.value);
    state.playback = requestAnimationFrame(time => animate(time, time, initial));
    updatePlaybackLabel();
  });
  morph.addEventListener("input", () => {
    pause();
    drawComparison();
  });

  for (const button of stepButtons) button.addEventListener("click", () => setStep(Number(button.dataset.step)));
  previous.addEventListener("click", () => setStep(state.step - 1));
  next.addEventListener("click", () => setStep(state.step + 1));
  nodeSelect.addEventListener("change", () => {
    state.node = Number(nodeSelect.value);
    setEdge(0);
  });
  layerSelect.addEventListener("change", () => {
    state.layer = Number(layerSelect.value);
    renderInspector();
  });
  neighborSelect.addEventListener("change", () => setEdge(Number(neighborSelect.value)));
  graphView.addEventListener("click", event => {
    const bounds = graphView.getBoundingClientRect();
    const edge = graph.hit(event.clientX - bounds.left, event.clientY - bounds.top);
    if (edge >= 0) setEdge(edge);
  });
}

start().catch(error => {
  console.error(error);
  status.dataset.text = "failure";
  status.textContent = translation().failure;
  status.hidden = false;
});
