import {BANDS} from "../plots.js";
import {chapters, createAnimation, sceneAt} from "./animation.js";
import {story} from "./strings.js";

const id = name => document.getElementById(name);
const checkbox = id("language");
const button = id("play");
const timeline = id("timeline");
const node = id("node");
const canvas = id("story-view");
const prefersReduced = matchMedia("(prefers-reduced-motion: reduce)");
const duration = 17000;
let locale = "en";
let progress = 0;
let frame = 0;
let visibleScene = "";
let data, animation;

const text = () => story[locale];
const number = (value, digits = 0) => value.toLocaleString(locale, {
  minimumFractionDigits: digits,
  maximumFractionDigits: digits,
});
const currentNode = () => data.nodes[Number(node.value)];

function updateButton() {
  const key = prefersReduced.matches ? "nextChapter" :
    frame ? "pause" : progress === 1 ? "replay" : progress > 0 ? "resume" : "playStory";
  const label = text()[key];
  if (button.textContent !== label) button.textContent = label;
}

function pause() {
  cancelAnimationFrame(frame);
  frame = 0;
  updateButton();
}

function jump(index) {
  pause();
  seek(chapters[index].preview);
}

function renderFacts(rows) {
  id("facts").replaceChildren(...rows.map(([label, value]) => {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    row.append(term, detail);
    return row;
  }));
}

function renderLegend(index) {
  const t = text();
  const legend = id("legend");
  if (index === 3) {
    const ramp = document.createElement("span");
    ramp.className = "ramp displacement-ramp";
    legend.replaceChildren(t.displacement, "0", ramp, `${number(animation.limit)} ${t.mm}`);
  } else if (index > 0) {
    legend.replaceChildren(...BANDS.map((color, band) => {
      const label = document.createElement("span");
      const mark = document.createElement("i");
      mark.style.background = color;
      label.append(mark, t.band(band + 1));
      return label;
    }));
  } else {
    legend.replaceChildren(t.nodeOption(currentNode().id));
  }
}

function renderScene({index, layer}) {
  const t = text();
  const selected = currentNode();
  id("chapter-label").textContent = index === 2 ?
    t.blockProgress(layer + 1, data.layers) : t.names[index];
  const title = id("chapter-title");
  const description = id("chapter-text");
  if (title.textContent !== t.titles[index]) title.textContent = t.titles[index];
  if (description.textContent !== t.descriptions[index]) description.textContent = t.descriptions[index];
  id("chapter-note").textContent = t.notes[index];
  for (const [i, chapter] of [...id("chapters").children].entries()) {
    chapter.setAttribute("aria-pressed", i === index);
  }

  const features = Object.values(selected.features).reduce((count, values) => count + values.length, 0);
  const pressure = `${number(data.pressureLv, 1)} / ${number(data.pressureRv, 1)} ${t.pressureUnit}`;
  const rows = [
    [[t.vertices, number(data.meshNodes)], [t.features, number(features)]],
    [[t.incoming, number(selected.neighbors.length)], [t.distances, number(BANDS.length)]],
    [[t.strongest, `${number(Math.max(...selected.neighbors.map(edge => edge.weights[layer])) * 100, 1)}%`],
      [t.ventricularLoad, pressure]],
    [[t.selectedDisplacement, `${number(Math.hypot(...selected.displacement), 2)} ${t.mm}`],
      [t.ventricularLoad, pressure]],
  ];
  renderFacts(rows[index]);
  renderLegend(index);
}

function seek(value) {
  progress = value;
  timeline.value = Math.round(value * 1000);
  const percent = `${number(Math.round(value * 100))}%`;
  const output = id("progress");
  if (output.value !== percent) output.value = percent;
  timeline.setAttribute("aria-valuetext", percent);
  const scene = sceneAt(value, data.layers);
  const key = `${locale}/${node.value}/${scene.index}/${scene.index === 2 ? scene.layer : ""}`;
  if (visibleScene !== key) {
    visibleScene = key;
    renderScene(scene);
  }
  animation.draw(currentNode(), scene);
  updateButton();
}

function translate() {
  const t = text();
  document.documentElement.lang = locale;
  document.title = t.pageTitle;
  for (const element of document.querySelectorAll("[data-text]")) element.textContent = t[element.dataset.text];
  for (const element of document.querySelectorAll("[data-aria]")) element.setAttribute("aria-label", t[element.dataset.aria]);
  if (!data) return;
  const selected = node.value || "0";
  node.replaceChildren(...data.nodes.map((value, i) => new Option(t.nodeOption(value.id), i)));
  node.value = selected;
  for (const [i, chapter] of [...id("chapters").children].entries()) chapter.textContent = t.names[i];
  seek(progress);
}

function play() {
  if (prefersReduced.matches) {
    jump((sceneAt(progress, data.layers).index + 1) % chapters.length);
    return;
  }
  if (frame) {
    pause();
    return;
  }
  const initial = progress === 1 ? 0 : progress;
  const start = performance.now();
  function tick(now) {
    const value = Math.min(1, initial + (now - start) / duration);
    frame = value < 1 ? requestAnimationFrame(tick) : 0;
    seek(value);
  }
  frame = requestAnimationFrame(tick);
  updateButton();
}

try {
  if (localStorage.getItem("heart-demo-lang") === "ru") locale = "ru";
} catch {
  // Translation remains available without storage.
}
checkbox.checked = locale === "ru";
checkbox.addEventListener("change", () => {
  locale = checkbox.checked ? "ru" : "en";
  try {
    localStorage.setItem("heart-demo-lang", locale);
  } catch {
    // The current page still uses the selected language.
  }
  translate();
});
translate();

async function start() {
  const response = await fetch("../data/heart-10.json");
  if (!response.ok) throw new Error(`Heart data: HTTP ${response.status}`);
  const payload = await response.json();
  animation = createAnimation(canvas, payload);
  data = payload;
  id("chapters").replaceChildren(...chapters.map((_, index) => {
    const chapter = document.createElement("button");
    chapter.type = "button";
    chapter.addEventListener("click", () => jump(index));
    return chapter;
  }));
  translate();
  id("status").hidden = true;
  for (const control of [button, timeline, node]) control.disabled = false;
  button.addEventListener("click", play);
  timeline.addEventListener("input", () => {
    pause();
    seek(Number(timeline.value) / 1000);
  });
  node.addEventListener("change", () => seek(progress));
  prefersReduced.addEventListener("change", pause);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
  const resize = new ResizeObserver(() => seek(progress));
  resize.observe(canvas);
}

start().catch(error => {
  console.error(error);
  const status = id("status");
  status.dataset.text = "failure";
  status.textContent = text().failure;
  status.hidden = false;
});
