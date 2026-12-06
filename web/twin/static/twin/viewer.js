// Трёхмерная визуализация поверхности сетки и полей смещений (three.js).
// Данные: JSON из /geometry/<id>/surface.json или /simulation/<id>/field.json.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const box = document.getElementById("viewer");
const legend = document.getElementById("legend");
const TYPE_COLORS = { 0: 0xc9a27e, 1: 0xc0392b, 2: 0x2e6fb7, 3: 0x7f8c8d };  // эпи, ЛЖ, ПЖ, основание

// Палитра viridis (9 опорных точек) -- монотонная по светлоте, различима при печати в оттенках серого.
const VIRIDIS = [[68,1,84],[72,40,120],[62,74,137],[49,104,142],[38,130,142],
                 [31,158,137],[53,183,121],[110,206,88],[253,231,37]];
function viridis(t) {
  t = Math.min(1, Math.max(0, t)) * (VIRIDIS.length - 1);
  const i = Math.min(Math.floor(t), VIRIDIS.length - 2), f = t - i;
  return VIRIDIS[i].map((a, k) => (a + (VIRIDIS[i + 1][k] - a) * f) / 255);
}

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.localClippingEnabled = true;
const clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e4);   // срез по длинной оси
renderer.setPixelRatio(window.devicePixelRatio);
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xffffff);
const camera = new THREE.PerspectiveCamera(35, 1, 1, 5000);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
camera.add(sun); sun.position.set(1, 1, 2); scene.add(camera);

function resize() {
  const w = box.clientWidth, h = box.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}

const data = await (await fetch(box.dataset.url)).json();
const X0 = new Float32Array(data.coords), nV = X0.length / 3;
const geom = new THREE.BufferGeometry();
geom.setAttribute("position", new THREE.BufferAttribute(X0.slice(), 3));
geom.setIndex(data.faces);
const colors = new Float32Array(nV * 3);
geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
geom.computeVertexNormals();
const mesh = new THREE.Mesh(geom, new THREE.MeshStandardMaterial(
  { vertexColors: true, side: THREE.DoubleSide, roughness: 0.75, metalness: 0.0,
    clippingPlanes: [clip] }));
scene.add(mesh);

// «призрак» исходной формы
const ghostGeom = new THREE.BufferGeometry();
ghostGeom.setAttribute("position", new THREE.BufferAttribute(X0, 3));
ghostGeom.setIndex(data.faces);
const ghost = new THREE.Mesh(ghostGeom, new THREE.MeshBasicMaterial(
  { color: 0x888888, wireframe: true, transparent: true, opacity: 0.08, clippingPlanes: [clip] }));

// камера по габаритам
geom.computeBoundingSphere();
const rad = geom.boundingSphere.radius;
// вид спереди: длинная ось (z) вертикальна, ЛЖ слева, ПЖ справа
camera.position.set(0, -2.4 * rad, 1.7 * rad); camera.up.set(0, 0, 1);
let zmin = Infinity, zmax = -Infinity;
for (let i = 2; i < X0.length; i += 3) { zmin = Math.min(zmin, X0[i]); zmax = Math.max(zmax, X0[i]); }
controls.target.set(0, 0, 0); controls.update();

function colorByType() {
  // цвет вершины -- по типу первой содержащей её грани
  const ft = data.face_type, f = data.faces;
  for (let k = 0; k < ft.length; k++) {
    const c = new THREE.Color(TYPE_COLORS[ft[k]] ?? 0x999999);
    for (let j = 0; j < 3; j++) { const v = f[3 * k + j]; colors.set([c.r, c.g, c.b], 3 * v); }
  }
  legend.innerHTML = Object.entries(data.face_type_names).map(([t, n]) =>
    `<span><i style="background:#${(TYPE_COLORS[t] ?? 0x999999).toString(16).padStart(6, "0")}"></i>${n}</span>`).join("");
}

function update() {
  const pos = geom.attributes.position.array;
  const cut = document.getElementById("cut");
  if (cut) {
    const t = parseFloat(cut.value);                 // 1 -- без среза
    clip.constant = t >= 0.999 ? 1e4 : zmin + t * (zmax - zmin) + 1e-3;
  }
  if (box.dataset.mode !== "simulation") {
    colorByType();
  } else {
    const name = document.getElementById("field").value;
    const scale = parseFloat(document.getElementById("scale").value);
    document.getElementById("scale_v").textContent = scale.toFixed(1);
    const U = data.fields.emu, F = data.fields[name];
    const norms = A => { const m = new Float32Array(nV);
      for (let i = 0; i < nV; i++) m[i] = Math.hypot(A[3 * i], A[3 * i + 1], A[3 * i + 2]); return m; };
    const p98 = m => Float32Array.from(m).sort()[Math.floor(0.98 * (nV - 1))];
    const mag = norms(F);
    const vtrue = mag.reduce((a, b) => Math.max(a, b), 0);
    // шкала по 98-му перцентилю; у смещений эмулятора и КЭА -- общая, чтобы их можно было сравнивать
    let vmax = p98(mag);
    if (name !== "err" && data.fields.fea) vmax = Math.max(p98(norms(U)), p98(norms(data.fields.fea)));
    // форма: смещения выбранного решения (для поля ошибки -- эмулятор)
    const D = name === "err" ? U : F;
    for (let i = 0; i < 3 * nV; i++) pos[i] = X0[i] + scale * D[i];
    for (let i = 0; i < nV; i++) colors.set(viridis(mag[i] / (vmax || 1)), 3 * i);
    const title = { emu: "|u| эмулятора", fea: "|u| КЭА", err: "|û − u|" }[name];
    legend.innerHTML = `<span class="bar"></span><span>0</span><span>${title}, мм</span><span>${vmax.toFixed(2)} (p98; max ${vtrue.toFixed(2)})</span>`;
    ghost.visible = document.getElementById("ghost").checked;
    if (!ghost.parent) scene.add(ghost);
  }
  geom.attributes.position.needsUpdate = true;
  geom.attributes.color.needsUpdate = true;
  geom.computeVertexNormals();
  if (typeof render === "function") render();
}

for (const id of ["field", "scale", "ghost", "cut"]) {
  const e = document.getElementById(id);
  if (e) e.addEventListener("input", update);
}
// перерисовка только по событию: не загружает процессор, на котором идут расчёты
const render = () => renderer.render(scene, camera);
controls.addEventListener("change", render);
window.addEventListener("resize", () => { resize(); render(); });
resize(); update(); render();
