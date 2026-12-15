import {BANDS, begin, displaced, displacementColors, dot, fillTriangles, outline, project, transform} from "../plots.js";

export const chapters = [
  {start: 0, preview: 0},
  {start: .20, preview: .38},
  {start: .42, preview: .48},
  {start: .78, preview: 1},
];

const clamp = value => Math.min(1, Math.max(0, value));
const mix = (a, b, fraction) => a + (b - a) * fraction;
const ease = value => value * value * (3 - 2 * value);

export function sceneAt(progress, layers) {
  const index = chapters.findLastIndex(({start}) => progress >= start);
  const end = chapters[index + 1]?.start ?? 1;
  const phase = clamp((progress - chapters[index].start) / (end - chapters[index].start));
  const atBlock = Math.min(1 - Number.EPSILON * 4, phase) * layers;
  return {index, phase, layer: Math.floor(atBlock), blockPhase: atBlock % 1};
}

function drawMesh(ctx, triangles, points, alpha) {
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  for (const [a, b, c] of triangles) {
    ctx.moveTo(...points[a]);
    ctx.lineTo(...points[b]);
    ctx.lineTo(...points[c]);
    ctx.closePath();
  }
  ctx.strokeStyle = "#8caaa0";
  ctx.lineWidth = .63;
  ctx.stroke();
  ctx.globalAlpha = 1;
}

function drawEdges(ctx, node, center, screen, scene, maxWeight) {
  const {index, phase, layer, blockPhase} = scene;
  node.neighbors.forEach((edge, i) => {
    const point = screen(project(edge.point));
    const reveal = index === 1 ? ease(clamp((phase - edge.band * .10) * 3)) : 1;
    const weight = edge.weights[layer];
    const startWidth = layer === 0 ? 1.5 : .7 + 5.5 * edge.weights[layer - 1] / maxWeight;
    const width = index === 2 ? mix(startWidth, .7 + 5.5 * weight / maxWeight, ease(clamp(blockPhase * 5))) : 1.5;
    const color = BANDS[edge.band];

    ctx.globalAlpha = .75 * reveal;
    ctx.beginPath();
    ctx.moveTo(...point);
    ctx.lineTo(...center);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
    ctx.globalAlpha = reveal;
    dot(ctx, point, 4, color, "#fffefa");

    if (index === 2) {
      const delay = i % 4 * .045;
      const travel = clamp((blockPhase - delay) / .78);
      ctx.globalAlpha = Math.sin(Math.PI * travel) * .95;
      dot(ctx, point.map((coordinate, axis) => mix(coordinate, center[axis], travel)),
        2.3 + 3 * weight / maxWeight, color, "#fffefa");
    }
    ctx.globalAlpha = 1;
  });
}

export function createAnimation(canvas, data) {
  const {slice, nodes} = data;
  const {base, triangles, boundary, gnn} = slice;
  const {limit, colors} = displacementColors(slice);
  const extents = [...base, ...base.map((point, i) => displaced(point, gnn[i], 1))];
  for (const node of nodes) {
    extents.push(...node.neighbors.map(edge => project(edge.point)));
  }
  const maxWeight = Math.max(...nodes.flatMap(node => node.neighbors.flatMap(edge => edge.weights)));

  function draw(node, scene) {
    const {ctx, width, height} = begin(canvas);
    const fit = transform(extents, width, height);
    const seed = project(node.point);
    const {index, phase, blockPhase} = scene;
    const focus = index === 1 ? ease(phase) : index === 2 ? ease(clamp((1 - phase) * 7)) : 0;
    const anchor = fit(seed);
    const scale = 1 + .65 * focus;
    const target = [mix(anchor[0], width / 2, focus * .7), mix(anchor[1], height / 2, focus * .7)];
    const screen = point => fit(point).map((coordinate, axis) => target[axis] + (coordinate - anchor[axis]) * scale);
    const rest = base.map(screen);
    const center = screen(seed);
    ctx.lineCap = "round";

    if (index === 3) {
      const fraction = ease(phase);
      const positions = base.map((point, i) => screen(displaced(point, gnn[i], fraction)));
      ctx.globalAlpha = .25 + .75 * fraction;
      fillTriangles(ctx, triangles, positions, colors);
      ctx.globalAlpha = 1;
      outline(ctx, boundary, rest, "#59716e", true);
      outline(ctx, boundary, positions, "#36565e");
      dot(ctx, screen(displaced(seed, node.displacement, fraction)), 6, "#17252b", "#fffefa");
      return;
    }

    drawMesh(ctx, triangles, rest, index === 0 ? .60 : mix(.60, .19, index === 1 ? phase : 1));
    outline(ctx, boundary, rest, "#6b8880");
    if (index === 1 || index === 2) drawEdges(ctx, node, center, screen, scene, maxWeight);

    if (index === 2) {
      const arrival = clamp((blockPhase - .62) / .38);
      ctx.globalAlpha = Math.sin(Math.PI * arrival) * .34;
      dot(ctx, center, 8 + 24 * arrival, "#12665d");
      ctx.globalAlpha = 1;
    }
    dot(ctx, center, 6.8, "#17252b", "#fffefa");
  }

  return {draw, limit};
}
