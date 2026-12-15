const DISPLACEMENT = [[212, 235, 227], [143, 203, 189], [65, 143, 145], [35, 91, 119], [23, 47, 87]];
const ERROR = [[247, 230, 204], [241, 191, 127], [218, 129, 93], [169, 76, 86], [100, 38, 66]];
export const BANDS = ["#00796b", "#2366ad", "#6957b2", "#a44776", "#ad5421"];

function palette(stops) {
  return Array.from({length: 128}, (_, i) => {
    const position = i / 127 * (stops.length - 1);
    const phase = Math.min(stops.length - 2, Math.floor(position));
    const weight = position - phase;
    const rgb = stops[phase].map((value, channel) => Math.round(value + weight * (stops[phase + 1][channel] - value)));
    return `rgb(${rgb.join(",")})`;
  });
}

export function begin(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const pixelWidth = Math.max(1, Math.round(width * ratio));
  const pixelHeight = Math.max(1, Math.round(height * ratio));
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

export function transform(points, width, height) {
  const xs = points.map(([x]) => x);
  const zs = points.map(([, z]) => z);
  const xlo = Math.min(...xs), xhi = Math.max(...xs);
  const zlo = Math.min(...zs), zhi = Math.max(...zs);
  const scale = Math.min((width - 32) / (xhi - xlo), (height - 32) / (zhi - zlo));
  return ([x, z]) => [width / 2 + (x - (xlo + xhi) / 2) * scale, height / 2 - (z - (zlo + zhi) / 2) * scale];
}

export function outline(ctx, boundary, points, style, dashed = false) {
  ctx.beginPath();
  for (const [a, b] of boundary) {
    ctx.moveTo(...points[a]);
    ctx.lineTo(...points[b]);
  }
  ctx.strokeStyle = style;
  ctx.lineWidth = 1;
  ctx.setLineDash(dashed ? [3, 3] : []);
  ctx.stroke();
  ctx.setLineDash([]);
}

export function project([x, , z]) {
  return [x, z];
}

export function displaced([x, z], vector, fraction) {
  return [x + fraction * vector[0], z + fraction * vector[2]];
}

function norm(vector) {
  return Math.hypot(...vector);
}

function centroidMagnitude(field, [a, b, c]) {
  return norm(field[a].map((value, axis) => (value + field[b][axis] + field[c][axis]) / 3));
}

export function displacementColors(slice) {
  const limit = displacementLimit(slice.fem, slice.gnn);
  const colorAt = palette(DISPLACEMENT);
  return {limit, colors: slice.triangles.map(triangle => magnitudeColor(centroidMagnitude(slice.gnn, triangle), limit, colorAt))};
}

function displacementLimit(fem, gnn) {
  return Math.ceil(Math.max(...fem.map(norm), ...gnn.map(norm)));
}

function magnitudeColor(value, limit, colors) {
  return colors[Math.min(colors.length - 1, Math.round(value / limit * (colors.length - 1)))];
}

export function fillTriangles(ctx, triangles, points, colors) {
  ctx.lineJoin = "round";
  ctx.lineWidth = 0.6;
  triangles.forEach(([a, b, c], i) => {
    ctx.beginPath();
    ctx.moveTo(...points[a]);
    ctx.lineTo(...points[b]);
    ctx.lineTo(...points[c]);
    ctx.closePath();
    ctx.fillStyle = colors[i];
    ctx.strokeStyle = colors[i];
    ctx.fill();
    ctx.stroke();
  });
}

export function makeComparison(slice, canvases) {
  const {base, fem, gnn, triangles, boundary} = slice;
  const error = gnn.map((u, i) => u.map((value, axis) => value - fem[i][axis]));
  const displacementMax = displacementLimit(fem, gnn);
  const errorMax = Math.ceil(Math.max(...error.map(norm)));
  const extents = [...base, ...base.map((p, i) => displaced(p, fem[i], 1)), ...base.map((p, i) => displaced(p, gnn[i], 1))];
  const panels = [
    {canvas: canvases[0], shape: fem, field: fem, limit: displacementMax, colors: palette(DISPLACEMENT)},
    {canvas: canvases[1], shape: gnn, field: gnn, limit: displacementMax, colors: palette(DISPLACEMENT)},
    {canvas: canvases[2], shape: fem, field: error, limit: errorMax, colors: palette(ERROR)},
  ].map(panel => ({...panel, magnitudes: triangles.map(triangle => centroidMagnitude(panel.field, triangle))}));

  function draw(fraction) {
    for (const {canvas, shape, magnitudes, limit, colors} of panels) {
      const {ctx, width, height} = begin(canvas);
      const screen = transform(extents, width, height);
      const rest = base.map(screen);
      const positions = base.map((point, i) => screen(displaced(point, shape[i], fraction)));
      fillTriangles(ctx, triangles, positions, magnitudes.map(value => magnitudeColor(value * fraction, limit, colors)));
      outline(ctx, boundary, positions, "#29494caa");
      if (fraction > 0) outline(ctx, boundary, rest, "#36565e99", true);
    }
  }

  return {draw, displacementMax, errorMax};
}

export function dot(ctx, [x, y], radius, fill, stroke) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

function arrow(ctx, start, end) {
  const [x, y] = end;
  const angle = Math.atan2(y - start[1], x - start[0]);
  ctx.beginPath();
  ctx.moveTo(...start);
  ctx.lineTo(x, y);
  for (const offset of [-0.45, 0.45]) {
    ctx.moveTo(x - 9 * Math.cos(angle + offset), y - 9 * Math.sin(angle + offset));
    ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#12665d";
  ctx.lineCap = "round";
  ctx.lineWidth = 3;
  ctx.stroke();
}

export function makeGraph(canvas, slice, nodes) {
  const extents = [...slice.base];
  for (const node of nodes) {
    const point = project(node.point);
    extents.push(point, displaced(point, node.displacement, 5), ...node.neighbors.map(edge => project(edge.point)));
  }
  const maxWeight = Math.max(...nodes.flatMap(node => node.neighbors.flatMap(edge => edge.weights)));
  let hitPoints = [];

  function draw(node, step, layer, selected) {
    const {ctx, width, height} = begin(canvas);
    const screen = transform(extents, width, height);
    const positions = slice.base.map(screen);
    const center = screen(project(node.point));
    ctx.lineCap = "round";
    if (step === 0) {
      ctx.beginPath();
      for (const [a, b, c] of slice.triangles) {
        ctx.moveTo(...positions[a]);
        ctx.lineTo(...positions[b]);
        ctx.lineTo(...positions[c]);
        ctx.closePath();
      }
      ctx.strokeStyle = "#a3b8ac70";
      ctx.lineWidth = 0.48;
      ctx.stroke();
    }
    outline(ctx, slice.boundary, positions, "#91aaa1");
    hitPoints = [];
    if (step === 1 || step === 2) {
      hitPoints = node.neighbors.map(edge => screen(project(edge.point)));
      const order = hitPoints.map((_, i) => i).filter(i => i !== selected);
      if (selected >= 0) order.push(selected);
      for (const i of order) {
        const edge = node.neighbors[i];
        const thickness = step === 2 ? 0.8 + 6 * edge.weights[layer] / maxWeight : 1.5;
        ctx.beginPath();
        ctx.moveTo(...center);
        ctx.lineTo(...hitPoints[i]);
        ctx.strokeStyle = BANDS[edge.band];
        ctx.lineWidth = thickness;
        ctx.globalAlpha = i === selected ? 1 : 0.67;
        ctx.stroke();
        ctx.globalAlpha = 1;
        dot(ctx, hitPoints[i], i === selected ? 6 : 3.6, BANDS[edge.band], "#fffefa");
      }
    }
    if (step === 3) arrow(ctx, center, screen(displaced(project(node.point), node.displacement, 5)));
    dot(ctx, center, 6.5, "#17252b", "#fffefa");
  }

  function hit(x, y) {
    let index = -1;
    let nearest = 14;
    hitPoints.forEach(([cx, cy], i) => {
      const distance = Math.hypot(x - cx, y - cy);
      if (distance < nearest) {
        nearest = distance;
        index = i;
      }
    });
    return index;
  }

  return {draw, hit};
}
