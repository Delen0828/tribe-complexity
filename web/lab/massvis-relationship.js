'use strict';

const $ = id => document.getElementById(id);
const number = new Intl.NumberFormat();
const format = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : '—';

function svgElement(parent, tag, attrs, content) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (content !== undefined) element.textContent = content;
  parent.append(element);
  return element;
}

function horizontalTicks(low, high, target) {
  if (low === high) {
    low -= 0.5;
    high += 0.5;
  }
  const interval = (high - low) / target;
  const magnitude = 10 ** Math.floor(Math.log10(interval));
  const step = [1, 2, 5, 10].find(factor => factor * magnitude >= interval) * magnitude;
  const start = Math.floor(low / step);
  const end = Math.ceil(high / step);
  return Array.from({length: end - start + 1}, (_, i) => (start + i) * step);
}

function drawScatter({label, unit, points, fit}) {
  const svg = $('scatter');
  const width = svg.clientWidth;
  const height = svg.clientHeight;
  const left = 55, right = width - 18, top = 16, bottom = height - 52;
  const values = points.map(point => point.x);
  const min = Math.min(...values), max = Math.max(...values);
  const ticks = horizontalTicks(unit === '%' ? 0 : min, max, width < 470 ? 5 : 8);
  const low = ticks[0], high = ticks.at(-1);
  const atX = value => left + (value - low) / (high - low) * (right - left);
  const atY = value => bottom - value / 100 * (bottom - top);
  const plotLabel = `${label}${unit ? ` (${unit})` : ''}`;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.replaceChildren();
  svgElement(svg, 'title', {id: 'scatter-title'}, `Perceived complexity versus ${label}`);
  const description = `${number.format(points.length)} MASSVIS visualizations. ${plotLabel} on the horizontal axis and perceived complexity out of 100 on the vertical axis.`;
  svgElement(svg, 'desc', {id: 'scatter-description'}, fit ? `${description} A least-squares line shows the fitted relationship.` : description);

  for (const tick of [0, 20, 40, 60, 80, 100]) {
    const y = atY(tick);
    svgElement(svg, 'line', {x1: left, x2: right, y1: y, y2: y, class: 'hist-grid'});
    svgElement(svg, 'text', {x: left - 8, y: y + 4, 'text-anchor': 'end', class: 'scatter-label'}, tick);
  }
  for (const tick of ticks) {
    const x = atX(tick);
    svgElement(svg, 'line', {x1: x, x2: x, y1: top, y2: bottom, class: 'hist-grid'});
    const label = Number(tick.toPrecision(8)).toLocaleString();
    svgElement(svg, 'text', {x, y: bottom + 18, 'text-anchor': 'middle', class: 'scatter-label'}, `${label}${unit}`);
  }
  svgElement(svg, 'path', {d: `M ${left} ${top} V ${bottom} H ${right}`, fill: 'none', class: 'scatter-axis'});
  svgElement(svg, 'text', {x: (left + right) / 2, y: height - 8, 'text-anchor': 'middle', class: 'scatter-axis-title'}, plotLabel);
  const axisMidpoint = (top + bottom) / 2;
  svgElement(svg, 'text', {x: 14, y: axisMidpoint, transform: `rotate(-90 14 ${axisMidpoint})`, 'text-anchor': 'middle', class: 'scatter-axis-title'}, 'Perceived complexity (0–100)');

  const clip = svgElement(svg, 'clipPath', {id: 'scatter-clip'});
  svgElement(clip, 'rect', {x: left, y: top, width: right - left, height: bottom - top});
  const marks = svgElement(svg, 'g', {'clip-path': 'url(#scatter-clip)', 'aria-hidden': 'true'});
  for (const point of points) {
    const dot = svgElement(marks, 'circle', {cx: atX(point.x), cy: atY(point.y), r: 2.25, class: 'scatter-point'});
    svgElement(dot, 'title', {}, `Visualization ${point.index}\n${label} ${format(point.x, 2)}${unit}\nPerceived complexity ${format(point.y, 1)}`);
  }
  if (fit) {
    svgElement(marks, 'line', {x1: atX(min), y1: atY(fit.intercept + fit.slope * min),
                              x2: atX(max), y2: atY(fit.intercept + fit.slope * max), class: 'scatter-fit'});
  }
}

function showRegression({points, total_count: totalCount, fit, unit}) {
  const count = number.format(points.length);
  const pairs = points.length < totalCount ? `${count} of ${number.format(totalCount)}` : count;
  const stats = [['Paired images', pairs]];
  $('fit-legend').hidden = !fit;
  if (fit) {
    const sign = fit.slope < 0 ? '−' : '+';
    $('fit-equation').textContent = `ŷ = ${format(fit.intercept)} ${sign} ${format(Math.abs(fit.slope))} × x`;
    const p = fit.p_value;
    const pValue = p === 0 ? '< 0.001' : p < 0.001 && p !== null ? p.toExponential(2) : format(p, 4);
    stats.push([unit ? 'Slope per percentage point' : 'Slope', format(fit.slope)],
               ['Intercept', format(fit.intercept)],
               ['R²', format(fit.r_squared, 4)],
               ['Pearson r', format(fit.r, 4)],
               ['Slope p-value', pValue],
               ['Slope 95% CI', fit.slope_ci?.map(value => format(value)).join(' to ') ?? '—']);
  } else {
    $('fit-equation').textContent = 'A fit requires at least two distinct predictor values.';
  }
  for (const [label, value] of stats) {
    const row = document.createElement('div');
    const name = document.createElement('dt');
    const result = document.createElement('dd');
    name.textContent = label;
    result.textContent = value;
    row.append(name, result);
    $('regression-stats').append(row);
  }
}

async function start() {
  const status = $('relationship-status');
  try {
    const metric = new URLSearchParams(location.search).get('metric') ?? 'ivc';
    const response = await fetch(`/api/lab/massvis-relationship?${new URLSearchParams({metric})}`);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'MASSVIS scores are unavailable.');
    const title = `Perceived complexity vs. ${result.label}`;
    document.title = `${title} · MASSVIS`;
    $('relationship-title').textContent = title;
    if (!result.points.length) {
      status.textContent = 'No visualizations have paired scores for this comparison.';
      return;
    }
    showRegression(result);
    status.hidden = true;
    $('relationship-results').hidden = false;
    new ResizeObserver(() => drawScatter(result)).observe($('scatter'));
  } catch (error) {
    status.textContent = error.message;
  }
}

start();
