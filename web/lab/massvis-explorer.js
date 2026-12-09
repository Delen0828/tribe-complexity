'use strict';
const $ = id => document.getElementById(id);
const names = {
  no_text: 'No text', axes_labels: 'Axis labels', axes_text: 'Axis text', titles: 'Titles',
  annotations: 'Annotations', captions: 'Captions', legend_text: 'Legend text', legend_title: 'Legend titles',
  text_only: 'Text only', black_and_white: 'Black and white', background_color: 'Non-white background',
  color_count: 'Distinct colors', quantitative: 'Quantitative variables', categorical: 'Categorical variables',
  chart_count: 'Charts', chart_types_count: 'Chart types', multi_panel: 'Multiple panels',
  area: 'Area', bar: 'Bar', circle: 'Circle', diagram: 'Diagram', distribution: 'Distribution',
  grid_or_matrix: 'Grid & matrix', line: 'Line', map: 'Map', point: 'Point', table: 'Table',
  text: 'Text', trees_or_networks: 'Trees & networks',
};
const counts = new Set(['color_count', 'quantitative', 'categorical', 'chart_count', 'chart_types_count']);
const categories = {S: 'Science', N: 'News', G: 'Government', I: 'Infographic'};
let records = [], current = 0;
const binCount = 20;
const left = 42, width = 500, plotTop = 20, height = 126, baseline = plotTop + height;

function svgElement(parent, tag, attrs, text) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  parent.append(element);
  return element;
}

function histogramFrame(svg, counts, domain, ticks, formatTick = String) {
  const [low, high] = domain;
  const x = value => left + (value - low) / (high - low) * width;
  const max = Math.ceil(Math.max(...counts) / 100) * 100;
  const y = count => baseline - count / max * height;
  svgElement(svg, 'text', {x: left, y: 12, class: 'hist-label'}, 'Images');
  for (const count of [0, max / 2, max]) {
    svgElement(svg, 'line', {x1: left, x2: left + width, y1: y(count), y2: y(count), class: 'hist-grid'});
    svgElement(svg, 'text', {x: left - 7, y: y(count) + 4, 'text-anchor': 'end', class: 'hist-label'}, String(count));
  }
  for (const tick of ticks) {
    svgElement(svg, 'text', {x: x(tick), y: baseline + 20, 'text-anchor': 'middle', class: 'hist-label'}, formatTick(tick));
  }
  const bars = counts.map((count, i) => svgElement(svg, 'rect', {
    x: left + i * width / binCount + 1, y: y(count), width: width / binCount - 2,
    height: baseline - y(count), class: 'hist-bar',
  }));
  return {x, bars};
}

function drawMarker(svg, x, domain, value, sd = null, ci = null) {
  if (sd !== null) {
    const low = x(Math.max(domain[0], value - sd));
    const high = x(Math.min(domain[1], value + sd));
    svgElement(svg, 'rect', {x: low, y: plotTop, width: high - low, height, class: 'hist-shade'});
  }
  svgElement(svg, 'line', {x1: x(value), x2: x(value), y1: plotTop, y2: baseline, class: 'hist-mean'});
  svgElement(svg, 'circle', {cx: x(value), cy: plotTop, r: 4, class: 'hist-dot'});
  if (ci) {
    const [low, high] = ci.map(x);
    const y = plotTop + 10;
    svgElement(svg, 'line', {x1: low, x2: high, y1: y, y2: y, class: 'hist-ci'});
    for (const end of [low, high]) {
      svgElement(svg, 'line', {x1: end, x2: end, y1: y - 4, y2: y + 4, class: 'hist-ci'});
    }
  }
}

function medianConfidenceInterval(sorted) {
  // The exact sign interval uses the symmetric tails of Binomial(n, 0.5).
  // Work relative to the mode to keep the probability calculation stable.
  const n = sorted.length;
  const mode = Math.floor(n / 2);
  const weights = Array(mode + 1).fill(1);
  for (let i = mode; i > 0; i--) {
    weights[i - 1] = weights[i] * i / (n - i + 1);
  }
  const total = 2 * weights.reduce((sum, weight) => sum + weight, 0) - (n % 2 === 0 ? 1 : 0);
  let tail = 0, rank = 0;
  for (const weight of weights) {
    tail += weight;
    if (tail > total * 0.025) break;
    rank++;
  }
  return rank ? [sorted[rank - 1], sorted[n - rank]] : null;
}

function drawLinkedHistogram(record, {id, field, label, percentage = false, hint = ''}) {
  const svg = $(`${id}-histogram`);
  svg.replaceChildren();
  const scale = percentage ? 100 : 1;
  const unit = percentage ? '%' : '';
  const format = value => `${value.toFixed(2)}${unit}`;
  const valuesFor = rows => rows.map(row => row[field]).filter(Number.isFinite).map(value => value * scale);
  const scores = valuesFor(records);
  const hasScore = Number.isFinite(record[field]);
  const currentScore = record[field] * scale;
  const summary = $(`${id}-summary`);
  $(`${id}-current`).hidden = !hasScore;
  $(`${id}-score`).textContent = hasScore ? format(currentScore) : '';
  const unavailable = scores.length === 0;
  svg.toggleAttribute('hidden', unavailable);
  $(`${id}-legend`).hidden = unavailable;
  if (unavailable) {
    summary.textContent = `${label} scores are unavailable for this dataset.`;
    return () => {};
  }

  const low = percentage ? 0 : Math.floor(Math.min(...scores));
  const maxScore = Math.max(...scores);
  const high = percentage ? Math.max(5, Math.ceil(maxScore / 5) * 5) : Math.max(low + 1, Math.ceil(maxScore));
  const domain = [low, high];
  const step = (high - low) / binCount;
  const counts = Array(binCount).fill(0);
  for (const score of scores) {
    counts[Math.min(binCount - 1, Math.floor((score - low) / step))]++;
  }
  const tickStep = percentage ? high / 5 : Math.ceil((high - low) / 7);
  const ticks = [];
  for (let tick = low; tick <= high; tick += tickStep) ticks.push(tick);
  const {x, bars} = histogramFrame(svg, counts, domain, ticks, tick => `${tick}${unit}`);
  bars.forEach((bar, i) => {
    const lower = format(low + i * step);
    const upper = format(low + (i + 1) * step);
    svgElement(bar, 'title', {}, `${label} ${lower} to ${upper} · ${counts[i]} images`);
  });
  const overlay = svgElement(svg, 'g', {'aria-hidden': 'true'});
  const currentLegend = $(`${id}-current-legend`);
  const medianLegend = $(`${id}-median-legend`);
  const sdLegend = $(`${id}-sd-legend`);
  const ciLegend = $(`${id}-ci-legend`);
  const datasetCoverage = scores.length < records.length
    ? `${scores.length.toLocaleString()} of ${records.length.toLocaleString()} images scored.` : '';
  const idleSummary = hint || datasetCoverage;

  function highlight(bin) {
    overlay.replaceChildren();
    const scores = bin ? valuesFor(bin.rows) : [];
    const n = scores.length;
    currentLegend.hidden = Boolean(bin) || !hasScore;
    medianLegend.hidden = n === 0;
    sdLegend.hidden = n === 0;
    ciLegend.hidden = true;
    if (!bin) {
      if (hasScore) drawMarker(overlay, x, domain, currentScore);
      summary.textContent = idleSummary;
      return;
    }

    const range = `Perceived ${bin.low}–${bin.high}`;
    if (!n) {
      summary.textContent = `${range} · No scores for this bin`;
      return;
    }
    const mean = scores.reduce((sum, value) => sum + value, 0) / n;
    const sd = Math.sqrt(scores.reduce((sum, value) => sum + (value - mean) ** 2, 0) / n);
    scores.sort((a, b) => a - b);
    const median = (scores[Math.floor((n - 1) / 2)] + scores[Math.floor(n / 2)]) / 2;
    const ci = medianConfidenceInterval(scores);
    drawMarker(overlay, x, domain, median, sd, ci);
    ciLegend.hidden = !ci;
    const count = bin.rows.length;
    const coverage = n === count ? `${n} images` : `${n} of ${count} images scored`;
    const interval = ci ? ci.map(format).join(' to ') : 'unavailable for this sample size';
    summary.textContent = `${range} · ${coverage} · Median ${format(median)} · SD ${format(sd)} · 95% CI ${interval}`;
  }

  highlight(null);
  return highlight;
}

function drawHistograms(record) {
  const svg = $('histogram');
  svg.replaceChildren();
  const bins = Array.from({length: binCount}, (_, i) => ({
    low: i * 5, high: (i + 1) * 5, rows: [], midpointIndex: Infinity,
    midpointDistance: Infinity,
  }));
  for (const row of records) {
    const score = row.mean_human_complexity_rating;
    const bin = bins[Math.min(binCount - 1, Math.floor(score / 5))];
    bin.rows.push(row);
    const distance = Math.abs(score - (bin.low + 2.5));
    const tied = Math.abs(distance - bin.midpointDistance) < 1e-9;
    if ((!tied && distance < bin.midpointDistance) || (tied && row.index < bin.midpointIndex)) {
      bin.midpointDistance = distance;
      bin.midpointIndex = row.index;
    }
  }
  const mean = record.mean_human_complexity_rating, sd = record.human_rating_sd;
  svgElement(svg, 'title', {}, `All ${records.length} image means; current mean ${mean.toFixed(1)}, standard deviation ${sd.toFixed(1)} from ${record.human_rating_count} human ratings.`);
  const domain = [0, 100];
  const {x, bars} = histogramFrame(svg, bins.map(bin => bin.rows.length), domain, [0, 25, 50, 75, 100]);
  const highlightIvc = drawLinkedHistogram(record, {
    id: 'ivc', field: 'ivc_score', label: 'IVC',
    hint: 'Hover over or focus a perceived complexity bar to compare IVC and edge density scores.',
  });
  const highlightEdgeDensity = drawLinkedHistogram(record, {
    id: 'edge-density', field: 'edge_density', label: 'Edge density', percentage: true,
  });
  function highlight(bin) {
    highlightIvc(bin);
    highlightEdgeDensity(bin);
  }
  let hovered = null, focused = null;
  bars.forEach((bar, i) => {
    const bin = bins[i];
    const {rows, low, high, midpointIndex} = bin;
    const count = rows.length;
    const label = `${low}–${high}${i === binCount - 1 ? ' (inclusive)' : ' (upper bound excluded)'}: ${count} images`;
    svgElement(bar, 'title', {}, label + (count ? `. Open index ${midpointIndex}: mean closest to ${low + 2.5}` : ''));
    if (!count) return;
    bar.setAttribute('role', 'button');
    bar.setAttribute('tabindex', '0');
    bar.setAttribute('aria-label', `${label}. Open visualization ${midpointIndex}, whose mean is closest to the bin midpoint ${low + 2.5}.`);
    bar.addEventListener('pointerenter', () => {
      hovered = bin;
      highlight(hovered);
    });
    bar.addEventListener('pointerleave', () => {
      hovered = null;
      highlight(focused);
    });
    bar.addEventListener('focus', () => {
      if (bar.matches(':focus-visible')) {
        focused = bin;
        highlight(focused);
      }
    });
    bar.addEventListener('blur', () => {
      focused = null;
      highlight(hovered);
    });
    bar.addEventListener('click', () => show(midpointIndex));
    bar.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        show(midpointIndex);
        // Redrawing replaces the bars; preserve keyboard focus on this bin.
        svg.querySelectorAll('.hist-bar')[i].focus();
      }
    });
  });
  drawMarker(svg, x, domain, mean, sd);
  $('rating-spread').textContent = `n = ${record.human_rating_count} · SD ${sd.toFixed(1)} · Variance ${record.human_rating_variance.toFixed(1)}`;
}
function show(value, updateURL = true) {
  if (!/^\d+$/.test(String(value)) || !records[Number(value)]) {
    $('status').textContent = 'Enter a whole-number visualization index from 0 to 5799.';
    return;
  }
  current = Number(value);
  const r = records[current];
  $('index').value = current;
  $('workspace').hidden = false;
  $('status').textContent = `Viewing visualization ${current} of indices 0–5799.`;
  $('image-title').textContent = r.filename;
  $('category').textContent = categories[r.category] || r.category;
  $('image-id').textContent = `Study ID ${r.image_id}`;
  const imageLabels = {
    documented_alias: 'Matched to local filename alias',
    recovered: 'Recovered MASSVIS image',
    exact: 'Original MASSVIS image',
  };
  $('match').textContent = r.image_path ? (imageLabels[r.image_match] || '') : '';
  const img = $('image');
  img.hidden = !r.image_path;
  $('image-error').hidden = Boolean(r.image_path);
  $('original').hidden = !r.image_path;
  img.alt = `MASSVIS visualization ${current}: ${r.filename}`;
  if (r.image_path) {
    const url = '/' + r.image_path.split('/').map(encodeURIComponent).join('/');
    img.src = url;
    $('original').href = url;
    $('original').textContent = r.image_match === 'recovered' ? 'Open recovered image ↗' : 'Open original ↗';
  } else {
    img.removeAttribute('src');
    $('original').removeAttribute('href');
  }
  $('score').textContent = r.mean_human_complexity_rating.toFixed(1);
  drawHistograms(r);
  $('dimensions').replaceChildren();
  for (const [group, title] of [['text', 'Text'], ['color', 'Color'], ['data', 'Data'], ['design', 'Design']]) {
    const section = document.createElement('section');
    section.className = 'dimension';
    const heading = document.createElement('h2');
    heading.textContent = title;
    section.append(heading);
    const list = document.createElement('table');
    list.setAttribute('aria-label', `${title} attributes`);
    const body = document.createElement('tbody');
    for (const [key, value] of Object.entries(r[group])) {
      const row = document.createElement('tr');
      const term = document.createElement('th');
      term.scope = 'row';
      const detail = document.createElement('td');
      term.textContent = names[key];
      detail.textContent = value == null ? 'Unavailable' : counts.has(key) ? value : value ? 'Yes' : 'No';
      if (!counts.has(key)) detail.className = value ? 'yes' : 'no';
      row.append(term, detail);
      body.append(row);
    }
    list.append(body);
    section.append(list);
    $('dimensions').append(section);
  }
  $('previous').disabled = current === 0;
  $('next').disabled = current === records.length - 1;
  document.title = `MASSVIS ${current} · Complexity explorer`;
  if (updateURL) {
    const url = new URL(location.href);
    url.searchParams.set('index', current);
    history.pushState(null, '', url);
  }
}
$('image').addEventListener('error', () => {
  $('image').hidden = true;
  $('image-error').hidden = false;
});
$('lookup').addEventListener('submit', event => { event.preventDefault(); show($('index').value); });
$('previous').addEventListener('click', () => show(current - 1));
$('next').addEventListener('click', () => show(current + 1));
window.addEventListener('popstate', () => show(new URLSearchParams(location.search).get('index') ?? '0', false));
async function start() {
  try {
    const response = await fetch('/api/lab/massvis-explorer');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    records = await response.json();
    show(new URLSearchParams(location.search).get('index') ?? '0', false);
  } catch (error) {
    $('status').textContent = 'MASSVIS annotations unavailable. Check that the lab asset bundle is extracted.';
    console.error(error);
  }
}
start();
