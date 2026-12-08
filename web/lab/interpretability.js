'use strict';
const byId = id => document.getElementById(id);
const directory = '/run/tribe/outputs/complexity_comparison/ridge_interpretability/';
const descriptions = {
  ablation: 'Each region is removed across all three time points and Ridge is tuned and fitted again. A positive ΔR² means the region adds predictive value given the remaining signals. Gray marks unlabeled cortex.',
  permutation: 'Within each held-out fold, charts exchange all signals in one region together. Positive ΔR² means the fitted model depends on that region. Scores average 30 shuffles, which disrupt correlations between regions. Gray marks unlabeled cortex.',
  haufe: 'Warm colors mark simulated signals that rise with predicted complexity. Cool colors mark signals that fall. Each vertex shows its training-fold covariance with the prediction divided by prediction variance, averaged by training-fold size. All three time points share one scale.',
  region_only: 'Each region gets its own Ridge model using only its vertices at all three time points. Higher held-out R² means better predictions of perceived complexity. A negative score means higher squared error than using the overall mean. The color scale spans the scores for the selected simulation. Gray marks unlabeled cortex.'
};
let report, reportRequest, mapDirectory;
function showTable(metric) {
  const rows = [...report.regions];
  const sort = byId('sort').value;
  rows.sort((a, b) => sort === 'name' ? a.name.localeCompare(b.name) :
    (sort === 'asc' ? a[metric] - b[metric] : b[metric] - a[metric]) || a.name.localeCompare(b.name));
  byId('regions').replaceChildren(...rows.map(row => {
    const tr = document.createElement('tr');
    for (const value of [...row.name.split(':'), row[metric].toPrecision(7)]) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.append(td);
    }
    return tr;
  }));
}
function update() {
  const metric = byId('metric').value;
  const view = byId('view').value;
  const haufe = metric === 'haufe';
  const regionOnly = metric === 'region_only';
  const score = regionOnly ? 'R²' : 'ΔR²';
  byId('description').textContent = descriptions[metric];
  byId('time-control').hidden = !haufe;
  byId('region-section').hidden = haufe;
  const key = haufe ? 'haufe-' + byId('time').value : metric;
  const panels = [];
  if (view !== 'four') panels.push('both-ventral');
  if (view !== 'inferior') panels.push('left-lateral', 'right-lateral', 'left-medial', 'right-medial');
  byId('panels').replaceChildren(...panels.map(panel => {
    const img = document.createElement('img');
    img.alt = byId('metric').selectedOptions[0].text + ', ' + panel.replace('-', ' ') +
      (haufe ? ', time point ' + byId('time').value : '');
    img.src = `${mapDirectory}${report.run}/${key}-${panel}.png`;
    return img;
  }));
  if (regionOnly) {
    const [low, high] = report.region_range;
    byId('low').textContent = low.toPrecision(4);
    byId('middle').textContent = ((low + high) / 2).toPrecision(4);
    byId('high').textContent = high.toPrecision(4);
  } else {
    const limit = report.limits[metric].toPrecision(4);
    byId('low').textContent = '−' + limit;
    byId('middle').textContent = '0';
    byId('high').textContent = '+' + limit;
  }
  byId('color-scale').classList.toggle('region-scale', regionOnly);
  byId('units').textContent = haufe ? 'Simulated response / predicted complexity point' : `Held-out ${score}`;
  byId('score-heading').textContent = score;
  if (!haufe) showTable(metric);
}
async function load() {
  reportRequest?.abort();
  const controller = new AbortController();
  reportRequest = controller;
  const picker = byId('mode');
  const mode = picker.value;
  const label = picker.selectedOptions[0].text;
  const url = new URL(location.href);
  url.searchParams.set('mode', mode);
  history.replaceState(null, '', url);
  byId('lab-link').href = mode === 'fit' ? './?dataset=massvis_fit' : './';
  const status = byId('status');
  byId('results').hidden = true;
  status.hidden = false;
  status.textContent = `Loading ${label} results…`;
  try {
    const request = {cache: 'no-store', signal: controller.signal};
    let resultsDirectory = `${directory}${mode}/`;
    let response = await fetch(`${resultsDirectory}report.json`, request);
    const legacyPad = mode === 'pad' && response.status === 404;
    if (legacyPad) {
      resultsDirectory = directory;
      response = await fetch(`${resultsDirectory}report.json`, request);
    }
    if (!response.ok) throw Error('report');
    const loaded = await response.json();
    if (controller.signal.aborted) return;
    if (!legacyPad && loaded.mode !== mode) throw Error('mode');
    report = loaded;
    mapDirectory = resultsDirectory;
    const metric = byId('metric');
    metric.querySelector('option[value="region_only"]').disabled = legacyPad;
    if (legacyPad && metric.value === 'region_only') metric.value = 'ablation';
    byId('summary').textContent = `TRIBE ${label} · Full-model OOF R² ${report.r2.toFixed(4)} · ` +
      `${report.images.toLocaleString()} charts · ${report.groups.toLocaleString()} source groups`;
    update();
    byId('results').hidden = false;
    status.hidden = true;
  } catch (error) {
    if (controller.signal.aborted) return;
    status.textContent = `${label} results unavailable. Generate them from the repository root with `;
    const cmd = document.createElement('code');
    cmd.textContent = `python -m web.interpret_ridge --mode ${mode}`;
    status.append(cmd);
  }
}

for (const id of ['metric', 'view', 'time']) byId(id).addEventListener('change', update);
byId('sort').addEventListener('change', () => showTable(byId('metric').value));
byId('mode').value = new URLSearchParams(location.search).get('mode') === 'fit' ? 'fit' : 'pad';
byId('mode').addEventListener('change', load);
load();
