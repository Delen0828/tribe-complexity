'use strict';

const el = id => document.getElementById(id);
const MAX_IMAGES = 19;
const MAX_FILE = 5 * 1024 * 1024;
const MAX_BATCH = 40 * 1024 * 1024;
const UPLOAD_ID = /^upload-[a-f0-9]{32}$/;
const PROGRESS_MIME = 'application/x-ndjson';
const format = new Intl.NumberFormat();
const imageCount = count => `${format.format(count)} ${count === 1 ? 'image' : 'images'}`;
let report, selectedCell, galleryAxes, gallery = [], shown = 0;
let mode = 'example', dataset = 'massvis', uploadId, uploadBusy = false;
let reportRequest, analysisRequest;
let evaluationRequest, evaluationTarget;
const groupNames = [];
let memberships = [];

async function request(url, {onProgress, headers, ...options} = {}) {
  const response = await fetch(url, {
    cache: 'no-store', ...options,
    headers: onProgress ? {...headers, Accept: PROGRESS_MIME} : headers,
  });
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes(PROGRESS_MIME) && onProgress) return readProgress(response, onProgress);
  if (!contentType.includes('application/json')) {
    throw new Error('Lab API unavailable. Start the local service with ./scripts/start-visualizer-dev.sh.');
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The lab request failed.');
  return data;
}

async function readProgress(response, onProgress) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let fragments = [];
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) throw new Error('The request ended early. Try again.');
      const lines = value.split('\n');
      fragments.push(lines[0]);
      if (lines.length === 1) continue;
      lines[0] = fragments.join('');
      fragments = [lines.pop()];
      for (const line of lines) {
        const event = JSON.parse(line);
        if ('error' in event) throw new Error(event.error || 'The lab request failed.');
        if ('result' in event) return event.result;
        if (event.progress) onProgress(event.progress);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

function showStatus(id, text, error = false) {
  const node = el(id);
  if (node.textContent !== text) node.textContent = text;
  node.hidden = !text;
  node.classList.toggle('error', error);
}

function showProgress(panel, {message, completed, total}) {
  const bar = el(`${panel}-progress`);
  if (total > 0) {
    bar.max = total;
    bar.value = completed;
  } else {
    bar.removeAttribute('value');
  }
  bar.hidden = false;
  showStatus(`${panel}-status`, message);
}

function setURL(value) {
  const url = new URL(location.href);
  url.searchParams.set('dataset', value);
  history.replaceState(null, '', url);
}

function setMode(value) {
  mode = value;
  el('example-mode').setAttribute('aria-pressed', String(mode === 'example'));
  el('upload-mode').setAttribute('aria-pressed', String(mode === 'upload'));
  el('example-panel').hidden = mode !== 'example';
  el('upload-panel').hidden = mode !== 'upload';
}

async function loadDataset(id) {
  reportRequest?.abort();
  analysisRequest?.abort();
  const controller = new AbortController();
  reportRequest = controller;
  dataset = id;
  setURL(id);
  report = null;
  selectedCell = undefined;
  evaluationTarget = null;
  clearEvaluation();
  el('evaluation-panel').hidden = true;
  clearAnalysisResults();
  el('analysis-controls').hidden = true;
  el('results-description').hidden = true;
  showStatus('analysis-status', '');
  showProgress('dataset', {message: 'Loading dataset…'});
  try {
    const loaded = await request('/api/report?' + new URLSearchParams({dataset: id}), {
      signal: controller.signal,
      onProgress: progress => {
        if (!controller.signal.aborted) showProgress('dataset', progress);
      },
    });
    if (controller.signal.aborted) return;
    report = loaded;
    const axisOptions = () => report.attributes.map(({label, key}) => new Option(label, key));
    el('x-axis').replaceChildren(...axisOptions());
    el('y-axis').replaceChildren(new Option('None', ''), ...axisOptions());
    updateYAxis();
    el('analysis-controls').hidden = false;
    el('results-description').textContent = `${report.title} · ${imageCount(report.count)}` +
      (report.complete ? '' : ` of ${format.format(report.selected_count)} simulated`) +
      (report.resize_mode ? ` · TRIBE ${report.resize_mode} responses` : '');
    el('results-description').hidden = false;
    showStatus('dataset-status', '');
  } catch (error) {
    if (!controller.signal.aborted) showStatus('dataset-status', error.message, true);
  } finally {
    if (reportRequest === controller) el('dataset-progress').hidden = true;
  }
  if (!controller.signal.aborted && report) await refreshAnalysis();
}

function updateYAxis() {
  const x = el('x-axis').value;
  const y = el('y-axis');
  if (y.value === x) y.value = '';
  for (const option of y.options) option.disabled = option.value === x;
}

function clearAnalysisResults() {
  const maps = el('maps');
  maps.replaceChildren();
  maps.classList.remove('is-matrix');
  maps.removeAttribute('tabindex');
  el('scale').hidden = true;
  el('stimuli-panel').hidden = true;
}

async function refreshAnalysis() {
  analysisRequest?.abort();
  const controller = new AbortController();
  analysisRequest = controller;
  const query = {dataset, x: el('x-axis').value, y: el('y-axis').value, statistic: el('statistic').value};
  clearAnalysisResults();
  showStatus('analysis-status', 'Grouping responses…');
  try {
    const result = await request('/api/analysis?' + new URLSearchParams(query), {signal: controller.signal});
    if (controller.signal.aborted) return;
    renderMaps(result, query);
    showStatus('analysis-status', '');
  } catch (error) {
    if (!controller.signal.aborted) showStatus('analysis-status', error.message, true);
  }
}

const cellKey = ({x, y}) => JSON.stringify([x, y]);

function axisHeading(row, label, scope) {
  const heading = document.createElement('th');
  heading.scope = scope;
  heading.textContent = label;
  row.append(heading);
}

function mapMatrix(maps, columns) {
  maps.classList.add('is-matrix');
  maps.tabIndex = 0;
  const table = document.createElement('table');
  table.className = 'map-matrix';
  table.style.setProperty('--map-columns', columns.length);
  table.createCaption().textContent = `X · ${el('x-axis').selectedOptions[0].textContent}`;
  const heading = table.createTHead().insertRow();
  axisHeading(heading, `Y · ${el('y-axis').selectedOptions[0].textContent}`, 'col');
  for (const column of columns) axisHeading(heading, column.label, 'col');
  maps.append(table);
  return table.createTBody();
}

function mapCard(cell, label, query, id) {
  const card = document.createElement('button');
  card.className = 'map-card';
  card.type = 'button';
  card.dataset.cell = cellKey(cell);
  card.setAttribute('aria-controls', 'stimuli-panel');
  card.setAttribute('aria-label', `${label}, ${imageCount(cell.count)}`);

  const heading = document.createElement('span');
  heading.className = 'map-title';
  if (!query.y) {
    const title = document.createElement('strong');
    title.textContent = label;
    heading.append(title);
  }
  const count = document.createElement('span');
  count.className = 'map-count';
  count.textContent = imageCount(cell.count);
  heading.append(count);

  const preview = document.createElement('span');
  preview.className = 'map-image';
  const image = document.createElement('img');
  image.alt = `Simulated cortical response for ${label}`;
  const views = el('views').value;
  image.width = views === 'inferior' ? 285 : 570;
  image.height = {inferior: 257, four: 513, all: 770}[views];
  image.loading = 'lazy';
  const params = new URLSearchParams({
    ...query, id, x_axis: query.x, y_axis: query.y, x: cell.x, y: cell.y, views,
  });
  image.src = '/api/map?' + params;
  image.addEventListener('error', () => {
    const error = document.createElement('span');
    error.className = 'help error';
    error.textContent = 'Brain map unavailable';
    preview.replaceChildren(error);
  });
  preview.append(image);
  card.append(heading, preview);
  return card;
}

function renderMaps({id, axes, cells, limit}, query) {
  const maps = el('maps');
  const matrix = query.y ? mapMatrix(maps, axes.x) : null;
  const populated = cells.filter(cell => cell.count);
  const matchingX = populated.filter(cell => cell.x === selectedCell?.x);
  const active = matchingX.find(cell => cell.y === selectedCell.y) || matchingX[0] || populated[0];
  const byKey = new Map(cells.map(cell => [cellKey(cell), cell]));
  let selectActive;

  for (const yGroup of axes.y) {
    const row = matrix?.insertRow();
    if (row) axisHeading(row, yGroup.label, 'row');
    for (const xGroup of axes.x) {
      const cell = byKey.get(cellKey({x: xGroup.value, y: yGroup.value}));
      if (!row && !cell.count) continue;
      const slot = row ? row.insertCell() : maps;
      if (!cell.count) {
        slot.className = 'map-empty';
        slot.textContent = 'No images';
        continue;
      }
      const label = row ? `${xGroup.label} × ${yGroup.label}` : xGroup.label;
      const card = mapCard(cell, label, query, id);
      const select = () => selectCell(cell, label, xGroup.label, query);
      card.addEventListener('click', select);
      slot.append(card);
      if (cell === active) selectActive = select;
    }
  }
  el('scale-low').textContent = '−' + limit.toPrecision(3);
  el('scale-high').textContent = '+' + limit.toPrecision(3);
  el('scale').hidden = false;
  selectActive();
}

function selectCell(cell, label, xLabel, query) {
  selectedCell = cell;
  const key = cellKey(cell);
  for (const button of el('maps').querySelectorAll('.map-card')) {
    button.setAttribute('aria-pressed', String(button.dataset.cell === key));
  }
  const members = new Set(cell.indices);
  galleryAxes = [query.x, query.y];
  gallery = report.rows.filter(row => members.has(row.index));
  shown = 0;
  el('stimuli-heading').textContent = `"${label}" stimuli`;
  el('stimuli-panel').hidden = false;
  el('stimuli').replaceChildren();
  renderStimuli();
  updateEvaluation(xLabel);
}

function renderStimuli() {
  const end = Math.min(shown + 18, gallery.length);
  const scores = [];
  if (galleryAxes.includes('ivc')) scores.push(['ivc_score', 'IVC score (pad)', 3, '']);
  if (galleryAxes.includes('ivc_fit')) scores.push(['ivc_fit_score', 'IVC score (fit)', 3, '']);
  if (!scores.length || galleryAxes.includes('complexity')) {
    scores.push(['score', 'Complexity rating', 1, ' / 100']);
  }
  for (const row of gallery.slice(shown, end)) {
    const link = document.createElement('a');
    link.href = row.image;
    link.className = 'stimulus';
    link.target = '_blank';
    link.rel = 'noopener';
    const image = document.createElement('img');
    image.alt = row.filename;
    image.src = row.image;
    image.loading = 'lazy';
    const label = document.createElement('strong');
    label.textContent = row.filename;
    link.append(image, label);
    for (const [field, name, precision, suffix] of scores) {
      const value = row[field];
      if (!Number.isFinite(value)) continue;
      const score = document.createElement('small');
      score.textContent = `${name} ${value.toFixed(precision)}${suffix}`;
      link.append(score);
    }
    el('stimuli').append(link);
  }
  shown = end;
  el('stimuli-count').textContent = shown === gallery.length ? imageCount(shown)
    : `${format.format(shown)} of ${imageCount(gallery.length)}`;
  el('more').hidden = shown >= gallery.length;
}

function clearEvaluation() {
  evaluationRequest?.abort();
  evaluationRequest = null;
  el('evaluation-settings').disabled = false;
  el('train-models').disabled = !selectedModels().length;
  el('evaluation-progress').hidden = true;
  el('evaluation-results').hidden = true;
  showStatus('evaluation-status', '');
}

function selectedModels() {
  return [...el('model-choices').querySelectorAll('input:checked')]
    .filter(input => !input.disabled).map(input => input.value);
}

function updateModelOptions() {
  const regression = el('prediction-mode').value === 'regression';
  for (const label of el('model-choices').querySelectorAll('[data-regression-only]')) {
    label.hidden = !regression;
    label.querySelector('input').disabled = !regression;
  }
  el('train-models').disabled = !selectedModels().length;
}

function updateEvaluation(groupLabel) {
  const key = el('x-axis').value;
  const definition = report.attributes.find(attribute => attribute.key === key);
  const membership = definition.kind === 'membership';
  const nextTarget = JSON.stringify([key, membership ? selectedCell.x : null]);
  if (nextTarget !== evaluationTarget) clearEvaluation();
  evaluationTarget = nextTarget;
  el('evaluation-panel').hidden = key === 'stimulus';
  const numeric = ['tertile', 'range'].includes(definition.kind);
  el('prediction-mode-field').hidden = !numeric;
  if (!numeric) el('prediction-mode').value = 'classification';
  el('evaluation-target').textContent = membership
    ? `Target: membership in "${groupLabel}"` : `Target: ${definition.label}`;
  updateModelOptions();
  highlightGroupPerformance();
}

function highlightGroupPerformance() {
  for (const row of el('performance-tables').querySelectorAll('tr[data-group]')) {
    row.classList.toggle('is-selected', row.dataset.group === JSON.stringify(selectedCell?.x));
  }
}

function performanceTable(caption, headers, rows) {
  const container = document.createElement('div');
  container.className = 'table-scroll';
  const table = document.createElement('table');
  table.className = 'performance-table';
  table.createCaption().textContent = caption;
  const head = table.createTHead().insertRow();
  for (const value of headers) {
    const cell = document.createElement('th');
    cell.scope = 'col';
    cell.textContent = value;
    head.append(cell);
  }
  const body = table.createTBody();
  for (const {label, values, group} of rows) {
    const row = body.insertRow();
    if (group !== undefined) row.dataset.group = JSON.stringify(group);
    const title = document.createElement('th');
    title.scope = 'row';
    title.textContent = label;
    row.append(title);
    for (const value of values) row.insertCell().textContent = value;
  }
  container.append(table);
  return container;
}

function showPerformance(result) {
  const categorical = result.mode === 'classification';
  const scores = new Intl.NumberFormat(undefined, categorical
    ? {style: 'percent', maximumFractionDigits: 1} : {maximumFractionDigits: 3});
  const display = value => value === null ? '—' : scores.format(value);
  const columns = [...result.models, result.baseline];
  const overall = performanceTable('Overall', ['Metric', ...columns.map(column => column.label)],
    result.metrics.map((label, index) => ({label, values: columns.map(column => display(column.scores[index]))})));
  const breakdowns = result.models.map(model => {
    const details = document.createElement('details');
    details.className = 'performance-details';
    const summary = document.createElement('summary');
    summary.textContent = `${model.label} by group`;
    const table = performanceTable(summary.textContent, ['Group', 'Test images', ...result.group_metrics],
      result.groups.map((group, index) => ({
        label: group.label, group: group.value,
        values: [format.format(group.test_count), ...model.group_scores[index].map(display)],
      })));
    table.querySelector('caption').classList.add('sr-only');
    details.append(summary, table);
    return details;
  });
  el('performance-summary').textContent = `${result.dataset} · ${result.target} · ` +
    `${format.format(result.train_count)} training / ${format.format(result.test_count)} test images`;
  el('performance-baseline').textContent = categorical
    ? `Baseline always predicts "${result.baseline.value}" (training majority).`
    : `Baseline always predicts ${display(result.baseline.value)} (training mean).`;
  el('performance-tables').replaceChildren(overall, ...breakdowns);
  highlightGroupPerformance();
  el('evaluation-results').hidden = false;
}

el('evaluation-form').addEventListener('submit', async event => {
  event.preventDefault();
  const models = selectedModels();
  if (evaluationRequest || !evaluationTarget || !models.length) return;
  clearEvaluation();
  const controller = new AbortController();
  evaluationRequest = controller;
  el('evaluation-settings').disabled = true;
  showProgress('evaluation', {message: 'Starting evaluation…'});
  try {
    const result = await request('/api/lab/evaluate', {
      method: 'POST', signal: controller.signal, headers: {'Content-Type': 'application/json'},
      onProgress: progress => {
        if (!controller.signal.aborted) showProgress('evaluation', progress);
      },
      body: JSON.stringify({
        dataset, target: el('x-axis').value, mode: el('prediction-mode').value,
        models, train_percent: el('train-percent').valueAsNumber,
        selected_group: selectedCell.x,
      }),
    });
    if (controller.signal.aborted) return;
    showPerformance(result);
    showStatus('evaluation-status', '');
  } catch (error) {
    if (!controller.signal.aborted) showStatus('evaluation-status', error.message, true);
  } finally {
    if (evaluationRequest === controller) {
      evaluationRequest = null;
      el('evaluation-settings').disabled = false;
      el('evaluation-progress').hidden = true;
    }
  }
});

el('prediction-mode').addEventListener('change', () => {
  updateModelOptions();
  clearEvaluation();
});
el('model-choices').addEventListener('change', clearEvaluation);
el('train-percent').addEventListener('input', () => {
  const input = el('train-percent');
  el('test-percent').value = input.validity.valid ? `${100 - input.valueAsNumber}% test` : '';
  clearEvaluation();
});

function validateFiles(files) {
  if (!files.length || files.length > MAX_IMAGES) return 'Choose between 1 and 19 images.';
  if (files.some(file => file.size > MAX_FILE) || files.reduce((total, file) => total + file.size, 0) > MAX_BATCH) {
    return 'Each image must be at most 5 MB and the full batch at most 40 MB.';
  }
  return '';
}

function setUploadBusy(busy) {
  uploadBusy = busy;
  el('images').disabled = busy;
  el('title').disabled = busy;
  el('group-editor').disabled = busy;
  el('run').disabled = busy || Boolean(validateFiles([...el('images').files]));
}

function renderGroups() {
  const scroll = el('files').scrollTop;
  el('upload-groups').replaceChildren();
  for (const name of groupNames) {
    const item = document.createElement('li');
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = '×';
    remove.setAttribute('aria-label', `Remove group ${name}`);
    remove.addEventListener('click', () => {
      groupNames.splice(groupNames.indexOf(name), 1);
      for (const groups of memberships) groups.delete(name);
      renderGroups();
      el('group-name').focus();
    });
    item.append(name, remove);
    el('upload-groups').append(item);
  }
  el('files').replaceChildren();
  if (el('group-editor').hidden) return;
  for (const [index, file] of [...el('images').files].entries()) {
    const item = document.createElement('li');
    const fields = document.createElement('fieldset');
    const legend = document.createElement('legend');
    legend.textContent = file.name;
    fields.append(legend);
    for (const name of groupNames) {
      const label = document.createElement('label');
      const check = document.createElement('input');
      check.type = 'checkbox';
      check.checked = memberships[index].has(name);
      check.addEventListener('change', () => {
        if (check.checked) memberships[index].add(name);
        else memberships[index].delete(name);
      });
      label.append(check, name);
      fields.append(label);
    }
    item.append(fields);
    el('files').append(item);
  }
  el('files').scrollTop = scroll;
}

function addGroup() {
  const entry = el('group-name');
  const name = entry.value.trim();
  if (!name || groupNames.some(group => group.toLowerCase() === name.toLowerCase())) {
    showStatus('upload-status', name ? 'That group already exists.' : 'Enter a group name.', true);
    entry.focus();
    return;
  }
  groupNames.push(name);
  entry.value = '';
  renderGroups();
  showStatus('upload-status', '');
  entry.focus();
}

function showFiles() {
  const files = [...el('images').files];
  const error = validateFiles(files);
  memberships = files.map(() => new Set());
  el('group-editor').hidden = Boolean(error);
  renderGroups();
  showStatus('upload-status', files.length ? error : '', Boolean(error));
  setUploadBusy(uploadBusy);
}

async function watchUpload(id) {
  try {
    const result = await request(`/api/lab/uploads/${id}`);
    if (result.status === 'running') {
      showStatus('upload-status', `Inference · ${result.completed}/${result.count} images`);
      setTimeout(() => watchUpload(id), 2000);
      return;
    }
    setUploadBusy(false);
    if (result.status === 'complete') {
      showStatus('upload-status', `Inference complete · ${imageCount(result.count)}`);
      el('open-upload').hidden = false;
      if (mode === 'upload') await loadDataset(id);
    } else {
      showStatus('upload-status', result.error, true);
    }
  } catch (error) {
    setUploadBusy(false);
    showStatus('upload-status', error.message + ' Reload to check the run.', true);
  }
}

el('upload-panel').addEventListener('submit', async event => {
  event.preventDefault();
  if (uploadBusy) return;
  const files = [...el('images').files];
  const error = validateFiles(files);
  if (error) {
    showStatus('upload-status', error, true);
    return;
  }
  const body = new FormData();
  body.append('metadata', JSON.stringify({
    title: el('title').value,
    groups: memberships.map(groups => [...groups]),
  }));
  for (const file of files) body.append('images', file);
  setUploadBusy(true);
  showStatus('upload-status', 'Uploading images…');
  try {
    const job = await request('/api/lab/uploads', {method: 'POST', body});
    uploadId = job.id;
    el('open-upload').hidden = true;
    if (mode === 'upload') setURL(uploadId);
    await watchUpload(uploadId);
  } catch (error) {
    setUploadBusy(false);
    showStatus('upload-status', error.message, true);
  }
});

el('example-mode').addEventListener('click', () => {
  setMode('example');
  if (dataset !== el('dataset').value || !report) loadDataset(el('dataset').value);
  else setURL(dataset);
});
el('upload-mode').addEventListener('click', () => setMode('upload'));
el('x-axis').addEventListener('change', () => {
  updateYAxis();
  selectedCell = undefined;
  evaluationTarget = null;
  clearEvaluation();
  el('evaluation-panel').hidden = true;
  refreshAnalysis();
});
el('y-axis').addEventListener('change', refreshAnalysis);
el('statistic').addEventListener('change', refreshAnalysis);
el('views').addEventListener('change', refreshAnalysis);
el('images').addEventListener('change', showFiles);
el('add-group').addEventListener('click', addGroup);
el('group-name').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.isComposing) {
    event.preventDefault();
    addGroup();
  }
});
el('more').addEventListener('click', renderStimuli);
el('open-upload').addEventListener('click', () => {
  setMode('upload');
  loadDataset(uploadId);
});

function start() {
  const initial = new URLSearchParams(location.search).get('dataset') || 'massvis';
  if (UPLOAD_ID.test(initial)) {
    setMode('upload');
    setUploadBusy(true);
    uploadId = initial;
    showStatus('upload-status', 'Checking inference status…');
    watchUpload(initial);
  } else {
    loadDataset(el('dataset').value);
  }
}

start();
