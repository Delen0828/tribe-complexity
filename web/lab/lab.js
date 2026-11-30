'use strict';

const el = id => document.getElementById(id);
const MAX_IMAGES = 19;
const MAX_FILE = 5 * 1024 * 1024;
const MAX_BATCH = 40 * 1024 * 1024;
const UPLOAD_ID = /^upload-[a-f0-9]{32}$/;
const format = new Intl.NumberFormat();
const imageCount = count => `${format.format(count)} ${count === 1 ? 'image' : 'images'}`;
let report, analysis, selectedGroup, gallery = [], shown = 0;
let mode = 'example', dataset = 'massvis', uploadId, uploadBusy = false;
let reportRequest, analysisRequest;
const groupNames = [];
let memberships = [];

async function request(url, options = {}) {
  const response = await fetch(url, {cache: 'no-store', ...options});
  if (!(response.headers.get('content-type') || '').includes('application/json')) {
    throw new Error('Lab API unavailable. Start the local service with ./scripts/start-visualizer-dev.sh.');
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The lab request failed.');
  return data;
}

function showStatus(id, text, error = false) {
  const node = el(id);
  node.textContent = text;
  node.hidden = !text;
  node.classList.toggle('error', error);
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

function setDatasetDescription() {
  el('dataset-description').textContent = el('dataset').value === 'massvis'
    ? 'A set of 12 charts and infographics with saved TRIBE v2 responses and human complexity ratings.'
    : 'The full MASSVIS collection, using the simulated responses saved on this server.';
}

async function loadDataset(id) {
  reportRequest?.abort();
  analysisRequest?.abort();
  const controller = new AbortController();
  reportRequest = controller;
  dataset = id;
  setURL(id);
  report = null;
  selectedGroup = undefined;
  el('maps').replaceChildren();
  el('scale').hidden = true;
  el('stimuli-panel').hidden = true;
  el('analysis-controls').hidden = true;
  showStatus('analysis-status', 'Loading dataset…');
  try {
    const loaded = await request('/api/report?' + new URLSearchParams({dataset: id}), {signal: controller.signal});
    if (controller.signal.aborted) return;
    report = loaded;
    el('group').replaceChildren(...report.attributes.map(attribute => new Option(attribute.label, attribute.key)));
    el('analysis-controls').hidden = false;
    el('results-description').textContent = `${report.title} · ${imageCount(report.count)}` +
      (report.complete ? '' : ` of ${format.format(report.selected_count)} simulated`);
    await refreshAnalysis();
  } catch (error) {
    if (error.name !== 'AbortError') showStatus('analysis-status', error.message, true);
  }
}

async function refreshAnalysis() {
  analysisRequest?.abort();
  const controller = new AbortController();
  analysisRequest = controller;
  const query = {dataset, x: el('group').value, statistic: el('statistic').value};
  el('maps').replaceChildren();
  el('scale').hidden = true;
  showStatus('analysis-status', 'Loading group responses…');
  try {
    const result = await request('/api/analysis?' + new URLSearchParams(query), {signal: controller.signal});
    if (controller.signal.aborted) return;
    analysis = result;
    renderMaps(query);
    showStatus('analysis-status', '');
  } catch (error) {
    if (error.name !== 'AbortError') showStatus('analysis-status', error.message, true);
  }
}

function renderMaps(query) {
  const views = el('views').value;
  const groups = analysis.axes.x.filter(group => group.indices.length);
  for (const group of groups) {
    const card = document.createElement('button');
    card.className = 'map-card';
    card.type = 'button';
    card.dataset.group = group.value;
    card.setAttribute('aria-controls', 'stimuli-panel');

    const heading = document.createElement('span');
    heading.className = 'map-title';
    const title = document.createElement('strong');
    title.textContent = group.label;
    const count = document.createElement('span');
    count.className = 'map-count';
    count.textContent = imageCount(group.indices.length);
    heading.append(title, count);

    const preview = document.createElement('span');
    preview.className = 'map-image';
    const image = document.createElement('img');
    image.alt = `Simulated cortical response for ${group.label}`;
    image.width = views === 'inferior' ? 285 : 570;
    image.height = {inferior: 257, four: 513, all: 770}[views];
    image.loading = 'lazy';
    const params = new URLSearchParams({...query, id: analysis.id, x_axis: query.x, x: group.value, views});
    image.src = '/api/map?' + params;
    image.addEventListener('error', () => {
      const error = document.createElement('span');
      error.className = 'help error';
      error.textContent = 'Brain map unavailable';
      preview.replaceChildren(error);
    });
    preview.append(image);
    card.append(heading, preview);
    card.addEventListener('click', () => selectGroup(group));
    el('maps').append(card);
  }
  const limit = analysis.limit.toPrecision(3);
  el('scale-low').textContent = '−' + limit;
  el('scale-high').textContent = '+' + limit;
  el('scale').hidden = false;
  selectGroup(groups.find(group => group.value === selectedGroup) || groups[0]);
}

function selectGroup(group) {
  selectedGroup = group.value;
  for (const button of el('maps').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.group === String(selectedGroup)));
  }
  const members = new Set(group.indices);
  gallery = report.rows.filter(row => members.has(row.index));
  shown = 0;
  el('stimuli-heading').textContent = `${group.label} stimuli`;
  el('stimuli-panel').hidden = false;
  el('stimuli').replaceChildren();
  renderStimuli();
}

function renderStimuli() {
  const end = Math.min(shown + 18, gallery.length);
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
    if (Number.isFinite(row.score)) {
      const score = document.createElement('small');
      score.textContent = `Complexity rating ${row.score.toFixed(1)} / 100`;
      link.append(score);
    }
    el('stimuli').append(link);
  }
  shown = end;
  el('stimuli-count').textContent = shown === gallery.length ? imageCount(shown)
    : `${format.format(shown)} of ${imageCount(gallery.length)}`;
  el('more').hidden = shown >= gallery.length;
}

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
  el('group-assignment-help').hidden = !groupNames.length;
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
      showStatus('upload-status', `Running inference · ${result.completed}/${result.count} images complete`);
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
    showStatus('upload-status', error.message + ' Reload to check the run again.', true);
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
el('dataset').addEventListener('change', () => {
  setDatasetDescription();
  loadDataset(el('dataset').value);
});
el('group').addEventListener('change', () => {
  selectedGroup = undefined;
  refreshAnalysis();
});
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

async function start() {
  const initial = new URLSearchParams(location.search).get('dataset') || 'massvis';
  if (initial === 'massvis_all') {
    el('dataset').add(new Option('MASSVIS · full dataset', 'massvis_all', true, true));
    setDatasetDescription();
  }
  if (UPLOAD_ID.test(initial)) {
    setMode('upload');
    setUploadBusy(true);
    uploadId = initial;
    showStatus('upload-status', 'Checking inference status…');
    watchUpload(initial);
  } else {
    loadDataset(el('dataset').value);
  }
  try {
    const catalog = await request('/api/reports');
    if (initial !== 'massvis_all' && catalog.some(entry => entry.id === 'massvis_all' && entry.available)) {
      el('dataset').add(new Option('MASSVIS · full dataset', 'massvis_all'));
    }
  } catch {
    // The bundled MASSVIS example has its own API route.
  }
}

start();
