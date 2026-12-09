import {buildChart, supportsSlope} from './prediction-comparison-chart.js';

const el = id => document.getElementById(id);
const cellLevels = ['Low', 'Middle', 'High'];
const fields = {
  observed_pc: ['Observed complexity', 'quantitative'],
  tribe_prediction: ['TRIBE v2 prediction', 'quantitative'],
  metadata_prediction: ['Metadata prediction', 'quantitative'],
  prediction_gap: ['Prediction difference', 'quantitative'],
  tribe_absolute_error: ['TRIBE v2 absolute error', 'quantitative'],
  metadata_absolute_error: ['Metadata absolute error', 'quantitative'],
  error_gap: ['Absolute error difference', 'quantitative'],
  predicted_pc: ['Predicted complexity', 'quantitative'],
  absolute_error: ['Absolute error', 'quantitative'],
  ivc: ['IVC', 'quantitative'],
  edge_density: ['Edge density', 'quantitative'],
  source: ['Prediction source', 'nominal', ['TRIBE v2', 'Metadata']],
  category: ['MASSVIS category', 'nominal'],
  ivc_cell: ['IVC cell', 'ordinal', cellLevels],
  edge_density_cell: ['Edge density cell', 'ordinal', cellLevels],
  pc_cell: ['PC cell', 'ordinal', cellLevels],
  group: ['Evaluation group', 'nominal'],
  fold: ['Test fold', 'ordinal'],
  bar: ['Bar chart', 'nominal'],
  map: ['Map', 'nominal'],
  background_color: ['Non-white background', 'nominal'],
  multi_panel: ['Multi-panel', 'nominal'],
  image_id: ['Image ID', 'nominal'],
  count: ['COUNT', 'quantitative']
};
const pairedOnly = [
  'tribe_prediction', 'metadata_prediction', 'prediction_gap',
  'tribe_absolute_error', 'metadata_absolute_error', 'error_gap'
];
const sourceOnly = ['source', 'predicted_pc', 'absolute_error'];
const positionShelves = ['x', 'y', 'column', 'row'];
const markShelves = ['size', 'color', 'shape', 'detail', 'text'];
const edgeFields = ['edge_density', 'edge_density_cell'];
const tableColumns = [
  'image_id', 'category', ...edgeFields, 'observed_pc', 'tribe_prediction', 'metadata_prediction',
  'prediction_gap', 'tribe_absolute_error', 'metadata_absolute_error', 'error_gap'
];
const pageSize = 15;
const thousands = new Intl.NumberFormat();
const collator = new Intl.Collator(undefined, {numeric: true});
const performanceOnly = new URLSearchParams(location.search).get('view') === 'performance';
if (performanceOnly) document.body.classList.add('performance-view');

let images = [];
let sourceRows = [];
let data = [];
let cohort = [];
let layout;
let availableFields;
let tableFields;
let shelves = {};
let mark = 'auto';
let chart;
let chartBrush = {};
let page = 0;
let sort = {key: 'image_id', ascending: true};
let filterTimer;
let draggedField;
let chartWidth;

const filters = new Map();
const shelfControls = new Map();

function fieldNames() {
  const hidden = layout === 'paired' ? sourceOnly : pairedOnly;
  return availableFields.filter(field => !hidden.includes(field));
}

function fieldsFor(channel) {
  const names = fieldNames();
  if (channel === 'filter') return names.filter(field => field !== 'count');
  if (channel === 'size') return names.filter(field => fields[field][1] === 'quantitative');
  if (['column', 'row', 'shape', 'detail'].includes(channel)) {
    return names.filter(field => fields[field][1] !== 'quantitative' && (channel === 'detail' || field !== 'image_id'));
  }
  if (channel === 'text' || channel === 'any') return names;
  return names.filter(field => field !== 'image_id');
}

function options(select, choices, value = '') {
  select.replaceChildren(...choices.map(([key, label]) => new Option(label, key)));
  select.value = value;
}

function button(label, action, accessibleName = label) {
  const node = document.createElement('button');
  node.type = 'button';
  node.textContent = label;
  node.setAttribute('aria-label', accessibleName);
  node.title = accessibleName;
  node.addEventListener('click', action);
  return node;
}

function dropTarget(target, channel, action) {
  target.addEventListener('dragover', event => {
    if (!fieldsFor(channel).includes(draggedField)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
    target.classList.add('drop-ready');
  });
  target.addEventListener('dragleave', event => {
    if (!target.contains(event.relatedTarget)) target.classList.remove('drop-ready');
  });
  target.addEventListener('drop', event => {
    if (!fieldsFor(channel).includes(draggedField)) return;
    event.preventDefault();
    target.classList.remove('drop-ready');
    action(draggedField);
  });
}

function setShelf(channel, field) {
  if (field) shelves[channel] = {field, op: ''};
  else delete shelves[channel];
  updateShelves();
  renderChart();
}

function placeField(field) {
  const priority = field === 'image_id' ? ['detail', 'text'] :
    field === 'source' ? ['color', 'x', 'y', 'column', 'row'] :
    [...positionShelves.slice(0, 2), ...markShelves, 'column', 'row'];
  const compatible = priority.filter(channel => fieldsFor(channel).includes(field));
  const channel = compatible.find(key => !shelves[key]);
  if (channel) {
    setShelf(channel, field);
    return;
  }
  shelfControls.get(compatible[0]).picker.focus();
}

function fieldSymbol(field) {
  return fields[field][1] === 'quantitative' ? '#' : 'Aa';
}

function renderFields() {
  el('fields').replaceChildren(...fieldNames().map(field => {
    const item = document.createElement('li');
    item.className = 'data-field';
    const type = document.createElement('span');
    type.className = 'field-type';
    type.textContent = fieldSymbol(field);
    type.setAttribute('aria-hidden', 'true');
    const label = document.createElement('span');
    label.textContent = fields[field][0];
    const filter = field === 'count' ? document.createElement('span') : button('', () => addFilter(field), `Filter by ${label.textContent}`);
    filter.className = 'field-filter';
    const add = button('+', () => placeField(field), `Add ${label.textContent} to encoding`);
    add.className = 'field-add';
    item.append(type, label, filter, add);
    item.draggable = true;
    item.addEventListener('dragstart', event => {
      draggedField = field;
      event.dataTransfer.setData('text/plain', field);
      event.dataTransfer.effectAllowed = 'copy';
    });
    item.addEventListener('dragend', () => {
      draggedField = undefined;
      document.querySelectorAll('.drop-ready').forEach(node => node.classList.remove('drop-ready'));
    });
    return item;
  }));
}

function createShelf(channel, parent) {
  const shelf = document.createElement('div');
  shelf.className = 'shelf';
  const label = document.createElement('label');
  const slot = document.createElement('div');
  slot.className = 'shelf-slot';
  const picker = document.createElement('select');
  picker.className = 'shelf-picker';
  picker.id = channel;
  label.htmlFor = channel;
  label.className = 'shelf-label';
  label.textContent = channel;
  const change = field => channel === 'any' ? placeField(field) : setShelf(channel, field);
  picker.addEventListener('change', () => {
    change(picker.value);
    if (channel === 'any') picker.value = '';
  });
  slot.append(picker);
  if (channel !== 'any') {
    const transform = document.createElement('select');
    transform.className = 'shelf-transform';
    transform.setAttribute('aria-label', `Transform ${channel}`);
    transform.title = `Transform ${channel}`;
    transform.addEventListener('change', () => {
      shelves[channel].op = transform.value;
      renderChart();
    });
    const remove = button('×', () => { setShelf(channel, ''); picker.focus(); }, `Remove ${channel} encoding`);
    slot.append(transform, remove);
    shelfControls.set(channel, {shelf, picker, transform, remove});
  } else {
    shelfControls.set(channel, {shelf, picker});
  }
  shelf.append(label, slot);
  parent.append(shelf);
  dropTarget(shelf, channel, change);
}

function updateShelves() {
  for (const [channel, {shelf, picker, transform, remove}] of shelfControls) {
    const {field, op} = shelves[channel] || {};
    const choices = fieldsFor(channel).map(key => [key, `${fieldSymbol(key)}  ${fields[key][0]}`]);
    options(picker, [['', 'Drop a field here'], ...choices], field || '');
    shelf.toggleAttribute('data-filled', Boolean(field));
    if (!transform) continue;
    remove.hidden = !field;
    transform.hidden = !field || field === 'count' || fields[field][1] !== 'quantitative' ||
      !['x', 'y', 'color', 'size'].includes(channel);
    const transforms = [['', 'Raw'], ['mean', 'Mean']];
    if (['x', 'y'].includes(channel)) transforms.push(['bin', 'Bin']);
    options(transform, transforms, op || '');
  }
  el('mark').value = mark;
  el('clear-encoding').disabled = !Object.keys(shelves).length && mark === 'auto';
}

function resetEncoding() {
  setDefaultShelves();
  renderChart();
}

function setDefaultShelves() {
  shelves = layout === 'paired'
    ? {x: {field: 'metadata_prediction'}, y: {field: 'tribe_prediction'}}
    : {
        x: {field: 'source'}, y: {field: 'absolute_error'}, column: {field: 'ivc_cell'},
        row: {field: 'pc_cell'}, color: {field: 'source'}
      };
  mark = layout === 'paired' ? 'auto' : 'violin';
  updateShelves();
}

function addFilter(field) {
  if (!field) return;
  if (filters.has(field)) {
    el(`filter-${field}`).focus();
    return;
  }
  filters.set(field, {value: '', min: '', max: ''});
  renderFilters();
  el(`filter-${field}`).focus();
}

function clearFilter(field) {
  filters.delete(field);
  renderFilters();
  applyFilters();
  el('filter-picker').focus();
}

function renderFilters() {
  const choices = fieldsFor('filter').filter(field => !filters.has(field)).map(field => [field, fields[field][0]]);
  options(el('filter-picker'), [['', 'Add or drop a field'], ...choices]);
  el('clear-filters').hidden = filters.size === 0;
  const cards = [];
  for (const [field, state] of filters) {
    const [name, type, order] = fields[field];
    const card = document.createElement('div');
    card.className = 'active-filter';
    const heading = document.createElement('div');
    heading.className = 'pane-heading';
    const label = document.createElement(type === 'quantitative' ? 'span' : 'label');
    label.textContent = name;
    const id = `filter-${field}`;
    if (label.tagName === 'LABEL') label.htmlFor = id;
    heading.append(label, button('×', () => clearFilter(field), `Remove ${name} filter`));
    card.append(heading);

    if (type === 'quantitative') {
      const range = document.createElement('div');
      range.className = 'range-inputs';
      for (const bound of ['min', 'max']) {
        const boundLabel = document.createElement('label');
        boundLabel.textContent = bound === 'min' ? 'Minimum' : 'Maximum';
        const input = document.createElement('input');
        input.type = 'number';
        input.step = 'any';
        input.id = bound === 'min' ? id : `${id}-max`;
        input.setAttribute('aria-label', `${name} ${boundLabel.textContent.toLowerCase()}`);
        input.value = state[bound];
        input.addEventListener('input', () => {
          state[bound] = input.value;
          queueFilter();
        });
        boundLabel.append(input);
        range.append(boundLabel);
      }
      card.append(range);
    } else if (field === 'image_id') {
      const input = document.createElement('input');
      input.id = id;
      input.type = 'search';
      input.placeholder = 'e.g. 4259.png';
      input.value = state.value;
      input.addEventListener('input', () => {
        state.value = input.value;
        queueFilter();
      });
      card.append(input);
    } else {
      const select = document.createElement('select');
      select.id = id;
      const base = layout === 'paired' ? images : sourceRows;
      const values = order || [...new Set(base.map(row => String(row[field])))].sort(collator.compare);
      options(select, [['', 'All'], ...values.map(value => [value, value])], state.value);
      select.addEventListener('change', () => {
        state.value = select.value;
        applyFilters();
      });
      card.append(select);
    }
    cards.push(card);
  }
  el('filters').replaceChildren(...cards);
}

function queueFilter() {
  clearTimeout(filterTimer);
  filterTimer = setTimeout(applyFilters, 140);
}

function applyFilters() {
  clearTimeout(filterTimer);
  const rows = layout === 'paired' ? images : sourceRows;
  data = rows.filter(row => {
    for (const [field, {value, min, max}] of filters) {
      if ((min || max) && row[field] == null) return false;
      if (min && row[field] < Number(min)) return false;
      if (max && row[field] > Number(max)) return false;
      if (field === 'image_id') {
        if (!row[field].toLowerCase().includes(value.toLowerCase().trim())) return false;
      } else if (value && String(row[field]) !== value) return false;
    }
    return true;
  });
  const included = new Set(data.map(row => row.image_id));
  cohort = filters.size ? images.filter(row => included.has(row.image_id)) : images;
  renderChart();
}

function completePairs(rows) {
  if (shelves.column?.field === 'source' || shelves.row?.field === 'source') return [];
  const counts = new Map();
  for (const {image_id} of rows) counts.set(image_id, (counts.get(image_id) || 0) + 1);
  return rows.filter(row => counts.get(row.image_id) === 2);
}

async function renderChart() {
  const host = el('chart');
  chartWidth = host.clientWidth;
  const viewPicker = el('comparison-views');
  const slopeAvailable = supportsSlope(shelves, fields);
  const showPairs = mark === 'slope' && slopeAvailable;
  const edgeEncodings = Object.values(shelves).map(({field}) => field).filter(field => edgeFields.includes(field));
  const encodedRows = edgeEncodings.length ? data.filter(row => edgeEncodings.every(field => row[field] != null)) : data;
  const chartRows = showPairs ? completePairs(encodedRows) : encodedRows;
  viewPicker.hidden = !slopeAvailable;
  for (const choice of viewPicker.querySelectorAll('button')) {
    choice.setAttribute('aria-pressed', String(choice.dataset.mark === mark));
  }
  if (chart) chart.finalize();
  chart = undefined;
  chartBrush = {};
  page = 0;
  if (!performanceOnly) renderTable();

  const hasMissingGroups = performanceOnly && encodedRows.length < data.length;
  const imageCount = hasMissingGroups ? new Set(encodedRows.map(row => row.image_id)).size : cohort.length;
  const predictionCount = hasMissingGroups ? encodedRows.length : data.length;
  const count = `${thousands.format(imageCount)} of ${thousands.format(images.length)} images`;
  const countLabel = layout === 'paired' ? count : `${count} · ${thousands.format(predictionCount)} predictions`;
  el('chart-count').textContent = showPairs ? `${thousands.format(chartRows.length / 2)} paired images` : countLabel;
  el('chart-note').textContent = '';

  if (!Object.keys(shelves).length || !chartRows.length || !window.vegaEmbed) {
    if (!data.length) host.textContent = 'No images match the current filters.';
    else if (!encodedRows.length) host.textContent = 'Edge density values are unavailable for the filtered images.';
    else if (!chartRows.length) host.textContent = 'No images have both predictions in the same panel.';
    else if (!Object.keys(shelves).length) host.textContent = 'Add a field to start the view.';
    else host.textContent = 'The chart libraries could not load. The prediction table is still available.';
    return;
  }
  const mount = document.createElement('div');
  mount.className = 'chart-mount';
  host.replaceChildren(mount);
  try {
    const {spec, brush, equalLine, violin, slope} = buildChart(shelves, mark, fields, chartRows, layout, chartWidth);
    const result = await window.vegaEmbed(mount, spec, {actions: false, renderer: 'canvas'});
    if (mount.parentNode !== host) {
      result.finalize();
      return;
    }
    chart = result;
    if (brush) result.view.addSignalListener('brush', (_, bounds) => {
      chartBrush = bounds || {};
      page = 0;
      renderTable();
    });
    const notes = [];
    if (violin) notes.push('Each violin is scaled to its peak density. Dots are individual predictions, jittered horizontally.');
    else if (mark === 'violin') notes.push('A violin uses a categorical X field and a raw numeric Y field.');
    if (slope) notes.push('Each line connects the two predictions for one image. Hover over a dot to highlight the pair. Only complete pairs are shown.');
    else if (mark === 'slope') notes.push('A slope chart uses Prediction source on X and a raw numeric field on Y.');
    if (brush) notes.push('Drag across the chart to inspect selected images in the table.');
    if (equalLine) notes.push('The dashed line marks equal values.');
    if (Object.values(shelves).some(({field}) => field === 'prediction_gap' || field === 'error_gap')) {
      notes.push('Differences are TRIBE v2 minus metadata.');
    }
    el('chart-note').textContent = notes.join(' ');
  } catch (error) {
    if (mount.parentNode === host) host.textContent = 'Unable to draw this encoding. Give another field or mark a try.';
    console.error(error);
  }
}
function renderTable() {
  const bounds = Object.entries(chartBrush);
  const selected = bounds.length ? new Set(data.filter(row =>
    bounds.every(([key, [lo, hi]]) => row[key] != null && row[key] >= lo && row[key] <= hi)
  ).map(row => row.image_id)) : null;
  const rows = selected ? cohort.filter(row => selected.has(row.image_id)) : cohort.slice();
  const {key, ascending} = sort;
  const [, type, order] = fields[key];
  rows.sort((a, b) => {
    if (a[key] == null) return b[key] == null ? 0 : 1;
    if (b[key] == null) return -1;
    const comparison = type === 'quantitative' ? a[key] - b[key] : order
      ? order.indexOf(a[key]) - order.indexOf(b[key]) : collator.compare(a[key], b[key]);
    return ascending ? comparison : -comparison;
  });
  for (const [index, field] of tableFields.entries()) {
    const heading = el('table-head').children[index];
    heading.setAttribute('aria-sort', field === key ? (ascending ? 'ascending' : 'descending') : 'none');
  }

  const pages = Math.ceil(rows.length / pageSize);
  page = Math.min(page, Math.max(0, pages - 1));
  const tableRows = rows.slice(page * pageSize, (page + 1) * pageSize).map(row => {
    const tr = document.createElement('tr');
    for (const field of tableFields) {
      const td = document.createElement('td');
      const value = row[field];
      td.textContent = typeof value === 'number' ? value.toFixed(field === 'edge_density' ? 4 : 2) : value ?? '—';
      tr.append(td);
    }
    return tr;
  });
  if (!tableRows.length) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = tableFields.length;
    td.textContent = selected ? 'No images in this selection.' : 'No images match the current filters.';
    tr.append(td);
    tableRows.push(tr);
  }
  el('table-body').replaceChildren(...tableRows);
  el('table-count').textContent = selected
    ? `${thousands.format(rows.length)} selected of ${thousands.format(cohort.length)} filtered images`
    : `${thousands.format(rows.length)} images · Differences are TRIBE v2 minus metadata`;
  el('clear-selection').hidden = !selected;
  el('page-number').textContent = pages ? `Page ${thousands.format(page + 1)} of ${thousands.format(pages)}` : 'No pages';
  el('previous').disabled = page === 0;
  el('next').disabled = page + 1 >= pages;
}

function setup() {
  const resize = new ResizeObserver(() => {
    const width = el('chart').clientWidth;
    if (width && width !== chartWidth && data.length && (shelves.column || shelves.row)) renderChart();
  });
  resize.observe(el('chart'));
  if (performanceOnly && window.parent !== window) {
    new ResizeObserver(([entry]) => {
      window.parent.postMessage({performanceChartHeight: entry.contentRect.height}, location.origin);
    }).observe(document.querySelector('.comparison'));
  }
  if (performanceOnly && availableFields.includes('edge_density_cell')) {
    const picker = el('performance-columns');
    const choices = picker.querySelectorAll('button');
    picker.hidden = false;
    for (const choice of choices) {
      choice.addEventListener('click', () => {
        if (shelves.column.field === choice.dataset.column) return;
        setShelf('column', choice.dataset.column);
        for (const option of choices) option.setAttribute('aria-pressed', String(option === choice));
      });
    }
  }
  for (const key of tableFields) {
    const heading = document.createElement('th');
    heading.scope = 'col';
    heading.append(button(fields[key][0], () => {
      sort = {key, ascending: key === sort.key ? !sort.ascending : true};
      page = 0;
      renderTable();
    }));
    el('table-head').append(heading);
  }
  for (const channel of positionShelves) createShelf(channel, el('position-shelves'));
  for (const channel of markShelves) createShelf(channel, el('mark-shelves'));
  createShelf('any', el('any-shelf'));

  el('layout').addEventListener('change', () => {
    layout = el('layout').value;
    for (const field of filters.keys()) {
      if (!fieldsFor('filter').includes(field)) filters.delete(field);
    }
    renderFields();
    renderFilters();
    setDefaultShelves();
    applyFilters();
  });
  const setMark = next => {
    if (mark === next) return;
    mark = next;
    updateShelves();
    renderChart();
  };
  el('mark').addEventListener('change', () => setMark(el('mark').value));
  for (const choice of el('comparison-views').querySelectorAll('button')) {
    choice.addEventListener('click', () => setMark(choice.dataset.mark));
  }
  el('clear-encoding').addEventListener('click', () => {
    shelves = {};
    mark = 'auto';
    updateShelves();
    renderChart();
  });
  el('filter-picker').addEventListener('change', () => addFilter(el('filter-picker').value));
  dropTarget(el('filter-panel'), 'filter', addFilter);
  el('clear-filters').addEventListener('click', () => {
    filters.clear();
    renderFilters();
    applyFilters();
    el('filter-picker').focus();
  });
  el('reset-view').addEventListener('click', resetEncoding);
  el('clear-selection').addEventListener('click', renderChart);
  el('prediction-table').addEventListener('toggle', () => {
    if (el('prediction-table').open) renderTable();
  });
  el('previous').addEventListener('click', () => { page--; renderTable(); });
  el('next').addEventListener('click', () => { page++; renderTable(); });
}

async function load() {
  try {
    const response = await fetch('/api/lab/prediction-comparison');
    if (!response.ok) throw new Error(`Saved predictions unavailable (HTTP ${response.status}).`);
    images = (await response.json()).map(row => {
      // A running lab can still return the combined cell label.
      const [ivc, pc] = row.evaluation_cell?.split(' / ') || [];
      return {
        ...row,
        ivc_cell: row.ivc_cell ?? ivc?.replace(/ IVC$/, ''),
        pc_cell: row.pc_cell ?? pc?.replace(/ PC$/, ''),
        prediction_gap: row.tribe_prediction - row.metadata_prediction,
        error_gap: row.tribe_absolute_error - row.metadata_absolute_error
      };
    });
    sourceRows = images.flatMap(row => [
      {...row, source: 'TRIBE v2', predicted_pc: row.tribe_prediction, absolute_error: row.tribe_absolute_error},
      {...row, source: 'Metadata', predicted_pc: row.metadata_prediction, absolute_error: row.metadata_absolute_error}
    ]);
    availableFields = Object.keys(fields).filter(field =>
      !edgeFields.includes(field) || images.some(row => row[field] != null));
    tableFields = tableColumns.filter(field => availableFields.includes(field));
    layout = el('layout').value;
    setup();
    renderFields();
    renderFilters();
    setDefaultShelves();
    el('load-status').hidden = true;
    el('explorer').hidden = false;
    applyFilters();
  } catch (error) {
    el('load-status').hidden = false;
    el('load-status').textContent = error.message || 'Unable to load saved predictions.';
    el('load-status').classList.add('error');
  }
}

load();
