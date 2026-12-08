const comparisonFields = [
  ['observed_pc', 'tribe_prediction', 'metadata_prediction', 'predicted_pc'],
  ['tribe_absolute_error', 'metadata_absolute_error', 'absolute_error']
];

function encode({field, op}, fields, channel, countTitle) {
  if (field === 'count') return {aggregate: 'count', type: 'quantitative', title: countTitle};

  const [title, type, sort] = fields[field];
  const encoding = {field, type, title};
  if (sort && ['x', 'y', 'color', 'row', 'column', 'shape'].includes(channel)) encoding.sort = sort;
  if (op === 'mean') {
    encoding.aggregate = op;
    encoding.title = 'Mean ' + title.toLowerCase();
  }
  if (op === 'bin') encoding.bin = {maxbins: 28};
  if (channel === 'color' && field === 'source') {
    encoding.scale = {domain: ['TRIBE v2', 'Metadata'], range: ['#087d75', '#a54b1f']};
  }
  if ((channel === 'x' || channel === 'y') && type !== 'quantitative') {
    encoding.axis = {labelAngle: 0, labelLimit: 100};
  }
  return encoding;
}

const discrete = encoding => encoding && encoding.type !== 'quantitative';
const rawNumber = encoding => encoding?.type === 'quantitative' && !encoding.aggregate && !encoding.bin;

export function buildChart(shelves, requestedMark, fields, rows, layout, availableWidth) {
  const countTitle = layout === 'paired' ? 'Image count' : 'Prediction count';
  const asCount = {aggregate: 'count', type: 'quantitative', title: countTitle};
  const encoding = {};
  const facet = {};
  for (const [channel, shelf] of Object.entries(shelves)) {
    const target = channel === 'column' || channel === 'row' ? facet : encoding;
    target[channel] = encode(shelf, fields, channel, countTitle);
  }
  const faceted = Object.keys(facet).length > 0;
  const positions = ['x', 'y'].filter(axis => encoding[axis]);
  const automatic = requestedMark === 'auto';
  const individualMarks = encoding.text || encoding.size || encoding.shape || encoding.detail;
  let mark = requestedMark;

  if (positions.length === 1 && ((automatic && !individualMarks) || mark === 'bar')) {
    const axis = positions[0];
    const other = axis === 'x' ? 'y' : 'x';
    const single = encoding[axis];
    if (rawNumber(single)) single.bin = {maxbins: 28};
    if (!single.aggregate) encoding[other] = asCount;
  } else if (!positions.length && !individualMarks) {
    if (automatic && discrete(encoding.color)) {
      const {field, type, title, sort} = encoding.color;
      encoding.x = {field, type, title, sort, axis: {labelAngle: 0}};
      encoding.y = asCount;
    } else {
      encoding.x = asCount;
    }
  }

  if (automatic) {
    const {x, y, text, shape, size, color, detail} = encoding;
    if (text) mark = 'text';
    else if (shape || size) mark = 'point';
    else if ((discrete(x) || x?.bin) && (discrete(y) || y?.bin) && !color && !detail) {
      mark = 'rect';
      encoding.color = asCount;
    } else {
      mark = [x, y].some(axis => axis?.aggregate || axis?.bin) ? 'bar' : 'point';
    }
  }

  if (mark === 'text' && !encoding.text) {
    const value = [encoding.y, encoding.x, encoding.color].find(Boolean);
    encoding.text = value || {value: '•'};
  }

  const {x, y, color} = encoding;
  if (mark === 'bar' && color && discrete(color)) {
    if (discrete(x) && y?.aggregate && x.field !== color.field) encoding.xOffset = color;
    if (discrete(y) && x?.aggregate && y.field !== color.field) encoding.yOffset = color;
    if (y?.aggregate) encoding.y = {...y, stack: null};
    if (x?.aggregate) encoding.x = {...x, stack: null};
  }

  const rawCoordinates = rawNumber(x) && rawNumber(y) && x.field !== y.field;
  const aggregated = Object.values(encoding).some(field => field.aggregate || field.bin);
  const equalLine = rawCoordinates && !aggregated &&
    ['point', 'tick'].includes(mark) && comparisonFields.some(keys => keys.includes(x.field) && keys.includes(y.field));
  const brush = rawCoordinates && !faceted && !aggregated && ['point', 'tick'].includes(mark);
  if (color) color.legend = {orient: 'top', columns: 2, labelLimit: 110};
  if (mark === 'point' || mark === 'tick') {
    for (const axis of [x, y]) {
      if (rawNumber(axis)) axis.scale = {zero: false};
    }
  }
  const usedFields = new Set();
  encoding.tooltip = aggregated ? [] : [{field: 'image_id', type: 'nominal', title: 'Image ID'}];
  for (const definition of [...Object.values(facet), ...Object.values(encoding)]) {
    const {field, type, title, aggregate, bin} = definition;
    const id = JSON.stringify([field, aggregate, bin]);
    if ((!field && !aggregate) || usedFields.has(id)) continue;
    usedFields.add(id);
    encoding.tooltip.push({field, type, title, aggregate, bin, ...(type === 'quantitative' ? {format: '.2~f'} : {})});
  }

  const markStyle = {type: mark, color: '#087d75', clip: true};
  if (mark === 'point') Object.assign(markStyle, {filled: true, opacity: .38, ...(encoding.size ? {} : {size: 24})});
  if (mark === 'bar' && color && (x?.bin || y?.bin)) markStyle.opacity = .55;
  if (mark === 'text') markStyle.fontSize = 11;
  const unit = {name: 'marks', mark: markStyle, encoding};
  if (brush) unit.params = [{name: 'brush', select: {type: 'interval', encodings: ['x', 'y']}}];

  let view = unit;
  if (equalLine) {
    const extent = rows.reduce(([lo, hi], row) => [
      Math.min(lo, row[x.field], row[y.field]), Math.max(hi, row[x.field], row[y.field])
    ], [Infinity, -Infinity]);
    const min = Math.floor(extent[0] / 5) * 5;
    const max = Math.max(min + 5, Math.ceil(extent[1] / 5) * 5);
    x.scale = y.scale = {domain: [min, max], nice: false};
    const rule = {
      transform: [{aggregate: [{op: 'count', as: 'records'}]}],
      mark: {type: 'rule', color: '#687985', strokeDash: [5, 4]},
      encoding: {
        x: {datum: min, type: 'quantitative', title: x.title, scale: x.scale},
        x2: {datum: max},
        y: {datum: min, type: 'quantitative', title: y.title, scale: y.scale},
        y2: {datum: max}
      }
    };
    view = {layer: [rule, unit]};
  }
  let sizing;
  if (faceted) {
    const columns = facet.column ? new Set(rows.map(row => row[facet.column.field])).size : 1;
    const spacing = 10;
    const plotWidth = Math.floor((availableWidth - 125 - spacing * (columns - 1)) / columns);
    sizing = {facet, spacing, spec: {width: Math.max(110, Math.min(210, plotWidth)), height: 155, ...view}};
  } else {
    sizing = {width: 'container', height: 365, autosize: {type: 'fit', contains: 'padding', resize: true}, ...view};
  }
  return {
    brush, equalLine,
    spec: {
      $schema: 'https://vega.github.io/schema/vega-lite/v6.json',
      data: {values: rows},
      ...sizing,
      padding: 8,
      config: {
        view: {stroke: '#dce5eb'},
        axis: {gridColor: '#e7eef1', labelColor: '#526778', titleColor: '#172839'},
        legend: {labelColor: '#526778', titleColor: '#172839'},
        range: {category: ['#087d75', '#a54b1f', '#485fb4', '#925990', '#8a6818', '#526778', '#819843', '#c66a79', '#5c8aa4']}
      }
    }
  };
}
