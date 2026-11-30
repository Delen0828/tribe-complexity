/* Run against a started lab with Playwright and its Chromium browser installed. */
const assert = require('node:assert/strict');
const path = require('node:path');
const {chromium} = require('playwright');

const base = process.argv[2] || 'http://127.0.0.1:8000/';
const stimulus = path.resolve(process.argv[3] || 'data/massvis/stimuli/751.png');
const secondStimulus = path.resolve('data/massvis/stimuli/4849.png');
const url = pathname => new URL(pathname, base).href;
const labels = page => page.locator('.map-title strong').allTextContents();

async function mapsLoaded(page, count) {
  await page.waitForFunction(expected => {
    const maps = [...document.querySelectorAll('.map-card img')];
    return maps.length === expected && maps.every(map => map.complete && map.naturalWidth > 0);
  }, count, {timeout: 60000});
}

async function main() {
  const executablePath = process.env.LAB_CHROMIUM_EXECUTABLE;
  const browser = await chromium.launch({executablePath});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1024}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));

    await page.goto(url('/'));
    assert.equal(new URL(page.url()).pathname, '/lab/');
    await mapsLoaded(page, 3);
    assert.deepEqual(await labels(page), ['Low', 'Mid', 'High']);
    await page.getByRole('button', {name: /^High/}).click();
    assert.equal(await page.locator('#stimuli-heading').textContent(), 'High stimuli');
    assert.equal(await page.locator('#stimuli a').count(), 4);
    await page.waitForFunction(() => [...document.querySelectorAll('#stimuli img')].every(img => img.naturalWidth > 0));
    await page.selectOption('#group', 'category');
    await mapsLoaded(page, 4);
    assert.deepEqual(await labels(page), ['Government', 'Infographic', 'News', 'Science']);
    await page.selectOption('#statistic', 'contrast');
    await mapsLoaded(page, 4);
    assert.match(await page.locator('.map-card img').first().getAttribute('src'), /statistic=contrast/);

    const catalog = await (await page.request.get(url('/api/reports'))).json();
    if (catalog.some(entry => entry.id === 'massvis_all' && entry.available)) {
      const full = await (await page.request.get(url('/api/report?dataset=massvis_all'), {timeout: 90000})).json();
      assert.equal(full.selected_count, 5800);
      const analysis = await (await page.request.get(url('/api/analysis?dataset=massvis_all&x=complexity'))).json();
      assert.deepEqual(analysis.axes.x.map(group => group.label), ['Low', 'Mid', 'High']);
      assert.equal(analysis.cells.reduce((sum, cell) => sum + cell.count, 0), full.count);
      const query = new URLSearchParams({id: analysis.id, dataset: 'massvis_all', x_axis: 'complexity', x: 'low'});
      const map = await page.request.get(url('/api/map?' + query));
      assert.equal(map.headers()['content-type'], 'image/png');
      console.log(`Full MASSVIS: ${full.count}/${full.selected_count} validated responses in three groups`);
    }

    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.setViewportSize({width: 1440, height: 1024});
    await page.getByRole('button', {name: 'Upload', exact: true}).click();
    const fixture = {name: 'fixture.png', mimeType: 'image/png', buffer: Buffer.from('fixture')};
    await page.locator('#images').setInputFiles(Array(20).fill(fixture));
    assert.match(await page.locator('#upload-status').textContent(), /1 and 19 images/);
    assert.equal(await page.locator('#run').isDisabled(), true);

    // Bypass the form to verify both sides of the limit at the HTTP endpoint.
    const body = new FormData();
    for (let index = 0; index < 19; index++) {
      body.append('images', new Blob(['fixture'], {type: 'image/png'}), `image-${index}.png`);
    }
    const nineteen = await fetch(url('/api/lab/uploads'), {method: 'POST', body});
    assert.equal(nineteen.status, 400);
    assert.match((await nineteen.json()).error, /readable still/);
    body.append('images', new Blob(['fixture'], {type: 'image/png'}), 'image-19.png');
    const tooMany = await fetch(url('/api/lab/uploads'), {method: 'POST', body});
    assert.equal(tooMany.status, 400);
    assert.match((await tooMany.json()).error, /1–19 images/);
    await page.locator('#images').setInputFiles([fixture]);
    await page.getByRole('button', {name: 'Run TRIBE v2 inference'}).click();
    await page.waitForFunction(() => document.querySelector('#upload-status').textContent.includes('readable still'));

    await page.fill('#title', 'MASSVIS upload test');
    await page.locator('#images').setInputFiles([stimulus, secondStimulus]);
    await page.locator('#files input').nth(0).fill('Science');
    await page.locator('#files input').nth(1).fill('Infographic');
    await page.getByRole('button', {name: 'Run TRIBE v2 inference'}).click();
    await page.waitForFunction(() => document.querySelector('#upload-status').textContent.includes('Inference complete'),
                               null, {timeout: 360000});
    await mapsLoaded(page, 2);
    assert.deepEqual(await labels(page), ['Infographic', 'Science']);
    await page.getByRole('button', {name: /^Science/}).click();
    assert.equal(await page.locator('#stimuli-heading').textContent(), 'Science stimuli');
    await page.waitForFunction(() => document.querySelector('#stimuli img')?.naturalWidth > 0);
    const dataset = new URL(page.url()).searchParams.get('dataset');
    assert.match(dataset, /^upload-[a-f0-9]{32}$/);
    const state = await (await page.request.get(url('/api/lab/uploads/' + dataset))).json();
    assert.deepEqual([state.status, state.completed, state.count], ['complete', 2, 2]);
    assert.equal((await page.request.get(url(`/run/lab/uploads/${dataset}/rows.json`))).status(), 404);
    await page.reload();
    await mapsLoaded(page, 2);
    assert.deepEqual(await labels(page), ['Infographic', 'Science']);
    assert.deepEqual(errors, []);
    console.log('MASSVIS grouped maps, mobile layout, upload limits, and live inference passed');
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
