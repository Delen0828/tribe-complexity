/* End-to-end check against the running lab. Use --fixture before computing the report. */
const assert = require('node:assert/strict');
const {chromium} = require('playwright');

async function main() {
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROME_PATH});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    const args = process.argv.slice(2);
    const base = args.find(arg => arg !== '--fixture') || 'http://127.0.0.1:8000/';
    if (args.includes('--fixture')) {
      const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aXioAAAAASUVORK5CYII=', 'base64');
      for (const mode of ['pad', 'fit']) {
        const run = (mode === 'pad' ? 'a' : 'b').repeat(64);
        await page.route(`**/ridge_interpretability/${mode}/report.json`, route => route.fulfill({json: {
          mode, run, r2: mode === 'pad' ? 0.2 : 0.3, images: 120, groups: 118,
          limits: {ablation: 0.12, permutation: 0.24, haufe: 0.35, region_only: 0.8},
          region_range: mode === 'pad' ? [0, 0.476] : [0.2, 0.676],
          regions: Array.from({length: 120}, (_, i) => ({
            name: `${i < 60 ? 'left' : 'right'}:Region ${i + 1}`,
            ablation: (i - 60) / 500,
            permutation: (60 - i) / 250,
            region_only: (i + (mode === 'fit' ? 50 : 0)) / 250
          }))
        }}));
        await page.route(`**/ridge_interpretability/${mode}/${run}/*.png`,
          route => route.fulfill({contentType: 'image/png', body: png}));
      }
    }
    await page.goto(new URL('lab/', base).href);
    await page.waitForFunction(() => document.querySelector('#results-description').textContent.includes('MASSVIS ·'));
    await page.waitForFunction(() => [...document.querySelectorAll('#maps img')]
      .some(img => img.complete && img.naturalWidth > 0));
    const stimulus = page.locator('#stimuli img').first();
    await stimulus.scrollIntoViewIfNeeded();
    await page.waitForFunction(() => document.querySelector('#stimuli img')?.naturalWidth > 0);
    await page.getByRole('link', {name: /Ridge interpretability/}).click();
    await page.locator('#results').waitFor();
    assert.match(await page.locator('#summary').innerText(), /TRIBE Pad · Full-model OOF R²/);
    const table = page.locator('#regions tr');
    assert.ok(await table.count() > 100);
    async function scores() {
      return table.locator('td:last-child').evaluateAll(cells => cells.map(c => Number(c.textContent)));
    }
    const descending = await scores();
    assert.deepEqual(descending, [...descending].sort((a, b) => b-a));
    await page.locator('#sort').selectOption('asc');
    assert.deepEqual(await scores(), descending.reverse());
    await page.locator('#metric').selectOption('permutation');
    assert.notDeepEqual(await scores(), descending);
    const regionScores = {};
    for (const mode of ['pad', 'fit']) {
      await page.locator('#mode').selectOption(mode);
      await page.locator('#results').waitFor();
      assert.match(await page.locator('#summary').innerText(), mode === 'pad' ? /TRIBE Pad/ : /TRIBE Fit/);
      assert.equal(new URL(page.url()).searchParams.get('mode'), mode);
      for (const metric of ['ablation', 'permutation', 'haufe', 'region_only']) {
        await page.locator('#metric').selectOption(metric);
        await page.locator('#view').selectOption('all');
        assert.equal(await page.locator('#region-section').isVisible(), metric !== 'haufe');
        assert.equal(await page.locator('#time').isVisible(), metric === 'haufe');
        const limit = await page.locator('#high').textContent();
        for (const time of metric === 'haufe' ? ['0','1','2'] : ['0']) {
          if (metric === 'haufe') await page.locator('#time').selectOption(time);
          const key = metric === 'haufe' ? `haufe-${time}` : metric;
          await page.waitForFunction(({mode, key}) => {
            const images = [...document.querySelectorAll('#panels img')];
            return images.length === 5 && images.every(img => img.complete && img.naturalWidth > 0 &&
              img.src.includes(`/ridge_interpretability/${mode}/`) && img.src.split('/').at(-1).startsWith(key));
          }, {mode, key});
          assert.equal(await page.locator('#high').textContent(), limit);
        }
      }
      assert.equal(await page.locator('#score-heading').innerText(), 'R²');
      assert.equal(await page.locator('#units').innerText(), 'Held-out R²');
      regionScores[mode] = await scores();
      assert.ok(Math.abs(Number(await page.locator('#low').innerText()) - Math.min(...regionScores[mode])) < 0.0001);
      assert.ok(Math.abs(Number(await page.locator('#high').innerText()) - Math.max(...regionScores[mode])) < 0.0001);
    }
    assert.notDeepEqual(regionScores.pad, regionScores.fit);
    await page.route('**/ridge_interpretability/fit/report.json', route => route.fulfill({status:404, body:''}));
    await page.reload();
    await page.getByText('python -m web.interpret_ridge --mode fit', {exact: true}).waitFor();
    assert.equal(await page.locator('#results').isVisible(), false);
    await page.locator('#mode').selectOption('pad');
    await page.locator('#results').waitFor();
    await page.locator('#mode').selectOption('fit');
    await page.getByRole('link', {name:'Back to the lab', exact:true}).click();
    assert.equal(new URL(page.url()).searchParams.get('dataset'), 'massvis_fit');
    assert.equal(await page.getByRole('link', {name:'Ridge interpretability', exact:true}).getAttribute('href'),
      'interpretability.html?mode=fit');
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
