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
      const run = 'a'.repeat(64);
      await page.route('**/ridge_interpretability/report.json', route => route.fulfill({json: {
        run, r2: 0.2, images: 120, groups: 118, limits: {ablation: 0.12, permutation: 0.24, haufe: 0.35},
        regions: Array.from({length: 120}, (_, i) => ({
          name: `${i < 60 ? 'left' : 'right'}:Region ${i + 1}`,
          ablation: (i - 60) / 500,
          permutation: (60 - i) / 250
        }))
      }}));
      const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aXioAAAAASUVORK5CYII=', 'base64');
      await page.route(`**/ridge_interpretability/${run}/*.png`,
        route => route.fulfill({contentType: 'image/png', body: png}));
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
    assert.match(await page.locator('#summary').innerText(), /Full-model OOF R²/);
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
    for (const metric of ['ablation', 'permutation', 'haufe']) {
      await page.locator('#metric').selectOption(metric);
      await page.locator('#view').selectOption('all');
      assert.equal(await page.locator('#region-section').isVisible(), metric !== 'haufe');
      assert.equal(await page.locator('#time').isVisible(), metric === 'haufe');
      const limit = await page.locator('#high').textContent();
      for (const time of metric === 'haufe' ? ['0','1','2'] : ['0']) {
        if (metric === 'haufe') await page.locator('#time').selectOption(time);
        await page.waitForFunction(() => {
          const images = [...document.querySelectorAll('#panels img')];
          return images.length === 5 && images.every(img => img.complete && img.naturalWidth > 0);
        });
        assert.equal(await page.locator('#high').textContent(), limit);
      }
    }
    await page.route('**/ridge_interpretability/report.json', route => route.fulfill({status:404, body:''}));
    await page.reload();
    await page.getByText('python -m web.interpret_ridge', {exact: true}).waitFor();
    assert.equal(await page.locator('#results').isVisible(), false);
    await page.getByRole('link', {name:'Back to the lab', exact:true}).click();
    await page.getByRole('link', {name:'Ridge interpretability', exact:true}).waitFor();
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
