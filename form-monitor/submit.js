// Submits one labelled test enquiry and writes the outcome to result.json.
// --dry-run fills the form but does not submit it.
const fs = require('fs');
const { chromium } = require('playwright');
const { makeEntry } = require('./data');

const URL = 'https://www.jugnucraft.com/get-started';
const DRY = process.argv.includes('--dry-run');
const ATTEMPTS = 3;

async function attempt(browser, entry, state) {
  const context = await browser.newContext({ locale: 'en-IN', timezoneId: 'Asia/Kolkata' });
  // Declares itself, so the site can recognise and filter this traffic.
  await context.route(/^https:\/\/www\.jugnucraft\.com\//, (route) =>
    route.continue({ headers: { ...route.request().headers(), 'x-form-monitor': 'jugnucraft-form-monitor' } }));
  const page = await context.newPage();
  try {
    const res = await page.goto(URL, { waitUntil: 'load', timeout: 45000 });
    if (!res.ok()) throw new Error(`page returned HTTP ${res.status()}`);
    const form = page.getByRole('form', { name: 'Contact us' });
    const fields = [['First name', entry.firstName], ['Last name', entry.lastName], ['Email', entry.email], ['Message', entry.message]];
    if (entry.phone) fields.push(['Phone. Phone', entry.phone]);
    // Text typed before the page's scripts start is lost, so refill until it sticks.
    let ok = false;
    for (let i = 0; i < 8 && !ok; i++) {
      for (const [label, value] of fields) await form.getByRole('textbox', { name: label, exact: true }).fill(value);
      await page.waitForTimeout(1500);
      ok = true;
      for (const [label, value] of fields) {
        const box = form.getByRole('textbox', { name: label, exact: true });
        const good = label.startsWith('Phone') ? (await box.inputValue()) !== '' : (await box.inputValue()) === value;
        if (!good || (await box.getAttribute('data-empty-state')) === 'true') ok = false;
      }
    }
    if (!ok) throw new Error('form did not accept input');
    if (DRY) return 'dry-run';

    if (process.env.DEBUG) page.on('response', (r) => r.request().method() === 'POST' && console.error(r.status(), r.url()));
    const reply = page.waitForResponse((r) => r.request().method() === 'POST' && /form.*submi/i.test(r.url()), { timeout: 30000 });
    reply.catch(() => {});
    state.sent = true; // from here a retry could create a duplicate
    await form.getByRole('button', { name: 'Submit' }).click();
    // The site's own bot check is respected: record it, never try to pass it.
    const challenge = page.getByText(/confirm you.re human/i).waitFor({ timeout: 30000 }).then(() => null);
    challenge.catch(() => {});
    const r = await Promise.any([reply, challenge]).catch(() => { throw new Error('no response after clicking Submit'); });
    if (r === null) return 'blocked';
    if (!r.ok()) throw new Error(`submission rejected with HTTP ${r.status()}`);
    return 'submitted';
  } finally {
    await page.screenshot({ path: 'last.png', fullPage: true }).catch(() => {});
    await context.close();
  }
}

(async () => {
  const at = new Date();
  const id = at.toISOString();
  const entry = makeEntry({ id, email: process.env.TEST_EMAIL, phone: process.env.TEST_PHONE });
  const result = { id, status: 'failed', attempts: 0, error: null, name: `${entry.firstName} ${entry.lastName}`, message: entry.message };
  const state = { sent: false };
  const browser = await chromium.launch();
  while (result.attempts < ATTEMPTS && !state.sent) {
    result.attempts++;
    try {
      result.status = await attempt(browser, entry, state);
      result.error = null;
      break;
    } catch (e) {
      result.error = e.message.split('\n')[0];
      console.error(`attempt ${result.attempts}: ${result.error}`);
    }
  }
  await browser.close();
  result.seconds = Math.round((Date.now() - at) / 1000);
  fs.writeFileSync('result.json', JSON.stringify(result, null, 2));
  console.log(JSON.stringify(result, null, 2));
  if (result.status === 'failed') process.exitCode = 1;
})();
