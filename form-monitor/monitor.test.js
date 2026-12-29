const test = require('node:test');
const assert = require('node:assert');
const { makeEntry } = require('./data');
const { summarise } = require('./summary');

test('every entry is labelled and uses a safe address by default', () => {
  for (let i = 0; i < 500; i++) {
    const e = makeEntry({ id: 'x' });
    assert.match(e.lastName, /\(TEST\)$/);
    assert.match(e.message, /^\[TEST - AUTOMATED MONITOR/);
    assert.match(e.email, /^[a-z.]+@example\.com$/);
    assert.equal(e.phone, '');
  }
});

test('summary counts each outcome and missing runs', () => {
  const r = (status, h) => ({ id: `2026-01-01T0${h}:00:00.000Z`, status, name: 'A B (TEST)', seconds: 9, error: null });
  const s = summarise([r('submitted', 1), r('blocked', 2), r('failed', 3), r('blocked', 4)]);
  assert.match(s, /Submitted:\*\* 1 · \*\*Blocked by bot check:\*\* 2 · \*\*Failed:\*\* 1 · \*\*Runs missing:\*\* 20/);
  assert.match(summarise([]), /Runs missing:\*\* 24/);
});
