// Prints a Markdown summary of every result file under the given folder.
const fs = require('fs');
const path = require('path');

function summarise(results, expected = 24) {
  const n = (s) => results.filter((r) => r.status === s).length;
  const missed = Math.max(0, expected - results.length);
  const ist = (id) => new Date(id).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', dateStyle: 'medium', timeStyle: 'short' });
  const rows = [...results].sort((a, b) => a.id.localeCompare(b.id))
    .map((r) => `| ${ist(r.id)} | ${r.status} | ${r.name} | ${r.seconds}s | ${(r.error || '').replace(/\|/g, '/')} |`);
  return [
    '## JugnuCraft form: last 24 hours', '',
    `**Submitted:** ${n('submitted')} · **Blocked by bot check:** ${n('blocked')} · **Failed:** ${n('failed')} · **Runs missing:** ${missed}`, '',
    '| Time (IST) | Result | Test name | Took | Error |', '|---|---|---|---|---|', ...rows,
  ].join('\n');
}

if (require.main === module) {
  const dir = process.argv[2];
  const files = fs.existsSync(dir) ? fs.readdirSync(dir, { recursive: true }).filter((f) => f.endsWith('result.json')) : [];
  console.log(summarise(files.map((f) => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')))));
}
module.exports = { summarise };
