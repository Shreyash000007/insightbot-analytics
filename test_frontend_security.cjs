/* Real frontend functions exercised with a DOM stub that rejects HTML sinks. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
class Element {
  constructor() {this.value = ''; this.children = []; this.handlers = {}; this.textContent = ''; this.classList = {remove() {}};}
  set innerHTML(value) {throw new Error('Unsafe HTML sink used');}
  replaceChildren() {this.children = [];}
  append(child) {this.children.push(child);}
  addEventListener(event, callback) {this.handlers[event] = callback;}
}
const elements = new Map();
const requests = [];
let storageCleared = false;
const context = vm.createContext({
  document: {getElementById(id) {if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id);}, createElement() {return new Element();}},
  Headers,
  localStorage: {removeItem(key) {storageCleared = key === 'paybill-ai-history';}, getItem() {throw new Error('Must not load persisted questions');}, setItem() {throw new Error('Must not persist secrets/questions');}},
  fetch: async (path, options) => {
    requests.push({path, options});
    return {ok: true, json: async () => ({data_loaded: true, row_count: 2, column_count: 1,
      success: true, status: 'completed', answer: '<img src=x onerror=alert(1)>', tools_used: ['statistics_tool'],
      images: ['javascript:alert(1)', 'data:image/png;base64,AAAA', 'data:image/png;base64,AAAA" onerror="bad']})};
  },
});
vm.runInContext(fs.readFileSync('static/app.js', 'utf8') + '\nglobalThis.testApi = {renderCharts, renderResult, clearSession};', context);
async function main() {
  assert.equal(requests.length, 0, 'No unauthenticated request on page load');
  assert.equal(storageCleared, true);
  const token = 'test-token-only-in-memory';
  context.document.getElementById('access-token').value = token;
  elements.get('access-form').handlers.submit({preventDefault() {}});
  await new Promise(setImmediate);
  assert.equal(elements.get('access-token').value, '');
  assert.equal(requests[0].options.headers.get('Authorization'), 'Bearer ' + token);
  assert.equal(requests[0].options.redirect, 'error');
  assert.equal(requests[0].options.credentials, 'omit');
  assert.equal(requests[0].options.cache, 'no-store');
  elements.get('question').value = '<script>alert(1)</script>';
  await elements.get('analyze-form').handlers.submit({preventDefault() {}});
  assert.equal(elements.get('result-output').textContent, '<img src=x onerror=alert(1)>');
  assert.equal(elements.get('history-list').children[0].textContent, '<script>alert(1)</script>');
  assert.equal(elements.get('charts-grid').children.length, 1);
  assert.equal(elements.get('charts-grid').children[0].children[0].src, 'data:image/png;base64,AAAA');
  elements.get('disconnect-btn').handlers.click();
  assert.equal(elements.get('question').value, '');
  assert.equal(elements.get('history-list').children.length, 0);
  assert.equal(elements.get('charts-grid').children.length, 0);
  assert.equal(elements.get('result-output').textContent, 'Your analysis output will appear here.');
  console.log('Frontend security: 15 assertions passed (DOM sink rejection, auth, PNG filtering, memory-only history, disconnect cleanup).');
}
main().catch(error => {console.error(error); process.exitCode = 1;});
