const el = id => document.getElementById(id);
let contextKey = '';
let accessToken = '', recentQuestions = [], sessionVersion = 0;
const message = (text, type = 'success') => {
  el('message-box').textContent = text;
  el('message-box').className = text ? `message-box ${type}` : 'message-box hidden';
};
const loading = active => {
  el('submit-btn').disabled = active;
  el('refresh-data-btn').disabled = active;
};
async function apiFetch(path, options = {}) {
  const version = sessionVersion;
  const headers = new Headers(options.headers || {});
  headers.set('Authorization', `Bearer ${accessToken}`);
  const response = await fetch(path, {...options, headers, credentials: 'omit', cache: 'no-store', redirect: 'error'});
  const data = await response.json();
  if (version !== sessionVersion) throw new Error('Session changed. Please rerun the request.');
  if (!response.ok) throw new Error(data.error || 'Request failed.');
  return data;
}
function renderCharts(images) {
  const target = el('charts-grid');
  target.replaceChildren();
  const safeImages = Array.isArray(images) ? images.filter(src => typeof src === 'string' && /^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(src)) : [];
  for (const [index, src] of safeImages.entries()) {
    const figure = document.createElement('figure');
    figure.className = 'chart-card';
    const image = document.createElement('img');
    image.src = src;
    image.alt = `Analysis chart ${index + 1}`;
    figure.append(image);
    target.append(figure);
  }
  if (!safeImages.length) target.textContent = 'No charts returned for this analysis.';
}
function renderHistory() {
  const target = el('history-list');
  target.replaceChildren();
  for (const question of recentQuestions) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'history-item';
    button.textContent = question;
    button.addEventListener('click', () => {el('question').value = question; updateCounter();});
    target.append(button);
  }
  if (!recentQuestions.length) target.textContent = 'No questions asked yet.';
}
function clearSession() {
  sessionVersion++; contextKey='';
  accessToken = ''; recentQuestions = [];
  for (const id of ['access-token', 'question']) el(id).value = '';
  el('result-output').textContent = 'Your analysis output will appear here.';
  el('result-meta').textContent = '';
  el('charts-grid').replaceChildren();
  for (const id of ['meta-rows', 'meta-columns', 'meta-model', 'meta-refresh']) el(id).textContent = '-';
  el('status-text').textContent = 'Disconnected';
  message(''); renderHistory(); updateCounter();
}
function renderResult(data) {
  el('result-output').textContent = data.answer || data.error || 'No answer returned.';
  el('result-output').classList.remove('empty');
  el('result-meta').textContent = `Status: ${data.status || '-'} | Tools: ${(data.tools_used || []).join(', ')}`;
  el('result-meta').classList.remove('hidden');
  renderCharts(data.images);
}
async function fetchStatus() {
  try {
    const data = await apiFetch('/status');
    el('status-dot').className = `status-dot ${data.data_loaded ? 'ready' : 'error'}`;
    el('status-text').textContent = data.data_loaded ? 'Dataset ready for analysis' : 'Dataset not loaded';
    el('meta-rows').textContent = data.row_count;
    el('meta-columns').textContent = data.column_count;
    el('meta-model').textContent = data.gemini_model || '-';
    el('meta-refresh').textContent = data.last_loaded_at ? new Date(data.last_loaded_at).toLocaleString() : '-';
  } catch (error) {message(error.message, 'error');}
}
const updateCounter = () => {el('char-counter').textContent = `${el('question').value.length} / 500`;};
el('access-form').addEventListener('submit', event => {
  event.preventDefault();
  const token = el('access-token').value;
  clearSession(); accessToken = token;
  fetchStatus();
});
el('new-chat').addEventListener('click', () => {
  sessionVersion++; contextKey=''; recentQuestions=[]; renderHistory();
  el('question').value=''; updateCounter(); renderCharts([]);
  el('result-output').textContent='Ask a new question.'; el('result-meta').textContent=''; message('');
});
el('disconnect-btn').addEventListener('click', clearSession);
el('analyze-form').addEventListener('submit', async event => {
  event.preventDefault();
  const question = el('question').value.trim();
  if (!question) {message('Please enter a question.', 'error'); return;}
  loading(true); message('Calculating and validating the result...');
  try {
    const data = await apiFetch('/analyze', {method: 'POST', headers: {'Content-Type': 'application/json', ...(contextKey ? {'X-Insight-Context': contextKey} : {})}, body: JSON.stringify({question: el('use-sql').checked ? 'SQL: '+question : question})});
    contextKey=data.context || '';
    renderResult(data);
    if (data.sql) el('result-meta').textContent += ' | Verified '+data.sql.engine+' • '+data.sql.statement;
    if (data.status==='waiting_for_user') {
      el('question').value=''; updateCounter(); el('question').focus();
      message('Choose from: '+data.choices.join(', ')); return;
    }
    recentQuestions = [question, ...recentQuestions.filter(item => item !== question)].slice(0, 8);
    renderHistory(); message('Analysis completed.'); await fetchStatus();
  } catch (error) {message(error.message, 'error');}
  finally {loading(false);}
});
el('refresh-data-btn').addEventListener('click', async () => {
  loading(true);
  try {
    const data = await apiFetch('/refresh-data', {method: 'POST'});
    contextKey=''; message(`Loaded ${data.row_count} rows.`); await fetchStatus();
  } catch (error) {message(error.message, 'error');}
  finally {loading(false);}
});
el('question').addEventListener('input', updateCounter);
el('status-text').textContent = 'Enter your access token to connect';
try {localStorage.removeItem('paybill-ai-history');} catch {}
renderHistory(); updateCounter();
