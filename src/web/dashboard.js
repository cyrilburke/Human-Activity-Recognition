const $ = (id) => document.getElementById(id);
let state, selected = '', optionSignature = '', rows = new Map();
const percent = (n) => `${(n * 100).toFixed(1)}%`;
async function get(path) {
  const response = await fetch(path, {cache: 'no-store', signal: AbortSignal.timeout(5000)});
  if (!response.ok) throw new Error(`Receiver returned ${response.status}`);
  return response.json();
}
function render() {
  const sessions = state.sessions;
  const keys = sessions.map(s => JSON.stringify([s.device, s.recording]));
  if (!keys.includes(selected)) selected = keys[sessions.findIndex(s => !s.stale)] || keys[0] || '';
  const signature = JSON.stringify(sessions.map(s => [s.device, s.recording, s.stale]));
  if (signature !== optionSignature) {
    $('session').replaceChildren();
    if (!sessions.length) $('session').add(new Option('Waiting for a phone', ''));
    sessions.forEach((s, i) => $('session').add(new Option(`${s.device} · ${s.recording.slice(0, 10)}${s.stale ? ' (stopped)' : ''}`, keys[i])));
    optionSignature = signature;
  }
  $('session').value = selected;
  const s = sessions[keys.indexOf(selected)];
  const fresh = s && !s.stale;
  const predictionFresh = fresh && s.predicted_at && s.prediction_age_seconds < 5;
  $('model').textContent = state.model;
  $('connection').textContent = 'Receiver online';
  $('connection').className = 'badge live';
  $('stream-state').textContent = !s ? 'Waiting' : s.stale ? 'Stream stopped' : predictionFresh ? 'Live' : 'Buffering';
  $('stream-state').className = `badge ${fresh ? 'live' : 'warn'}`;
  $('activity').textContent = predictionFresh ? s.activity : s?.stale ? 'Stream paused' : 'Ready when you are';
  $('score').textContent = predictionFresh ? percent(s.score) : '—';
  $('activity-detail').textContent = predictionFresh ? `Updated ${s.age_seconds.toFixed(1)}s ago · 50 Hz input window` : s?.stale ? 'Resume recording in the app to receive fresh classifications.' : 'Collecting 128 aligned samples for the first classification.';
  $('notice').textContent = !s ? 'Receiver ready. Follow the connection guide, then start recording on your phone.' : s.stale ? `No new data for ${s.age_seconds.toFixed(1)} seconds. Check the phone and Wi-Fi connection.` : s.missing_sensors.length ? `Enable missing sensors: ${s.missing_sensors.join(', ')}.` : Object.values(s.source_hz).some(hz => hz < 45 || hz > 55) ? 'Receiving data. Check that every motion sensor is sampling near 50 Hz.' : 'Phone connected. Motion data is flowing to the model.';
  $('buffer').value = fresh ? s.buffer_samples : 0;
  $('buffer-label').textContent = fresh ? `${s.buffer_samples} / 128 samples buffered` : 'Waiting for sensor data';
  for (const [id, name] of [['accel', 'accelerometer'], ['gravity', 'gravity'], ['gyro', 'gyroscope']]) {
    $(id).textContent = fresh ? `${s.source_hz[name].toFixed(1)} Hz` : '— Hz';
  }
  if (!rows.size) for (const name of state.classes) {
    const row = document.createElement('div'); row.className = 'probability';
    const label = document.createElement('label'), title = document.createElement('span'), value = document.createElement('span');
    title.textContent = name; label.append(title, value);
    const track = document.createElement('div'), fill = document.createElement('div');
    track.className = 'track'; fill.className = 'fill'; track.append(fill); row.append(label, track);
    $('probabilities').append(row); rows.set(name, {value, fill});
  }
  for (const [name, row] of rows) {
    const score = predictionFresh ? s.probabilities[name] : null;
    row.value.textContent = score === null ? '—' : percent(score);
    row.fill.style.width = score === null ? '0%' : percent(score);
  }
  $('history').replaceChildren();
  for (const prediction of [...(s?.history || [])].reverse()) {
    const li = document.createElement('li'), label = document.createElement('span'), time = document.createElement('time');
    label.textContent = `${prediction.activity} · ${percent(prediction.score)}`;
    time.textContent = new Date(prediction.time * 1000).toLocaleTimeString();
    li.append(label, time); $('history').append(li);
  }
  if (!$('history').children.length) { const li = document.createElement('li'); li.textContent = 'No predictions yet.'; $('history').append(li); }
}
async function poll() {
  try { state = await get('/api/status'); render(); }
  catch {
    $('connection').textContent = 'Receiver offline'; $('connection').className = 'badge warn';
    $('notice').textContent = 'Cannot reach the receiver. Keep the Python server running. Reconnecting automatically…';
    $('activity').textContent = 'Connection lost'; $('score').textContent = '—';
    $('stream-state').textContent = 'Offline'; $('stream-state').className = 'badge warn';
    $('activity-detail').textContent = 'Waiting to reconnect to the model.';
    $('buffer').value = 0; $('buffer-label').textContent = 'No live data';
    for (const id of ['accel', 'gravity', 'gyro']) $(id).textContent = '— Hz';
    for (const row of rows.values()) { row.value.textContent = '—'; row.fill.style.width = '0%'; }
  } finally { setTimeout(poll, 500); }
}
$('session').addEventListener('change', () => { selected = $('session').value; render(); });
$('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($('push-url').value); $('copy-result').textContent = 'Copied. Paste into HTTP Push in the app.'; }
  catch { $('push-url').focus(); $('push-url').select(); $('copy-result').textContent = 'Address selected. Press Ctrl+C (or copy on your phone).'; }
});
async function setup() {
  $('push-url').value = `${location.origin}/data`;
  try {
    const {push_urls: urls} = await get('/api/setup');
    if (['localhost', '127.0.0.1'].includes(location.hostname)) $('push-url').value = urls[0] || 'http://YOUR_WIFI_IP:8000/data';
    $('push-url').setAttribute('list', 'addresses');
    urls.forEach(url => $('addresses').append(new Option(url, url)));
  } catch { $('url-help').textContent = 'Enter http://YOUR_WIFI_IP:PORT/data using the computer’s Wi-Fi address and server port.'; }
}
setup(); poll();
