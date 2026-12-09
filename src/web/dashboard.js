const $ = (id) => document.getElementById(id);
const REST = 'Phone at rest';
const SLOTS = 40;
let state = null, selected = '', optionSignature = '', toggleSignature = '';
let phase = 'setup', forceSetup = false, everConnected = false, online = false;
let calibrationNote = null, calibrating = false;
const bars = new Map();
const onLanPage = !['localhost', '127.0.0.1'].includes(location.hostname);
// Hosted site: each visitor's page lives at /r/<code>; the code goes with every request.
const ROOM = (location.pathname.match(/^\/r\/([a-z0-9]{8})\/?$/i) || [])[1]?.toLowerCase() || '';
let sessionEnded = false, switchingModel = false, modelGeneration = 0;
const pct = (n) => `${Math.round(n * 100)}%`;
const clock = (seconds) => new Date(seconds * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', second: '2-digit'});
const secs = (n) => `${Number(n.toFixed(1))} s`;

function withRoom(path) {
  return ROOM ? `${path}${path.includes('?') ? '&' : '?'}room=${ROOM}` : path;
}

function endSession() {
  sessionEnded = true;
  $('ended').hidden = false;
  setStatus($('connection'), 'Session ended', 'warn');
}

async function get(path) {
  const response = await fetch(withRoom(path), {cache: 'no-store', signal: AbortSignal.timeout(5000)});
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    if (payload.session_ended) endSession();
    throw new Error(payload.error || `Server returned ${response.status}`);
  }
  return response.json();
}

async function post(path, body) {
  const response = await fetch(path, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(ROOM ? {...body, room: ROOM} : body),
    cache: 'no-store', signal: AbortSignal.timeout(5000),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (payload.session_ended) endSession();
    throw new Error(payload.error || `Server returned ${response.status}`);
  }
  return payload;
}

function setStatus(el, text, tone) {
  el.className = el.className.replace(/\b(live|warn)\b/g, '').trim() + (tone ? ` ${tone}` : '');
  const label = el.querySelector('span:last-child');
  (label || el).textContent = text;
}

function setPhase(next) {
  phase = next;
  // Swap only the phase class: mode-hosted must survive phase changes.
  document.body.classList.remove('phase-setup', 'phase-live');
  document.body.classList.add(`phase-${next}`);
  $('setup-stage').hidden = next !== 'setup';
  $('live-stage').hidden = next !== 'live';
  $('show-setup').hidden = next !== 'live';
  $('back-live').hidden = !(next === 'setup' && everConnected);
  document.title = next === 'live' ? 'Motion Lab: live activity' : 'Motion Lab: connect your phone';
}

function currentSession() {
  const sessions = state?.sessions || [];
  const keys = sessions.map(s => JSON.stringify([s.device, s.recording]));
  if (!keys.includes(selected)) selected = keys[sessions.findIndex(s => !s.stale)] || keys[0] || '';
  const signature = JSON.stringify(sessions.map(s => [s.device, s.recording, s.stale]));
  if (signature !== optionSignature) {
    $('session').replaceChildren(...sessions.map((s, i) =>
      new Option(`${s.device}, ${s.recording.slice(0, 8)}${s.stale ? ' (stopped)' : ''}`, keys[i])));
    optionSignature = signature;
  }
  $('session').value = selected;
  $('session-wrap').hidden = sessions.length < 2;
  return sessions[keys.indexOf(selected)];
}

function setActivity(text, detail, tone) {
  const heading = $('activity');
  if (heading.textContent !== text) {
    heading.textContent = text;
    heading.classList.remove('changed');
    void heading.offsetWidth;  // Restart the arrival animation on a new label.
    heading.classList.add('changed');
  }
  $('activity-detail').textContent = detail;
  $('hero').className = `hero ${tone || ''}`.trim();
}

function renderHero(s, fresh, predictionFresh) {
  $('buffer-wrap').hidden = !(fresh && !predictionFresh);
  if (!s) {
    setActivity('Waiting for motion', 'Start recording in Sensor Logger. The first label appears after 2.56 s of motion.', 'idle');
    return;
  }
  if (s.stale) {
    setActivity('Stream paused', `No data for ${Math.round(s.age_seconds)} s. Check that Sensor Logger is still recording.`, 'idle');
    return;
  }
  if (!predictionFresh) {
    $('buffer').value = s.buffer_samples;
    $('buffer-label').textContent = `${s.buffer_samples} of 128 samples`;
    setActivity('Reading motion', 'The first label appears after 2.56 s of motion.', 'idle');
    return;
  }
  const shown = s.display || {activity: s.activity, state: 'model', votes: 1, window: 1};
  if (shown.state === 'rest') {
    setActivity(REST, 'Flat and perfectly still, so it is not counted as Lying down.', 'rest');
    return;
  }
  let detail = `${shown.votes} of the last ${shown.window} windows agree.`;
  if (shown.pending) {
    const dwell = state.smoothing?.dwell_seconds;
    detail += ` ${shown.pending} is winning the vote and shows if it holds${dwell ? ` for ${secs(dwell)}` : ''}.`;
  }
  setActivity(shown.activity, detail, '');
}

function renderPhone(s, fresh, predictionFresh) {
  const mount = predictionFresh ? s.mount : null;
  const check = $('mount-check');
  check.className = `check ${!mount ? '' : mount.state === 'upright' ? 'ok' : 'warn'}`.trim();
  $('mount-text').textContent = mount ? mount.message : 'Waiting for motion data.';
  check.title = mount ? `Mean gravity (x, y, z): ${mount.gravity.join(', ')} m/s²` : '';

  const calibration = state.calibration || {};
  const status = $('calibration-status');
  if (calibrationNote && Date.now() < calibrationNote.until) {
    status.textContent = calibrationNote.text;
    status.className = `hint ${calibrationNote.tone}`;
  } else if (calibration.calibrated) {
    status.textContent = `Calibrated at ${clock(calibration.at)} (${calibration.degrees}° adjustment). Press again if you move the phone.`;
    status.className = 'hint done';
  } else {
    status.textContent = 'Stand still with the phone at your waist, then press. It helps the model tell sitting from standing.';
    status.className = 'hint';
  }
  $('calibrate').disabled = !fresh || calibrating;
  $('calibrate').textContent = calibration.calibrated ? 'Calibrate again' : 'Calibrate while standing';

  const rates = $('sensor-rates');
  if (!fresh) { rates.textContent = 'Sensors: waiting'; return; }
  const hz = ['accelerometer', 'gravity', 'gyroscope'].map(name => s.source_hz[name] || 0);
  rates.textContent = hz.every(v => v >= 45 && v <= 55)
    ? 'Sensors streaming at 50 Hz.'
    : `Sensor rates ${hz.map(v => v.toFixed(0)).join(' / ')} Hz (accelerometer / gravity / gyroscope). Set each to 50 Hz.`;
}

function runs(items) {
  const out = [];
  items.forEach((item, i) => {
    const label = item.display || item.activity;
    const last = out[out.length - 1];
    if (last && last.label === label) last.length += 1;
    else out.push({label, start: i, length: 1});
  });
  return out;
}

function renderTimeline(s) {
  const items = (s?.history || []).slice(-SLOTS);
  const offset = SLOTS - items.length;
  const hop = state.smoothing?.hop_seconds || 0.5;
  const shownRow = $('shown-row'), modelRow = $('model-row');
  const shownRuns = runs(items);
  shownRow.replaceChildren(...shownRuns.map(run => {
    const el = document.createElement('div');
    el.className = run.label === REST ? 'run rest' : 'run';
    el.style.gridColumn = `${offset + run.start + 1} / span ${run.length}`;
    el.textContent = run.length >= 4 ? run.label : '';
    el.dataset.tip = `${run.label}, shown for ${secs(run.length * hop)}`;
    return el;
  }));
  let agreed = 0;
  modelRow.replaceChildren(...items.map((item, i) => {
    const el = document.createElement('div');
    const shown = item.display || item.activity;
    const agrees = item.activity === shown;
    agreed += agrees;
    el.className = `tick ${agrees ? 'agree' : 'overruled'}`;
    el.style.gridColumn = String(offset + i + 1);
    el.dataset.tip = `${clock(item.time)}\nModel: ${item.activity} (${pct(item.score)})\nShown: ${shown}`;
    return el;
  }));
  shownRow.setAttribute('aria-label', `Shown labels, oldest first: ${shownRuns.map(r => `${r.label} for ${secs(r.length * hop)}`).join(', ') || 'none yet'}`);
  modelRow.setAttribute('aria-label', `${agreed} of ${items.length} model windows agreed with the shown label`);
  $('timeline-empty').hidden = items.length >= 8;
}

function renderBars(s, predictionFresh) {
  if (!bars.size) for (const name of state.classes) {
    const row = document.createElement('div'); row.className = 'bar';
    const label = document.createElement('span'); label.textContent = name;
    const track = document.createElement('div'); track.className = 'track';
    const fill = document.createElement('div'); fill.className = 'fill'; track.append(fill);
    const value = document.createElement('span'); value.className = 'value';
    row.append(label, track, value); $('probabilities').append(row);
    bars.set(name, {row, fill, value});
  }
  const scores = predictionFresh ? s.probabilities : null;
  const best = scores ? Object.entries(scores).sort((a, b) => b[1] - a[1])[0][0] : null;
  for (const [name, bar] of bars) {
    const score = scores ? scores[name] : null;
    bar.value.textContent = score === null ? '-' : pct(score);
    bar.fill.style.width = score === null ? '0%' : `${(score * 100).toFixed(1)}%`;
    bar.row.classList.toggle('top', name === best);
  }
}

function renderPipeline() {
  const smoothing = state.smoothing || {};
  const fills = {
    hop: smoothing.hop_seconds && secs(smoothing.hop_seconds),
    vote: smoothing.vote_windows && `${smoothing.vote_windows} windows (${secs(smoothing.vote_seconds)})`,
    dwell: smoothing.dwell_seconds && secs(smoothing.dwell_seconds),
  };
  document.querySelectorAll('[data-fill]').forEach(el => { if (fills[el.dataset.fill]) el.textContent = fills[el.dataset.fill]; });
  const calibration = state.calibration || {};
  $('pipeline-calibration').textContent = calibration.calibrated
    ? `Calibrated while standing (${calibration.degrees}° adjustment).`
    : 'Calibrating while standing fine-tunes the tilt.';
}

function renderModelToggle() {
  const models = state.available_models || [];
  const active = state.active_model_id || '';
  const signature = JSON.stringify(models.map(m => [m.id, m.available, m.label])) + '|' + active;
  if (signature === toggleSignature) return;
  toggleSignature = signature;
  $('model-toggle').replaceChildren(...models.map(model => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = model.label;
    button.disabled = !model.available || switchingModel;
    button.title = model.available ? model.label : (model.reason || 'Not available');
    button.setAttribute('aria-pressed', String(model.id === active));
    if (model.id === active) button.classList.add('active');
    if (model.available) button.addEventListener('click', async () => {
      if (switchingModel || model.id === state.active_model_id) return;
      switchingModel = true;
      modelGeneration++;
      toggleSignature = '';
      renderModelToggle();
      try {
        const payload = await post('/api/model', {id: model.id});
        state.active_model_id = payload.active_model_id;
        state.model = payload.label;
        state.sessions = []; // old model's scores must not remain under the new label
        toggleSignature = '';
        render();
      } catch (error) {
        $('model-hint').textContent = error.message || 'Could not switch model.';
      } finally {
        switchingModel = false;
        modelGeneration++;
        toggleSignature = '';
        renderModelToggle();
      }
    });
    return button;
  }));
}

function renderNotice(s, fresh) {
  let text = '', info = false;
  if (s && fresh && s.missing_sensors.length) text = `Turn on ${s.missing_sensors.join(', ')} in Sensor Logger.`;
  else if (onLanPage && !ROOM) { text = 'Keep Sensor Logger open on the phone. The laptop is the better screen for this view.'; info = true; }
  $('notice').hidden = !text;
  $('notice').textContent = text;
  $('notice').className = info ? 'notice info' : 'notice';
}

function render() {
  const sessions = state.sessions || [];
  const connected = sessions.some(s => !s.stale);
  if (connected) everConnected = true;
  if (connected && !forceSetup && phase !== 'live') setPhase('live');
  $('back-live').hidden = !(phase === 'setup' && everConnected);
  $('back-live').classList.toggle('attention', phase === 'setup' && connected);

  const s = currentSession();
  const fresh = Boolean(s && !s.stale);
  const predictionFresh = fresh && s.predicted_at && s.prediction_age_seconds < 5;

  setStatus($('connection'), !s ? 'Waiting for phone' : s.stale ? 'Stream paused' : 'Phone streaming',
            !s ? '' : s.stale ? 'warn' : 'live');

  renderHero(s, fresh, predictionFresh);
  renderPhone(s, fresh, predictionFresh);
  renderTimeline(s);
  renderBars(s, predictionFresh);
  renderPipeline();
  renderNotice(s, fresh);
  renderModelToggle();
}

async function poll() {
  if (sessionEnded) return;
  try {
    // A hidden tab keeps updating but does not keep its room's slot (touch=0).
    const generation = modelGeneration;
    const snapshot = await get(document.hidden ? '/api/status?touch=0' : '/api/status');
    if (switchingModel || generation !== modelGeneration) return;
    state = snapshot;
    online = true;
    render();
  } catch {
    online = false;
    if (sessionEnded) return;
    setStatus($('connection'), 'Server offline', 'warn');
    if (phase === 'live') {
      setActivity('Connection lost', ROOM ? 'Cannot reach the server. This page reconnects by itself.'
        : 'Cannot reach the server. Keep it running on the laptop; this page reconnects by itself.', 'idle');
      $('buffer-wrap').hidden = true;
      $('calibrate').disabled = true;
    }
  } finally {
    if (!sessionEnded) setTimeout(poll, 500);
  }
}

$('calibrate').addEventListener('click', async () => {
  calibrating = true;
  $('calibrate').disabled = true;
  const s = state && currentSession();
  try {
    const result = await post('/api/calibrate', s ? {device: s.device, recording: s.recording} : {});
    state.calibration = result;
    calibrationNote = {text: `Calibrated (${result.degrees}° adjustment). Sit down and stand up to try it.`, tone: 'done', until: Date.now() + 8000};
  } catch (error) {
    calibrationNote = {text: error.message || 'Calibration failed.', tone: 'error', until: Date.now() + 10000};
  } finally {
    calibrating = false;
    if (state) render();
  }
});

// One shared tooltip for the timeline marks (hover or keyboard-free pointer use).
const tooltip = document.createElement('div');
tooltip.className = 'tooltip'; tooltip.hidden = true; tooltip.setAttribute('role', 'tooltip');
document.body.append(tooltip);
$('timeline').addEventListener('pointermove', (event) => {
  const target = event.target.closest('[data-tip]');
  if (!target) { tooltip.hidden = true; return; }
  tooltip.textContent = target.dataset.tip;
  tooltip.style.whiteSpace = 'pre-line';
  tooltip.hidden = false;
  const x = Math.min(event.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8);
  const y = event.clientY + 16 + tooltip.offsetHeight > window.innerHeight ? event.clientY - tooltip.offsetHeight - 12 : event.clientY + 16;
  tooltip.style.left = `${x}px`; tooltip.style.top = `${y}px`;
});
$('timeline').addEventListener('pointerleave', () => { tooltip.hidden = true; });

// "How the label is decided?" opens a box under the button; Escape or a click elsewhere closes it.
function setExplain(open) {
  $('explain').hidden = !open;
  $('explain-toggle').setAttribute('aria-expanded', String(open));
}
$('explain-toggle').addEventListener('click', () => setExplain($('explain').hidden));
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !$('explain').hidden) { setExplain(false); $('explain-toggle').focus(); }
});
document.addEventListener('click', (event) => {
  if (!$('explain').hidden && !$('explain').contains(event.target) && !$('explain-toggle').contains(event.target)) setExplain(false);
});

$('session').addEventListener('change', () => { selected = $('session').value; render(); });
$('show-setup').addEventListener('click', () => { forceSetup = true; setPhase('setup'); if (state) render(); });
$('back-live').addEventListener('click', () => { forceSetup = false; setPhase('live'); if (state) render(); });

async function copyField(input, result, done) {
  try { await navigator.clipboard.writeText(input.value); result.textContent = done; }
  catch { input.focus(); input.select(); result.textContent = 'Selected. Copy it with Cmd+C or Ctrl+C.'; }
}
$('copy').addEventListener('click', () => copyField($('push-url'), $('copy-result'), 'Copied. Paste it into HTTP Push in Sensor Logger.'));
$('copy-phone-page').addEventListener('click', () => copyField($('phone-page-url'), $('phone-page-copy-result'), 'Copied. Open it in the phone’s browser.'));

// The QR code opens this page on the phone, so the push URL can be copied there.
function showQr() {
  // Once the QR code shows, laptops hide the copy box (phones still show it; see dashboard.css).
  $('qr').onload = () => { $('qr-wrap').hidden = false; document.body.classList.add('has-qr'); };
  $('qr-url').textContent = $('push-url').value;  // to type by hand if the phone cannot scan
  $('qr').src = withRoom('/api/qr');
}

// "Report an issue" links appear only when the server was given a feedback form.
function showFeedback(url) {
  if (!url) return;
  for (const link of document.querySelectorAll('.feedback-link')) link.href = url;
  $('feedback').hidden = false;
  for (const item of document.querySelectorAll('.feedback-item')) item.hidden = false;
}

async function setup() {
  $('push-url').value = ROOM ? `${location.origin}/data/${ROOM}` : `${location.origin}/data`;
  if (onLanPage && !ROOM) {
    $('device-hint').textContent = 'You opened this page on another device, probably the phone. Copy the push URL here, then watch the live view on the laptop.';
    $('url-help').textContent = 'This page’s address already points at the laptop, so this URL is ready to paste.';
  }
  try {
    const data = await get('/api/setup');
    showFeedback(data.feedback_url);
    if (data.mode === 'hosted') {
      document.body.classList.add('mode-hosted');
      $('push-url').value = data.push_url;
      showQr();
      return;
    }
    const urls = data.push_urls || [];
    const wifiIp = data.wifi_ip || (urls[0] ? new URL(urls[0]).hostname : '');
    const port = data.port || location.port || 8000;
    $('wifi-ip').value = wifiIp || 'Not detected';
    $('phone-page-url').value = data.phone_page_url || (wifiIp ? `http://${wifiIp}:${port}` : 'Not detected');
    if (wifiIp && data.lan_ips?.length > 1) $('ip-help').textContent = `Other laptop addresses: ${data.lan_ips.slice(1).join(', ')}.`;
    if (!onLanPage) $('push-url').value = urls[0] || (wifiIp ? `http://${wifiIp}:${port}/data` : 'http://YOUR_WIFI_IP:8000/data');
    $('push-url').setAttribute('list', 'addresses');
    $('addresses').replaceChildren(...urls.map(url => new Option(url, url)));
    // On the laptop itself, the QR code opens this page on the phone over Wi-Fi.
    if (!onLanPage && data.phone_page_url) showQr();
  } catch {
    $('wifi-ip').value = 'Not detected';
    $('phone-page-url').value = 'Not detected';
    $('ip-help').textContent = 'Could not read the laptop’s network details. Check that the server is running on the laptop.';
    if (!onLanPage) $('url-help').textContent = 'Type http://YOUR_WIFI_IP:8000/data using the laptop’s Wi-Fi address.';
  }
}

if (ROOM) {
  // Show the hosted copy before the first request, and keep the logo on this room.
  document.body.classList.add('mode-hosted');
  document.querySelector('.brand').href = location.pathname;
}
setPhase('setup');
setup();
poll();
