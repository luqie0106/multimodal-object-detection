// Existing MONITOR_KV / READ_TOKEN / WRITE_TOKEN bindings; no new service or endpoint.
const statuses = new Set(['test', 'idle', 'training', 'inference', 'evaluating', 'running', 'completed', 'failed', 'unknown']);
const label = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;
const numeric = {
  gpu_util: [0, 100], gpu_temp: [0, 150], vram_used_mb: [0, 1e7], vram_total_mb: [0, 1e7],
  gpu_power_w: [0, 1e5], progress_percent: [0, 100], eta_minutes: [0, 1e8], exit_code: [-2147483648, 2147483647],
  epoch: [1, 1e6], iteration: [1, 1e9], iterations_per_epoch: [1, 1e9], completed_epochs: [0, 1e6],
  total_epochs: [1, 1e6], start_epoch: [1, 1e6], loss: [-1e12, 1e12], last_epoch_loss: [-1e12, 1e12],
  native_ap: [0, 1], progress_age_seconds: [0, 1e9], last_epoch_age_seconds: [0, 1e9],
  last_epoch_seconds: [0, 1e9], optimizer_steps: [0, 1e12], amp_skips: [0, 1e12], ema_updates: [0, 1e12],
  boundary_attempts: [0, 1e12], amp_skip_ratio: [0, 1], counters_epoch: [0, 1e6],
  eta_samples: [1, 3], eta_epoch_seconds: [0, 1e9],
};
const labels = ['task_name', 'experiment', 'stage', 'reason', 'task_scope', 'gpu_scope', 'gpu_task_attribution',
  'loss_basis', 'last_epoch_loss_basis', 'eta_basis', 'eta_stability', 'progress_freshness',
  'progress_basis', 'counters_basis', 'scores_basis'];
const dates = ['sampled_at', 'progress_at', 'last_epoch_at', 'estimated_finish_at'];
const iso = value => typeof value === 'string' && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,7})?(?:Z|\+00:00)$/.test(value) && Number.isFinite(Date.parse(value));
const number = (value, range) => typeof value === 'number' && Number.isFinite(value) && value >= range[0] && value <= range[1];

// Construct a fresh allowlisted object on both write and read, including for old KV data.
export function sanitize(data) {
  const out = { status: statuses.has(data.status) ? data.status : 'unknown' };
  for (const [key, range] of Object.entries(numeric)) out[key] = number(data[key], range) ? data[key] : null;
  for (const key of labels) out[key] = typeof data[key] === 'string' && label.test(data[key]) ? data[key] : null;
  for (const key of dates) out[key] = iso(data[key]) ? data[key] : null;
  out.attempt = typeof data.attempt === 'string' && /^attempt-\d{8}T\d{9}Z-[0-9a-f]{8}$/.test(data.attempt) ? data.attempt : null;
  out.scores_map50_95 = null;
  if (data.scores_map50_95 && typeof data.scores_map50_95 === 'object' && !Array.isArray(data.scores_map50_95)) {
    const scores = Object.entries(data.scores_map50_95).slice(0, 16).filter(([k, v]) => label.test(k) && number(v, [0, 1]));
    if (scores.length) out.scores_map50_95 = Object.fromEntries(scores);
  }
  return out;
}

export function summary(data, now = Date.now()) {
  if (!data) return { status: 'unknown', freshness: 'unknown', sampled_at: null, received_at: null };
  const out = sanitize(data);
  out.received_at = iso(data.received_at) ? data.received_at : null;
  const age = timestamp => timestamp ? (now - Date.parse(timestamp)) / 1000 : null;
  out.received_age_seconds = age(out.received_at);
  out.sample_age_seconds = age(out.sampled_at);
  // Legacy clients have no sampled_at. Receipt age is explicitly marked as that weaker basis.
  out.freshness_basis = out.sampled_at ? 'sample_and_receipt_time' : 'receipt_time_only';
  const invalid = n => n === null || n < -60 || n > 900;
  const stale = invalid(out.received_age_seconds) || (out.sampled_at !== null && invalid(out.sample_age_seconds));
  out.freshness = stale ? 'stale' : 'fresh';
  if (stale) {
    // No stale task identity, GPU readings, loss, progress or ETA masquerading as current.
    for (const key of Object.keys(out)) {
      if (!['received_at', 'sampled_at', 'received_age_seconds', 'sample_age_seconds', 'freshness', 'freshness_basis'].includes(key)) out[key] = null;
    }
    out.status = 'stale';
    out.reason = 'telemetry_expired';
  } else {
    if (out.progress_at) {
      out.progress_age_seconds = Math.max(0, age(out.progress_at));
      if (age(out.progress_at) < -60 || out.progress_age_seconds > 900) {
        out.progress_freshness = 'stale';
        for (const key of ['epoch', 'iteration', 'iterations_per_epoch', 'loss', 'loss_basis', 'eta_minutes', 'estimated_finish_at', 'eta_basis', 'eta_samples', 'eta_epoch_seconds', 'eta_stability']) out[key] = null;
        out.progress_percent = out.completed_epochs !== null && out.total_epochs > out.start_epoch - 1
          ? 100 * (out.completed_epochs - (out.start_epoch - 1)) / (out.total_epochs - (out.start_epoch - 1)) : null;
        out.progress_basis = 'completed_epochs_only';
      }
    }
    if (out.last_epoch_at) out.last_epoch_age_seconds = Math.max(0, age(out.last_epoch_at));
    // Estimate is training-only and anchored to the sample, not extended on each GET.
    if (out.estimated_finish_at && out.status === 'training') out.eta_minutes = Math.max(0, (Date.parse(out.estimated_finish_at) - now) / 60000);
  }
  return out;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const reply = (data, status = 200) => Response.json(data, { status, headers: { 'Cache-Control': 'no-store' } });
    if (url.pathname === '/summary') {
      if (request.method !== 'GET') return reply({ error: 'Method not allowed' }, 405);
      return reply(summary(await env.MONITOR_KV.get('latest', { type: 'json', cacheTtl: 60 })));
    }
    if (url.pathname !== '/status') return reply({ error: 'Not found' }, 404);
    const method = request.method;
    if (method !== 'GET' && method !== 'POST') return reply({ error: 'Method not allowed' }, 405);
    const token = method === 'GET' ? env.READ_TOKEN : env.WRITE_TOKEN;
    if (!token || request.headers.get('Authorization') !== `Bearer ${token}`) return reply({ error: 'Unauthorized' }, 401);
    if (method === 'GET') {
      const data = await env.MONITOR_KV.get('latest', 'json');
      return data ? reply(data) : reply({ error: 'No data' }, 404);
    }
    const body = await request.text();
    if (new TextEncoder().encode(body).length > 8192) return reply({ error: 'Payload too large' }, 413);
    let data;
    try { data = JSON.parse(body); } catch { return reply({ error: 'Invalid JSON' }, 400); }
    if (!data || typeof data !== 'object' || Array.isArray(data)) return reply({ error: 'Invalid data' }, 400);
    data = sanitize(data);
    data.received_at = new Date().toISOString();
    await env.MONITOR_KV.put('latest', JSON.stringify(data), { expirationTtl: 86400 });
    return reply({ ok: true });
  },
};
