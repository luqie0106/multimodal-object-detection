import test from 'node:test';
import assert from 'node:assert/strict';
import worker, { summary, sanitize } from '../tools/tx_monitor/worker.mjs';

const now = Date.parse('2026-12-03T14:00:00Z');
const data = { status: 'training', sampled_at: '2026-12-03T13:59:00.0000000Z', received_at: '2026-12-03T13:59:03Z',
  task_name: 'MMD-R38-C3-X', experiment: 'r38-c3', attempt: 'attempt-20261203T130404552Z-332c15d5', stage: 'fit',
  epoch: 3, iteration: 101, completed_epochs: 2, start_epoch: 1, total_epochs: 100, progress_percent: 2.144,
  loss: 60.4114, last_epoch_loss: 66.0786, optimizer_steps: 170, amp_skips: 6, ema_updates: 170,
  amp_skip_ratio: 6 / 176, counters_basis: 'cumulative_through_completed_epoch',
  progress_at: '2026-12-03T13:58:00Z', estimated_finish_at: '2026-12-04T06:00:00Z', gpu_scope: 'host_device_0' };

test('safe rich summary and ETA anchored to sample time', () => {
  const out = summary({ ...data, token: 'secret', command: 'private', path: 'C:/secret' }, now);
  assert.equal(out.task_name, data.task_name);
  assert.equal(out.amp_skips, 6);
  assert.equal(out.freshness, 'fresh');
  assert.equal(out.sample_age_seconds, 60);
  assert.equal(out.progress_age_seconds, 120);
  assert.equal(out.eta_minutes, 960);
  assert.equal(out.token, undefined);
  assert.equal(out.path, undefined);
  assert.equal(sanitize({ loss: '2', task_name: 'C:/private', scores_map50_95: { 'C:/secret': 0.9 } }).loss, null);
});
test('stale receipt or delayed sample suppresses all current identity and telemetry', () => {
  for (const row of [{ ...data, received_at: '2026-12-03T13:00:00Z' },
    { ...data, sampled_at: '2026-12-03T13:00:00Z' }, { ...data, received_at: 'invalid' }]) {
    const out = summary(row, now);
    assert.equal(out.status, 'stale');
    for (const key of ['task_name', 'attempt', 'loss', 'gpu_util', 'eta_minutes', 'progress_percent', 'amp_skips']) assert.equal(out[key], null);
  }
});
test('stale log in fresh sample retains completed record only', () => {
  const out = summary({ ...data, progress_at: '2026-12-03T13:00:00Z' }, now);
  assert.equal(out.status, 'training');
  assert.equal(out.progress_percent, 2);
  assert.equal(out.loss, null);
  assert.equal(out.eta_minutes, null);
  assert.equal(out.last_epoch_loss, data.last_epoch_loss);
});
test('original auth, methods, size bound, KV expiry and sanitization', async () => {
  let stored;
  const env = { READ_TOKEN: 'read', WRITE_TOKEN: 'write', MONITOR_KV: {
    async get() { return stored; }, async put(key, value, opts) { assert.equal(key, 'latest'); assert.equal(opts.expirationTtl, 86400); stored = JSON.parse(value); },
  } };
  const call = (path, method = 'GET', token, body) => worker.fetch(new Request(`https://test${path}`, {
    method, headers: token ? { Authorization: `Bearer ${token}` } : {}, ...(body === undefined ? {} : { body }),
  }), env);
  assert.equal((await call('/status')).status, 401);
  assert.equal((await call('/status', 'POST', 'read', '{}')).status, 401);
  assert.equal((await call('/summary', 'POST')).status, 405);
  assert.equal((await call('/command')).status, 404);
  assert.equal((await call('/status', 'POST', 'write', '[]')).status, 400);
  assert.equal((await call('/status', 'POST', 'write', 'x'.repeat(8193))).status, 413);
  assert.equal((await call('/status', 'POST', 'write', JSON.stringify({ ...data, token: 'secret', received_at: 'forged' }))).status, 200);
  assert.equal(stored.token, undefined);
  assert.notEqual(stored.received_at, 'forged');
  assert.equal((await call('/status', 'GET', 'read')).status, 200);
  assert.equal((await call('/summary')).headers.get('Cache-Control'), 'no-store');
});
