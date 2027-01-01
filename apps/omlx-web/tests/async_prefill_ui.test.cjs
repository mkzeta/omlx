// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const root = path.resolve(__dirname, '..');
const context = {localStorage: {getItem: () => null}, window: {t: k => k}, console, URLSearchParams,
    alert: message => {throw Error(message)}};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8'), context);
(async () => {
    const app = context.dashboard();
    app.loadModels = async () => {};
    app.selectedModel = {id: 'm', config_model_type: 'qwen3_5', prefill_helper_supported: true};
    let payload;
    context.fetch = async (_, init) => {
        payload = JSON.parse(init.body);
        return {ok: true, json: async () => ({})};
    };
    // Defaults when nothing is saved yet.
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
    assert.equal(app.modelSettings.async_prefill_enabled, false);
    assert.equal(app.modelSettings.async_prefill_max_inflight, 2);
    assert.equal(app.modelSettings.async_prefill_max_queue, 4);
    assert.equal(app.modelSettings.async_prefill_max_prepared, 4);
    assert.equal(app.modelSettings.async_prefill_max_prepared_gib, 0);
    assert.equal(app.modelSettings.async_prefill_prefill_first, false);
    assert.equal(app.modelSettings.async_prefill_backpressure, true);
    await app.saveModelSettings();
    assert.equal(payload.async_prefill_enabled, false);
    assert.equal(payload.async_prefill_max_prepared_bytes, 0);
    assert.equal(payload.async_prefill_backpressure, true);
    // Saved values round-trip, including the GiB <-> bytes conversion.
    const saved = {
        async_prefill_enabled: true,
        async_prefill_max_inflight: 3,
        async_prefill_max_queue: 6,
        async_prefill_max_prepared: 5,
        async_prefill_max_prepared_bytes: 8 * 2 ** 30,
        async_prefill_prefill_first: true,
        async_prefill_backpressure: false,
    };
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, saved);
    assert.equal(app.modelSettings.async_prefill_max_prepared_gib, 8);
    await app.saveModelSettings();
    assert.equal(payload.async_prefill_enabled, true);
    assert.equal(payload.async_prefill_max_inflight, 3);
    assert.equal(payload.async_prefill_max_queue, 6);
    assert.equal(payload.async_prefill_max_prepared, 5);
    assert.equal(payload.async_prefill_max_prepared_bytes, 8 * 2 ** 30);
    assert.equal(payload.async_prefill_prefill_first, true);
    assert.equal(payload.async_prefill_backpressure, false);
    // Fractional GiB survives a save round-trip.
    app.modelSettings.async_prefill_max_prepared_gib = 2.5;
    await app.saveModelSettings();
    assert.equal(payload.async_prefill_max_prepared_bytes, Math.round(2.5 * 2 ** 30));
    // The template binds toggles and inputs to these fields.
    const html = fs.readFileSync(
        path.join(root, 'omlx_web/templates/dashboard/_modal_model_settings.html'), 'utf8'
    );
    for (const binding of [
        'modelSettings.async_prefill_enabled = !modelSettings.async_prefill_enabled',
        'x-model.number="modelSettings.async_prefill_max_inflight"',
        'x-model.number="modelSettings.async_prefill_max_queue"',
        'x-model.number="modelSettings.async_prefill_max_prepared"',
        'x-model.number="modelSettings.async_prefill_max_prepared_gib"',
        'modelSettings.async_prefill_prefill_first = !modelSettings.async_prefill_prefill_first',
        'modelSettings.async_prefill_backpressure = !modelSettings.async_prefill_backpressure',
    ]) {
        assert.ok(html.includes(binding), binding);
    }
    console.log('async prefill settings round-trip and template bindings passed');
})().catch(err => {
    console.error(err);
    process.exit(1);
});