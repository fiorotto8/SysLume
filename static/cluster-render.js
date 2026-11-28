"use strict";
// SysLume Cluster — render module.
// Pure view layer: takes data from the live snapshot/service sample and
// populates the fixed DOM. No fetching, no timers; cluster.js owns those.
window.SysClusterRender = (() => {
  const {byId, has, number, unit, gib, rate, text, date} = M;

  const NODE_IDS = ["dgx01", "dgx02", "dgx03"];
  const NODE_LABEL = {dgx01: "DGX01", dgx02: "DGX02", dgx03: "DGX03"};
  const NODE_ROLE = {
    dgx01: "control · qwen + gemma (Ollama)",
    dgx02: "glm rank 0 · API 192.168.0.2:8888",
    dgx03: "glm rank 1",
  };
  // DGX01 Ollama models behind the two light aliases.
  const LIGHT_MODELS = [["qwen", "qwen3.8-orca:q8-qwen38"], ["gemma", "gemma4-31b-heretic:q8"]];
  const MODE_LABEL = {
    split: "Split", independent: "Independent (legacy)", pooled: "Pooled · glm",
    "heavy-qwen": "Heavy · Qwen", "heavy-deepseek": "Heavy · DeepSeek",
    "heavy:qwen": "Heavy · Qwen", "heavy:deepseek": "Heavy · DeepSeek",
    stop: "Stopped", unknown: "Unknown",
  };

  // --- small formatters (all null-safe, "—" for unknown) ---------------
  function pct(v) { return has(v) ? number(v, 0) + "%" : "—"; }
  function frac(v) { return has(v) ? number(v * 100, 0) + "%" : "—"; }
  function secs(v) { return has(v) ? number(v, 0) + "s" : "—"; }
  function tokens(v) { return has(v) ? number(v / 1000, 0) + "k" : "—"; }
  function clock(ts) { return ts ? new Date(ts * 1000).toLocaleTimeString() : "—"; }
  // Stored 0/1 service flags arrive as numbers (1.0 / 0.0); live ones as booleans.
  function flag(v) { return v === true || v === 1 ? true : v === false || v === 0 ? false : null; }
  function tps(v) { return has(v) ? number(v, v >= 100 ? 0 : 1) : "—"; }
  function ago(ts, now) {
    if (!has(ts)) return "";
    const d = Math.max(0, (now || Date.now() / 1000) - ts);
    return d < 90 ? "just now" : d < 5400 ? `${Math.round(d / 60)} min ago`
      : d < 172800 ? `${Math.round(d / 3600)} h ago` : date(ts);
  }
  function uptime(v) {
    if (!has(v)) return "—";
    const d = Math.floor(v / 86400), h = Math.floor((v % 86400) / 3600), m = Math.floor((v % 3600) / 60);
    return d ? `${d}d ${h}h` : h ? `${h}h ${m}m` : `${m}m ${Math.floor(v % 60)}s`;
  }
  function modeClass(mode) { return (["split", "independent", "pooled", "heavy-qwen", "heavy-deepseek", "stop", "unknown", "transitioning", "degraded", "unreachable"].includes(mode) ? mode : (mode === "heavy:qwen" || mode === "heavy:deepseek") ? mode.replace("heavy:", "heavy-") : "unknown"); }

  function dot(kind) {
    const d = document.createElement("span"); d.className = "dot " + kind; return d;
  }
  function line(label, value, kind) {
    const row = document.createElement("div"); row.className = "status-line";
    row.append(dot(kind || "off"));
    const lab = document.createElement("span"); lab.textContent = label;
    const val = document.createElement("span");
    val.style.marginLeft = "auto"; val.style.fontVariantNumeric = "tabular-nums";
    val.textContent = value === null || value === undefined ? "—" : value;
    row.append(lab, val);
    return row;
  }
  function panel(title, rows) {
    const p = document.createElement("div"); p.className = "subpanel";
    const h = document.createElement("h3"); h.textContent = title;
    p.append(h); rows.forEach(r => p.append(r));
    return p;
  }

  // --- cluster banner (mode block + 3 subpanels) -------------------------
  function renderBanner(cluster, service, snapshot) {
    const banner = byId("cluster-banner");
    if (!banner) return;
    if (!cluster) { banner.innerHTML = '<p class="empty">Waiting for a cluster reading…</p>'; return; }
    banner.innerHTML = "";
    const mode = cluster.mode || "unknown";
    const transitioning = cluster.transitioning === true;
    const grid = document.createElement("div"); grid.className = "banner-grid";

    const block = document.createElement("div"); block.className = "mode-block";
    const chip = document.createElement("span");
    chip.className = "mode-chip " + modeClass(transitioning ? "transitioning" : mode);
    chip.textContent = transitioning ? "Transitioning…" : (MODE_LABEL[mode] || mode);
    const meta = document.createElement("div"); meta.className = "mode-meta";
    const metaItem = (label, ok, val) => {
      const s = document.createElement("span");
      s.className = ok === true ? "ok" : ok === false ? "bad" : "warn";
      s.textContent = `${label}: ${val}`; meta.append(s);
    };
    metaItem("healthy", cluster.healthy === true, cluster.healthy === true ? "yes" : cluster.healthy === false ? "no" : "n/a");
    metaItem("transitioning", !transitioning, transitioning ? "yes" : "no");
    metaItem("controller", cluster.controller === "ok", cluster.controller === "ok" ? "ok" : cluster.controller === "error" ? "error" : "absent");
    if (cluster.error) metaItem("detail", false, String(cluster.error).slice(0, 90));
    block.append(chip, meta);
    grid.append(block);

    const sub = document.createElement("div"); sub.className = "subpanels";
    sub.append(["independent", "pooled"].includes(mode) ? inferencePanel(snapshot) : vllmPanel(service));
    sub.append(gatewayPanel(service));
    sub.append(rayOllamaPanel(snapshot));
    grid.append(sub);
    banner.append(grid);
  }

  // Endpoint readiness comes from the same controller snapshot as the mode.
  // Fall back to the original independent schema emitted by the controller.
  function inferenceBackends(snapshot) {
    const cluster = snapshot && snapshot.cluster || {};
    const raw = cluster.raw && typeof cluster.raw === "object" ? cluster.raw : {};
    const independent = raw.independent_vllm || {};
    const pool = raw.pooled || {};
    const result = {};
    ["dgx02", "dgx03"].forEach(id => {
      const e = independent[id] || {};
      const models = Array.isArray(e.models) ? e.models : id === "dgx02"
        ? (raw.heavy_api && raw.heavy_api.models || []) : String(e.model || "").split(",").filter(Boolean);
      const expected = e.model_expected || (id === "dgx02" ? e.model : null);
      result[id] = {alias: id === "dgx02" ? "legacy vLLM · DGX02" : "legacy vLLM · DGX03",
        models, expected, ready: e.health === "200" && !!expected && models.includes(expected)};
    });
    const models = Array.isArray(pool.models) ? pool.models : [];
    result.pool = {alias: "glm", models, expected: pool.model_expected,
      ready: pool.health === "200" && pool.both_ranks_present === true &&
        !!pool.model_expected && models.includes(pool.model_expected)};
    return result;
  }

  // DGX01 light models: resident / installed / missing, from its Ollama component.
  function lightModels(snapshot) {
    const n = snapshot && snapshot.nodes && snapshot.nodes.dgx01;
    const models = (n && n.sample && n.sample.components && n.sample.components.ollama &&
      n.sample.components.ollama.models) || {};
    return LIGHT_MODELS.map(([alias, model]) => {
      const e = models[model];
      return {alias, model, state: !e ? "missing" : e.resident ? "resident" : e.installed ? "installed" : "missing"};
    });
  }

  function inferencePanel(snapshot) {
    const mode = snapshot && snapshot.cluster && snapshot.cluster.mode;
    const transitioning = snapshot && snapshot.cluster && snapshot.cluster.transitioning;
    const backends = inferenceBackends(snapshot);
    const rows = [];
    lightModels(snapshot).forEach(l => rows.push(line(`${l.alias} · DGX01`, l.state,
      l.state === "resident" ? "good" : l.state === "installed" ? "warn" : "bad")));
    (mode === "pooled" ? ["pool"] : ["dgx02", "dgx03", "pool"]).forEach(id => {
      const e = backends[id];
      const expectedActive = mode === "pooled" ? id === "pool" : id !== "pool";
      const status = transitioning ? "transitioning" : e.ready ? "ready" : expectedActive ? "unavailable" : "inactive";
      rows.push(line(e.alias, status, transitioning ? "warn" : e.ready ? "good" : expectedActive ? "bad" : "off"));
      if (e.models.length) rows.push(line(id === "pool" ? "pool model" : id.toUpperCase(), e.models.join(", "), "off"));
    });
    if (mode === "pooled") rows.push(line("pool ranks", backends.pool.ready ? "both present" : "not verified", backends.pool.ready ? "good" : "warn"));
    return panel("Inference backends", rows);
  }

  function vllmPanel(s) {
    const g = k => s ? s[k] : undefined;
    const st = g("vllm_status");
    const stKind = st === "ok" ? "good" : st === "inactive" ? "off" : st === "starting" ? "warn" : "bad";
    const rows = [
      line("status", st || "—", stKind),
      line("served model", g("vllm_served_model") || "—", g("vllm_served_model") ? "good" : "off"),
      line("healthy", flag(g("vllm_healthy")) === true ? "yes" : flag(g("vllm_healthy")) === false ? "no" : "—", flag(g("vllm_healthy")) === true ? "good" : flag(g("vllm_healthy")) === false ? "bad" : "off"),
      line("running / queue", [g("vllm_running_reqs"), g("vllm_waiting_reqs")].map(v => has(v) ? number(v, 0) : "—").join(" / "), "off"),
      line("KV cache", frac(g("vllm_kv_cache_usage")), "off"),
      line("tokens in/out", [g("vllm_prompt_tokens_total"), g("vllm_generation_tokens_total")].map(tokens).join(" / "), "off"),
    ];
    return panel("vLLM · heavy", rows);
  }

  function gatewayPanel(s) {
    const g = k => s ? s[k] : undefined;
    const avail = flag(g("gw_available")), stale = flag(g("gw_stale")) === true;
    const kind = avail === true ? (stale ? "warn" : "good") : avail === false ? "bad" : "off";
    const rows = [
      line("status", avail === true ? (stale ? "stale" : "up") : avail === false ? "down" : "—", kind),
      line("uptime", uptime(g("gw_since_start_seconds")), "off"),
      line("requests (total)", has(g("gw_requests_total")) ? number(g("gw_requests_total"), 0) : "—", "off"),
      line("errors (total)", has(g("gw_errors_total")) ? number(g("gw_errors_total"), 0) : "—", has(g("gw_errors_total")) && g("gw_errors_total") > 0 ? "warn" : "off"),
      line("in flight", has(g("gw_in_flight")) ? number(g("gw_in_flight"), 0) : "—", "off"),
      line("latency p50/p95/max", [g("gw_latency_p50_ms"), g("gw_latency_p95_ms"), g("gw_latency_max_ms")].map(v => has(v) ? number(v, 1) : "—").join(" / "), "off"),
    ];
    return panel("API gateway", rows);
  }

  function rayOllamaPanel(snapshot) {
    const nodes = (snapshot && snapshot.nodes) || {};
    const sum = key => NODE_IDS.reduce((t, id) => {
      const m = nodes[id] && nodes[id].sample && nodes[id].sample.metrics;
      return t + (m && has(m[key]) ? m[key] : 0);
    }, 0);
    const anyOllamaUp = NODE_IDS.some(id => {
      const m = nodes[id] && nodes[id].sample && nodes[id].sample.metrics;
      return m && m.ollama_up === 1;
    });
    const rows = [
      line("ray processes", number(sum("ray_process_count"), 0), sum("ray_process_count") > 0 ? "good" : "off"),
      line("ollama up", anyOllamaUp ? "yes" : "no", anyOllamaUp ? "good" : "warn"),
      line("ollama daemon/runners", `${number(sum("ollama_daemon_count"), 0)} / ${number(sum("ollama_runner_count"), 0)}`, "off"),
      line("ollama models inst/res", `${number(sum("ollama_models_installed"), 0)} / ${number(sum("ollama_models_resident"), 0)}`, "off"),
      line("vllm engine/worker", `${number(sum("vllm_engine_core_count"), 0)} / ${number(sum("vllm_rank_worker_count"), 0)}`, "off"),
      line("containers / tmux", `${number(sum("docker_container_count"), 0)} / ${number(sum("tmux_session_count"), 0)}`, "off"),
    ];
    return panel("ray · ollama", rows);
  }

  // --- three-node overview ----------------------------------------------
  const STATE_BADGE = {online: "online", stale: "stale", error: "error", never: "never", unknown: "unknown"};
  const STATE_TEXT = {online: "online", stale: "stale", error: "error", never: "no data", unknown: "—"};
  function quick(label, value) {
    const q = document.createElement("div"); q.className = "quick";
    const lab = document.createElement("div"); lab.className = "quick-label";
    const k = document.createElement("span"); k.textContent = label;
    const b = document.createElement("b"); b.textContent = value === null || value === undefined ? "—" : value;
    lab.append(k, b); q.append(lab);
    return q;
  }
  function detailRow(label, value) {
    const r = document.createElement("div"); r.className = "status-line";
    const lab = document.createElement("span"); lab.textContent = label;
    const val = document.createElement("span"); val.style.marginLeft = "auto";
    val.style.fontVariantNumeric = "tabular-nums";
    val.textContent = value === null || value === undefined ? "—" : value;
    r.append(lab, val);
    return r;
  }

  // Same-scale bars on every card so the three nodes compare at a glance.
  // GB10 shares one memory pool: "memory" is unified RAM, and the marker is
  // where 16 GiB would remain free (the cluster's operating rule).
  const FREE_RULE_BYTES = 16 * 1073741824;
  const POWER_SCALE_W = 150, TEMP_SCALE_C = 100;
  function bar(label, fraction, valueText, kind, markFraction, title) {
    const row = document.createElement("div"); row.className = "perf-row";
    if (title) row.title = title;
    const lab = document.createElement("span"); lab.className = "perf-label"; lab.textContent = label;
    const track = document.createElement("div"); track.className = "bar";
    const fill = document.createElement("div"); fill.className = "bar-fill " + (kind || "");
    fill.style.width = has(fraction) ? Math.max(0, Math.min(100, fraction * 100)).toFixed(1) + "%" : "0%";
    track.append(fill);
    if (has(markFraction)) {
      const mark = document.createElement("div"); mark.className = "bar-mark";
      mark.style.left = Math.max(0, Math.min(100, markFraction * 100)).toFixed(1) + "%";
      track.append(mark);
    }
    const val = document.createElement("span"); val.className = "perf-val"; val.textContent = valueText;
    row.append(lab, track, val);
    return row;
  }
  function perfBars(m) {
    const wrap = document.createElement("div"); wrap.className = "perf";
    const util = v => has(v) ? (v >= 85 ? "hot" : v >= 50 ? "busy" : "") : "";
    const total = has(m.mem_unified_total_bytes) ? m.mem_unified_total_bytes : m.ram_total_bytes;
    const used = has(m.mem_unified_used_bytes) ? m.mem_unified_used_bytes : m.ram_used_bytes;
    const free = has(m.ram_available_bytes) ? m.ram_available_bytes : (has(total) && has(used) ? total - used : null);
    const memKind = has(free) ? (free < FREE_RULE_BYTES ? "bad" : free < FREE_RULE_BYTES * 1.25 ? "warn" : "ok") : "";
    const memText = has(free) ? `${number(free / 1073741824, 1)} GiB free` : "—";
    wrap.append(
      bar("CPU", has(m.cpu_percent) ? m.cpu_percent / 100 : null, pct(m.cpu_percent), util(m.cpu_percent)),
      bar("GPU", has(m.gpu_percent) ? m.gpu_percent / 100 : null, pct(m.gpu_percent), util(m.gpu_percent)),
      bar("Memory", has(total) && has(used) ? used / total : null, memText, memKind,
        has(total) ? (total - FREE_RULE_BYTES) / total : null,
        has(total) && has(used) ? `${gib(used)} used of ${gib(total)} · marker = 16 GiB free` : ""),
      bar("GPU power", has(m.gpu_power_w) ? m.gpu_power_w / POWER_SCALE_W : null,
        has(m.gpu_power_w) ? number(m.gpu_power_w, 0) + " W" : "—", "power"),
      bar("GPU temp", has(m.gpu_temp_c) ? m.gpu_temp_c / TEMP_SCALE_C : null,
        has(m.gpu_temp_c) ? number(m.gpu_temp_c, 0) + " °C" : "—", has(m.gpu_temp_c) && m.gpu_temp_c >= 85 ? "hot" : "temp"),
    );
    return wrap;
  }

  function renderNodes(nodes, snapshot, throughput) {
    const grid = byId("node-grid");
    if (!grid) return;
    if (!nodes) { grid.innerHTML = '<p class="empty">Waiting for node telemetry…</p>'; return; }
    grid.innerHTML = "";
    NODE_IDS.forEach(id => grid.append(nodeCard(id, (nodes && nodes[id]) || null, snapshot, throughput)));
  }

  function nodeCard(id, entry, snapshot, throughput) {
    const card = document.createElement("article"); card.className = "node-card";
    const state = entry ? entry.state : "unknown";
    card.dataset.state = STATE_BADGE[state] || "unknown";
    card.dataset.node = id;

    const head = document.createElement("div"); head.className = "node-head";
    const namebox = document.createElement("div");
    const name = document.createElement("div"); name.className = "node-name"; name.textContent = NODE_LABEL[id] || id;
    const role = document.createElement("div"); role.className = "node-role"; role.textContent = NODE_ROLE[id] || "";
    namebox.append(name, role);
    const badge = document.createElement("span");
    badge.className = "state " + (STATE_BADGE[state] || "unknown");
    badge.textContent = STATE_TEXT[state] || "—";
    head.append(namebox, badge);
    card.append(head);

    const sample = entry && entry.sample;
    const m = sample && sample.metrics;
    if (!sample || !m) {
      const empty = document.createElement("p"); empty.className = "empty";
      empty.textContent = entry && entry.state === "never" ? "No telemetry received yet"
        : "Telemetry unavailable" + (entry && entry.error ? " — " + String(entry.error).slice(0, 80) : "");
      card.append(empty);
      return card;
    }

    const mode = snapshot && snapshot.cluster && snapshot.cluster.mode;
    const currentInference = id !== "dgx01" && ["independent", "pooled"].includes(mode);
    const backend = currentInference ? inferenceBackends(snapshot)[mode === "pooled" ? "pool" : id] : null;
    card.append(perfBars(m));
    const quicks = document.createElement("div"); quicks.className = "node-quick";
    const speed = alias => {
      const t = throughput && throughput.models && throughput.models[alias];
      return t && has(t.decode_tps) ? ` ${tps(t.decode_tps)} tok/s` : "";
    };
    const serving = id === "dgx01"
      ? lightModels(snapshot).map(l => `${l.alias}${l.state === "resident" ? "" : " (" + l.state + ")"}${speed(l.alias)}`).join(" · ")
      : currentInference
        ? backend.alias + (snapshot.cluster.transitioning ? " · transitioning" : backend.ready ? " · ready" : " · unavailable")
          + (mode === "pooled" && speed("glm") ? " ·" + speed("glm") : "")
        : "idle";
    quicks.append(
      quick("serving", serving),
      quick("load (1m)", has(m.load_1) ? number(m.load_1, 1) : "—"),
    );
    card.append(quicks);
    card.append(detailsSection(card, id, sample, entry, m));
    return card;
  }

  function detailsSection(card, id, sample, entry, m) {
    const wrap = document.createElement("div"); wrap.className = "node-details";
    const toggle = document.createElement("button"); toggle.type = "button";
    toggle.className = "toggle-details"; toggle.textContent = "Details";
    wrap.append(toggle);

    const rows = document.createElement("div"); rows.className = "rows";
    rows.append(
      detailRow("cpu iowait", pct(m.cpu_iowait_percent)),
      detailRow("gpu memory controller", pct(m.gpu_memory_percent)),
      detailRow("cpu freq", has(m.cpu_freq_mhz) ? number(m.cpu_freq_mhz, 0) + " MHz" : "—"),
      detailRow("gpu temp / power", `${has(m.gpu_temp_c) ? number(m.gpu_temp_c, 0) + "°C" : "—"} / ${has(m.gpu_power_w) ? number(m.gpu_power_w, 0) + " W" : "—"}`),
      detailRow("gpu vram", `${m.gpu_vram_used_bytes ? gib(m.gpu_vram_used_bytes) : "—"} / ${m.gpu_vram_total_bytes ? gib(m.gpu_vram_total_bytes) : "—"}`),
      detailRow("ram used / total", `${m.mem_unified_used_bytes ? gib(m.mem_unified_used_bytes) : "—"} / ${m.mem_unified_total_bytes ? gib(m.mem_unified_total_bytes) : "—"}`),
      detailRow("disk used / total", `${m.disk_used_bytes ? gib(m.disk_used_bytes) : "—"} / ${m.disk_total_bytes ? gib(m.disk_total_bytes) : "—"} ${m.disk_total_bytes && m.disk_used_bytes ? "(" + number(m.disk_used_bytes / m.disk_total_bytes * 100, 0) + "%)" : ""}`),
      detailRow("net rx / tx", `${rate(m.net_rx_bps)} / ${rate(m.net_tx_bps)}`),
      detailRow("tailscale rx / tx", `${rate(m.tailscale_rx_bps)} / ${rate(m.tailscale_tx_bps)}`),
      detailRow("swap in / out", `${rate(m.swap_in_bps)} / ${rate(m.swap_out_bps)}`),
      detailRow("load 1/5/15", [m.load_1, m.load_5, m.load_15].map(v => has(v) ? number(v, 1) : "—").join(" / ")),
      detailRow("uptime", uptime(m.uptime_seconds)),
      detailRow("ollama resident (GiB)", m.ollama_resident_bytes ? gib(m.ollama_resident_bytes) : "—"),
      detailRow("ollama ctx max (tokens)", has(m.ollama_context_tokens_max) ? number(m.ollama_context_tokens_max / 1000, 0) + "k" : "—"),
      detailRow("ray procs", has(m.ray_process_count) ? number(m.ray_process_count, 0) : "0"),
      detailRow("vllm proc / eng / worker", `${has(m.vllm_process_count) ? number(m.vllm_process_count, 0) : 0} / ${has(m.vllm_engine_core_count) ? number(m.vllm_engine_core_count, 0) : 0} / ${has(m.vllm_rank_worker_count) ? number(m.vllm_rank_worker_count, 0) : 0}`),
    );
    wrap.append(rows);

    const models = sample.components && sample.components.ollama && sample.components.ollama.models;
    if (models && Object.keys(models).length) wrap.append(modelsTable(models));
    if (entry && entry.sample_age_seconds !== null && entry.sample_age_seconds !== undefined)
      wrap.append(detailRow("last fresh sample", entry.sample_age_seconds < 1 ? "just now" : Math.round(entry.sample_age_seconds) + "s ago"));
    if (sample.warnings && sample.warnings.length)
      rows.append(detailRow("warnings", sample.warnings.length + " (see history)"));
    toggle.onclick = () => {
      const open = card.classList.toggle("open");
      toggle.textContent = open ? "Hide details" : "Details";
    };
    return wrap;
  }


  function sizeText(e) {
    const b = e.size_bytes || e.disk_size_bytes;
    return b ? gib(b) : "—";
  }
  function modelsTable(models) {
    const det = document.createElement("details"); det.className = "models";
    const summary = document.createElement("summary");
    summary.textContent = `ollama models (${Object.keys(models).length})`;
    det.append(summary);
    const table = document.createElement("table"); table.className = "model-table";
    const thead = document.createElement("thead");
    const th = document.createElement("tr");
    ["model", "state", "size", "ctx"].forEach((t, i) => {
      const c = document.createElement("th"); c.textContent = t;
      if (i >= 2) c.className = "num";
      th.append(c);
    });
    thead.append(th);
    const tbody = document.createElement("tbody");
    Object.keys(models).sort().forEach(nm => {
      const e = models[nm];
      const tr = document.createElement("tr");
      const nameTd = document.createElement("td"); nameTd.textContent = nm;
      const stateTd = document.createElement("td");
      const tags = [];
      if (e.resident) tags.push("resident");
      else if (e.installed) tags.push("installed");
      if (e.quantization_level) tags.push(e.quantization_level);
      tags.forEach(t => {
        const span = document.createElement("span");
        span.className = "tag " + (t === "resident" ? "resident" : t === "installed" ? "installed" : "");
        span.textContent = t;
        stateTd.append(span, " ");
      });
      const sizeTd = document.createElement("td"); sizeTd.className = "num"; sizeTd.textContent = sizeText(e);
      const ctxTd = document.createElement("td"); ctxTd.className = "num";
      ctxTd.textContent = e.context_length_tokens ? number(e.context_length_tokens / 1000, 0) + "k" : "—";
      tr.append(nameTd, stateTd, sizeTd, ctxTd);
      tbody.append(tr);
    });
    table.append(thead, tbody); det.append(table);
    return det;
  }

  // --- per-model token throughput (sampler window from /api/cluster/current)
  // Speeds are tokens per second while the model was generating (or reading
  // the prompt) in the last 15 s window; idle models show their last speed.
  const MODEL_INFO = [
    {alias: "qwen", where: "DGX01 · Ollama"},
    {alias: "gemma", where: "DGX01 · Ollama"},
    {alias: "glm", where: "DGX02 + DGX03 · TensorFold"},
  ];
  const TP_STATE = {busy: ["online", "busy"], idle: ["unknown", "idle"], unloaded: ["stale", "not loaded"],
    unreachable: ["error", "unreachable"], unknown: ["unknown", "—"]};
  function modelTile(info, m, now) {
    const tile = document.createElement("article"); tile.className = "tp-tile"; tile.dataset.model = info.alias;
    const head = document.createElement("div"); head.className = "tp-head";
    const name = document.createElement("span"); name.className = "tp-name"; name.textContent = info.alias;
    const [cls, label] = TP_STATE[m.state] || TP_STATE.unknown;
    const badge = document.createElement("span"); badge.className = "state " + cls; badge.textContent = label;
    head.append(name, badge);
    const where = document.createElement("div"); where.className = "tp-where"; where.textContent = info.where;

    const live = has(m.decode_tps);
    const main = document.createElement("div"); main.className = "tp-main" + (live ? "" : " last");
    const big = document.createElement("b"); const cap = document.createElement("span");
    if (live) { big.textContent = tps(m.decode_tps); cap.textContent = "tok/s generating"; }
    else if (m.state === "busy" && has(m.prefill_tps)) { big.textContent = "—"; cap.textContent = "reading the prompt"; }
    else if (has(m.last_decode_tps)) { big.textContent = tps(m.last_decode_tps); cap.textContent = `tok/s · last, ${ago(m.last_decode_ts, now)}`; }
    else { big.textContent = "—"; cap.textContent = "no generation measured yet"; }
    main.append(big, cap);

    const sub = document.createElement("div"); sub.className = "tp-sub";
    const item = (labelText, value) => {
      const s = document.createElement("span"); s.append(document.createTextNode(labelText + " "));
      const b = document.createElement("b"); b.textContent = value; s.append(b); return s;
    };
    const prefill = has(m.prefill_tps) ? `${tps(m.prefill_tps)} tok/s`
      : has(m.last_prefill_tps) ? `${tps(m.last_prefill_tps)} tok/s (last)` : "—";
    sub.append(item("prefill", prefill), item("generated (15 s)", has(m.tokens_out) ? number(m.tokens_out, 0) : "—"));
    tile.append(head, where, main, sub);
    return tile;
  }
  function renderThroughput(throughput) {
    const el = byId("throughput");
    if (!el) return;
    const models = throughput && throughput.models;
    el.innerHTML = "";
    if (!models) {
      el.append(Object.assign(document.createElement("p"), {className: "empty", textContent: "Waiting for the throughput sampler…"}));
      return;
    }
    MODEL_INFO.forEach(info => { if (models[info.alias]) el.append(modelTile(info, models[info.alias], throughput.ts)); });
  }

  // --- warnings panel -----------------------------------------------------
  function renderWarnings(warnings) {
    const list = (Array.isArray(warnings) ? warnings : []);
    const panel = byId("warn-panel");
    if (!panel) return;
    if (!list.length) { panel.hidden = true; return; }
    panel.hidden = false;
    const ul = document.createElement("ul"); ul.className = "warn-list";
    list.slice(0, 12).forEach(w => { const li = document.createElement("li"); li.textContent = String(w); ul.append(li); });
    panel.innerHTML = "";
    panel.append(Object.assign(document.createElement("h3"), {textContent: "Warnings"}), ul);
  }

  return {
    renderBanner, renderNodes, renderWarnings, renderThroughput,
    NODE_IDS, NODE_LABEL, NODE_ROLE, MODE_LABEL, MODEL_INFO,
  };
})();
