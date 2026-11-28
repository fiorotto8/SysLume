"use strict";
// SysLume Cluster — history + mode-timeline module.
// Reuses the shared SysCharts.Chart engine (same rendering/zoom/tooltips as
// the single-host History page). Owns the shared time-range object and loads
// /api/history/node + /api/history/cluster. No live-sample fetching.
window.SysClusterHistory = (() => {
  const {byId, has, number, text, date, get} = M;
  const {Chart} = window.SysCharts;

  const RETENTION = 30 * 86400;     // 30-day retention
  const SAMPLE = 15;                // central 15s sampling (seconds)
  const MIN_SPAN = SAMPLE * 2;

  // Same chart groups as the single-host History page (identical metric keys).
  const GROUPS = [
    {title: "Utilization", unit: "%", max: 100, wide: true, keys: [["cpu_percent", "CPU"], ["gpu_percent", "GPU"], ["gpu_memory_percent", "GPU memory controller"]]},
    {title: "Host memory", unit: "GiB", factor: 1073741824, keys: [["ram_used_bytes", "RAM used"], ["ram_available_bytes", "RAM available"], ["swap_used_bytes", "Swap used"]]},
    {title: "GPU VRAM", unit: "GiB", factor: 1073741824, keys: [["gpu_vram_used_bytes", "VRAM used"], ["gpu_vram_total_bytes", "VRAM total"]]},
    {title: "Temperatures", unit: "°C", keys: [["cpu_temp_c", "CPU"], ["gpu_temp_c", "GPU"]]},
    {title: "GPU power", unit: "W", keys: [["gpu_power_w", "Draw"], ["gpu_power_limit_w", "Limit"]]},
    {title: "Clocks", unit: "MHz", keys: [["cpu_freq_mhz", "CPU mean"], ["gpu_freq_mhz", "GPU graphics"], ["gpu_memory_freq_mhz", "GPU memory"]]},
    {title: "Storage I/O", unit: "MiB/s", factor: 1048576, keys: [["disk_read_bps", "Read"], ["disk_write_bps", "Write"]]},
    {title: "Network", unit: "MiB/s", factor: 1048576, keys: [["net_rx_bps", "Receive"], ["net_tx_bps", "Transmit"]]},
    {title: "Tailscale traffic", unit: "MiB/s", factor: 1048576, keys: [["tailscale_rx_bps", "Receive"], ["tailscale_tx_bps", "Transmit"]]},
    {title: "Swap I/O", unit: "MiB/s", factor: 1048576, keys: [["swap_in_bps", "Swap in"], ["swap_out_bps", "Swap out"]]},
    {title: "Storage capacity", unit: "GiB", factor: 1073741824, keys: [["disk_used_bytes", "Used"]]},
    {title: "Load average", unit: "runnable / waiting", keys: [["load_1", "1 minute"], ["load_5", "5 minutes"], ["load_15", "15 minutes"]]},
  ];
  const METRICS = Array.from(new Set(GROUPS.reduce((a, g) => a.concat(g.keys.map(k => k[0])), []))).join(",");

  // Compare view: one metric per chart, one line per node, same colour per
  // node everywhere (DGX01 = chart-1, DGX02 = chart-2, DGX03 = chart-3).
  const NODES = [["dgx01", "DGX01"], ["dgx02", "DGX02"], ["dgx03", "DGX03"]];
  const NODE_COMPARE = [
    {metric: "gpu_percent", title: "GPU utilization", unit: "%", max: 100, wide: true},
    {metric: "cpu_percent", title: "CPU utilization", unit: "%", max: 100},
    {metric: "ram_available_bytes", title: "Free memory", unit: "GiB", factor: 1073741824,
     refs: [{value: 16, label: "16 GiB rule"}]},
    {metric: "gpu_power_w", title: "GPU power", unit: "W"},
    {metric: "gpu_temp_c", title: "GPU temperature", unit: "°C"},
    {metric: "net_rx_bps", title: "Network receive", unit: "MiB/s", factor: 1048576},
    {metric: "net_tx_bps", title: "Network transmit", unit: "MiB/s", factor: 1048576},
    {metric: "load_1", title: "Load average (1 min)", unit: "runnable / waiting"},
    {metric: "swap_used_bytes", title: "Swap used", unit: "GiB", factor: 1073741824},
  ].map(g => Object.assign({}, g, {keys: NODES}));
  // Per-model token throughput from /api/history/service: one colour per
  // model (qwen keeps DGX01's colour, glm DGX02's, gemma its own).
  const MODELS = [["qwen", "qwen · DGX01", "--chart-1"], ["gemma", "gemma · DGX01", "--chart-4"],
    ["glm", "glm · DGX02+03", "--chart-2"]];
  const MODEL_GROUPS = [
    {source: "service", title: "Generation speed", unit: "tok/s", empty: "No generation in this time range",
     keys: MODELS.map(m => [`tps_${m[0]}_decode`, m[1]]), colors: MODELS.map(m => m[2])},
    {source: "service", title: "Prefill speed", unit: "tok/s", empty: "No prompt processing in this time range",
     keys: MODELS.map(m => [`tps_${m[0]}_prefill`, m[1]]), colors: MODELS.map(m => m[2])},
  ];
  const COMPARE_GROUPS = [NODE_COMPARE[0], ...MODEL_GROUPS, ...NODE_COMPARE.slice(1)];
  const COMPARE_METRICS = NODE_COMPARE.map(g => g.metric).join(",");
  const SERVICE_METRICS = MODEL_GROUPS.reduce((a, g) => a.concat(g.keys.map(k => k[0])), []).join(",");
  const NODE_LIST = NODES.map(n => n[0]).join(",");

  // Merge one metric of every node into the single-node data shape the Chart
  // engine expects, with the node ids as series keys. node_history puts all
  // nodes on the same bucket grid, so entries line up by index.
  function mergeNodes(data, metric) {
    const per = (data && data.per_node) || {};
    const ids = NODES.map(n => n[0]).filter(id => per[id]);
    const len = ids.reduce((n, id) => Math.max(n, (per[id].timestamps || []).length), 0);
    const timestamps = [], sampleCounts = [], series = {};
    for (let i = 0; i < len; i++) {
      const counts = ids.map(id => (per[id].sample_counts || [])[i] || 0);
      const withData = ids.find((id, k) => counts[k] > 0) || ids[0];
      timestamps.push(per[withData].timestamps[i]);
      sampleCounts.push(Math.max(0, ...counts));
    }
    ids.forEach(id => {
      const s = per[id].series && per[id].series[metric];
      series[id] = s || {mean: [], min: [], max: [], count: []};
    });
    const sampleCount = ids.reduce((t, id) => t + (per[id].sample_counts || []).reduce((a, b) => a + (b || 0), 0), 0);
    return {timestamps, sample_counts: sampleCounts, series, sample_count: sampleCount,
            bucket_seconds: data && data.bucket_seconds};
  }

  let range = null, charts = [], container = null;
  let histNode = "all", baseDuration = 21600;
  const compare = () => histNode === "all";
  let nodeEl, presetEl, liveEl, controller = null, debounce = null;
  const now = () => Date.now() / 1000;

  function setWindow(start, end) {
    let span = Math.min(RETENTION, Math.max(MIN_SPAN, end - start));
    if (end > now()) { end = now(); start = end - span; }
    range.from = Math.max(0, start); range.to = range.from + span;
    text("range-label", `${date(range.from)} → ${date(range.to)}`);
    charts.forEach(c => c.draw());
  }

  async function loadHistory() {
    if (controller) controller.abort();
    controller = new AbortController();
    const my = controller;
    try {
      const nodes = compare() ? NODE_LIST : histNode, metrics = compare() ? COMPARE_METRICS : METRICS;
      const nodeReq = get(`/api/history/node?nodes=${nodes}&metrics=${metrics}&start=${range.from}&end=${range.to}&points=1000`, my.signal);
      // Throughput charts are optional: a failed service query leaves them empty.
      const svcReq = compare()
        ? get(`/api/history/service?metrics=${SERVICE_METRICS}&start=${range.from}&end=${range.to}&points=1000`, my.signal)
            .catch(error => { if (error.name === "AbortError") throw error; return null; })
        : Promise.resolve(null);
      const [data, svc] = await Promise.all([nodeReq, svcReq]);
      if (my !== controller) return;
      let summary;
      if (compare()) {
        const none = {timestamps: [], sample_counts: [], series: {}, sample_count: 0};
        const merged = charts.map(c => c.def.source === "service" ? (svc || none) : mergeNodes(data, c.def.metric));
        charts.forEach((c, i) => c.setData(merged[i]));
        summary = merged[0] || {sample_count: 0, sample_counts: []};
        summary.bucket_seconds = data.bucket_seconds;
      } else {
        summary = data.per_node && data.per_node[histNode];
        charts.forEach(c => c.setData(summary || {timestamps: [], sample_counts: [], series: {}}));
        if (summary) summary.bucket_seconds = summary.bucket_seconds || data.bucket_seconds;
      }
      const n = summary && summary.sample_count ? summary.sample_count : 0;
      const grouped = summary && summary.sample_counts && summary.sample_counts.some(x => x > 1);
      const scope = compare() ? " across 3 nodes" : "";
      text("hist-summary", n ? `${n.toLocaleString()} samples${scope} · ${grouped ? `${number(summary.bucket_seconds, 0)}s buckets` : "recorded resolution"} · 30-day retention` : "no stored samples in this range · 30-day retention");
      M.notice("");
    } catch (error) {
      if (error.name === "AbortError") return;
      text("hist-summary", "history unavailable");
      M.notice(`Cannot load history: ${error.message}`);
    }
  }
  function queueHistory() { clearTimeout(debounce); debounce = setTimeout(loadHistory, 150); }

  // --- mode timeline (fixed 24h window; authoritative cluster-model mode)
  const TL_HOURS = 24;
  const MODE_SHORT = {"independent": "independent", "pooled": "pooled·glm", "heavy-qwen": "heavy·qwen", "heavy-deepseek": "heavy·deepseek", "split": "split", "heavy:qwen": "heavy·qwen", "heavy:deepseek": "heavy·deepseek", "stop": "stop", "unknown": "unknown"};
  function modeCls(mode) {
    if (mode === "heavy:qwen" || mode === "heavy:deepseek") return mode.replace("heavy:", "heavy-");
    return ["independent", "pooled", "heavy-qwen", "heavy-deepseek", "split", "stop", "unknown", "degraded", "unreachable", "transitioning"].includes(mode) ? mode : "unknown";
  }
  async function loadTimeline() {
    const el = byId("timeline");
    if (!el) return;
    const end = now(), start = end - TL_HOURS * 3600;
    try {
      const data = await get(`/api/history/cluster?start=${start}&end=${end}&points=288`);
      renderTimeline(el, data);
    } catch (error) {
      el.innerHTML = '<p class="empty">Timeline unavailable</p>';
    }
  }
  function renderTimeline(el, data) {
    el.innerHTML = "";
    const modes = data.series.mode || [];
    const times = data.timestamps || [];
    const wrap = document.createElement("div"); wrap.className = "tl-wrap";
    const strip = document.createElement("div"); strip.className = "tl-strip";
    const segs = [];
    for (let i = 0; i < modes.length; i++) {
      const m = modes[i];
      const last = segs.length ? segs[segs.length - 1] : null;
      if (last && last.mode === m) last.end = i;
      else segs.push({mode: m, start: i, end: i});
    }
    const span = times.length ? (times[times.length - 1] - times[0]) || 1 : 1;
    segs.forEach(s => {
      const seg = document.createElement("div");
      seg.className = "tl-seg " + modeCls(s.mode);
      seg.textContent = MODE_SHORT[s.mode] || s.mode || "—";
      seg.style.flexGrow = (s.end - s.start + 1);
      seg.title = `${MODE_SHORT[s.mode] || s.mode || "no data"} · ${date(times[s.start])} → ${date(times[s.end])}`;
      strip.append(seg);
    });
    wrap.append(strip);
    const axis = document.createElement("div"); axis.className = "tl-axis";
    axis.append(...[0, 0.25, 0.5, 0.75, 1].map(f => {
      const s = document.createElement("span");
      s.textContent = new Date(times[0] * 1000 + f * span * 1000).toLocaleString([], {hour: "2-digit", minute: "2-digit", weekday: f === 0 ? "short" : undefined});
      return s;
    }));
    wrap.append(axis);
    const list = document.createElement("ul"); list.className = "tl-list";
    let prev = null;
    for (let i = 0; i < modes.length; i++) {
      const m = modes[i] || "no data";
      if (m !== prev) {
        const li = document.createElement("li");
        const t = document.createElement("span"); t.className = "tl-time"; t.textContent = date(times[i]);
        const from = document.createElement("span"); from.className = "tl-from"; from.textContent = prev || "—";
        const to = document.createElement("span"); to.className = "tl-to"; to.textContent = m;
        li.append(t, from, document.createTextNode(" → "), to);
        list.append(li); prev = m;
      }
    }
    if (!list.children.length) list.innerHTML = '<li><span class="tl-time">no transitions</span></li>';
    wrap.append(list);
    el.append(wrap);
  }

  function buildCharts() {
    charts.forEach(c => { if (c.resize) c.resize.disconnect(); });
    container.innerHTML = "";
    charts = (compare() ? COMPARE_GROUPS : GROUPS).map(def => new Chart(def, range, container));
  }

  function init() {
    nodeEl = byId("hist-node"); presetEl = byId("preset"); liveEl = byId("live");
    if (presetEl) baseDuration = Math.min(RETENTION, Number(presetEl.value) || baseDuration);
    histNode = nodeEl && nodeEl.value ? nodeEl.value : "all";
    range = {
      from: now() - baseDuration, to: now(), interval: SAMPLE,
      onChange: (start, end) => { if (liveEl) liveEl.checked = false; setWindow(start, end); queueHistory(); },
      onReset: () => { if (liveEl) liveEl.checked = true; setWindow(now() - baseDuration, now()); queueHistory(); },
      onZoom: (factor, fraction) => {
        const span = range.to - range.from;
        const newSpan = Math.min(RETENTION, Math.max(MIN_SPAN, span * factor));
        const anchor = range.from + span * fraction;
        if (liveEl) liveEl.checked = false;
        setWindow(anchor - newSpan * fraction, anchor + newSpan * (1 - fraction));
        queueHistory();
      },
    };
    container = byId("charts");
    buildCharts();
    window.addEventListener("themechange", () => charts.forEach(c => c.draw()));

    if (nodeEl) nodeEl.addEventListener("change", () => {
      const wasCompare = compare();
      histNode = nodeEl.value || "all";
      if (wasCompare !== compare()) { buildCharts(); setWindow(range.from, range.to); }
      queueHistory();
    });
    if (presetEl) presetEl.addEventListener("change", () => {
      baseDuration = Math.min(RETENTION, Number(presetEl.value) || baseDuration);
      if (liveEl) liveEl.checked = true;
      setWindow(now() - baseDuration, now());
      queueHistory();
    });
    const resetBtn = byId("reset");
    if (resetBtn) resetBtn.addEventListener("click", () => {
      if (liveEl) liveEl.checked = true;
      setWindow(now() - baseDuration, now());
      queueHistory();
    });
    if (liveEl) liveEl.addEventListener("change", () => {
      if (liveEl.checked) { const span = range.to - range.from; setWindow(now() - span, now()); queueHistory(); }
    });

    setWindow(now() - baseDuration, now());
    loadHistory();
    loadTimeline();
    let lastTick = now();
    setInterval(() => {
      if (document.hidden) return;
      const t = now();
      if (liveEl && liveEl.checked && t - lastTick >= 15) {
        setWindow(now() - (range.to - range.from), now());
        queueHistory();
        loadTimeline();
        lastTick = t;
      } else if (t - lastTick >= 30) {
        loadTimeline();
        lastTick = t;
      }
    }, 15000);
    return {range};
  }
  return {init, GROUPS, COMPARE_GROUPS, MODEL_GROUPS, mergeNodes};
})();
