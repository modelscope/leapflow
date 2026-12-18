// Runtime is a focused, incremental Custom ViewSpec renderer. No task actions.
(function (global) {
  "use strict";
  const MAX_POINTS = 300, MAX_SERIES = 12, WINDOW_S = 600, BUCKET_S = 2;
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  const number = (v, digits = 1) => finite(v) ? v.toFixed(digits) : "—";
  const short = (v) => String(v == null || v === "" ? "unknown" : v).slice(0, 160);
  const array = (v) => Array.isArray(v) ? v : [];
  const profiles = ["balanced", "economy", "last"];
  const degraded = (...values) => profiles[Math.max(...values.map(v => Math.max(0, profiles.indexOf(v))))];
  let controller = null;

  class History {
    constructor() { this.series = new Map(); }
    clear() { this.series.clear(); }
    append(key, at, value, extent) {
      if (!finite(at)) return;
      if (!this.series.has(key)) {
        if (this.series.size >= MAX_SERIES) return;
        this.series.set(key, []);
      }
      const points = this.series.get(key), bucket = Math.floor(at / BUCKET_S) * BUCKET_S;
      while (points.length && points[0].x < bucket - WINDOW_S + BUCKET_S) points.shift();
      let point = points[points.length - 1];
      if (point && bucket < point.x) {
        if (!extent) return; // stale/reordered observer delivery
        point = points.find((p) => p.x === bucket);
        if (!point) return; // no replay backlog to fill an old interval
      }
      if (!point || point.x !== bucket) {
        point = { x: bucket, y: null, min: null, max: null, samples: 0 };
        points.push(point);
      }
      if (finite(value)) {
        point.min = point.min === null ? value : Math.min(point.min, value);
        point.max = point.max === null ? value : Math.max(point.max, value);
        point.y = value;
        point.samples += 1;
      } else point.y = null; // a missing sample is never interpolated as zero
      if (extent) {
        if (finite(extent.lo)) point.min = point.min === null ? extent.lo : Math.min(point.min, extent.lo);
        if (finite(extent.hi)) point.max = point.max === null ? extent.hi : Math.max(point.max, extent.hi);
      }
      if (points.length > MAX_POINTS) points.splice(0, points.length - MAX_POINTS);
    }
    points(key, now, window) {
      return (this.series.get(key) || []).filter((p) => p.x >= now - window && p.x <= now);
    }
    retain(keys) {
      for (const key of this.series.keys()) if (!keys.has(key)) this.series.delete(key);
    }
  }

  function geometry(points, now, window, limits, width = 320) {
    const values = points.flatMap((p) => [p.min, p.max]).filter(finite);
    const bounds = [limits && limits.min, limits && limits.max].filter(finite);
    const all = values.concat(bounds);
    let lo = all.length ? Math.min(...all) : 0, hi = all.length ? Math.max(...all) : 1;
    if (lo === hi) { lo -= 0.5; hi += 0.5; }
    const x = (t) => 46 + (t - now + window) / window * Math.max(1, width - 50);
    const y = (v) => 82 - (v - lo) / (hi - lo) * 70;
    let line = "", excursions = "", previous = null, last = null;
    for (const point of points) {
      if (!finite(point.y)) { previous = null; continue; }
      const px = x(point.x), py = y(point.y);
      line += (previous && point.x - previous.x <= BUCKET_S ? "L" : "M") + px.toFixed(2) + "," + py.toFixed(2);
      if (finite(point.min) && finite(point.max)) excursions += "M" + px.toFixed(2) + "," + y(point.min).toFixed(2) + "V" + y(point.max).toFixed(2);
      previous = point; last = { x: px, y: py };
    }
    return { line, excursions, lo, hi, last, y };
  }

  function mount(props, dependencies) {
    dispose();
    const d = dependencies, root = d.el("div", "runtime-monitor");
    const t = (key) => d.t ? d.t(String(key)) : String(key);
    const fmt = (key, vars) => t(key).replace(/\{(\w+)\}/g, (_match, name) => vars && vars[name] != null ? t(vars[name]) : "");
    function text(e, key, vars) {
      e.dataset.i18n = String(key);
      e.dataset.i18nVars = vars ? JSON.stringify(vars) : "";
      e.textContent = fmt(key, vars);
    }
    const node = (tag, cls, key, vars) => {
      const e = d.el(tag, cls);
      if (key !== undefined) text(e, key, vars);
      return e;
    };
    const history = new History(), availability = new History(), sourceNodes = new Map(), media = new Map(), consumedNodes = new Map(), sourceOptions = new Set();
    let snapshot = {}, generation = "", windowS = 300, paused = false, disposed = false;
    let quality = "balanced", localFidelity = "balanced", fidelity = "balanced", renderMs = 0, lastStatistics = 0, lastCharts = 0, slow = 0, headroom = 0;
    const budget = props.budget || props.data && props.data.browser_budget || {};
    const renderBudgetMs = finite(budget.render_ms) ? Math.max(1, budget.render_ms) : 20;
    const statisticsS = finite(budget.statistics_s) ? Math.max(1, budget.statistics_s) : 10;
    const heading = node("div", "runtime-heading");
    const identity = node("div", "runtime-identity"), freshness = node("span", "runtime-freshness");
    const cost = node("span", "runtime-cost"), badge = node("span", "badge", "cached · balanced");
    heading.append(identity, freshness, badge, cost); root.appendChild(heading);
    const controls = node("div", "toolbar runtime-controls");
    function select(label, options, change) {
      const wrap = node("label", "runtime-control"), input = node("select");
      wrap.appendChild(node("span", null, label));
      for (const [value, text] of options) {
        const option = node("option", null, text); option.value = value; input.appendChild(option);
      }
      input.addEventListener("change", () => change(input.value)); wrap.appendChild(input); controls.appendChild(wrap);
      return input;
    }
    const timeSelect = select("Time window", [["30", "30 seconds"], ["300", "5 minutes"], ["600", "10 minutes"]], (value) => {
      windowS = Number(value); drawSources(); drawStatistics(true);
    }); timeSelect.value = "300";
    const sourceSelect = select("Source", [["", "All selected sources"]], (value) => {
      stopMedia(); d.selectSources(value);
    });
    const qualitySelect = select("Preview quality", [["balanced", "Balanced · 640 px / 5 FPS"], ["economy", "Economy · 320 px / 2 FPS"], ["last", "Last image · no stream"]], (value) => {
      quality = value; localFidelity = value;
      fidelity = degraded(value, (snapshot.board_observer || {}).fidelity, (snapshot.node_observer || {}).fidelity);
      slow = 0; headroom = 0; stopMedia(); reconcileMedia(); updateFreshness();
    });
    const pause = node("button", null, "Pause visualization");
    pause.addEventListener("click", () => {
      paused = !paused; text(pause, paused ? "Resume visualization" : "Pause visualization");
      if (paused) stopMedia();
      d.pause(paused); if (!paused) reconcileMedia(); updateFreshness();
    }); controls.appendChild(pause);
    controls.appendChild(node("span", "runtime-hint", "Display controls never pause the task.")); root.appendChild(controls);
    const task = node("div", "runtime-task"); task.setAttribute("role", "status"); root.appendChild(task);
    const realtime = node("section", "runtime-realtime runtime-panel"); realtime.hidden = true;
    realtime.setAttribute("aria-label", "Realtime session");
    const voiceState = node("p", "runtime-voice-state"), voiceModel = node("p", "runtime-voice-model");
    const voiceSources = node("div", "runtime-table-wrap"), voiceQueue = node("p", "runtime-voice-queue");
    const voiceTransport = node("p", "runtime-voice-transport"), voiceCameras = node("p", "runtime-voice-cameras");
    const voiceLatency = node("p", "runtime-voice-latency");
    realtime.append(node("h2", "runtime-panel-title", "Realtime session"), voiceState, voiceModel, voiceTransport, voiceCameras, voiceQueue, voiceLatency, voiceSources);
    const voiceTable = node("table", "data-table runtime-voice-sources"), voiceHead = node("thead"), voiceHeadRow = node("tr");
    for (const label of ["Source", "Ingested packets/s", "Capture FPS", "Provider FPS", "Arrival age (s)", "Clock uncertainty (s)"]) voiceHeadRow.appendChild(node("th", null, label));
    voiceHead.appendChild(voiceHeadRow);
    const voiceBody = node("tbody"), voiceRows = new Map();
    voiceTable.append(voiceHead, voiceBody); voiceSources.appendChild(voiceTable);
    root.appendChild(realtime);
    function drawRealtime() {
      const rt = snapshot.realtime;
      realtime.hidden = !rt || rt.session_id !== snapshot.session_id;
      if (realtime.hidden) {
        for (const label of [voiceState, voiceModel, voiceTransport, voiceCameras, voiceQueue, voiceLatency]) { text(label, ""); }
        voiceBody.replaceChildren(); voiceRows.clear(); voiceBody.dataset.order = ""; return;
      }
      realtime.dataset.state = short(rt.state);
      text(voiceState, "Voice: {state} · output {mute} · hold {hold}", {
        state: short(rt.state), mute: rt.muted ? "muted" : "on",
        hold: rt.hold_verified === true ? "verified" : rt.hold_verified === false ? "unverified" : "unknown"});
      const model = rt.semantic_model || {};
      text(voiceModel, "Model: {model} · role {role} · {mode}", {
        model: short(model.model || model.service_id), role: short(model.role), mode: short(rt.input_mode)});
      const transport = rt.model_transport, cameras = rt.node_cameras;
      voiceTransport.hidden = !transport; voiceCameras.hidden = !cameras;
      if (transport) text(voiceTransport, "Model media: {state} · {protocol} · native duplex {duplex} · conformance {qualification} · node snapshot received {age} s ago · round trip {rtt} s · {error}", {
        state: short(transport.state), protocol: short(transport.protocol),
        duplex: transport.native_duplex === true ? "supported" : "unsupported", qualification: short(transport.model_conformance),
        age: number(transport.status_age_s, 3), rtt: number(transport.status_round_trip_s, 3),
        error: transport.status_error || "Arrival ages are measured at the node snapshot"});
      else text(voiceTransport, "");
      if (cameras) text(voiceCameras, "Node cameras: {state} · prepared images {images} · requests {requests} · sampling limit {fps} FPS · provider consumption unknown · {alignment}", {
        state: short(cameras.state), images: number(cameras.selected_images, 0), requests: number(cameras.prepared_requests, 0),
        fps: number(cameras.sampling_fps_limit), alignment: short(cameras.alignment)});
      else text(voiceCameras, "");
      const queues = array((rt.media || {}).consumers);
      const durations = queues.map(q => q.queued_duration_s).filter(finite), dropped = queues.map(q => q.dropped_packets).filter(finite);
      const duration = durations.length ? durations.reduce((sum, v) => sum + v, 0) : null;
      const drops = dropped.length ? dropped.reduce((sum, v) => sum + v, 0) : null;
      text(voiceQueue, "Media queues: {duration} s · dropped packets {drops} · gaps {gaps} · {failure}", {
        duration: number(duration, 3), drops: number(drops, 0), gaps: queues.filter(q => q.gap_pending === true).length,
        failure: rt.failure_code || "No reported failure"});
      const latency = rt.latency || {};
      voiceLatency.textContent = "Host-observed latency · " + short(latency.input_boundary) +
        " · first text " + number(latency.first_text_ms) + " ms · first audio " + number(latency.first_audio_ms) +
        " ms · consent wait " + number(latency.consent_wait_ms) + " ms" +
        (latency.consent_wait_excluded === true ? " (excluded)" : " (exclusion unknown)") +
        " · hold request " + number(latency.hold_request_ms) + " ms · hold response " + number(latency.hold_response_ms) +
        " ms. Source capture, acoustic output and mechanical stop latency remain unknown.";
      const rows = [...array(rt.sources).map(source => ({...source, machine: "host"})),
        ...array((cameras || {}).capture).map(source => ({...source, machine: "node"}))].slice(0, MAX_SERIES), keys = new Set();
      for (const source of rows) {
        const key = source.machine + ":" + short(source.stream_id || source.source + "." + source.channel); keys.add(key);
        if (!voiceRows.has(key)) {
          const row = node("tr"), cells = Array.from({length: 6}, () => node("td"));
          row.append(...cells); voiceRows.set(key, {row, cells}); voiceBody.appendChild(row);
        }
        const entry = voiceRows.get(key);
        const values = [source.machine + " · " + short(source.source) + "." + short(source.channel), number(source.ingestion_fps),
          number(source.capture_fps), number(source.provider_fps), number(source.arrival_age_s, 3), number(source.clock_uncertainty_s, 3)];
        entry.cells.forEach((cell, i) => { if (cell.textContent !== values[i]) cell.textContent = values[i]; });
      }
      for (const [key, entry] of voiceRows) if (!keys.has(key)) { entry.row.remove(); voiceRows.delete(key); }
      const order = [...keys].join("|");
      if (voiceBody.dataset.order !== order) {
        for (const key of keys) voiceBody.appendChild(voiceRows.get(key).row);
        voiceBody.dataset.order = order;
      }
    }
    const notice = node("div", "runtime-notice"); notice.setAttribute("role", "status"); root.appendChild(notice);
    const grid = node("div", "runtime-grid"); root.appendChild(grid);
    function panel(code, title, caption) {
      const section = node(code === "C" ? "details" : "section", "runtime-panel");
      section.dataset.figure = code;
      const h = node("h2", "runtime-panel-title", "{code} · {title}", {code, title});
      const body = node("div", "runtime-panel-body");
      if (code === "C") {
        const summary = node("summary", "runtime-panel-toggle");
        const chevron = node("span", "runtime-chevron", "⌄"); chevron.setAttribute("aria-hidden", "true");
        summary.append(h, node("span", "runtime-utilization-summary"), chevron);
        section.addEventListener("toggle", () => { if (section.open) { drawSources(); drawStatistics(true); } });
        section.appendChild(summary);
      } else section.appendChild(h);
      section.append(body, node("p", "figcaption", "Fig. {code}. {caption}", {code, caption})); grid.appendChild(section);
      return body;
    }
    const visual = panel("A", "Visual observation", "Exact task-shared images update when the task publishes a frame. Separate previews use existing caches only; no capture is started here.");
    const mediaGrid = node("div", "runtime-media-grid"); visual.appendChild(mediaGrid);
    const mediaEmpty = node("p", "empty-inline"); visual.appendChild(mediaEmpty);
    const robot = panel("B", "Robot state", "Measured joint/state channels with their declared limits. Different units use separate axes; cached axes use local reception time.");
    const robotEmpty = node("p", "empty-inline", "No measured robot-state channels are declared."); robot.appendChild(robotEmpty);
    const robotTraces = node("div", "runtime-state-traces"); robot.appendChild(robotTraces);
    const utilization = panel("C", "Signal utilization", "Available ≠ observed/routed ≠ consumed. Counts describe task evidence, not visualization or hardware drops.");
    const tableWrap = node("div", "runtime-table-wrap"), table = node("table", "data-table runtime-utilization");
    const tableHead = node("thead"), tableHeadRow = node("tr");
    for (const label of ["Source / machine", "Task phase", "Attribution", "Acquired Hz", "Consumed Hz", "Age (s)"]) tableHeadRow.appendChild(node("th", null, label));
    tableHead.appendChild(tableHeadRow); table.appendChild(tableHead);
    const tableBody = node("tbody"); table.appendChild(tableBody); tableWrap.appendChild(table); utilization.appendChild(tableWrap);
    const matrix = node("div", "runtime-table-wrap runtime-phase-matrix"); utilization.appendChild(matrix);
    const timeline = node("div", "runtime-phase-timeline"); utilization.appendChild(timeline);
    const host = panel("D", "Host / controller", "Infrastructure observations unless task use is established. Machine identity comes from declared metadata.");
    const hostEmpty = node("p", "empty-inline", "No cached host/controller metrics are available. No shell or SSH polling is performed."); host.appendChild(hostEmpty);
    const hostTraces = node("div", "runtime-state-traces"); host.appendChild(hostTraces);
    const other = node("div", "runtime-other-traces"); utilization.appendChild(other);
    const assessment = panel("E", "Task assessment", "Measured outcomes and durations with explicit sample counts; one attempt is not an established success rate.");
    const assessmentControls = node("div", "runtime-assessment-controls"); assessment.appendChild(assessmentControls);
    const summaryLabel = node("label", "runtime-control"), summarySelect = node("select");
    summaryLabel.appendChild(node("span", null, "Summary"));
    for (const [value, text] of [["30", "30 seconds"], ["300", "5 minutes"], ["run", "Current run"]]) {
      const option = node("option", null, text); option.value = value; summarySelect.appendChild(option);
    }
    summarySelect.value = "run"; summarySelect.addEventListener("change", () => drawStatistics(true));
    summaryLabel.appendChild(summarySelect); assessmentControls.appendChild(summaryLabel);
    const statsGrid = node("div", "runtime-stats-grid"), counts = node("div", "runtime-outcomes"), phases = node("div", "runtime-phases"), latency = node("div", "runtime-latency"), trends = node("div", "runtime-availability");
    statsGrid.append(counts, phases, latency, trends); assessment.appendChild(statsGrid);
    // Independent editorial columns keep each figure content-sized. Mobile CSS
    // restores A–E order without a resize loop or additional observer work.
    const mainColumn = node("div", "runtime-column runtime-main"), sideColumn = node("div", "runtime-column runtime-side");
    mainColumn.append(visual.parentNode, utilization.parentNode);
    sideColumn.append(robot.parentNode, host.parentNode, assessment.parentNode);
    grid.append(mainColumn, sideColumn);
    const details = node("details", "runtime-details"), detailsSummary = node("summary", null, "Evidence details"), raw = node("pre", "runtime-json");
    details.append(detailsSummary, raw); root.appendChild(details);
    details.addEventListener("toggle", () => { if (details.open) raw.textContent = JSON.stringify(snapshot.references || [], null, 2).slice(0, 16384); else raw.textContent = ""; });

    function makePlot(title, unit) {
      // Reuse the Board SVG/figure primitives, but keep keyed nodes mounted.
      const box = node("div", "runtime-trace chart"), label = node("div", "runtime-trace-label"), value = node("span", "runtime-trace-value"); label.append(node("span", null, title), value);
      const svg = d.svgEl("svg"); svg.setAttribute("viewBox", "0 0 320 106"); svg.setAttribute("class", "sparkline runtime-plot"); svg.setAttribute("preserveAspectRatio", "xMinYMin meet"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", t(title) + " (" + t(unit) + ")");
      const band = d.svgEl("rect"), path = d.svgEl("path"), excursions = d.svgEl("path"), dot = d.svgEl("circle"), top = d.svgEl("text"), bottom = d.svgEl("text"), left = d.svgEl("text"), right = d.svgEl("text");
      band.setAttribute("class", "runtime-limit-band"); band.setAttribute("x", "46");
      path.setAttribute("class", "runtime-line"); excursions.setAttribute("class", "runtime-excursions"); dot.setAttribute("r", "2.5"); dot.setAttribute("class", "runtime-dot");
      top.setAttribute("x", "0"); top.setAttribute("y", "14"); bottom.setAttribute("x", "0"); bottom.setAttribute("y", "83");
      left.setAttribute("x", "46"); left.setAttribute("y", "101"); right.setAttribute("x", "316"); right.setAttribute("y", "101"); right.setAttribute("text-anchor", "end");
      svg.append(band, excursions, path, dot, top, bottom, left, right);
      box.append(label, svg);
      return { box, draw(points, now, window, limits, currentValue) {
        const width = Math.max(160, svg.clientWidth || 320);
        svg.setAttribute("viewBox", "0 0 " + width + " 106");
        band.setAttribute("width", String(width - 50)); right.setAttribute("x", String(width - 4));
        const g = geometry(points, now, window, limits || {}, width);
        path.setAttribute("d", g.line); excursions.setAttribute("d", g.excursions);
        dot.setAttribute("visibility", g.last ? "visible" : "hidden");
        if (g.last) { dot.setAttribute("cx", g.last.x); dot.setAttribute("cy", g.last.y); }
        const a = limits && limits.min, b = limits && limits.max;
        band.setAttribute("visibility", finite(a) && finite(b) ? "visible" : "hidden");
        if (finite(a) && finite(b)) { band.setAttribute("y", g.y(b)); band.setAttribute("height", Math.max(0, g.y(a) - g.y(b))); }
        top.textContent = number(g.hi) + " " + t(unit); bottom.textContent = number(g.lo);
        left.textContent = "−" + window + " s"; right.textContent = t("now");
        svg.setAttribute("aria-label", t(title) + " (" + t(unit) + ")");
        value.textContent = finite(currentValue) ? number(currentValue, 2) + " " + t(unit) : currentValue == null ? "—" : t(short(currentValue));
      } };
    }
    const availabilityPlot = makePlot("Known fresh sensor samples", "fraction");
    trends.append(node("h3", null, "Sensor sample availability"), availabilityPlot.box);
    function drawSources() {
      const now = snapshot.generated_at;
      for (const entry of sourceNodes.values()) for (const [component, plot] of entry.plots) {
        const value = component === "" ? entry.source.value : (entry.source.value || {})[component];
        plot.draw(history.points(plot.key, now, windowS), now, windowS, entry.source.limits, value);
      }
    }
    function updateFreshness() {
      const age = finite(snapshot.delivered_at) ? Math.max(0, Date.now() / 1000 - snapshot.delivered_at) : null;
      freshness.textContent = (paused ? t("Visualization paused") + " · " : document.hidden ? t("Tab hidden") + " · " : "") + fmt("Delivery age {age} s", {age: number(age)});
      badge.textContent = t("cached") + " · " + t(fidelity);
      text(cost, "Observer: node {fidelity} {node} ms · Board {board} ms · render {render} ms", {fidelity: (snapshot.node_observer || {}).fidelity || "cached", node: number((snapshot.observer || {}).snapshot_ms, 2), board: number((snapshot.board_observer || {}).request_ms, 2), render: number(renderMs, 2)});
    }
    function drawStatistics(force) {
      const now = finite(snapshot.generated_at) ? snapshot.generated_at : 0;
      if (!force && now - lastStatistics < statisticsS * (fidelity === "last" ? 3 : fidelity === "economy" ? 2 : 1) && snapshot.status === "running") return;
      lastStatistics = now;
      const allStats = snapshot.statistics || {}, stats = summarySelect.value === "run" ? allStats : (allStats.windows || {})[summarySelect.value];
      matrix.replaceChildren();
      const evidence = array(allStats.source_phases), phaseNames = [...new Set(evidence.map((r) => r.phase))].slice(0, 24);
      if (phaseNames.length) {
        const cells = new Map(evidence.map((r) => [r.source + "\u0000" + r.phase, r]));
        const view = node("table", "data-table"), head = node("tr"); head.appendChild(node("th", null, "Source × task phase · observed / consumed"));
        for (const phase of phaseNames) head.appendChild(node("th", null, short(phase))); view.appendChild(head);
        for (const source of array(snapshot.sources).slice(0, MAX_SERIES)) {
          const row = node("tr"); row.appendChild(node("th", null, source.source));
          for (const phase of phaseNames) {
            const item = cells.get(source.source + "\u0000" + phase), cell = node("td", null, item ? Number(item.observed || 0) + " / " + Number(item.consumed || 0) : "—");
            if (item) cell.dataset.state = item.consumed ? "consumed" : "observed";
            row.appendChild(cell);
          }
          view.appendChild(row);
        }
        matrix.appendChild(view);
      }
      counts.replaceChildren(node("h3", null, "Attempt outcomes"));
      if (!stats) counts.appendChild(node("p", "empty-inline", "This interval has no measured outcome aggregate."));
      else {
        counts.appendChild(node("p", "runtime-count-note", "n = {count} attempts", {count: Number(stats.sample_count || 0)}));
        const values = stats.counts || {};
        for (const [key, label] of [["completed", "Completed"], ["failed", "Failed"], ["cancelled", "Canceled"], ["unknown", "Unknown"]]) {
          const row = node("div", "runtime-count-row"); row.append(node("span", null, label), node("strong", null, String(values[key] || 0))); counts.appendChild(row);
        }
      }
      phases.replaceChildren(node("h3", null, "Phase durations · s")); timeline.replaceChildren();
      const phaseRows = array(allStats.phases);
      if (!phaseRows.length) phases.appendChild(node("p", "empty-inline", "No measured phase transitions are available."));
      const max = Math.max(1, ...phaseRows.map((p) => finite(p.duration_s) ? p.duration_s : 0));
      for (const phase of phaseRows.slice(-24)) {
        const row = node("div", "bar-row"), track = node("span", "bar-track"), fill = node("span", "bar-fill");
        fill.style.width = (Math.max(0, phase.duration_s || 0) / max * 100) + "%"; track.appendChild(fill);
        row.append(node("span", "bar-label", short(phase.phase)), track, node("span", "bar-value", number(phase.duration_s))); phases.appendChild(row);
        timeline.appendChild(node("span", "runtime-phase-segment", t(short(phase.phase)) + " · " + number(phase.duration_s) + " s"));
      }
      latency.replaceChildren(node("h3", null, "Tool execution duration · ms"));
      const distribution = stats && stats.latency || {};
      latency.appendChild(node("p", "runtime-count-note", "n = " + Number(distribution.sample_count || 0) + " · p50 " + number(distribution.p50_ms) + " · p95 " + number(distribution.p95_ms)));
      if (!distribution.sample_count) latency.appendChild(node("p", "empty-inline", "No measured tool durations. Sensor-to-model and cross-machine latency remain unknown."));
      else {
        const bins = array(distribution.histogram).slice(0, 16);
        const maximum = Math.max(1, ...bins.map((bin) => Number(bin.count) || 0));
        for (const bin of bins) {
          const count = Math.max(0, Number(bin.count) || 0);
          const row = node("div", "bar-row runtime-latency-bin"), track = node("span", "bar-track"), fill = node("span", "bar-fill");
          fill.style.width = (count / maximum * 100) + "%"; track.appendChild(fill);
          row.setAttribute("aria-label", fmt("{label}: {count} samples", {label: short(bin.label), count}));
          row.append(node("span", "bar-label", short(bin.label)), track, node("span", "bar-value", String(count))); latency.appendChild(row);
        }
      }
      if (distribution.basis) latency.appendChild(node("p", "runtime-count-note", short(distribution.basis)));
      availabilityPlot.draw(availability.points("known", now, windowS), now, windowS, { min: 0, max: 1 }, null);
      if (details.open) raw.textContent = JSON.stringify(snapshot.references || [], null, 2).slice(0, 16384);
    }
    function stopMedia() {
      for (const entry of media.values()) entry.stop();
      for (const entry of consumedNodes.values()) {
        entry.image.hidden = true;
        // Completed stills have no lease; retain at most two instead of refetching
        // on every focus change. Only an in-flight request needs cancellation.
        if (entry.state === "loading") { entry.state = "idle"; entry.image.removeAttribute("src"); }
      }
    }
    function renderConsumed(entry) {
      const ref = entry.ref;
      entry.image.alt = fmt("Exact task-context image {frame}", {frame: short(ref.frame_id)});
      const acquired = finite(ref.acquired_at) ? " · " + t("acquired") + " " + new Date(ref.acquired_at * 1000).toLocaleTimeString(d.locale ? d.locale() : undefined) : "";
      entry.caption.textContent = short(ref.frame_id) + acquired + " · " + t(short(ref.image_presentation)) + " · " + t("provider receipt not established");
      if (ref.thumbnail_status !== "retained" || entry.state === "failed") entry.caption.textContent += " · " + t("exact thumbnail unavailable (no substitution)");
    }
    function reconcileConsumed() {
      // Show the newest exact frame per task source, not two historical frames
      // from one camera. Sharing authorizes these bytes, never another capture.
      const latest = new Map();
      for (const ref of array(snapshot.consumed_images).slice(-2)) latest.set(ref.source || ref.image_reference, ref);
      const refs = [...latest.values()], keys = new Set(refs.map((r) => r.image_reference));
      for (const [key, entry] of consumedNodes) if (!keys.has(key)) { entry.image.removeAttribute("src"); entry.box.remove(); consumedNodes.delete(key); }
      for (const ref of refs) {
        if (!consumedNodes.has(ref.image_reference)) {
          const box = node("figure", "runtime-media runtime-consumed-frame"), image = node("img", "runtime-consumed-thumbnail"), caption = node("figcaption", "runtime-reference");
          const title = node("figcaption", "runtime-media-title", "{source} · exact task-shared image", {source: short(ref.source)});
          image.alt = fmt("Exact task-context image {frame}", {frame: short(ref.frame_id)}); box.append(title, image, caption); mediaGrid.appendChild(box);
          const entry = { box, image, caption, ref, state: "idle" };
          image.hidden = true;
          image.addEventListener("load", () => {
            if (entry.state !== "loading") return;
            entry.state = "ready"; image.hidden = paused || document.hidden || disposed;
          });
          image.addEventListener("error", () => {
            if (entry.state !== "loading") return;
            entry.state = "failed"; image.hidden = true;
            renderConsumed(entry);
          });
          consumedNodes.set(ref.image_reference, entry);
        }
        const entry = consumedNodes.get(ref.image_reference);
        entry.ref = ref; renderConsumed(entry);
        if (ref.thumbnail_status !== "retained" || entry.state === "failed") {
          entry.image.hidden = true; continue;
        }
        entry.image.hidden = entry.state !== "ready" || paused || document.hidden;
        if (entry.state === "idle" && !paused && !document.hidden) {
          const url = new URL("/api/media/frame", location.origin), scope = d.scope();
          for (const key of ["session_id", "workspace_root", "runtime_key"]) if (scope[key]) url.searchParams.set(key, scope[key]);
          url.searchParams.set("run_id", snapshot.run_id || ""); url.searchParams.set("token", d.token);
          url.searchParams.set("cache_only", "1"); url.searchParams.set("image_reference", ref.image_reference); url.searchParams.set("frame_id", ref.frame_id);
          entry.state = "loading"; entry.image.src = url.href;
        }
      }
    }
    function reconcileMedia() {
      reconcileConsumed();
      // Exact current-task images own the primary slots. Unauthorized or unsupported
      // preview declarations are a compact status, never blank visualizations.
      const mediaSources = array(snapshot.sources).filter((source) => source.media_status && source.media_status !== "not_media");
      const observable = (source) => !!(source.media && source.media.observe_supported && source.media.status !== "consent_required");
      const rows = mediaSources.filter(observable).slice(0, 2 - consumedNodes.size), keys = new Set(rows.map((s) => s.source));
      for (const [key, entry] of media) if (!keys.has(key)) { entry.stop(); entry.box.remove(); media.delete(key); }
      mediaGrid.dataset.count = String(rows.length + consumedNodes.size);
      mediaEmpty.hidden = rows.length + consumedNodes.size > 0;
      text(mediaEmpty, mediaSources.some((s) => s.media && s.media.status === "consent_required")
        ? "No task-shared image is retained yet; separate camera previews have no existing task consent. Images appear here when the task shares them."
        : "No exact task-shared image or supported task-owned preview cache is available yet.");
      for (const source of rows) {
        if (!media.has(source.source)) {
          const box = node("figure", "runtime-media"), title = node("figcaption", "runtime-media-title", "{source} · latest cached preview", {source: source.source}), canvas = node("canvas", "runtime-media-canvas"), message = node("p", "runtime-media-status"), colorbar = node("div", "runtime-depth-scale");
          canvas.width = 320; canvas.height = 180; canvas.hidden = true; box.append(title, canvas, message, colorbar); mediaGrid.appendChild(box);
          let socket = null, pending = null, decoding = false, metadata = null, pendingMetadata = null, epoch = 0;
          const entry = { box, source, stop() { epoch++; if (socket) { const old = socket; socket = null; old.close(); } pending = null; metadata = null; pendingMetadata = null; }, start() {
            const capability = entry.source.media || {};
            if (!capability.observe_supported || capability.status === "consent_required" || paused || document.hidden || fidelity === "last" || socket) return;
            // Only the daemon-advertised cache-only path may be used automatically.
            // There is no fallback to the active-capture preview path.
            const url = new URL("/api/media/ws", location.origin); url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
            const scope = d.scope();
            for (const key of ["session_id", "workspace_root", "runtime_key", "run_id"]) if (scope[key]) url.searchParams.set(key, scope[key]);
            url.searchParams.set("token", d.token); url.searchParams.set("device", source.device_id); url.searchParams.set("channel", source.channel_id); url.searchParams.set("cache_only", "1");
            url.searchParams.set("max_width", fidelity === "balanced" ? "640" : "320"); url.searchParams.set("fps", fidelity === "balanced" ? "5" : "2");
            socket = new WebSocket(url); const own = socket; own.binaryType = "blob";
            own.onmessage = (event) => {
              if (own !== socket) return;
              if (typeof event.data === "string") {
                let parsed; try { parsed = JSON.parse(event.data); } catch (_) { return; }
                if (parsed.type === "frame.metadata") metadata = parsed;
                if (parsed.type === "error" || parsed.type === "media.status") text(message, short(parsed.error || parsed.code || "Cached media unavailable."));
                return;
              }
              if (!metadata) return; // uncorrelated imagery is not silently relabeled
              pending = event.data; pendingMetadata = metadata; metadata = null;
              if (!decoding) void draw();
            };
            own.onclose = () => { if (socket === own) { socket = null; text(message, "Cache stream closed; telemetry remains available."); } };
          } };
          async function draw() {
            if (decoding || !pending) return;
            const blob = pending, info = pendingMetadata, ownEpoch = epoch; pending = null; pendingMetadata = null; decoding = true;
            let bitmap = null;
            try {
              bitmap = await createImageBitmap(blob);
              if (ownEpoch !== epoch || disposed) return;
              canvas.width = bitmap.width; canvas.height = bitmap.height;
              canvas.getContext("2d").drawImage(bitmap, 0, 0); canvas.hidden = false;
              text(message, "Frame {frame} · acquired {time}", {frame: short(info.frame_id || info.sequence), time: finite(info.observed_at) ? new Date(info.observed_at * 1000).toLocaleTimeString(d.locale ? d.locale() : undefined) : "unknown"});
              text(colorbar, finite(info.depth_min_m) && finite(info.depth_max_m) ? "Depth · {min}—{max} m" : "", {min: number(info.depth_min_m, 2), max: number(info.depth_max_m, 2)});
              colorbar.classList.toggle("measured", !!colorbar.textContent);
              colorbar.classList.toggle("linear-depth", info.color_map === "blue-cyan-yellow-red");
            } catch (_) { text(message, "Cached image could not be decoded."); }
            finally { if (bitmap) bitmap.close(); decoding = false; if (pending && !disposed) void draw(); }
          }
          media.set(source.source, entry);
          text(message, source.media && source.media.status === "consent_required" ? "No existing task consent. Request preview through the existing approval path." : source.media && source.media.observe_supported ? "Waiting for task-owned cached frame…" : "Cache-only imagery unsupported or unavailable. Use the existing explicit preview path to request capture.");
        }
        const entry = media.get(source.source); entry.source = source; entry.start();
      }
    }
    function renderSource(entry) {
      const source = entry.source, capture = source.device_capture || {};
      const acquisition = capture.frame_id ? " · " + fmt("device RGB-D capture {frame} ({age} s since receipt; channel preview not certified)", {frame: short(capture.frame_id), age: number(source.device_capture_age_s)}) : "";
      const values = [source.source + " / " + t(short(source.machine)), t(source.phase || snapshot.phase || "unknown"), t(short(source.availability)) + " · " + t(short(source.state)) + " · " + t(short(source.attribution)) + acquisition, number(source.acquired_hz), number(source.consumed_hz), number(source.age_s)];
      entry.cells.forEach((cell, i) => { cell.textContent = values[i]; }); entry.cells[2].dataset.state = source.state;
    }
    function renderLabels() {
      const next = snapshot, skill = next.skill || {}, progress = skill.progress || {};
      notice.textContent = next.ok ? (next.notice ? t(next.notice) : next.sources_omitted ? fmt("{count} additional channels exceed the visible limit; retained task channels are in the Source selector.", {count: next.sources_omitted}) : "") : t(next.error || next.code || "Runtime unavailable; task execution is unaffected."); notice.hidden = !notice.textContent;
      identity.textContent = fmt("Session {session} / run {run} · {status} · phase {phase} · elapsed {elapsed} s", {session: short(next.session_id), run: short(next.run_id), status: short(next.status), phase: short(next.phase), elapsed: number(next.elapsed_s)});
      task.textContent = skill.skill_id ? short(skill.workcell) + " · " + short(skill.skill_id) + " · " + t(short(skill.status))
        + (finite(progress.completed) && finite(progress.total) ? " · " + fmt("{completed} / {total} steps completed · {op}", {completed: number(progress.completed, 0), total: number(progress.total, 0), op: short(progress.op)}) : "")
        + (finite(skill.elapsed_s) ? " · " + fmt("node elapsed {elapsed} s", {elapsed: number(skill.elapsed_s)}) : "") : t("Waiting for task-dependent observations…");
      text(utilization.parentNode.querySelector(".runtime-utilization-summary"), "{count} sources · {phaseCount} phases", {count: array(next.sources).length, phaseCount: array((next.statistics || {}).phases).length});
    }
    function localize() {
      for (const e of root.querySelectorAll("[data-i18n]")) e.textContent = fmt(e.dataset.i18n, e.dataset.i18nVars ? JSON.parse(e.dataset.i18nVars) : undefined);
      renderLabels(); drawRealtime(); realtime.setAttribute("aria-label", t("Realtime session"));
      sourceNodes.forEach(renderSource); consumedNodes.forEach(renderConsumed);
      drawSources(); drawStatistics(true); updateFreshness();
    }
    function update(next) {
      if (disposed || paused) return;
      const started = performance.now(), scope = d.scope();
      if (next.ok && next.session_id !== scope.session_id) return;
      if (next.ok && scope.run_id && next.run_id !== scope.run_id) return;
      const phaseChanged = next.phase !== snapshot.phase || (next.statistics || {}).revision !== (snapshot.statistics || {}).revision;
      snapshot = next;
      const requestedFidelity = degraded(quality, localFidelity, (next.board_observer || {}).fidelity, (next.node_observer || {}).fidelity);
      if (requestedFidelity !== fidelity) { fidelity = requestedFidelity; stopMedia(); }
      renderLabels(); drawRealtime();
      if (!next.ok) { stopMedia(); updateFreshness(); return; }
      if (generation !== next.generation) {
        generation = next.generation; history.clear(); availability.clear(); lastStatistics = 0; lastCharts = 0; stopMedia();
        for (const entry of consumedNodes.values()) entry.image.removeAttribute("src");
        sourceOptions.clear();
        for (const entry of consumedNodes.values()) entry.box.remove(); consumedNodes.clear();
        for (const entry of media.values()) entry.box.remove(); media.clear();
        for (const entry of sourceNodes.values()) for (const plot of entry.plots.values()) plot.box.remove();
        sourceNodes.clear(); tableBody.replaceChildren();
      }
      const previousSourceKeys = [...sourceNodes.keys()].join("|");
      const rows = array(next.sources).slice(0, MAX_SERIES), keys = new Set(rows.map((s) => s.source));
      for (const [key, entry] of sourceNodes) if (!keys.has(key)) {
        entry.row.remove(); for (const plot of entry.plots.values()) plot.box.remove(); sourceNodes.delete(key);
      }
      history.retain(new Set([...sourceNodes.values()].flatMap((e) => [...e.plots.values()].map((p) => p.key))));
      const selected = sourceSelect.value;
      // Filtered snapshots must not erase the other known source choices.
      // All-source snapshots replace the catalog; a generation reset clears it.
      if (!selected) sourceOptions.clear();
      for (const source of array(next.source_catalog).concat(rows.map(s => s.source))) if (sourceOptions.size < 64) sourceOptions.add(source);
      const optionKeys = [...sourceOptions].join("|");
      if (optionKeys !== sourceSelect.dataset.keys) {
        sourceSelect.replaceChildren(); const all = node("option", null, "All selected sources"); all.value = ""; sourceSelect.appendChild(all);
        for (const source of sourceOptions) { const option = node("option", null, source); option.value = source; sourceSelect.appendChild(option); }
        sourceSelect.dataset.keys = optionKeys; sourceSelect.value = selected;
      }
      for (const source of rows) {
        if (!sourceNodes.has(source.source)) {
          // Reserve one visible series for sensor availability; media never gets
          // an empty scalar chart. Total visible series remains at most twelve.
          const isMedia = !!(source.media_status && source.media_status !== "not_media");
          const row = node("tr"), cells = [];
          for (let i = 0; i < 6; i++) { const cell = node("td"); cells.push(cell); row.appendChild(cell); }
          tableBody.appendChild(row);
          const family = source.panel || (/(robot|arm|gripper)/i.test(source.device_class || "") || /(joint|angle|position|gripper|mode)/i.test(source.quantity || "") ? "robot" : /(^|_)(cpu|memory|rss|network|throughput|fps|lag)(_|$)/i.test(source.quantity || "") ? "host" : "other");
          sourceNodes.set(source.source, { plots: new Map(), row, cells, source, family, isMedia });
        }
        const entry = sourceNodes.get(source.source); entry.source = source;
        const components = source.value && typeof source.value === "object" ? Object.keys(source.value).slice(0, MAX_SERIES)
          : source.value == null && entry.plots.size ? [...entry.plots.keys()] : [""];
        for (const [component, plot] of entry.plots) if (!components.includes(component)) { plot.box.remove(); entry.plots.delete(component); }
        history.retain(new Set([...sourceNodes.values()].flatMap((e) => [...e.plots.values()].map((p) => p.key))));
        for (const component of components) {
          const plotted = [...sourceNodes.values()].reduce((sum, e) => sum + e.plots.size, 0);
          if (!entry.isMedia && !entry.plots.has(component) && plotted < MAX_SERIES - 1) {
            const key = source.source + (component === "" ? "" : "[" + component + "]");
            const plot = makePlot(key, source.unit || "value"); plot.key = key;
            entry.plots.set(component, plot);
            (entry.family === "robot" ? robotTraces : entry.family === "host" ? hostTraces : other).appendChild(plot.box);
          }
          const plot = entry.plots.get(component);
          if (!plot) continue;
          // Cached bucket extrema preserve excursions between delivery ticks.
          // Their aligned axis is explicitly local reception, not remote acquisition.
          for (const point of array(source.cached_points).slice(-2)) {
            const value = (point.values || {})[component];
            if (value) history.append(plot.key, point.x, value.y, value);
          }
          const value = component === "" ? source.value : (source.value || {})[component];
          const readable = source.age_s != null && value != null && source.availability !== "stale" && source.availability !== "unavailable";
          const at = readable && source.chart_timebase === "local_reception" && finite(source.age_s) ? next.generated_at - source.age_s : next.generated_at;
          history.append(plot.key, at, readable ? value : null);
        }
        renderSource(entry);
      }
      for (const [key, entry] of sourceNodes) if (!keys.has(key)) {
        entry.row.remove(); for (const plot of entry.plots.values()) plot.box.remove(); sourceNodes.delete(key);
      }
      history.retain(new Set([...sourceNodes.values()].flatMap((e) => [...e.plots.values()].map((p) => p.key))));
      const known = rows.filter((s) => s.media_status === "not_media" && ["available", "stale", "unavailable"].includes(s.availability));
      const fresh = known.filter((s) => s.availability === "available").length;
      availability.append("known", next.generated_at, known.length ? fresh / known.length : null);
      robotEmpty.hidden = [...sourceNodes.values()].some((e) => e.family === "robot"); hostEmpty.hidden = [...sourceNodes.values()].some((e) => e.family === "host");
      const changed = phaseChanged || next.status !== "running" || [...keys].join("|") !== previousSourceKeys;
      const chartCadence = fidelity === "last" ? 2 : fidelity === "economy" ? 1 : .5;
      if (changed || next.generated_at - lastCharts >= chartCadence) { drawSources(); lastCharts = next.generated_at; }
      drawStatistics(changed); reconcileMedia();
      renderMs = performance.now() - started;
      slow = renderMs > renderBudgetMs ? slow + 1 : 0; headroom = renderMs < renderBudgetMs / 4 ? headroom + 1 : 0;
      if (slow >= 4 && localFidelity !== "last") { localFidelity = localFidelity === "balanced" ? "economy" : "last"; slow = 0; headroom = 0; }
      if (headroom >= 60 && localFidelity !== quality) {
        localFidelity = profiles[Math.max(profiles.indexOf(quality), profiles.indexOf(localFidelity) - 1)]; headroom = 0;
      }
      const effective = degraded(quality, localFidelity, (next.board_observer || {}).fidelity, (next.node_observer || {}).fidelity);
      if (effective !== fidelity) { fidelity = effective; stopMedia(); }
      updateFreshness();
    }
    const timer = setInterval(updateFreshness, 1000);
    controller = { update, localize, visibility() { if (document.hidden) stopMedia(); else if (!paused) reconcileMedia(); updateFreshness(); }, dispose() { disposed = true; clearInterval(timer); stopMedia(); history.clear(); availability.clear(); sourceNodes.clear(); media.clear();
      for (const entry of consumedNodes.values()) entry.image.removeAttribute("src");
      consumedNodes.clear(); sourceOptions.clear(); voiceRows.clear(); } };
    update(props.data || {});
    return root;
  }
  function dispose() { if (controller) controller.dispose(); controller = null; }
  global.LeapRuntime = Object.freeze({ mount, localize() { if (controller) controller.localize(); }, update(snapshot) { if (controller) controller.update(snapshot); }, visibility() { if (controller) controller.visibility(); }, dispose, History, geometry });
})(globalThis);
