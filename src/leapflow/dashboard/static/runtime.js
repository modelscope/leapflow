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
    const node = (tag, cls, text) => {
      const e = d.el(tag, cls);
      if (text !== undefined) e.textContent = String(text);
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
      const wrap = node("label", "runtime-control", label), input = node("select");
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
      paused = !paused; pause.textContent = paused ? "Resume visualization" : "Pause visualization";
      if (paused) stopMedia();
      d.pause(paused); if (!paused) reconcileMedia(); updateFreshness();
    }); controls.appendChild(pause);
    controls.appendChild(node("span", "runtime-hint", "Display controls never pause the task.")); root.appendChild(controls);
    const notice = node("div", "runtime-notice"); notice.setAttribute("role", "status"); root.appendChild(notice);
    const grid = node("div", "runtime-grid"); root.appendChild(grid);
    function panel(code, title, caption) {
      const section = node("section", "runtime-panel");
      section.dataset.figure = code;
      const h = node("h2", "runtime-panel-title", code + " · " + title);
      const body = node("div", "runtime-panel-body");
      section.append(h, body, node("p", "figcaption", "Fig. " + code + ". " + caption)); grid.appendChild(section);
      return body;
    }
    const visual = panel("A", "Visual observation", "Latest cached previews are not evidence of what the model saw. No capture is started here.");
    const mediaGrid = node("div", "runtime-media-grid"); visual.appendChild(mediaGrid);
    const mediaEmpty = node("p", "empty-inline", "No task-owned RGB/depth cache is available."); visual.appendChild(mediaEmpty);
    const consumed = node("div", "runtime-consumed"); visual.appendChild(consumed);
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
    const summaryLabel = node("label", "runtime-control", "Summary"), summarySelect = node("select");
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
      const box = node("div", "runtime-trace chart"), label = node("div", "runtime-trace-label", title), value = node("span", "runtime-trace-value"); label.appendChild(value);
      const svg = d.svgEl("svg"); svg.setAttribute("viewBox", "0 0 320 106"); svg.setAttribute("class", "sparkline runtime-plot"); svg.setAttribute("preserveAspectRatio", "xMinYMin meet"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", title + " (" + unit + ")");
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
        top.textContent = number(g.hi) + " " + unit; bottom.textContent = number(g.lo);
        left.textContent = "−" + window + " s"; right.textContent = "now";
        value.textContent = finite(currentValue) ? number(currentValue, 2) + " " + unit : currentValue == null ? "—" : short(currentValue);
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
      freshness.textContent = (paused ? "Visualization paused · " : document.hidden ? "Tab hidden · " : "") + "Delivery age " + number(age) + " s";
      badge.textContent = "cached · " + fidelity;
      cost.textContent = "Observer: node " + ((snapshot.node_observer || {}).fidelity || "cached") + " " + number((snapshot.observer || {}).snapshot_ms, 2) + " ms · Board " + number((snapshot.board_observer || {}).request_ms, 2) + " ms · render " + number(renderMs, 2) + " ms";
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
        counts.appendChild(node("p", "runtime-count-note", "n = " + Number(stats.sample_count || 0) + " attempts"));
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
        timeline.appendChild(node("span", "runtime-phase-segment", short(phase.phase) + " · " + number(phase.duration_s) + " s"));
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
          row.setAttribute("aria-label", short(bin.label) + ": " + count + " samples");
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
    function reconcileConsumed() {
      const refs = array(snapshot.consumed_images).slice(-2), keys = new Set(refs.map((r) => r.image_reference));
      for (const [key, entry] of consumedNodes) if (!keys.has(key)) { entry.image.removeAttribute("src"); entry.box.remove(); consumedNodes.delete(key); }
      if (!consumed.firstChild) consumed.appendChild(node("h3", null, "Last task-consumed frame / reference"));
      let empty = consumed.querySelector(".empty-inline");
      if (!refs.length && !empty) { empty = node("p", "empty-inline", "No exact presented frame reference is available. A newer preview is never substituted."); consumed.appendChild(empty); }
      if (refs.length && empty) empty.remove();
      for (const ref of refs) {
        if (!consumedNodes.has(ref.image_reference)) {
          const box = node("figure", "runtime-consumed-frame"), image = node("img", "runtime-consumed-thumbnail"), caption = node("figcaption", "runtime-reference");
          image.alt = "Exact task-context image " + short(ref.frame_id); box.append(image, caption); consumed.appendChild(box);
          const entry = { box, image, caption, state: "idle" };
          image.hidden = true;
          image.addEventListener("load", () => {
            if (entry.state !== "loading") return;
            entry.state = "ready"; image.hidden = paused || document.hidden || disposed;
          });
          image.addEventListener("error", () => {
            if (entry.state !== "loading") return;
            entry.state = "failed"; image.hidden = true;
            caption.textContent += " · exact thumbnail unavailable (no substitution)";
          });
          consumedNodes.set(ref.image_reference, entry);
        }
        const entry = consumedNodes.get(ref.image_reference);
        entry.caption.textContent = short(ref.source) + " · " + short(ref.frame_id) + " · " + short(ref.image_presentation) + " · provider receipt not established";
        if (ref.thumbnail_status !== "retained" || entry.state === "failed") {
          entry.image.hidden = true; entry.caption.textContent += " · exact thumbnail unavailable (no substitution)"; continue;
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
      // Another session's denied camera must not occupy both preview slots ahead
      // of this task's authorized cache. The daemon still owns every consent check.
      const mediaSources = array(snapshot.sources).filter((source) => source.media_status && source.media_status !== "not_media");
      const observable = (source) => !!(source.media && source.media.observe_supported && source.media.status !== "consent_required");
      const rows = mediaSources.filter(observable).concat(mediaSources.filter((source) => !observable(source))).slice(0, 2), keys = new Set(rows.map((s) => s.source));
      for (const [key, entry] of media) if (!keys.has(key)) { entry.stop(); entry.box.remove(); media.delete(key); }
      mediaEmpty.hidden = rows.length > 0;
      for (const source of rows) {
        if (!media.has(source.source)) {
          const box = node("figure", "runtime-media"), title = node("figcaption", "runtime-media-title", source.source + " · latest cached preview"), canvas = node("canvas", "runtime-media-canvas"), message = node("p", "runtime-media-status"), colorbar = node("div", "runtime-depth-scale");
          canvas.width = 320; canvas.height = 180; box.append(title, canvas, message, colorbar); mediaGrid.appendChild(box);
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
                if (parsed.type === "error" || parsed.type === "media.status") message.textContent = short(parsed.error || parsed.code || "Cached media unavailable.");
                return;
              }
              if (!metadata) return; // uncorrelated imagery is not silently relabeled
              pending = event.data; pendingMetadata = metadata; metadata = null;
              if (!decoding) void draw();
            };
            own.onclose = () => { if (socket === own) { socket = null; message.textContent = "Cache stream closed; telemetry remains available."; } };
          } };
          async function draw() {
            if (decoding || !pending) return;
            const blob = pending, info = pendingMetadata, ownEpoch = epoch; pending = null; pendingMetadata = null; decoding = true;
            let bitmap = null;
            try {
              bitmap = await createImageBitmap(blob);
              if (ownEpoch !== epoch || disposed) return;
              canvas.width = bitmap.width; canvas.height = bitmap.height;
              canvas.getContext("2d").drawImage(bitmap, 0, 0);
              message.textContent = "Frame " + short(info.frame_id || info.sequence) + " · acquired " + (finite(info.observed_at) ? new Date(info.observed_at * 1000).toLocaleTimeString() : "unknown");
              colorbar.textContent = finite(info.depth_min_m) && finite(info.depth_max_m) ? "Depth · " + number(info.depth_min_m, 2) + "—" + number(info.depth_max_m, 2) + " m" : "";
              colorbar.classList.toggle("measured", !!colorbar.textContent);
              colorbar.classList.toggle("linear-depth", info.color_map === "blue-cyan-yellow-red");
            } catch (_) { message.textContent = "Cached image could not be decoded."; }
            finally { if (bitmap) bitmap.close(); decoding = false; if (pending && !disposed) void draw(); }
          }
          media.set(source.source, entry);
          message.textContent = source.media && source.media.status === "consent_required" ? "No existing task consent. Request preview through the existing approval path." : source.media && source.media.observe_supported ? "Waiting for task-owned cached frame…" : "Cache-only imagery unsupported or unavailable. Use the existing explicit preview path to request capture.";
        }
        const entry = media.get(source.source); entry.source = source; entry.start();
      }
      reconcileConsumed();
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
      notice.textContent = next.ok ? (next.notice ? short(next.notice) : "") : short(next.error || next.code || "Runtime unavailable; task execution is unaffected."); notice.hidden = !notice.textContent;
      if (!next.ok) { stopMedia(); updateFreshness(); return; }
      if (generation !== next.generation) {
        generation = next.generation; history.clear(); availability.clear(); lastStatistics = 0; lastCharts = 0; stopMedia();
        for (const entry of consumedNodes.values()) entry.image.removeAttribute("src");
        sourceOptions.clear(); consumedNodes.clear(); consumed.replaceChildren();
        for (const entry of media.values()) entry.box.remove(); media.clear();
        for (const entry of sourceNodes.values()) for (const plot of entry.plots.values()) plot.box.remove();
        sourceNodes.clear(); tableBody.replaceChildren();
      }
      identity.textContent = "Session " + short(next.session_id) + " / run " + short(next.run_id) + " · " + short(next.phase || next.status) + " · elapsed " + number(next.elapsed_s) + " s";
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
      for (const source of rows) if (sourceOptions.size < MAX_SERIES) sourceOptions.add(source.source);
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
          const family = source.panel || (/(joint|angle|position|gripper|mode)/i.test(source.quantity || "") ? "robot" : /(^|_)(cpu|memory|rss|network|throughput|fps|lag)(_|$)/i.test(source.quantity || "") ? "host" : "other");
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
        const values = [source.source + " / " + short(source.machine), source.phase || next.phase || "unknown", source.state + " · " + source.attribution, number(source.acquired_hz), number(source.consumed_hz), number(source.age_s)];
        entry.cells.forEach((cell, i) => { cell.textContent = values[i]; }); entry.cells[2].dataset.state = source.state;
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
    controller = { update, visibility() { if (document.hidden) stopMedia(); else if (!paused) reconcileMedia(); updateFreshness(); }, dispose() { disposed = true; clearInterval(timer); stopMedia(); history.clear(); availability.clear(); sourceNodes.clear(); media.clear();
      for (const entry of consumedNodes.values()) entry.image.removeAttribute("src");
      consumedNodes.clear(); sourceOptions.clear(); } };
    update(props.data || {});
    return root;
  }
  function dispose() { if (controller) controller.dispose(); controller = null; }
  global.LeapRuntime = Object.freeze({ mount, update(snapshot) { if (controller) controller.update(snapshot); }, visibility() { if (controller) controller.visibility(); }, dispose, History, geometry });
})(globalThis);
