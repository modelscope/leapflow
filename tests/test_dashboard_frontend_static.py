# Copyright (c) Alibaba, Inc. and its affiliates.
"""Static regressions for the frontend defects measured on a live board.

There is no JS test runner in this repository, so these guard the shipped source
directly — the same approach ``test_dashboard_i18n_static.py`` takes. Each test names
the symptom a reader saw, because that is what must never come back.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_STATIC = Path(__file__).parents[1] / "src" / "leapflow" / "dashboard" / "static"
_APP_JS = _STATIC / "app.js"
_STYLES = _STATIC / "styles.css"
_INDEX = _STATIC / "index.html"


def _app() -> str:
    return _APP_JS.read_text(encoding="utf-8")


def test_board_icon_needs_no_failing_implicit_network_request() -> None:
    """Fresh isolated browsers must not request the absent /favicon.ico."""
    from html.parser import HTMLParser

    class Icons(HTMLParser):
        def __init__(self):
            super().__init__()
            self.hrefs = []
        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if tag == "link" and values.get("rel") == "icon":
                self.hrefs.append(values.get("href", ""))

    icons = Icons()
    icons.feed(_INDEX.read_text(encoding="utf-8"))
    assert len(icons.hrefs) == 1 and icons.hrefs[0].startswith("data:image/svg+xml,")


# ════════════════════════════════════════════════════════════════
# Markdown: nine notices rendered as raw markup
# ════════════════════════════════════════════════════════════════


def test_markdown_node_is_parsed_not_printed_verbatim() -> None:
    """The defect: the component named Markdown did not parse Markdown.

    It escaped its text and inserted it as-is, so every explanatory aside on the
    evolution board showed a literal ``>`` and literal ``**`` — nine of eleven
    Markdown notices in the shipped templates, all of them on the one board whose
    job is explaining how the framework evolves.
    """
    src = _app()
    assert "Markdown: (n) => renderMarkdown(" in src
    assert 'Markdown: (n) => el("div", "md prose", esc(' not in src, (
        "the renderer must not go back to printing escaped text verbatim"
    )


def test_markdown_escapes_before_it_transforms() -> None:
    """Order is the whole security argument: escape, then add only known tags.

    ``esc`` must be applied to the text before any transform runs, so prose can never
    introduce an element and the only tags in the output are the ones added here.
    """
    src = _app()
    assert "mdInline(esc(" in src, "transforms must run on already-escaped text"
    assert "esc(mdInline(" not in src, (
        "escaping after transforming would neutralise the tags this renderer adds"
    )


def test_markdown_recognises_exactly_the_three_authored_constructs() -> None:
    """Blockquote, bold, inline code — and no general parser was pulled in.

    The SDUI contract is a closed component catalog; widening the trusted surface to
    a Markdown library to gain three constructs would be a bad trade.
    """
    src = _app()
    assert '<blockquote' in src or 'el("blockquote"' in src
    assert "<strong>$1</strong>" in src
    assert "<code>" in src
    for library in ("marked", "showdown", "markdown-it", "remark"):
        assert library not in src, f"no third-party markdown parser ({library})"


def test_parsed_prose_releases_pre_wrap() -> None:
    """The blocks the renderer emits must not inherit whitespace preservation.

    ``.md`` sets ``pre-wrap`` for raw text elsewhere; leaving it on would reintroduce
    the folded-scalar indentation the YAML carried as visible leading gaps.
    """
    css = _STYLES.read_text(encoding="utf-8")
    assert ".md.prose { white-space: normal; }" in css
    assert ".md.prose code" in css, "inline code needs a monospace treatment"


# ════════════════════════════════════════════════════════════════
# Live lens: five of six metrics froze while looking current
# ════════════════════════════════════════════════════════════════


def test_live_metrics_declare_their_provenance() -> None:
    """The defect: snapshot-derived figures sat on load-time values silently.

    A presentation event carries one fact, never a recount, so those metrics cannot
    move between producer cycles. They are now labelled rather than redrawn as though
    they had, which is the distinction the producer's own fingerprint docstring
    warns about.
    """
    src = _app()
    assert "function evolutionLiveStat(label, value, provenance)" in src
    assert '"stat prov-" + provenance' in src
    assert '"Live since snapshot"' in src, (
        "the count of uncounted increments is the figure that makes the strip honest"
    )
    for label, provenance in (
        ("Event count", "live"),
        ("Live since snapshot", "live"),
        ("Episodes", "snapshot"),
        ("Mutation", "snapshot"),
        ("Regressions", "snapshot"),
        ("Unadmitted intents", "snapshot"),
    ):
        assert re.search(
            rf'\["{re.escape(label)}",[^\]]*"{provenance}"\]', src
        ), f"{label!r} must be declared as {provenance}-derived"


def test_live_lens_counts_increments_against_the_snapshot_instant() -> None:
    """Only events strictly newer than the snapshot are uncounted by it."""
    src = _app()
    assert "const baselineAt = Number(snapshot.observed_at || 0);" in src
    assert "Number(event.ts || 0) > baselineAt" in src


def test_drift_is_stated_only_when_the_two_provenances_diverge() -> None:
    """A permanent caveat is noise; a count that appears when true is a fact."""
    src = _app()
    assert "if (since > 0)" in src
    assert "Snapshot metrics refresh on the next monitor cycle." in src


def test_empty_lanes_say_what_would_appear_and_why_nothing_has() -> None:
    """"No live events" alone left quiet indistinguishable from broken."""
    src = _app()
    assert '"lane-hint"' in src
    for hint in (
        "Environment events appear when a probe records a change in the surroundings.",
        "Decision events appear when a recorded observation drives a capability choice.",
        "Governance events appear when trust, quarantine or reclamation moves.",
    ):
        assert hint in src, f"missing lane guidance: {hint!r}"


def test_lanes_are_equal_height_rather_than_a_fixed_short_box() -> None:
    """Three lanes with different fill read as a ragged row when height is fixed."""
    css = _STYLES.read_text(encoding="utf-8")
    assert "align-items: stretch" in css
    assert "min-height: 148px" not in css, "the fixed lane height is what made it ragged"
    assert ".evolution-live-lane .lane-hint" in css


# ════════════════════════════════════════════════════════════════
# Sparkline: a one-point series reported "No entries."
# ════════════════════════════════════════════════════════════════


def test_a_single_sample_series_is_drawn_not_discarded() -> None:
    """The defect: ``length >= 2`` filtered out the only reading a new board has.

    The chart then printed "No entries.", telling the reader there was no data when
    there was exactly one observation.
    """
    src = _app()
    assert "g.points.length >= 1" in src
    assert "g.points.length >= 2" not in src, (
        "a one-point series must not be filtered back out"
    )
    assert "g.points.length === 1" in src, "a lone sample needs its own marker branch"
    assert 'svgEl("circle")' in src


# ════════════════════════════════════════════════════════════════
# Provenance bar: page-level freshness on every lens
# ════════════════════════════════════════════════════════════════


def test_the_provenance_bar_renders_on_every_view_fetch() -> None:
    """Freshness is page chrome, not a panel a template author must remember."""
    src = _app()
    assert "renderProvenance(payload.meta || {})" in src
    assert "function renderProvenance(meta)" in src


def test_the_bar_offers_a_refresh_so_the_loop_closes() -> None:
    """Several boards prescribe a fix; without this the reader cannot confirm it landed."""
    src = _app()
    assert '"Refresh now"' in src
    assert 'name: "watch.refresh"' in src


def test_an_unobserved_board_is_not_aged_from_the_clock() -> None:
    """Saying "0s ago" where nothing was observed invents the fact the bar exists for."""
    src = _app()
    assert 't("Not yet observed")' in src


def test_static_assets_are_cache_busted_together() -> None:
    """A stale cached app.js against a new stylesheet is its own class of bug report."""
    html = _INDEX.read_text(encoding="utf-8")
    versions = re.findall(r"/static/(?:app\.js|styles\.css)\?v=([\w-]+)", html)
    assert len(versions) == 2, "both assets must carry a cache-busting version"
    assert versions[0] == versions[1], "asset versions must be bumped together"
    assert versions[0] != "status-i18n-20260808", (
        "the version predates the markdown and provenance changes"
    )


# ════════════════════════════════════════════════════════════════
# Bar charts: long labels overlapped their tracks in narrow cells
# ════════════════════════════════════════════════════════════════


def test_bar_chart_labels_wrap_without_consuming_the_track() -> None:
    """Long translated labels must never be allowed to overlap a value or bar.

    ``max-content`` paired with ``white-space: nowrap`` made the maturity label
    ``new_unproven`` paint over its track. The base grid reserves a bounded label
    column, and a narrow chart promotes the track to a dedicated second row.
    """
    css = _STYLES.read_text(encoding="utf-8")
    assert ".chart { min-height: 120px; min-width: 0; container-type: inline-size; }" in css
    assert "grid-template-columns: fit-content(13rem) minmax(4rem, 1fr) max-content;" in css
    assert "column-gap: 0.65rem;" in css
    assert ".bar-label { min-width: 0; white-space: normal; overflow-wrap: anywhere; }" in css
    assert ".bar-track { min-width: 0; width: 100%;" in css
    assert "@container (max-width: 18rem)" in css
    assert '"label value"\n      "track track"' in css


def test_bar_chart_labels_preserve_full_text_for_accessibility() -> None:
    """Wrapping is visible; the title retains the complete translated label."""
    src = _app()
    assert 'const label = el("span", "bar-label", esc(tx(row.label)));' in src
    assert "label.title = tx(row.label);" in src


# ════════════════════════════════════════════════════════════════
# Preview: a refused camera fell back to "Not streaming." silently
# ════════════════════════════════════════════════════════════════


def test_a_failed_preview_start_keeps_its_reason_on_screen() -> None:
    """The defect, on a Jetson whose ROS driver owns /dev/video*: the daemon answered
    ``device_busy`` naming the holder, the socket handler wrote it into the status, and
    the start path immediately called ``stop()`` -- which reset it to "Not streaming."
    """
    src = _app()
    assert "if (!ready.value) { failed(); return; }" in src
    assert 'if (first.value === "stop") { failed(); return; }' in src
    assert "if (!ready.value) { stop(); return; }" not in src
    failed = src[src.index("function failed() {"):]
    assert failed.index("stop(true);") < failed.index("}"), "failed() must preserve the status"


# ════════════════════════════════════════════════════════════════
# Preview: a re-render tore down the stream it was reporting on
# ════════════════════════════════════════════════════════════════


def test_a_rerender_keeps_a_running_preview_alive() -> None:
    """Every ``monitor.finding`` toasted and refetched the view, and ``render`` released
    every preview on the way -- so a hardware notice closed the very camera it reported
    on, in the same millisecond. That read as a rate limit ending the stream; it was the
    notification. A live panel is carried into the new tree instead.
    """
    src = _app()
    body = src[src.index("function render(spec) {"):src.index("function toast(finding) {")]
    assert "disposePreviews(true)" in body, "render() must not release a live preview"
    assert "disposePreviews();" not in body
    assert "carried.set(entry.key, entry)" in body
    # A panel the new spec no longer asks for is still stopped, so a dropped lens cannot
    # leave a socket and a device lease attached to a detached card.
    assert "if (entry.reused) return;" in body
    assert "_carryPreviews.get(previewKey)" in src
    assert "isLive: () => running || starting" in src


def test_preview_lifecycle_executes_across_notification_rerenders() -> None:
    """Execute the shipped lifecycle, not just assert that keep-alive text exists.

    DOM rendering is the boundary stub; the real registry, disposal and render
    functions decide whether to close the stream and release its viewer.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend lifecycle execution probe")
    src = _app()
    dispose = src[src.index("function disposePreviews("):src.index("function renderViewError(")]
    render = src[src.index("function render(spec) {"):src.index("function toast(finding) {")]
    script = """
const assert = require('node:assert/strict');
const _previews = new Set();
let _carryPreviews = null, _evolutionLiveControllers = [], figSeq = 0, tblSeq = 0;
let _runtimePaused = false;
const window = {LeapRuntime: {dispose() {}}};
const rootEl = {innerHTML: '', appendChild() {}};
const document = {title: ''};
const el = () => ({}), esc = x => x, t = x => x;
function renderNode(node) {
  if (node.fail) throw new Error('render failed');
  const entry = _carryPreviews.get(node.key);
  if (entry) { entry.reused = true; return entry.dom; }
  return {};
}
""" + dispose + render + """
function preview(key, live) {
  const entry = {key, dom: {}, stops: 0, isLive: () => live,
                 stop() { this.stops += 1; }};
  _previews.add(entry);
  return entry;
}
const color = preview('color', true);
const depth = preview('depth', true);
const idle = preview('idle', false);
const same = {root: [{key: 'color'}, {key: 'depth'}]};
// Findings, watch transitions, reconnect and resync all call the same renderer.
for (let event = 0; event < 4; event += 1) render(same);
assert.equal(color.stops, 0);
assert.equal(depth.stops, 0);
assert.equal(idle.stops, 1);
assert.equal(_previews.size, 2);
render({root: [{key: 'color'}]});
assert.equal(color.stops, 0);
assert.equal(depth.stops, 1);
render({root: []});
render({root: []});
assert.equal(color.stops, 1);
assert.equal(_previews.size, 0);
const orphan = preview('orphan', true);
assert.throws(() => render({root: [{fail: true}]}), /render failed/);
assert.equal(orphan.stops, 1);
assert.equal(_carryPreviews, null);
assert.equal(_previews.size, 0);
"""
    result = subprocess.run(
        [node, "-"], input=script, text=True, capture_output=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_incremental_renderer_and_bounds_execute() -> None:
    """Run the shipped module: keyed nodes, gaps, scope and observer lifecycle."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for Runtime execution")
    source = (_STATIC / "runtime.js").read_text(encoding="utf-8")
    app = _app()
    translations = app[app.index("const I18N ="):app.index("function applyLocale()")]
    script = r"""
const supportedLocales = ['en', 'zh', 'fr', 'es', 'ar', 'ru'];
let locale = 'en';
""" + translations + r"""
const assert = require('node:assert/strict');
const timers = new Set();
global.setInterval = fn => { timers.add(fn); return fn; };
global.clearInterval = fn => timers.delete(fn);
global.document = {hidden: false};
global.location = {origin:'http://127.0.0.1:8765', protocol:'http:'};
let sockets = 0, clock = 0, renderCost = 0;
const socketURLs = [];
global.performance = {now() { clock += renderCost; return clock; }};
global.WebSocket = class { constructor(url) { sockets++; socketURLs.push(url); } close() {} };
class Element {
  constructor(tag, cls) {
    this.tag = tag; this.cls = cls || ''; this.children = []; this.style = {};
    this.dataset = {}; this.events = {}; this.attributes = {}; this.textContent = '';
    this.classList = {toggle() {}};
  }
  append(...children) { children.forEach(c => this.appendChild(c)); }
  appendChild(c) { if (c.parent) c.remove(); c.parent = this; this.children.push(c); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(c => c !== this); this.parent = null; }
  replaceChildren(...c) { this.children.forEach(c => { c.parent = null; }); this.children = []; this.append(...c); }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  removeAttribute(k) { delete this.attributes[k]; if (k === 'src') delete this.src; }
  get firstChild() { return this.children[0]; }
  get parentNode() { return this.parent; }
  querySelector(selector) { return walk(this).slice(1).find(e => e.cls.split(' ').includes(selector.slice(1))) || null; }
  querySelectorAll() { return walk(this).slice(1).filter(e => e.dataset.i18n !== undefined); }
  addEventListener(k, v) { this.events[k] = v; }
}
function walk(n) { return [n, ...n.children.flatMap(walk)]; }
""" + source + r"""
const {History, geometry} = LeapRuntime;
const history = new History();
for (let i = 0; i < 10000; i++) history.append('joint', i * 2, i);
assert.equal(history.series.get('joint').length, 300);
for (let i = 0; i < 30; i++) history.append(String(i), 20000, 1);
assert.equal(history.series.size, 12);
const spike = new History(); spike.append('x', 100, 1); spike.append('x', 101, 10); spike.append('x', 101.5, 2);
assert.deepEqual(spike.series.get('x')[0], {x:100,y:2,min:1,max:10,samples:3});
spike.append('x', 104, null); spike.append('x', 106, 3);
const drawn = geometry(spike.points('x', 108, 30), 108, 30, {});
assert.equal((drawn.line.match(/M/g) || []).length, 2);
const wide = geometry([{x:108,y:1,min:1,max:1}], 108, 30, {}, 960);
assert.equal(wide.last.x, 956); // plot geometry follows width, text stays uniform
assert.ok(drawn.excursions);
let selected = '', paused = false;
const deps = {el:(tag, cls) => new Element(tag, cls), svgEl:tag => new Element(tag), token:'test',
  scope:() => ({session_id:'s1',workspace_root:'/w1',runtime_key:'key'}), selectSources:v => { selected = v; }, pause:v => { paused = v; }};
const snapshot = (time, generation = 'g1', value = 1) => ({ok:true,session_id:'s1',run_id:'r1',generation,
  generated_at:time,delivered_at:time,status:'running',sources:[{source:'arm.joint',device_id:'arm',channel_id:'joint',
    quantity:'angle',unit:'rad',value,age_s:0.1,media_status:'not_media',availability:'available',state:'available'}],
  statistics:{counts:{},sample_count:0,latency:{sample_count:0},source_phases:[]}});
const root = LeapRuntime.mount({data:snapshot(100)}, deps);
const find = cls => walk(root).find(e => e.cls.split(' ').includes(cls));
assert.deepEqual(find('runtime-main').children.map(e => e.dataset.figure), ['A', 'C']);
assert.deepEqual(find('runtime-side').children.map(e => e.dataset.figure), ['B', 'D', 'E']);
const chart = find('runtime-trace'), row = find('runtime-utilization').children[1].children[0];
for (let i = 1; i < 40; i++) LeapRuntime.update(snapshot(100 + i, 'g1', i));
assert.equal(find('runtime-trace'), chart);
assert.equal(find('runtime-utilization').children[1].children[0], row);
assert.equal(sockets, 0); // a cached scalar view never starts a media acquisition
assert.equal(find('runtime-realtime').hidden, true);
const voice = {session_id:'s1',state:'listening',muted:true,hold_verified:null,input_mode:'audio_commit',
  semantic_model:{model:'Omni',role:'fast_semantic'},media:{consumers:[{queued_duration_s:.02,dropped_packets:2,gap_pending:true}]},
  model_transport:{state:'connected',protocol:'leapflow-session-media.v1',native_duplex:false,model_conformance:'not_qualified',status_age_s:1.25,status_round_trip_s:.02},
  node_cameras:{state:'capturing',sampling_fps_limit:2,selected_images:2,prepared_requests:1,alignment:'host_capture_alignment_unknown',
    capture:[{source:'wrist',channel:'rgb',stream_id:'wrist',ingestion_fps:30,provider_fps:2,capture_fps:30}]},
  sources:[{source:'node.camera',channel:'rgb',stream_id:'video',ingestion_fps:2,capture_fps:null,arrival_age_s:.1,clock_uncertainty_s:null}]};
LeapRuntime.update({...snapshot(139),realtime:voice});
assert.equal(find('runtime-realtime').hidden, false);
assert.match(find('runtime-voice-state').textContent,/listening.*muted.*unknown/);
assert.match(find('runtime-voice-queue').textContent,/0.020.*2.*gaps 1/);
const voiceTable = find('runtime-voice-sources'), voiceRow = voiceTable.children[1].children[0];
assert.deepEqual(voiceRow.children.map(c=>c.textContent),['host · node.camera.rgb','2.0','—','—','0.100','—']);
assert.match(find('runtime-voice-transport').textContent,/connected.*unsupported.*not_qualified.*received 1.250 s ago.*round trip 0.020 s.*measured at the node snapshot/);
LeapRuntime.update({...snapshot(139),realtime:{...voice,model_transport:{...voice.model_transport,status_error:'model_timeout'}}});
assert.match(find('runtime-voice-transport').textContent,/model_timeout/);
assert.match(find('runtime-voice-cameras').textContent,/capturing.*prepared images 2 · requests 1.*2.0.*provider consumption unknown.*alignment_unknown/);
assert.equal(voiceTable.children[1].children[1].children[0].textContent,'node · wrist.rgb');
assert.equal(voiceTable.children[1].children[1].children[3].textContent,'2.0');
for (let i=0;i<30;i++) LeapRuntime.update({...snapshot(139),realtime:{...voice,state:'speaking'}});
assert.equal(find('runtime-voice-sources'),voiceTable);
assert.equal(voiceTable.children[1].children[0],voiceRow);
assert.equal(sockets,0); // realtime metadata never starts capture or a model connection
LeapRuntime.update({...snapshot(139),realtime:{...voice,session_id:'other',semantic_model:{model:'foreign'}}});
assert.equal(find('runtime-realtime').hidden,true);
assert.equal(find('runtime-voice-model').textContent,'');
assert.equal(find('runtime-voice-transport').textContent,'');
assert.equal(find('runtime-voice-cameras').textContent,'');
LeapRuntime.localize(); assert.equal(find('runtime-voice-model').textContent,''); // localization cannot resurrect foreign labels
LeapRuntime.update({...snapshot(139),realtime:{...voice,sources:Array.from({length:100},(_,i)=>({...voice.sources[0],stream_id:String(i)}))}});
assert.equal(voiceTable.children[1].children.length,12);
LeapRuntime.update({...snapshot(139),realtime:null});
assert.equal(find('runtime-realtime').hidden,true);
assert.equal(voiceTable.children[1].children.length,0);
LeapRuntime.update({...snapshot(140), phase:'inspect', statistics:{revision:1,phases:[{phase:'inspect',duration_s:2}]}});
assert.match(find('runtime-phase-segment').textContent, /inspect/);
LeapRuntime.update({...snapshot(141), phase:'execute', statistics:{revision:2,phases:[{phase:'execute',duration_s:1}]}});
assert.match(find('runtime-phase-segment').textContent, /execute/); // phase completion bypasses 10-second cadence
LeapRuntime.update({...snapshot(142),statistics:{revision:3,sample_count:1,counts:{completed:1},latency:{
  sample_count:3,p50_ms:10,p95_ms:20,histogram:[{label:'≤ 10 ms',count:2},{label:'≤ 20 ms',count:1},{label:'≤ 50 ms',count:0}]},
  windows:{'30':{sample_count:0,counts:{},latency:{sample_count:1,p50_ms:20,p95_ms:20,histogram:[{label:'≤ 20 ms',count:1}]}}}}});
let bins = walk(root).filter(e=>e.cls.split(' ').includes('runtime-latency-bin'));
assert.equal(bins.length,3);
assert.deepEqual(bins.map(e=>e.children[1].children[0].style.width),['100%','50%','0%']);
assert.equal(bins[0].attributes['aria-label'],'≤ 10 ms: 2 samples');
assert.match(find('runtime-latency').children[1].textContent,/n = 3 · p50 10.0 · p95 20.0/);
const summary = walk(find('runtime-assessment-controls')).find(e => e.tag === 'select');
summary.value='30'; summary.events.change();
bins = walk(root).filter(e=>e.cls.split(' ').includes('runtime-latency-bin'));
assert.equal(bins.length,1); assert.equal(bins[0].children[1].children[0].style.width,'100%');
summary.value='run'; summary.events.change();
assert.equal(walk(root).filter(e=>e.cls.split(' ').includes('runtime-latency-bin')).length,3);
LeapRuntime.update({...snapshot(200),session_id:'other'});
assert.match(find('runtime-identity').textContent, /s1/);
const button = walk(root).find(e => e.tag === 'button'); button.events.click();
assert.equal(paused, true); LeapRuntime.update(snapshot(201, 'g1', 999));
assert.doesNotMatch(find('runtime-trace-value').textContent, /999/);
button.events.click(); assert.equal(paused, false);
const sourceSelect = walk(root).filter(e => e.tag === 'select')[1];
sourceSelect.value = 'arm.joint'; sourceSelect.events.change(); assert.equal(selected, 'arm.joint');
const hostSource = {...snapshot(205).sources[0],source:'host.cpu',quantity:'cpu',unit:'%'};
sourceSelect.value = ''; LeapRuntime.update({...snapshot(205),sources:[snapshot(205).sources[0],hostSource]});
sourceSelect.value = 'host.cpu'; sourceSelect.events.change();
LeapRuntime.update({...snapshot(206),sources:[hostSource]});
assert.ok(sourceSelect.children.some(o => o.value === 'arm.joint')); // filtered snapshot preserves choices
assert.ok(!walk(root).includes(chart)); // obsolete plot disappears immediately
sourceSelect.value = ''; sourceSelect.events.change();
LeapRuntime.update({...snapshot(208),sources:[snapshot(208).sources[0],hostSource]});
assert.equal(selected, ''); assert.equal(find('runtime-utilization').children[1].children.length, 2);
LeapRuntime.update(snapshot(210, 'g2')); assert.notEqual(find('runtime-trace'), chart);
const secondChart = find('runtime-trace');
LeapRuntime.update({...snapshot(212, 'g2'),sources:[]});
assert.ok(!walk(root).includes(secondChart));
const imageSnapshot = {...snapshot(214, 'g2'), consumed_images:[{source:'node/cell/camera', frame_id:'v1', image_reference:'g2:7', thumbnail_status:'retained', image_presentation:'included_in_context'}]};
LeapRuntime.update(imageSnapshot);
const thumbnail = find('runtime-consumed-thumbnail');
const url = new URL(thumbnail.src);
assert.equal(url.pathname, '/api/media/frame'); assert.equal(url.searchParams.get('cache_only'), '1');
assert.equal(url.searchParams.get('image_reference'), 'g2:7'); assert.equal(url.searchParams.get('frame_id'), 'v1');
assert.equal(url.searchParams.get('workspace_root'), '/w1'); assert.equal(url.searchParams.get('runtime_key'), 'key');
assert.equal(thumbnail.parentNode.parentNode, find('runtime-media-grid')); // exact evidence is the primary visual
assert.equal(find('runtime-media-grid').dataset.count, '1');
assert.match(find('runtime-media-title').textContent, /exact task-shared image/);
LeapRuntime.update({...imageSnapshot, generated_at:216}); assert.equal(find('runtime-consumed-thumbnail'), thumbnail);
assert.equal(thumbnail.hidden, true); // do not display a placeholder while loading
thumbnail.events.load(); assert.equal(thumbnail.hidden, false);
const completedURL = thumbnail.src;
for (let i = 0; i < 30; i++) {
  document.hidden = true; LeapRuntime.visibility(); assert.equal(thumbnail.hidden, true);
  document.hidden = false; LeapRuntime.visibility(); assert.equal(thumbnail.hidden, false);
  assert.equal(thumbnail.src, completedURL); // loaded still never refetches on focus
}
const deniedTaskCameras = ['color','depth'].map(channel => ({source:'task_camera.'+channel,
  device_id:'task_camera',channel_id:channel,media_status:'cache_reference_only',
  media:{observe_supported:true,status:'consent_required'},availability:'consent_required'}));
LeapRuntime.update({...imageSnapshot,sources:deniedTaskCameras,consumed_images:[
  {...imageSnapshot.consumed_images[0],image_reference:'g2:6'},imageSnapshot.consumed_images[0]]});
assert.equal(find('runtime-consumed-thumbnail'), thumbnail); // newest frame per source, no old-image substitution
assert.equal(find('runtime-media-grid').children.length, 1);
assert.equal(walk(root).filter(e=>e.tag==='canvas').length, 0); // no large blank consent-gated panels
assert.equal(sockets, 0); assert.equal(thumbnail.hidden, false); // already-shared bytes need no new capture grant
LeapRuntime.update({...imageSnapshot,consumed_images:[{...imageSnapshot.consumed_images[0],image_reference:'g2:8'}]});
const failedThumbnail = find('runtime-consumed-thumbnail'); failedThumbnail.events.error();
assert.equal(failedThumbnail.hidden, true);
const failedURL = failedThumbnail.src;
LeapRuntime.update({...imageSnapshot,consumed_images:[{...imageSnapshot.consumed_images[0],image_reference:'g2:8'}]});
assert.equal(failedThumbnail.src, failedURL); assert.equal(failedThumbnail.hidden, true);
assert.match(find('runtime-reference').textContent, /unavailable.*no substitution/);
LeapRuntime.update({...snapshot(220,'g3'),consumed_images:[]}); assert.ok(!walk(root).includes(failedThumbnail));
assert.equal(failedThumbnail.src, undefined);
const vector = {...snapshot(222,'g3').sources[0],source:'arm.joints',value:[1,2,3],chart_timebase:'local_reception',
  cached_points:[{x:222,values:{'0':{y:1,lo:-4,hi:99}}}]};
LeapRuntime.update({...snapshot(222,'g3'),sources:[vector]});
assert.equal(walk(root).filter(e=>e.cls.split(' ').includes('runtime-trace')).length,4); // three joints plus availability
assert.equal(find('runtime-utilization').children[1].children.length,1); // one channel, no invented consumption
assert.ok(walk(root).some(e=>e.attributes['aria-label']==='arm.joints[0] (rad)'));
assert.ok(walk(root).some(e=>e.textContent==='99.0 rad')); // cached excursion survives latest value of 1
LeapRuntime.update({...snapshot(224,'g3'),sources:[{...vector,value:null,availability:'unavailable'}]});
assert.ok(walk(root).some(e=>e.attributes['aria-label']==='arm.joints[0] (rad)')); // missing vector keeps measured axes
LeapRuntime.update({...snapshot(226,'g3'),sources:[{...vector,value:Array(100).fill(1)}]});
assert.equal(walk(root).filter(e=>e.cls.split(' ').includes('runtime-trace')).length,12);
const fidelityBadge = walk(root).find(e => e.cls === 'badge');
LeapRuntime.update({...snapshot(228,'g3'),board_observer:{fidelity:'last'}});
assert.equal(fidelityBadge.textContent, 'cached · last');
const quality = walk(root).filter(e => e.tag === 'select')[2];
quality.value = 'balanced'; quality.events.change();
assert.equal(fidelityBadge.textContent, 'cached · last'); // selector cannot override server pressure
LeapRuntime.update({...snapshot(229,'g3'),node_observer:{fidelity:'economy'}});
assert.equal(fidelityBadge.textContent, 'cached · economy');
quality.value = 'balanced'; quality.events.change();
assert.equal(fidelityBadge.textContent, 'cached · economy'); // node cap cannot be overridden
LeapRuntime.update(snapshot(230,'g3'));
assert.equal(fidelityBadge.textContent, 'cached · balanced');
renderCost = 30;
for (let i=0;i<4;i++) LeapRuntime.update(snapshot(232+i,'g3'));
assert.equal(fidelityBadge.textContent, 'cached · economy');
for (let i=0;i<4;i++) LeapRuntime.update(snapshot(240+i,'g3'));
assert.equal(fidelityBadge.textContent, 'cached · last');
renderCost = 0;
for (let i=0;i<59;i++) LeapRuntime.update(snapshot(250+i,'g3'));
assert.equal(fidelityBadge.textContent, 'cached · last');
LeapRuntime.update(snapshot(309,'g3'));
assert.equal(fidelityBadge.textContent, 'cached · economy'); // sustained one-step recovery
for (let i=0;i<60;i++) LeapRuntime.update(snapshot(310+i,'g3'));
assert.equal(fidelityBadge.textContent, 'cached · balanced');
const cameraSource = (device, channel, consent) => ({source:device+'.'+channel,device_id:device,
  channel_id:channel,quantity:'image',value:null,age_s:null,media_status:'cache_reference_only',
  media:{observe_supported:true,status:consent},state:'available',availability:'unavailable'});
const blocked = ['rgb','depth'].map(channel=>cameraSource('other_camera',channel,'consent_required'));
const authorized = ['rgb','depth'].map(channel=>cameraSource('task_camera',channel,'cached'));
LeapRuntime.update({...snapshot(380,'g3'),sources:[...blocked,...authorized]});
assert.equal(sockets,2); // denied inventory entries cannot occupy the authorized preview slots
assert.ok(socketURLs.every(url=>new URL(url).searchParams.get('device')==='task_camera'));
assert.ok(socketURLs.every(url=>new URL(url).searchParams.get('cache_only')==='1'));
assert.deepEqual(walk(root).filter(e=>e.cls==='runtime-media-title').map(e=>e.textContent),
  ['task_camera.rgb · latest cached preview','task_camera.depth · latest cached preview']);
LeapRuntime.update({...snapshot(382,'g3'),sources:blocked});
assert.equal(sockets,2); // denied previews never start a capture or occupy a visual slot
assert.equal(find('runtime-media-grid').children.length,0);
assert.match(find('runtime-media-grid').parentNode.querySelector('.empty-inline').textContent,/no existing task consent/);
const shared = {...imageSnapshot.consumed_images[0],image_reference:'g3:6',frame_id:'f6'};
LeapRuntime.update({...snapshot(384,'g3'),sources:blocked,consumed_images:[shared]});
const primary = find('runtime-consumed-thumbnail'); primary.events.load();
assert.equal(primary.hidden,false); assert.equal(sockets,2);
assert.equal(find('runtime-media-grid').children.length,1); // user's real screenshot: exact frame, no gray panes
LeapRuntime.update({...snapshot(386,'g3'),sources:authorized,consumed_images:[shared]});
assert.equal(sockets,3); assert.equal(find('runtime-media-grid').children.length,2); // shared image + one cache slot
assert.equal(walk(root).filter(e=>e.tag==='canvas').length,1);
const currentURL = primary.src;
LeapRuntime.update({...snapshot(388,'g3'),session_id:'other',consumed_images:[{...shared,image_reference:'other:1'}]});
assert.equal(primary.src,currentURL); // another session cannot replace current-task imagery
// Exercise the real dictionaries in all six locales, not a fake translator.
// The exact image, selected source, paused observer and disclosure state survive.
LeapRuntime.dispose();
let localePause = false, localeSources = '';
const localized = LeapRuntime.mount({data:{...snapshot(400),status:'completed',phase:'execute',realtime:voice,
  skill:{workcell:'piper_cell',skill_id:'pick-and-show-box',status:'succeeded',elapsed_s:15.6,progress:{completed:9,total:9,op:'verify'}},
  sources:[{...snapshot(400).sources[0],state:'consumed',attribution:'task_evidence'}],
  consumed_images:[{...shared,image_reference:'g1:6'}]}}, {...deps,t:runtimeText,locale:() => locale,
    pause:v => {localePause=v;},selectSources:v => {localeSources=v;}});
const lookup = cls => walk(localized).find(e => e.cls.split(' ').includes(cls));
const disclosure = walk(localized).find(e => e.dataset.figure === 'C');
assert.equal(disclosure.tag, 'details'); assert.ok(!disclosure.open);
assert.equal(disclosure.children[0].tag, 'summary');
disclosure.open = true; disclosure.events.toggle();
const sameRow = lookup('runtime-utilization').children[1].children[0];
const sameImage = lookup('runtime-consumed-thumbnail'); sameImage.events.load();
const sameURL = sameImage.src, socketCount = sockets;
const pauseButton = walk(localized).find(e => e.tag === 'button'); pauseButton.events.click();
const selector = walk(localized).filter(e=>e.tag==='select')[1]; selector.value='arm.joint'; selector.events.change();
const titles = ['Visual observation','视觉观察','Observation visuelle','Observación visual','الرصد البصري','Визуальное наблюдение'];
for (const [index, lang] of supportedLocales.entries()) {
  locale=lang; LeapRuntime.localize();
  assert.equal(walk(localized).find(e => e.dataset.figure === 'A').children[0].textContent, 'A · '+titles[index]);
  assert.equal(lookup('runtime-realtime').hidden, false);
  assert.ok(lookup('runtime-voice-state').textContent.includes(runtimeText('listening')));
  assert.ok(lookup('runtime-voice-state').textContent.includes(runtimeText('muted')));
  assert.equal(sameRow.children[2].textContent, runtimeText('available')+' · '+runtimeText('consumed')+' · '+runtimeText('task_evidence'));
  assert.match(lookup('runtime-task').textContent, /pick-and-show-box/);
  assert.ok(lookup('runtime-task').textContent.includes(runtimeText('succeeded')));
  for (const [status, label] of [['planning','Planning'],['succeeded','Succeeded'],['halted','Halted'],['escalated','Escalated']]) {
    assert.equal(runtimeText(status), t(label));
    assert.notEqual(runtimeText(status), status);
  }
  assert.equal(runtimeText('custom.phase'), 'custom.phase');
  assert.equal(pauseButton.textContent, t('Resume visualization'));
  assert.equal(selector.children[0].textContent, t('All selected sources'));
  assert.equal(disclosure.open,true); assert.equal(selector.value,'arm.joint');
  assert.equal(localePause,true); assert.equal(localeSources,'arm.joint');
  assert.equal(lookup('runtime-utilization').children[1].children[0], sameRow);
  assert.equal(lookup('runtime-consumed-thumbnail'),sameImage); assert.equal(sameImage.src,sameURL);
  assert.equal(sockets,socketCount); // changing locale creates no stream or acquisition
  assert.equal(timers.size,1);
  assert.ok(!lookup('runtime-utilization-summary').textContent.includes('{'));
  assert.ok(!lookup('runtime-panel-title').textContent.includes('{'));
}
locale='zh'; LeapRuntime.localize();
assert.match(lookup('runtime-task').textContent,/已完成 9 \/ 9 步/);
assert.match(lookup('runtime-reference').textContent,/尚未确认模型服务已接收/);
assert.match(lookup('runtime-utilization-summary').textContent,/1 个信号源/);
disclosure.open=false; disclosure.events.toggle(); pauseButton.events.click();
LeapRuntime.update({...snapshot(402),statistics:{revision:4,phases:[{phase:'inspect',duration_s:2}]}});
assert.equal(disclosure.open,false); assert.match(lookup('runtime-utilization-summary').textContent,/1 个阶段/);
LeapRuntime.dispose(); LeapRuntime.dispose(); assert.equal(timers.size, 0);
"""
    result = subprocess.run([node, "-"], input=script, text=True, capture_output=True,
                            timeout=10, check=False)
    assert result.returncode == 0, result.stderr


def test_removed_pages_leave_no_frontend_implementation() -> None:
    src = _app()
    css = _STYLES.read_text(encoding="utf-8")
    for token in ("signalTimeline", "SignalTimeline", "_signalStream", "SignalAutoRefresh", "SubagentAutoRefresh", "subagent.started", "subagent.completed", "subagent.failed", '"signal.stream"'):
        assert token not in src
    for token in (".signal-timeline", ".signal-tabs", ".signal-counter-badge", ".refresh-btn"):
        assert token not in css


def test_runtime_layout_is_content_sized_and_restores_mobile_figure_order() -> None:
    css = _STYLES.read_text(encoding="utf-8")
    assert ".runtime-column { display: flex; flex-direction: column;" in css
    assert ".runtime-column { display: contents; }" in css
    assert ".runtime-state-traces { display: grid;" in css
    assert '.runtime-media-grid[data-count="1"] { grid-template-columns: minmax(0, 1fr); }' in css
    assert ".runtime-consumed-thumbnail { display: block; width: 100%;" in css
    assert ".runtime-consumed-thumbnail[hidden], .runtime-media-canvas[hidden] { display: none; }" in css
    assert "width: 120px; max-height: 100px" not in css
    assert "runtime-span-" not in css
    for order, figure in enumerate("ABCDE", start=1):
        assert f'.runtime-panel[data-figure="{figure}"] {{ order: {order}; }}' in css


def test_runtime_socket_scope_pause_and_reconnect_execute() -> None:
    """Existing websocket owner releases only observation and rejects stale sockets."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for Runtime lifecycle execution")
    src = _app()
    lifecycle = src[src.index("function retireViewSocket() {"):src.index("// ── Approval prompts raised")]
    script = r"""
const assert = require('node:assert/strict');
let current = {template:'runtime',session_id:'s1',workspace_root:'/w1',runtime_key:'key',sources:'arm.joint'};
let _viewSocket = null, _viewSocketKey = '', _viewRetry = null, _pageLeaving = false, _runtimePaused = false, _runtimeReduced = false;
const document = {hidden:false}, location = {origin:'http://127.0.0.1:8765',protocol:'http:'}, TOKEN = 'board';
let updates = 0, fetches = 0, status = '';
const window = {LeapRuntime:{update() {updates++;}}}, timers = new Map();
function setTimeout(fn) { timers.set(fn, fn); return fn; }
function clearTimeout(fn) { timers.delete(fn); }
function setConnectionStatus(value) { status = value; }
function fetchView() { fetches++; }
class WebSocket {
  static all = [];
  constructor(url) { this.url = url; this.closed = false; WebSocket.all.push(this); }
  close() { this.closed = true; if (this.onclose) this.onclose(); }
}
""" + lifecycle + r"""
connectWS(); const first = _viewSocket; first.onopen();
assert.equal(status, 'live'); assert.equal(fetches, 0);
const url = new URL(first.url); assert.equal(url.pathname, '/ws');
assert.equal(url.searchParams.get('runtime_key'), 'key'); assert.equal(url.searchParams.get('sources'), 'arm.joint');
connectWS(); assert.equal(WebSocket.all.length, 1);
first.onmessage({data:JSON.stringify({type:'runtime.snapshot',payload:{}})}); assert.equal(updates, 1);
_runtimePaused = true; connectWS(); assert.equal(first.closed, true); assert.equal(timers.size, 0);
_runtimePaused = false; connectWS(); const resumed = _viewSocket;
first.onmessage({data:JSON.stringify({type:'runtime.snapshot',payload:{}})}); assert.equal(updates, 1);
document.hidden = true; connectWS(); assert.equal(resumed.closed, true); assert.equal(timers.size, 0);
document.hidden = false; connectWS(); const shown = _viewSocket;
shown.onmessage({data:JSON.stringify({type:'view.resync'})}); assert.equal(shown.closed, true); assert.equal(fetches, 0);
current.sources = 'camera.rgb'; connectWS(); assert.equal(new URL(_viewSocket.url).searchParams.get('sources'), 'camera.rgb');
_runtimeReduced = true; connectWS(); assert.equal(_viewSocket, null); assert.equal(status, 'reduced fidelity');
const count = WebSocket.all.length;
connectWS(); assert.equal(WebSocket.all.length, count); assert.equal(timers.size, 0);
_runtimeReduced = false; connectWS(); assert.ok(_viewSocket);
_pageLeaving = true; connectWS(); assert.equal(_viewSocket, null); assert.equal(timers.size, 0);
"""
    result = subprocess.run([node, "-"], input=script, text=True, capture_output=True,
                            timeout=10, check=False)
    assert result.returncode == 0, result.stderr


def test_critical_charts_and_coalesced_notices_execute() -> None:
    """Shipped JS includes critical in totals and never toasts stored noise."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for frontend execution")
    src = _app()
    severities = src[src.index("const SEVERITIES ="):src.index("// Academic numbering:")]
    charts = src[src.index("function renderPie("):src.index("function renderTable(")]
    notices = src[src.index("let criticalToast ="):src.index("// ── Live updates over WebSocket")]
    script = """
const assert = require('node:assert/strict');
const timers = new Map(); let nextTimer = 0, refreshes = 0;
function setTimeout(fn, delay) { timers.set(++nextTimer, {fn, delay}); return nextTimer; }
function clearTimeout(id) { timers.delete(id); }
function fetchView() { refreshes++; }
const esc = x => x, t = x => x, tx = x => x;
function asArray(x) { return Array.isArray(x) ? x : []; }
function el(tag, cls, text) {
  return {cls, text, style: {}, children: [], setAttribute() {},
          appendChild(child) { this.children.push(child); child.parent = this; },
          remove() { this.parent.children = this.parent.children.filter(x => x !== this); }};
}
const toastsEl = el('div');
""" + severities + charts + notices + r"""
const pie = renderPie([{severity:'critical'}, {severity:'alert'}, {severity:'info'}]);
assert.match(pie.children[0].style.background, /var\(--critical\) 0% 33/);
assert.equal(pie.children[1].children[0].text, 'critical 1');
for (let i = 0; i < 3000; i++) toast({severity:'alert', title:'noise'});
assert.equal(toastsEl.children.length, 0);
toast({severity:'critical', title:'first'});
toast({severity:'critical', title:'aggregate'});
assert.equal(toastsEl.children.length, 1);
assert.equal(toastsEl.children[0].children[0].text, 'aggregate');
for (let i = 0; i < 1000; i++) scheduleMonitorRefresh();
assert.equal([...timers.values()].filter(x => x.delay === 250).length, 1);
[...timers.values()].find(x => x.delay === 250).fn();
assert.equal(refreshes, 1);
[...timers.values()].find(x => x.delay === 8000).fn();
assert.equal(toastsEl.children.length, 0);
"""
    result = subprocess.run([node, "-"], input=script, text=True, capture_output=True,
                            timeout=10, check=False)
    assert result.returncode == 0, result.stderr


def _assert_runtime_browser_geometry(geometry: dict, width: int, sid: str) -> None:
    assert geometry["viewport"] == width
    assert geometry["width"] <= width, geometry
    assert "Synthetic Omni " + sid in geometry["model"], geometry
    assert "prepared images 2 · requests 1" in geometry["cameras"], geometry
    assert "provider consumption unknown" in geometry["cameras"], geometry
    assert ("output muted" in geometry["state"].lower()) == (sid == "s2"), geometry
    assert sid + "_global" in geometry["sources"] and sid + "_wrist" in geometry["sources"]
    assert ("s2" if sid == "s1" else "s1") + "_global" not in geometry["sources"]
    if width <= 1000:
        panels = sorted(geometry["panels"], key=lambda p: p["y"])
        assert [p["code"] for p in panels] == list("ABCDE"), geometry
        assert all(p["width"] > width * .8 for p in panels), geometry


@pytest.mark.asyncio
async def test_runtime_browser_geometry_and_scoped_interaction(tmp_path: Path) -> None:
    """Opt-in rendered acceptance on a dedicated Chromium CDP endpoint, never a user's tab."""
    import asyncio
    import base64
    import json
    import os
    from urllib.parse import urlencode, urlparse

    import aiohttp
    from aiohttp.test_utils import TestServer

    from leapflow.dashboard.server import DashboardServer
    from test_board_session_binding import _runtime_fixture_client

    endpoint = os.environ.get("LEAPFLOW_BOARD_TEST_CDP", "")
    if not endpoint:
        pytest.skip("Set LEAPFLOW_BOARD_TEST_CDP to an explicitly owned loopback Chromium endpoint")
    assert urlparse(endpoint).hostname in {"127.0.0.1", "localhost", "::1"}
    evidence = Path(os.environ.get("LEAPFLOW_BOARD_TEST_EVIDENCE", str(tmp_path)))
    fixture = await _runtime_fixture_client(realtime=True)
    board = TestServer(DashboardServer(client=fixture, token="fixture").build_app())
    target = None
    try:
        await board.start_server()
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as http:
            async with http.put(endpoint + "/json/new?about:blank") as response:
                response.raise_for_status()
                target = await response.json()
            async with http.ws_connect(target["webSocketDebuggerUrl"]) as socket:
                request_id = 0
                runtime_errors = []

                async def command(method: str, **params: object) -> dict:
                    nonlocal request_id
                    request_id += 1
                    await socket.send_json({"id": request_id, "method": method, "params": params})
                    async with asyncio.timeout(15):
                        while True:
                            message = await socket.receive_json()
                            if message.get("method") == "Runtime.exceptionThrown":
                                runtime_errors.append(message["params"]["exceptionDetails"])
                            if message.get("id") == request_id:
                                assert "error" not in message, message
                                return message.get("result", {})

                async def evaluate(expression: str) -> object:
                    reply = await command("Runtime.evaluate", expression=expression, returnByValue=True)
                    assert "exceptionDetails" not in reply, reply
                    return reply["result"].get("value")

                await command("Runtime.enable")
                await command("Network.enable")
                await command("Network.setBlockedURLs", urls=["*fonts.googleapis.com*", "*fonts.gstatic.com*"])
                await command("Page.enable")
                for width in (390, 900, 1440):
                    await command("Emulation.setDeviceMetricsOverride", width=width, height=844,
                                  deviceScaleFactor=1, mobile=False)
                    for sid in ("s1", "s2"):
                        query = urlencode({"token": "fixture", "template": "runtime", "session_id": sid,
                            "workspace_root": "/tmp/runtime-" + sid, "runtime_key": "fixture-" + sid})
                        await command("Page.navigate", url=str(board.make_url("/?" + query)))
                        async with asyncio.timeout(15):
                            while not await evaluate("!!document.querySelector('.runtime-realtime[data-state=\"listening\"]') && "
                                    f"document.querySelector('.runtime-voice-model').textContent.includes('Synthetic Omni {sid}')"):
                                await asyncio.sleep(.05)
                        await evaluate("document.querySelector('#locale-switch').value='en'; "
                                       "document.querySelector('#locale-switch').dispatchEvent(new Event('change'))")
                        await evaluate("document.querySelector('[data-figure=\"C\"]').open=true")
                        await asyncio.sleep(.1)
                        geometry = await evaluate("""(() => ({
                          viewport: innerWidth, width: document.documentElement.scrollWidth,
                          panels: [...document.querySelectorAll('[data-figure]')].map(e => ({
                            code:e.dataset.figure, x:e.getBoundingClientRect().x,
                            width:e.getBoundingClientRect().width, y:e.getBoundingClientRect().y})),
                          state:document.querySelector('.runtime-voice-state').textContent,
                          model:document.querySelector('.runtime-voice-model').textContent,
                          cameras:document.querySelector('.runtime-voice-cameras').textContent,
                          sources:document.querySelector('.runtime-voice-sources').textContent
                        }))()""")
                        image = await command("Page.captureScreenshot", captureBeyondViewport=True)
                        (evidence / f"realtime-board-{sid}-{width}.png").write_bytes(base64.b64decode(image["data"]))
                        (evidence / f"realtime-board-{sid}-{width}.json").write_text(json.dumps(geometry), encoding="utf-8")
                        _assert_runtime_browser_geometry(geometry, width, sid)
                        assert not runtime_errors, runtime_errors
                        assert await evaluate("document.querySelector('.runtime-controls button').click(); document.querySelector('.runtime-controls button').textContent") == "Resume visualization"
                        assert await evaluate("document.querySelector('.runtime-controls button').click(); document.querySelector('.runtime-controls button').textContent") == "Pause visualization"
                await command("Page.navigate", url="about:blank")
    finally:
        try:
            if target:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as http:
                    async with http.get(endpoint + "/json/close/" + target["id"]) as response:
                        response.raise_for_status()
        finally:
            try:
                await board.close()
            finally:
                await fixture.broker.close()
    assert fixture.broker._registry.acquisitions == 0
