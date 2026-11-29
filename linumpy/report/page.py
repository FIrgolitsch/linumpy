"""The style sheet and the script of the report page.

The page is one self-contained HTML file: no network, no framework. The
script adds what plain HTML cannot do (a tooltip on chart marks, sorting and
filtering the slice table, opening the pictures of a slice) and the page reads
without it.
"""

CSS = """
:root {
  --bg: #f6f7f9; --surface: #ffffff; --text: #1c2330; --muted: #5d6878; --line: #dfe3ea;
  --data: #2b6cb0; --data2: #2c8a82; --data3: #7a5cc0; --faint: #9aa5b5;
  --look: #b3541e; --look-bg: #fdf1e7; --note: #3d5a80; --note-bg: #eef3f9; --ok: #2f7d4f; --ok-bg: #eaf6ee;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #12161d; --surface: #1b212b; --text: #e6eaf0; --muted: #a0abbb; --line: #2e3745;
    --data: #6fa8e6; --data2: #5cc2b8; --data3: #b09be8; --faint: #6c7788;
    --look: #f0a56b; --look-bg: #3a2a1d; --note: #9bb8dd; --note-bg: #1f2b3a; --ok: #7fcf9c; --ok-bg: #1c3226;
  }
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 56px; }
body { margin: 0; background: var(--bg); color: var(--text); font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
a { color: var(--data); }
header.top { position: sticky; top: 0; z-index: 20; background: var(--surface); border-bottom: 1px solid var(--line);
  display: flex; gap: 18px; align-items: center; padding: 8px 16px; overflow-x: auto; white-space: nowrap; }
header.top strong { font-size: 15px; }
header.top nav { display: flex; gap: 14px; }
header.top nav a { color: var(--muted); text-decoration: none; }
header.top nav a:hover { color: var(--text); }
main { max-width: 1180px; margin: 0 auto; padding: 16px; }
section { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 18px 20px; margin: 0 0 16px; }
h1 { font-size: 22px; margin: 0 0 2px; }
h2 { font-size: 17px; margin: 0 0 4px; }
h3 { font-size: 14px; margin: 18px 0 2px; }
p { margin: 4px 0 10px; }
.lead, .hint { color: var(--muted); max-width: 78ch; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 12px 0; }
.fact { border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; }
.fact b { display: block; font-size: 18px; font-weight: 600; }
.fact span { color: var(--muted); font-size: 12px; }
.findings { list-style: none; margin: 10px 0 0; padding: 0; }
.findings li { border-left: 4px solid var(--note); background: var(--note-bg); border-radius: 4px; padding: 8px 12px; margin: 0 0 8px; }
.findings li.look { border-left-color: var(--look); background: var(--look-bg); }
.findings li.clear { border-left-color: var(--ok); background: var(--ok-bg); }
.findings .tag { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; margin-right: 8px; color: var(--note); }
.findings li.look .tag { color: var(--look); }
.findings li.clear .tag { color: var(--ok); }
.findings .detail { display: block; color: var(--muted); margin-top: 2px; }
.pictures { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; margin-top: 12px; }
figure { margin: 0; }
figure img { width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--line); cursor: zoom-in; background: #000; display: block; }
figcaption { color: var(--muted); font-size: 12px; margin-top: 4px; }
svg.chart { width: 100%; height: auto; display: block; margin: 4px 0 2px; }
svg .grid { stroke: var(--line); stroke-width: 1; }
svg .tick { fill: var(--muted); font-size: 11px; }
svg .baseline { stroke: var(--faint); stroke-width: 1.5; stroke-dasharray: 5 4; }
svg .line { fill: none; stroke-width: 1.5; opacity: .55; }
svg .s0 { stroke: var(--data); } svg .s1 { stroke: var(--data2); } svg .s2 { stroke: var(--data3); }
svg .dot { stroke: var(--surface); stroke-width: 1.5; cursor: pointer; }
svg .dot.s0 { fill: var(--data); } svg .dot.s1 { fill: var(--data2); } svg .dot.s2 { fill: var(--data3); }
svg .dot.flag { fill: var(--look); }
svg .stem { stroke-width: 2; stroke: var(--data); }
svg .stem.nominal, svg .stem.other { stroke: var(--faint); } svg .stem.gap { stroke: var(--look); }
svg .dot.joint.measured { fill: var(--data); }
svg .dot.joint.nominal { fill: var(--surface); stroke: var(--faint); stroke-width: 2; }
svg .dot.joint.gap { fill: var(--look); } svg .dot.joint.other { fill: var(--faint); }
svg .profile { fill: none; stroke: var(--faint); stroke-width: 1; opacity: .45; }
svg .profile.flag { stroke: var(--look); stroke-width: 2; opacity: 1; }
svg .profile.ref { stroke: var(--text); stroke-width: 2.5; opacity: .9; stroke-dasharray: 6 4; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; color: var(--muted); font-size: 12px; margin: 2px 0 0; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }
.legend i.ring { background: var(--surface); border: 2px solid var(--faint); }
.legend i.dash { width: 18px; height: 0; border-radius: 0; border-top: 2px dashed var(--faint); vertical-align: 3px; }
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 6px; max-height: 70vh; overflow-y: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 5px 10px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child, td.text, th.text { text-align: left; }
thead th { position: sticky; top: 0; background: var(--surface); font-weight: 600; font-size: 12px; color: var(--muted); z-index: 2; }
thead th[data-sort] { cursor: pointer; } thead th[data-sort]:hover { color: var(--text); }
tbody tr.slice { cursor: pointer; } tbody tr.slice:hover { background: var(--note-bg); }
td.flag { color: var(--look); font-weight: 600; }
td.dim { color: var(--muted); }
td.wrap { white-space: normal; min-width: 280px; }
a.pill { text-decoration: none; }
.pill { display: inline-block; font-size: 11px; border-radius: 10px; padding: 0 7px; margin-right: 4px; background: var(--note-bg); color: var(--note); }
.pill.look { background: var(--look-bg); color: var(--look); }
tr.detail td { text-align: left; background: var(--bg); white-space: normal; }
tr.detail .pictures { position: sticky; left: 10px; width: min(1100px, calc(100vw - 90px)); margin: 4px 0; }
.toolbar { display: flex; gap: 14px; align-items: center; margin: 8px 0; color: var(--muted); }
details { margin: 8px 0; } summary { cursor: pointer; color: var(--muted); }
pre { background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 10px; overflow-x: auto; font-size: 12px; }
code { font-size: 12px; }
.bars { display: grid; gap: 3px; margin: 8px 0; }
.bar-row { display: grid; grid-template-columns: 230px 1fr 90px 1fr; gap: 10px; align-items: center; font-size: 12px; }
.bar-track { background: var(--bg); border-radius: 3px; height: 10px; }
.bar-fill { display: block; background: var(--data); height: 10px; border-radius: 3px; }
.bar-value { text-align: right; font-variant-numeric: tabular-nums; } .bar-note { color: var(--muted); }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; }
.gallery figcaption { text-align: center; }
#tip { position: fixed; pointer-events: none; background: var(--text); color: var(--bg); padding: 3px 8px; border-radius: 4px;
  font-size: 12px; z-index: 50; display: none; white-space: nowrap; }
#lightbox { position: fixed; inset: 0; background: rgba(0,0,0,.88); display: none; z-index: 60; align-items: center; justify-content: center; cursor: zoom-out; }
#lightbox img { max-width: 96vw; max-height: 94vh; }
footer { color: var(--muted); font-size: 12px; text-align: center; padding: 8px 0 24px; }
@media (max-width: 640px) { .bar-row { grid-template-columns: 130px 1fr 70px; } .bar-note { display: none; } main { padding: 8px; } section { padding: 14px; } }
@media print { header.top, .toolbar, #tip, #lightbox { display: none; } section { break-inside: avoid; } }
"""

JS = """
(function () {
  var tip = document.getElementById('tip');
  document.addEventListener('mousemove', function (e) {
    var t = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!t) { tip.style.display = 'none'; return; }
    tip.textContent = t.getAttribute('data-tip');
    tip.style.display = 'block';
    var x = Math.min(e.clientX + 12, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + 'px'; tip.style.top = (e.clientY - 30) + 'px';
  });
  var box = document.getElementById('lightbox');
  function show(src) { box.firstElementChild.src = src; box.style.display = 'flex'; }
  box.addEventListener('click', function () { box.style.display = 'none'; box.firstElementChild.src = ''; });
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') box.click(); });
  document.addEventListener('click', function (e) {
    var img = e.target.closest ? e.target.closest('img[data-full]') : null;
    if (img) { show(img.getAttribute('data-full')); return; }
    var mark = e.target.closest ? e.target.closest('svg [data-slice]') : null;
    if (mark) { openSlice(mark.getAttribute('data-slice'), true); return; }
    var row = e.target.closest ? e.target.closest('tr.slice') : null;
    if (row) openSlice(row.getAttribute('data-slice'), false);
  });
  function openSlice(id, scroll) {
    var row = document.querySelector('tr.slice[data-slice="' + id + '"]');
    if (!row) return;
    var next = row.nextElementSibling;
    if (next && next.classList.contains('detail')) { if (!scroll) { next.remove(); return; } }
    else {
      var tpl = document.getElementById('pics-' + id);
      var tr = document.createElement('tr'); tr.className = 'detail';
      var td = document.createElement('td'); td.colSpan = row.children.length;
      td.innerHTML = tpl ? tpl.innerHTML : '<span class="hint">No pictures of this slice in this report.</span>';
      tr.appendChild(td); row.after(tr);
    }
    if (scroll) { row.style.display = ''; row.scrollIntoView({ block: 'center' }); }
  }
  var table = document.getElementById('slice-table');
  if (table) {
    table.querySelectorAll('thead th[data-sort]').forEach(function (th, index) {
      th.addEventListener('click', function () {
        var body = table.tBodies[0];
        body.querySelectorAll('tr.detail').forEach(function (r) { r.remove(); });
        var rows = Array.prototype.slice.call(body.querySelectorAll('tr.slice'));
        var dir = th.getAttribute('data-dir') === 'asc' ? -1 : 1;
        th.setAttribute('data-dir', dir === 1 ? 'asc' : 'desc');
        rows.sort(function (a, b) {
          var x = a.children[index].getAttribute('data-v'), y = b.children[index].getAttribute('data-v');
          var nx = parseFloat(x), ny = parseFloat(y);
          if (isNaN(nx) && isNaN(ny)) return dir * String(x).localeCompare(String(y));
          if (isNaN(nx)) return 1; if (isNaN(ny)) return -1;
          return dir * (nx - ny);
        });
        rows.forEach(function (r) { body.appendChild(r); });
      });
    });
    var only = document.getElementById('only-flagged');
    if (only) only.addEventListener('change', function () {
      table.querySelectorAll('tr.detail').forEach(function (r) { r.remove(); });
      table.querySelectorAll('tr.slice').forEach(function (r) {
        r.style.display = (only.checked && !r.hasAttribute('data-flagged')) ? 'none' : '';
      });
    });
  }
})();
"""
