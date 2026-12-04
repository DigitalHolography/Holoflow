// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
"use strict";

const runs = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const esc = value =>
    String(value ?? "")
        .replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const unique = values => [...new Set(values)];
const tag = value => '<span class="tag">' + esc(value) + '</span>';
const panel = content => '<section class="panel">' + content + '</section>';
const empty = text => '<p class="empty">' + esc(text) + '</p>';
const modeNames = {
  same: "Same buffers",
  rotating: "Rotating buffers",
  evicted: "Same buffers + L2 sweep",
  historical: "Historical batch replay"
};
const facets = {
  source: "Source",
  relation: "Seed provenance",
  construction: "Construction",
  family: "Graph family",
  kind: "Fusion kind",
  backend: "Candidate backend",
  outcome: "Candidate outcome",
  contract: "Contract verdict",
  eligibility: "Case eligibility",
  unknowns: "Unknown verdicts",
  policy: "Discovery policy",
  decision: "Recorded decision",
  reason: "Rejection reason",
  tier: "Size",
  mode: "Buffer mode"
};
const pretty = (key, value) => key === "mode" ? modeNames[value] || value : value;
function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}
const state = {
  view: "Cases",
  run: "",
  filters: {},
  search: "",
  detail: null,
  focus: null,
  all: false,
  decision: null
};
let records = [], choices = {};
function values(r, key) {
  switch (key) {
    case "source":
      return [r.c.origin.source];
    case "relation":
      return [r.c.origin.relation];
    case "construction":
      return [r.c.construction];
    case "family":
      return [r.c.family];
    case "kind":
      return r.v.kinds;
    case "backend":
      return [r.v.backend];
    case "outcome":
      return r.o.kept ? [r.o.result.status, "retained"] : [r.o.result.status];
    case "policy":
      return r.v.policies;
    case "eligibility":
      return [r.c.eligibility];
    case "unknowns":
      return [r.c.unknowns];
    case "contract":
      return [r.o.result.contract?.verdict || "Not assessed"];
    case "decision":
      return [r.d.ranking];
    case "reason":
      return r.reasons;
    case "tier":
      return r.s.tiers;
    case "mode":
      return [r.d.mode];
  }
}
function selectRun(id) {
  state.run = id;
  Object.assign(state, {detail: null, focus: null, all: false, decision: null, filters: {}, search: ""});
  $("search").value = "";
  records = [];
  for (const c of Object.values(runs[id].cases)) {
    const verdicts = Object.values(c.sizes).flatMap(s => s.conditions.flatMap(d =>
        d.observations.filter((o,i) => s.candidates[i].backend !== "primitive").map(o => o.result.contract?.verdict)));
    c.eligibility = verdicts.includes("eligible") ? "Has eligible candidate" :
        verdicts.includes(undefined) ? "Not assessed" : "Zero eligible candidates";
    c.unknowns = verdicts.includes("unknown") ? "Has unknown candidates" :
        verdicts.includes(undefined) ? "Not assessed" : "No unknown candidates";
    for (const s of Object.values(c.sizes)) {
      for (const d of s.conditions) {
        d.observations.forEach((o, index) => {
          const v = s.candidates[index];
          const reasons = o.result.status === "invalid" ? unique(v.witnesses.map(w => w[0])) : [];
          if (o.result.status === "invalid" && !reasons.length)
            reasons.push(o.result.reason || "Other structural rejection");
          if (o.result.status === "unsupported") reasons.push(o.result.reason || "Unsupported backend");
          const search = [
            c.lineage, c.variation, c.family, c.reference, ...(c.pipeline_sites || []),
            c.id, v.id, v.layout, v.backend, "C" + (index + 1),
            ...v.kinds, ...reasons, ...v.witnesses.flat()
          ].join(" ").toLowerCase();
          records.push({c, s, d, v, o, index, reasons, search, id: records.length});
        });
      }
    }
  }
  for (const key of Object.keys(facets)) {
    choices[key] = unique(records.flatMap(r => values(r, key)));
    if (key === "construction") choices[key] = unique([...choices[key], "Seeded fuzz variation"]);
  }
  const meta = runs[id].metadata, target = meta.target || {};
  const info = [
    target.gpu, target.l2_bytes && (target.l2_bytes / 2 ** 20 + " MiB L2"),
    meta.timing || "CUDA events around a batch of graph launches"
  ].filter(Boolean);
  const cache = meta.cache_control, checks = [];
  if (cache?.warm_us?.length && cache?.post_sweep_us?.length) {
    checks.push(
        "Read probe (" + cache.probe_bytes / 2 ** 20 + " MiB) · " + median(cache.warm_us).toFixed(2) +
        " µs warm, " + median(cache.post_sweep_us).toFixed(2) + " µs after a " + cache.sweep_bytes / 2 ** 20 +
        " MiB sweep.");
  }
  if (cache?.minimal_graph_us)
    checks.push(
        "Minimal graph · " +
        Object.entries(cache.minimal_graph_us)
            .map(([m, t]) => pretty("mode", m) + " " + t.toFixed(2) + " µs")
            .join(", "));
  $("context").innerHTML = esc(info.join(" · ")) + '<details><summary>Run evidence</summary>' +
      checks.map(x => '<p>' + esc(x) + '</p>').join("") + '<pre>' + esc(JSON.stringify(meta, null, 2)) +
      '</pre></details>';
  render();
}
function selected(key) {
  if (key in state.filters) return state.filters[key];
  if (state.view === "Patterns" && (key === "tier" || key === "mode")) {
    const first = key === "tier" ? "original" : "same";
    return [choices[key].includes(first) ? first : choices[key][0]].filter(Boolean);
  }
  return [];
}
function matching() {
  const active = Object.keys(facets).map(key => [key, selected(key)]).filter(([, v]) => v.length);
  const words = state.search.toLowerCase().trim().split(/\s+/).filter(Boolean);
  return records.filter(
      r => words.every(w => r.search.includes(w)) &&
          active.every(([key, vals]) => values(r, key).some(v => vals.includes(v))));
}
function renderFilters() {
  const open = new Set([...$("facets").querySelectorAll("details[open]")].map(el => el.dataset.facet));
  const chips = [];
  $("facets").innerHTML =
      Object.entries(facets)
          .map(([key, title]) => {
            const picked = selected(key);
            for (const value of picked)
              chips.push(
                  '<button class="chip" data-clear="' + key + '" data-value="' + esc(value) + '">' +
                  esc(title + " · " + pretty(key, value)) + ' ×</button>');
            return '<details class="facet" data-facet="' + key + '"' + (open.has(key) ? " open" : "") +
                '><summary>' + esc(title) + (picked.length ? ' (' + picked.length + ')' : '') + '</summary>' +
                choices[key]
                    .map(
                        v => '<label><input type="checkbox" data-key="' + key + '" value="' + esc(v) + '"' +
                            (picked.includes(v) ? " checked" : "") + '> ' + esc(pretty(key, v)) + '</label>')
                    .join("") +
                (!choices[key].length ? '<small>No recorded values</small>' : '') + '</details>';
          })
          .join("");
  if (state.search)
    chips.unshift('<button class="chip" data-clear="search">Search · ' + esc(state.search) + ' ×</button>');
  $("chips").innerHTML = chips.join("");
}
const pairKey = r => JSON.stringify([r.c.id, r.index]);
function group(rows, key) {
  const groups = new Map();
  for (const r of rows) {
    const k = key(r);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  return groups;
}
const caseName = r => r.c.lineage + " / " + r.c.variation;
const label = r => "C" + (r.index + 1) + " · " + r.v.backend + (r.v.cooperative_pick ? " · cooperative pick" : r.v.compiler_selected ? " · compiler pick" : "");
const condition = r => r.s.tiers.join(" / ") + " · " + pretty("mode", r.d.mode);
const jump = (r, text, cls = "open") =>
    '<button class="' + cls + '" data-jump="' + r.id + '">' + esc(text) + '</button>';
function casesView(rows) {
  const tr = [...group(rows, r => r.c).values()]
                 .map(items => {
                   const r = items[0];
                   return '<tr><td>' + jump(r, caseName(r)) + '<br><small>' + esc(r.c.family) +
                       '</small></td><td>' + tag(r.c.origin.source) + '<br><small>' +
                       esc(r.c.origin.relation) + '</small></td><td>' + esc(r.c.construction) +
                       '</td><td class="num">' + unique(items.map(pairKey)).length + '</td></tr>';
                 })
                 .join("");
  return panel(
      '<div class="section-head"><h2>Case index</h2></div>' +
      (tr ?
           '<div class="scroll"><table><thead><tr><th>Case</th><th>Seed source</th><th>Construction</th><th>Matching candidates</th></tr></thead><tbody>' +
               tr + '</tbody></table></div>' :
           empty("No cases match these filters.")));
}
function evidence(r) {
  const result = r.o.result;
  const lines = [r.v.id, "Status · " + result.status];
  if (r.v.cooperative_pick) lines.push("Selected by the cooperative planner");
  else if (r.v.compiler_selected) lines.push("Selected by the compiler");
  const contract = result.contract;
  lines.push("Contract verdict · " + (contract?.verdict || "Not assessed"));
  if (contract?.evidence) lines.push(contract.evidence);
  if (contract?.expected) lines.push("Expected (" + contract.basis + ") · " + contract.expected + " · " + contract.comparison);
  if (contract?.capability) lines.push("Capability · " + JSON.stringify(contract.capability));
  for (const region of contract?.regions || [])
    lines.push(region.verdict + " · reads " + region.reads.join(", ") + " · exports " + region.exports.join(", ") + " · " + region.evidence);
  if (r.v.policies.length) lines.push("Discovery policies · " + r.v.policies.join(" / "));
  for (const group of r.v.exports)
    for (const [value, uses] of Object.entries(group)) lines.push(value + " → " + uses.join(", "));
  if (result.counterexample) lines.push("Independent counterexample · " + JSON.stringify(result.counterexample));
  if (result.validation) lines.push("Numerical validation · " + result.validation);
  if (result.observed_backend) lines.push("Observed backend · " + result.observed_backend);
  if (result.semantics) lines.push(result.semantics.eligibility + " · " + result.semantics.reason);
  if (result.samples_us.length)
    lines.push("Rounds (µs) · " + result.samples_us.map(t => t.toFixed(3)).join(", "));
  if (result.repetitions) lines.push("Replays per round · " + result.repetitions.join(", "));
  if (result.paired_wins_vs_primitive != null && r.v.backend !== "primitive")
    lines.push(
        "Faster than primitive · " + result.paired_wins_vs_primitive + "/" + result.samples_us.length +
        " rounds");
  if (result.sweep_us)
    lines.push("Sweep per round (µs, excluded) · " + result.sweep_us.map(t => t.toFixed(2)).join(", "));
  if (result.status === "invalid") lines.push(...r.v.witnesses.map(w => w.join(" · ")));
  for (const key of ["reason", "fallback_reason", "witness"])
    if (result[key]) lines.push(typeof result[key] === "string" ? result[key] : JSON.stringify(result[key]));
  return '<details><summary>Evidence</summary><pre>' + esc(lines.join("\n")) + '</pre></details>';
}
function cell(r, matched) {
  if (!r) return '<td>—</td>';
  const {us, speed, kept, result} = r.o;
  const timing = us == null ? result.status :
                              us.toFixed(2) + " µs" + (speed == null ? "" : " · " + speed.toFixed(2) + "×");
  return '<td tabindex="-1" id="obs-' + r.id + '" class="measure ' + (kept ? "kept " : "") +
      (state.focus === r.id ? "focus-cell" : "") + '">' + esc(timing) +
      (us != null && result.status !== "validated" ? '<br>' + esc(result.status) : '') +
      (kept ? '<br><b>Retained</b>' : '') + (!matched ? '<br><small>Context</small>' : '') + evidence(r) +
      '</td>';
}
function cooperativeView(s, conditions) {
  if (!s.ablations.length) return "";
  const number = id => "C" + (s.candidates.findIndex(c => c.id === id) + 1);
  const decisions = Object.keys(conditions[0].policies).map(policy => {
    const cells = conditions.map(d => {
      const decision = d.policies[policy];
      const winners = decision.candidates.map(id => {
        const obs = d.observations[s.candidates.findIndex(c => c.id === id)];
        return number(id) + " · " + obs.us.toFixed(2) + " µs";
      });
      return "<td>" + esc([decision.status, ...winners].join(" · ")) + "</td>";
    });
    return "<tr><td>" + esc(policy) + "</td>" + cells.join("") + "</tr>";
  });
  const taskLines = Object.entries(s.tasks).map(([name,t]) => t.unknown ? name + " · unknown · " + t.unknown :
      name + " · (" + t.inputs.map((v,i)=>v+" "+t.input_types[i]).join(", ") + ") → " + t.output +
      " [" + t.shape.join(" × ") + "]\n" + t.device_source);
  const names = {scalar:"Scalar function", layout:"Input layout", uses:"External uses"};
  const ablations = s.ablations.map(a => names[a.fact] + " for " + a.value + " withheld · " +
      (a.missing.length ? "original schedule unavailable · " + a.missing.map(number).join(", ") : "all schedules still discoverable") +
      (a.conservative_exports?.length ? " · " + a.conservative_exports.length + " alternatives with extra exports" : ""));
  return '<h3>Policy comparison</h3><div class="scroll"><table><thead><tr><th>Enabled fusion</th>' +
      conditions.map(d=>"<th>"+esc(pretty("mode",d.mode))+"</th>").join("") +
      '</tr></thead><tbody>' + decisions.join("") + '</tbody></table></div>' +
      '<details><summary>Task contributions and metadata ablations</summary><pre>' +
      esc([...taskLines,"",...ablations].join("\n")) + '</pre></details>';
}
function detailView(rows) {
  const c = runs[state.run].cases[state.detail];
  const matches = rows.filter(r => r.c === c);
  const visible = new Set(matches), conditions = new Set(matches.map(r => r.d));
  let html = panel(
      '<button class="link" data-back>← Back to ' + esc(state.view.toLowerCase()) + '</button><h2>' +
      esc(c.lineage + " / " + c.variation) + '</h2><p>' +
      [c.origin.source, c.origin.relation, c.construction, c.family, c.eligibility, ...(c.unknowns === "Has unknown candidates" ? [c.unknowns] : [])].map(tag).join("") +
      '</p><p class="note">' + esc(c.origin.note) + '</p><p class="source">' +
      unique([c.reference, ...(c.pipeline_sites || [])]).map(esc).join('<br>') +
      '</p><small>' + esc([c.id, c.split].filter(Boolean).join(" · ")) + '</small>');
  if (!matches.length) return html + panel(empty("This case has no observations matching the filters."));
  html += '<label><input type="checkbox" id="all-candidates"' + (state.all ? " checked" : "") +
      '> Show all candidates in matching comparisons</label>';
  const context = records.filter(r => r.c === c && conditions.has(r.d));
  for (const [s, sizeRows] of group(context, r => r.s)) {
    const ds = unique(sizeRows.map(r => r.d)), ring = ds.find(d => d.ring)?.ring;
    const desc = [
      s.shape.join(" × "),
      s.bytes &&
          (s.bytes / 2 ** 20).toLocaleString(undefined, {maximumFractionDigits: 3}) + " MiB logical input",
      ring &&
          (ring.slots.toLocaleString() + " rotating slots · " +
           (ring.working_set_bytes / 2 ** 20).toFixed(1) + " MiB")
    ].filter(Boolean);
    let table = '<div class="scroll"><table><thead><tr><th>Candidate and operations</th>' +
        ds.map(d => '<th>' + esc(pretty("mode", d.mode)) + '<br>' + esc(d.ranking) + '</th>').join("") +
        '</tr></thead><tbody>';
    for (const items of group(sizeRows, r => r.index).values()) {
      const r = items[0];
      if (!state.all && r.v.backend !== "primitive" && !items.some(x => visible.has(x))) continue;
      const verdict = r.v.backend === "primitive" ? "" :
          '<div><small>Contract · ' + esc(r.o.result.contract?.verdict || "Not assessed") + '</small></div>';
      table += '<tr><td><strong>' + esc(label(r)) + '</strong><div class="layout">' + esc(r.v.layout) +
          '</div>' + r.v.kinds.map(tag).join("") + verdict + '</td>' +
          ds.map(d => {
              const obs = items.find(x => x.d === d);
              return cell(
                  obs && (state.all || visible.has(obs) || obs.v.backend === "primitive") ? obs : null,
                  visible.has(obs));
            }).join("") +
          '</tr>';
    }
    const compiler = ds.find(d => Object.keys(d.compiler).length)?.compiler;
    html += panel(
        '<h3>' + esc(s.tiers.join(" / ")) + '</h3><p class="note">' + esc(desc.join(" · ")) +
        '</p><details><summary>Primitive graph</summary><pre>' + esc(s.graph) + '</pre></details>' +
        (compiler ? '<details><summary>Compiler evidence</summary><pre>' +
                 esc(JSON.stringify(compiler, null, 2)) + '</pre></details>' :
                    '') +
        table + '</tbody></table></div>' + cooperativeView(s, ds));
  }
  return html;
}

function patternsView(rows) {
  let html = panel(
      '<h2>Fusion patterns</h2><p class="note">Each point is a validated fusion candidate. The dashed line marks its primitive baseline at 1×. Multi-kind candidates appear in each applicable group.</p>');
  if (!rows.length) return html + panel(empty("No comparisons match these filters."));
  const panels = new Map();
  for (const r of rows) {
    for (const tier of r.s.tiers.filter(t => !selected("tier").length || selected("tier").includes(t))) {
      const key = tier + " · " + pretty("mode", r.d.mode);
      if (!panels.has(key)) panels.set(key, []);
      panels.get(key).push(r);
    }
  }
  for (const [title, items] of panels) {
    const points =
        items.filter(r => r.v.backend !== "primitive" && r.o.result.status === "validated" && r.o.speed > 0);
    const limit = points.reduce((max, r) => Math.max(max, r.o.speed), 1.25) * 1.04;
    const comparisons = [...group(items, r => r.d).values()].map(g => g[0]);
    let charts = '<h3>Recorded decisions</h3><div class="breakdown">';
    const decisions = group(comparisons, r => r.d.ranking);
    for (const [status, ds] of decisions) {
      const key = title + "/" + status;
      charts += '<button class="outcome" data-decision="' + esc(key) + '" aria-pressed="' +
          (state.decision === key) + '" style="--portion:' + (100 * ds.length / comparisons.length) + '%">' +
          esc(status) + '<i></i><strong>' + ds.length + '</strong> comparisons</button>';
    }
    charts += '</div>';
    for (const [status, ds] of decisions) {
      if (state.decision === title + "/" + status)
        charts += ds.map(
                        r => '<div class="entry">' + jump(r, caseName(r) + " · " + r.s.shape.join(" × ")) +
                            '</div>')
                      .join("");
    }
    charts += '<h3>Speedup by fusion kind</h3>';
    if (!points.length) charts += empty("No validated fusion with a measured primitive baseline.");
    for (const kind of unique(points.flatMap(r => r.v.kinds))) {
      if (selected("kind").length && !selected("kind").includes(kind)) continue;
      const groupPoints = points.filter(r => r.v.kinds.includes(kind)).sort((a, b) => a.o.speed - b.o.speed);
      charts += '<details class="group" open><summary>' + esc(kind) + ' · ' + groupPoints.length +
          ' observations</summary><div style="--baseline:' + (100 / limit) + '%">';
      for (const r of groupPoints) {
        charts += '<button class="plot-row" data-jump="' + r.id + '" title="' + esc(r.v.layout) + '"><span>' +
            esc(caseName(r) + " · C" + (r.index + 1)) +
            '</span><span class="track" aria-hidden="true"><i class="dot ' + (r.o.speed < 1 ? "below" : "") +
            '" style="--point:' + (100 * r.o.speed / limit) + '%"></i></span><strong>' +
            r.o.speed.toFixed(2) + '×</strong></button>';
      }
      charts += '</div></details>';
    }
    html += panel(
        '<h2>' + esc(title) + '</h2><p class="note">' + comparisons.length +
        ' size-and-buffer comparisons · ' + points.length + ' validated fusion observations</p>' + charts);
  }
  return html;
}

function exceptionGroup(title, entries, unit) {
  const noun = entries.length === 1 ? unit.replace(/s$/, "") : unit;
  return '<details class="group"><summary>' + esc(title) + ' · ' + entries.length + ' ' + noun +
      '</summary>' + entries.join("") + '</details>';
}
function exceptionsView(rows) {
  const groups = [];
  const proposals = rows.filter(r => r.v.backend !== "primitive");
  const assessed = proposals.filter(r => r.o.result.contract);
  const distinct = rs => unique(rs.map(pairKey)).length;
  const known = assessed.filter(r => r.o.result.contract.verdict !== "unknown");
  const comparisonGroups = group(assessed, r => r.o.result.contract.comparison);
  const comparisonsText = ["false accept", "false reject", "unknown"].map(type => {
    const count = distinct(comparisonGroups.get(type) || []);
    return count + " " + type + (count !== 1 && type !== "unknown" ? "s" : "");
  }).join(" · ");
  const summary = assessed.length ? distinct(known) + " / " + distinct(proposals) +
      " case–candidate pairs have a definite verdict · " + comparisonsText : "Not assessed";
  const basis = [...group(assessed, r => r.o.result.contract.basis)].map(([key, items]) =>
      distinct(items) + " " + key + " proposals").join(" · ");
  for (const type of ["false accept", "false reject", "unknown"]) {
    const pairs = group(comparisonGroups.get(type) || [], pairKey);
    if (pairs.size) groups.push(exceptionGroup("Contract " + type, [...pairs.values()].map(([r]) =>
        '<div class="entry">' + jump(r, caseName(r) + " · " + label(r)) + '</div>'), "case–candidate pairs"));
  }
  const invalid = rows.filter(r => r.o.result.status === "invalid");
  for (const reason of unique(invalid.flatMap(r => r.reasons))) {
    if (selected("reason").length && !selected("reason").includes(reason)) continue;
    const pairs = group(invalid.filter(r => r.reasons.includes(reason)), pairKey);
    const entries = [...pairs.values()].map(items => {
      const r = items[0], witnesses = r.v.witnesses.filter(w => w[0] === reason).map(w => w[1]);
      return '<div class="entry">' + jump(r, caseName(r) + " · " + label(r)) + ' <span class="layout">' +
          esc(witnesses.join(", ") || r.o.result.reason) + '</span></div>';
    });
    groups.push(exceptionGroup(reason, entries, "case–candidate pairs"));
  }
  const other = rows.filter(r => !["validated", "invalid"].includes(r.o.result.status));
  for (const [status, items] of group(other, r => r.o.result.status)) {
    groups.push(exceptionGroup(
        status,
        items.map(
            r => '<div class="entry">' + jump(r, caseName(r) + " · " + label(r) + " · " + condition(r)) +
                ' ' +
                esc(r.o.result.reason || r.o.result.fallback_reason || JSON.stringify(r.o.result.witness) ||
                    "") +
                '</div>'),
        "observations"));
  }
  const comparisons = [...group(rows, r => r.d).values()].map(g => g[0]);
  for (const status of ["inconclusive", "no comparison"]) {
    const entries =
        comparisons.filter(r => r.d.ranking === status)
            .map(r => '<div class="entry">' + jump(r, caseName(r) + " · " + condition(r)) + '</div>');
    if (entries.length) groups.push(exceptionGroup(status, entries, "comparisons"));
  }
  const changed = [], uncertain = [];
  for (const items of group(comparisons, r => r.s).values()) {
    const decided = items.filter(r => ["winner", "tied"].includes(r.d.ranking));
    if (!decided.length) continue;
    const kept = r => r.d.observations.flatMap((o, i) => o.kept ? ["C" + (i + 1)] : []).join(", ");
    const different = unique(decided.map(kept)).length > 1;
    const unresolved = items.some(r => r.d.ranking === "inconclusive");
    if (!different && !unresolved) continue;
    const entry = '<div class="entry"><strong>' +
        esc(caseName(items[0]) + " · " + items[0].s.tiers.join(" / ")) + '</strong><br>' +
        items.map(r => jump(r, pretty("mode", r.d.mode) + " · " + (kept(r) || r.d.ranking))).join(" / ") +
        '</div>';
    if (different) changed.push(entry);
    if (unresolved) uncertain.push(entry);
  }
  return panel(
             '<h2>Exceptions</h2><h3>Shadow contract</h3><p>' + esc(summary) + '</p>' +
             (basis ? '<p class="note">' + esc(basis) + '</p>' : '') +
             '<p class="note">Structural rejections are counted once per case and candidate. Open an entry for its evidence.</p>' +
             (groups.join("") || empty("No exceptions match these filters."))) +
      panel('<h2>Across buffer modes</h2><p class="note">Recorded selections for the same graph and shape across the visible modes.</p>' +
            exceptionGroup("Different retained candidates", changed, "case sizes") +
            exceptionGroup("Decisive in one mode, inconclusive in another", uncertain, "case sizes"));
}
function render() {
  renderFilters();
  const rows = matching();
  const counts = [
    [unique(rows.map(r => r.c)).length, "Original cases"],
    [unique(rows.map(pairKey)).length, "Case–candidate pairs"],
    [unique(rows.map(r => r.d)).length, "Size-and-buffer comparisons"],
    [rows.length, "Candidate observations"]
  ];
  $("metrics").innerHTML =
      counts.map(([n, unit]) => '<div class="metric"><b>' + n.toLocaleString() + '</b>' + unit + '</div>')
          .join("");
  document.querySelectorAll("nav button").forEach(el => {
    if (el.dataset.view === state.view)
      el.setAttribute("aria-current", "page");
    else
      el.removeAttribute("aria-current");
  });
  $("content").innerHTML = state.detail ?
      detailView(rows) :
      {Cases: casesView, Patterns: patternsView, Exceptions: exceptionsView}[state.view](rows);
}
function changeFilter(key, value, checked) {
  const vals = new Set(selected(key));
  if (checked)
    vals.add(value);
  else
    vals.delete(value);
  state.filters[key] = [...vals];
  state.detail = null;
  state.decision = null;
  render();
}
document.addEventListener("change", event => {
  const el = event.target;
  if (el.id === "run")
    selectRun(el.value);
  else if (el.id === "all-candidates") {
    state.all = el.checked;
    render();
  } else if (el.dataset.key) {
    changeFilter(el.dataset.key, el.value, el.checked);
    [...$("facets").querySelectorAll("input")]
        .find(input => input.dataset.key === el.dataset.key && input.value === el.value)
        ?.focus();
  }
});
$("search").addEventListener("input", event => {
  state.search = event.target.value;
  state.detail = null;
  render();
});
document.addEventListener("click", event => {
  const b = event.target.closest("button");
  if (!b) return;
  if (b.dataset.view) {
    state.view = b.dataset.view;
    state.detail = null;
    state.decision = null;
  } else if (b.id === "reset") {
    Object.assign(state, {filters: {}, detail: null, search: "", decision: null});
    $("search").value = "";
  } else if ("clear" in b.dataset) {
    if (b.dataset.clear === "search") {
      state.search = "";
      $("search").value = "";
      state.detail = null;
    } else {
      changeFilter(b.dataset.clear, b.dataset.value, false);
      return;
    }
  } else if ("decision" in b.dataset) {
    state.decision = state.decision === b.dataset.decision ? null : b.dataset.decision;
  } else if ("jump" in b.dataset) {
    const r = records[Number(b.dataset.jump)];
    state.detail = r.c.id;
    state.focus = state.view === "Cases" ? null : r.id;
    state.all = false;
    render();
    const target = $("obs-" + state.focus);
    if (target) {
      target.focus();
      target.scrollIntoView({block: "center"});
    } else
      $("content").scrollIntoView({block: "start"});
    return;
  } else if ("back" in b.dataset) {
    state.detail = null;
    state.focus = null;
    render();
    $("content").scrollIntoView({block: "start"});
    return;
  } else
    return;
  render();
});
const runIds = Object.keys(runs).sort().reverse();
$("run").innerHTML = runIds.map(id => '<option>' + esc(id) + '</option>').join("");
if (runIds.length) selectRun(runIds[0]);
