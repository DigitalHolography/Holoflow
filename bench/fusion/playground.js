// Copyright 2026 Digital Holography Foundation
// SPDX-License-Identifier: Apache-2.0
"use strict";

const $ = id => document.getElementById(id);
const fmt = (n, digits=2) => Number.isFinite(n) ? n.toLocaleString("en-US", {maximumFractionDigits: digits}) : "—";
const integer = n => fmt(n, 0);
const pct = n => Number.isFinite(n) ? fmt(100*n, 1) + "%" : "—";
const fraction = (n, d) => d ? pct(n/d) : "—";
const signed = (n, digits=2) => Number.isFinite(n) ? (n > 0 ? "+" : "") + fmt(n, digits) : "—";
const change = n => Number.isFinite(n) ? signed((n-1)*100, 1) + "%" : "—";
const sci = n => Number.isFinite(n) ? (n === 0 ? "0" : n.toExponential(2)) : "—";
const metricValue = n => Number.isFinite(n) && n!==0 && Math.abs(n)<.0001 ? sci(n) : fmt(n,6);
const sum = values => values.reduce((a,b) => a+b, 0);
const count = (rows, fn) => rows.filter(fn).length;
const unique = list => [...new Set(list)];
const distinct = (rows, key) => unique(rows.map(r => r[key])).length;
const compact = rows => rows.filter(Number.isFinite);
const signedColor = ratio => !Number.isFinite(ratio) ? "" : ratio < .99 ? "good" : ratio > 1.01 ? "bad" : "";
const labels = {primitive: "Primitives", algebra: "Algebra only", fusion: "Original + fusion",
  heuristic: "Heuristic + fusion", both: "Both passes", handwritten: "Independent schedule"};
const outcomes = ["win", "tie", "uncertain", "loss", "missing"];
const palette = {win: "#00785f", tie: "#316fa8", uncertain: "#a26904", loss: "#bb4337", missing: "#71879a"};
const pageSize = 30;
const filterKeys = {
  compiler: [["lineage","Family"],["split","Split"],["size","Size"],["change","Form choice"],
    ["outcome","Seven rounds"],["status","Validation"],["device","GPU"],["shape","Shape"],
    ["dtype","Inputs"],["precision","Arithmetic"],["storage","Input layout"],["layout","Fusion layout"],
    ["cache","Cache"],["selected","Selected"],["groupChange","Region membership"],["fusedChange","Fused form"],
    ["backendKey","Backend"],["target","Research target"],["tailHistory","Tail history"],
    ["policy","Policy"],["series","Series"]],
  applications: [["run","Run"],["application","Application"],["source","Source"],["family","Family"],
    ["shape","Shape"],["status","Status"],["device","GPU"],["precision","Precision"],["io","I/O"]],
  registry: [["producer","Producer"],["consumer","Consumer"],["status","Status"],
    ["route","Execution"],["fusion","Fusion only"],["joint","Joint"],["timed","Timed"],["series","Series"]]
};

function median(list) {
  const values = compact(list).sort((a,b) => a-b);
  if (!values.length) return null;
  const i = values.length >> 1;
  return values.length % 2 ? values[i] : (values[i-1]+values[i])/2;
}

function el(tag, text, cls="") {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function box(cls) {return el("div", null, cls);}
function append(parent, ...items) {parent.append(...items); return parent;}
function button(text, fn, cls="") {
  const b = el("button", text, cls);
  b.type="button"; b.onclick=fn;
  return b;
}
function pill(text) {
  const cls = ["win","validated","within 5%"].includes(text) ? "good" :
              ["loss","failed","execution-error","validation-failed",">15%"].includes(text) ? "bad" :
              ["uncertain","inconclusive","unavailable","blocked","5–15%"].includes(text) ? "warn" : "";
  return el("span", text || "—", "pill " + cls);
}
function panel(title, subtitle="") {
  const p = append(box("panel"), el("h2", title));
  if (subtitle) p.append(el("p", subtitle));
  return p;
}
function card(label, value, footer, cls="") {
  return append(box("card"), el("div", label, "eyebrow"), el("div", value, "stat " + cls), el("p", footer));
}
function opt(label, options, selected, onChange, all="All") {
  const holder = el("label", label), select = el("select");
  const values = all ? ["", ...options] : options;
  // Keep the option value internal. Labels are text, including user-provided run names.
  values.forEach((v, i) => {
    const item = el("option", v === "" ? all : v);
    item.value=String(i); select.append(item);
  });
  select.selectedIndex = Math.max(0, values.indexOf(selected));
  if (selected && all) holder.className="chosen";
  select.onchange=() => onChange(values[select.selectedIndex]);
  return append(holder, select);
}
function table(headers, rows) {
  const t = el("table"), head = el("tr"), body=el("tbody");
  for (const header of headers) head.append(append(el("th"), header));
  for (const row of rows) {
    const tr=el("tr");
    for (const value of row) {
      const td=el("td");
      if (value instanceof Node) td.append(value);
      else td.textContent=value ?? "—";
      if (typeof value === "string" && value.length > 38) td.className="wrap";
      tr.append(td);
    }
    body.append(tr);
  }
  t.append(append(el("thead"), head), body);
  return append(box("scroll"), t);
}
function raw(title, data) {
  const d=append(el("details"), el("summary",title));
  d.ontoggle=() => {
    if (d.open && d.children.length === 1) d.append(el("pre", JSON.stringify(data,null,2)));
  };
  return d;
}
function compare(a,b) {
  if (typeof a === "number" && typeof b === "number") return a-b;
  return String(a).localeCompare(String(b), "en", {numeric:true});
}
function frequencies(values) {
  const m=new Map();
  for (const v of values) m.set(v, 1 + (m.get(v) || 0));
  return [...m].sort((a,b)=>b[1]-a[1]);
}
function fail(error) {
  $("error").hidden=false;
  $("error").textContent="Unable to open the evidence. Keep the report folder together and use a current browser. " + error;
}

// Gzip keeps the full compiler provenance and source graphs on disk. A
// file:// document can load local scripts without a fetch request or server.
async function unpack(text) {
  const string=atob(text), bytes=new Uint8Array(string.length);
  for (let i=0; i<string.length; ++i) bytes[i]=string.charCodeAt(i);
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return JSON.parse(await new Response(stream).text());
}
const pending=new Map(), loaded=new Map();
function part(i) {
  if (loaded.has(i)) return Promise.resolve(loaded.get(i));
  if (pending.has(i)) return pending.get(i).job;
  const script=el("script");
  const entry={script};
  entry.job=new Promise((resolve,reject) => {entry.resolve=resolve; entry.reject=reject;});
  pending.set(i,entry);
  script.onerror=() => {
    pending.delete(i); script.remove(); entry.reject(new Error("Missing detail shard " + i));
  };
  script.src="data/part-" + i + ".js";
  document.body.append(script);
  return entry.job;
}
window.studyPart=async (i,text) => {
  const entry=pending.get(i);
  if (!entry) return;
  try {
    const rows=await unpack(text);
    loaded.set(i,rows);
    if (loaded.size>2) loaded.delete(loaded.keys().next().value);
    entry.resolve(rows);
  } catch (e) {entry.reject(e);}
  finally {entry.script.remove(); pending.delete(i);}
};

let data, active, selectedRun="", selectedMetric="", page=0, sort="", descending=false;
let visible=[], filters={}, advanced=false, columns="Timing", modalVersion=0;
const tabs={compiler:"Compiler",registry:"Public pairs",applications:"Applications",runs:"Provenance"};
const title={compiler:"Fusion and algebra",registry:"Public NumPy pairs",applications:"Application and kernel trials",runs:"Evidence and protocol"};
const sub={
  compiler:"Did choosing among algebraic forms help when the fusion pass stayed the same?",
  registry:"Every ordered pair in the public C++ NumPy registry. Select a square to see its tested ports, settings and results.",
  applications:"Paired measurements supplied by application and isolated kernel studies. Select a metric to compare the two arms.",
  runs:"Each series retains its own hardware, workload, compiler build and measurement identity."
};
const metricKey=m => m.name + " (" + m.unit + ", " + (m.lower ? "lower" : "higher") + " is better)";
const filtered = (r, terms, choices) => terms.every(t=>r.search.includes(t)) &&
  Object.entries(choices).every(([k,v])=>!v || String(r[k] ?? "missing")===v);
const labelTarget = r => r.repeated || r.worst > 1.15 ? ">15%" : r.worst > 1.05 ? "5–15%" :
  r.comparisonGap || r.repeatGap ? "gap" : r.drift || r.unresolved ? "inconclusive" : r.worst != null ? "within 5%" :
  r.us == null ? "untimed" : r.policy==="heuristic" ? "heuristic only" : "screen";
function prepare() {
  for (const r of data.compiler) {
    r.target=labelTarget(r);
    r.tailHistory=r.repeated?"confirmed":r.unresolved?"needs repeat":r.reversed?"reversed":
                  r.worst!=null?"none":r.us==null?"untimed":"no joint comparison";
    r.backendKey=r.backends?.join(" · ") || (r.regions===0?"primitive tasks":"unreported");
    r.outcome=r.outcome || "missing";
    r.change=r.change || "unavailable";
  }
  for (const list of [data.compiler,data.registry,data.applications]) {
    for (const row of list) {
      row.search=Object.values(row).flat(2).filter(x=>typeof x==="string").join(" ").toLowerCase();
      if (row.metrics) row.search+=" " + row.metrics.map(metricKey).join(" ").toLowerCase();
    }
  }
  if (data.compiler.length) {
    const names=unique(data.compiler.map(r=>r.run));
    const priority = r => (r.series==="run"?100:0) + (r.cache!=="correctness"?40:0) +
                           (r.policy==="ablation"?20:0) + (r.split==="held-out"?10:0);
    const ranked=new Map();
    for (const r of data.compiler) if (!ranked.has(r.run)) ranked.set(r.run,priority(r));
    selectedRun=names.sort((a,b)=>ranked.get(b)-ranked.get(a))[0];
  }
  if (data.applications.length) {
    selectedMetric=frequencies(data.applications.flatMap(r=>r.metrics.map(metricKey)))[0]?.[0] || "";
  }
}
function selectTab(name) {
  active=name; page=0; sort=""; descending=false; advanced=false; filters={}; $("search").value="";
  $("title").textContent=title[name]; $("subtitle").textContent=sub[name]; $("nav").replaceChildren();
  for (const [k,v] of Object.entries(tabs)) {
    if (data[k].length) $("nav").append(button(v,()=>selectTab(k),k===name?"active":""));
  }
  $("controls").hidden=active==="runs";
  $("primary").replaceChildren();
  if (active==="compiler") {
    const names=unique(data.compiler.map(r=>r.run));
    $("primary").append(opt("Measurement series",names,selectedRun,v=>{
      selectedRun=v; selectTab("compiler");
    },"All series · separate summaries"));
  } else if (active==="applications") {
    const names=unique(data.applications.flatMap(r=>r.metrics.map(metricKey))).sort(compare);
    if (names.length) $("primary").append(opt("Metric", names, selectedMetric, v=>{
      selectedMetric=v; page=0; sort=""; render();
    },null));
  }
  buildFilters();
  render();
}
function subset() {
  return active==="compiler" && selectedRun ? data.compiler.filter(r=>r.run===selectedRun) : data[active];
}
function filter(key,value) {
  filters[key]=value; page=0; buildFilters(); render();
}
function buildFilters() {
  $("filters").replaceChildren(); $("advanced").replaceChildren();
  if (active==="runs") return;
  const base=subset(), spec=filterKeys[active];
  let total=0;
  for (const [key,label] of spec) {
    const options=unique(base.map(r=>String(r[key]??"missing"))).sort(compare);
    if (options.length<2 && !filters[key]) continue;
    const field=opt(label,options,filters[key] || "",v=>filter(key,v));
    $(total++<5?"filters":"advanced").append(field);
  }
  if (total>5) $("filters").append(button(advanced?"Fewer filters":"More filters",()=>{
    advanced=!advanced; buildFilters();
  }));
  $("advanced").hidden=!advanced;
}
function render() {
  $("dashboard").replaceChildren(); $("table").replaceChildren(); $("context").replaceChildren();
  if (active==="runs") {renderRuns(); return;}
  const base=subset(), terms=$("search").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  visible=base.filter(r=>filtered(r, terms, filters));
  if (active==="applications") {
    for (const row of visible) {
      const m = row.metrics.find(m=>metricKey(m)===selectedMetric);
      row.baseValue=m?.baseline; row.newValue=m?.candidate;
      row.gain=m?.gain; row.eligible=m?.eligible;
    }
  }
  const total=integer(visible.length)+" of "+integer(base.length)+" records";
  const applied=Object.values(filters).filter(Boolean);
  $("context").textContent=total+(applied.length?"   ·   "+applied.join("   ·   "):"");
  if (!visible.length) {
    $("dashboard").append(panel("No matching records","Try fewer filters or another search."));
    return;
  }
  if (active==="compiler") {
    if (selectedRun) renderCompiler(visible);
    else renderSeries(visible);
  }
  if (active==="applications") renderApplications(visible);
  if (active==="registry") renderRegistry(visible);
  renderTable();
}

function renderSeries(rows) {
  const p=panel("Independent series","Select a series to inspect individual comparisons. Runs with different builds or protocols stay separate.");
  const cohorts=unique(rows.map(r=>r.run));
  p.append(table(["Series","Evidence","Suite","Split","Cache","Cases","Validated","Choices","Changes","Wins"],cohorts.map(name=>{
    const group=rows.filter(r=>r.run===name), r=group[0];
    return [button(name,()=>{selectedRun=name; selectTab("compiler");},"link"),r.series,r.suite,r.split,r.cache,integer(group.length),
            integer(count(group,r=>r.status==="validated")),integer(count(group,r=>r.forms>1)),
            integer(count(group,r=>r.change==="changed")),integer(count(group,r=>r.change==="changed"&&r.outcome==="win"))];
  })));
  $("dashboard").append(p);
}

function renderCompiler(rows) {
  const dash=$("dashboard"), valid=rows.filter(r=>r.status==="validated");
  const timed=valid.filter(r=>Number.isFinite(r.us));
  const alternatives=valid.filter(r=>r.forms>1);
  const changed=valid.filter(r=>r.change==="changed");
  const changedTimed=changed.filter(r=>r.outcome!=="missing");
  const wins=count(changedTimed,r=>r.outcome==="win");
  const r=rows[0];
  $("context").append("   ·   "+[r.device,r.split,r.cache,r.policy].join("   ·   "));
  if (r.cache==="correctness" && r.baselineStatus) {
    const both=count(rows,c=>c.status==="validated" && c.baselineStatus==="validated");
    dash.append(el("div",integer(both)+" of "+integer(rows.length)+" configurations validated in both the current and pinned old compiler. These runs contribute correctness checks only.","note"));
  }
  if (r.series==="history") dash.append(el("div","Historical series. Its harness or validation protocol differs from the current study. These records remain isolated.","note"));
  if (r.series==="screen") dash.append(el("div","Exploratory screen. Supply the frozen candidate SHA-256 to certify held-out measurements.","note"));
  if (r.suite==="sensor") dash.append(el("div","Development calibration only. This suite varies input encoding, depth, normalization and callback permission. It contributes no held-out cases.","note"));
  if (r.policy==="joint-vs-handwritten") dash.append(el("div","Independent schedules. The two shorter preflight shapes are validated separately and excluded from the timing denominator.","note"));
  if (r.policy==="heuristic") {
    dash.append(el("div","Both passes use the frozen algebraic heuristic with fusion in this series. It has no joint search or held-out verdict.","note"));
    if (timed.length) dash.append(controlsTable(rows));
    dash.append(performance(rows));
    return;
  }
  const head=append(box("cards"),
    card("Validated cases",integer(valid.length)+" / "+integer(rows.length),integer(distinct(rows,"structure"))+" distinct structures"),
    card("Multiple forms",integer(alternatives.length),fraction(alternatives.length,rows.length)+" of all cases"),
    card("Changed selection",integer(changed.length),fraction(changed.length,alternatives.length)+" of choices · "+integer(distinct(changed,"structure"))+" structures"),
    card("Changed and faster",integer(wins)+" / "+integer(changedTimed.length),fraction(wins,rows.length)+" of all cases · 7 of 7 rounds","good"),
    card("Replay saving",changedTimed.some(r=>r.saving!=null)?signed(median(changedTimed.map(r=>r.saving)))+" µs":"—","Median among timed changes"),
    card("Compile difference",compact(valid.map(r=>r.compileDelta)).length?signed(median(valid.map(r=>r.compileDelta)))+" ms":"—","Joint minus frozen heuristic"));
  dash.append(head);
  const grid=box("grid");
  if (r.policy==="ablation") grid.append(decisions(rows,changed,valid.filter(r=>r.change==="unchanged")));
  grid.append(exploration(rows,valid,alternatives,changed));
  dash.append(grid);
  if (timed.length) dash.append(controlsTable(rows));
  if (r.cache!=="correctness") dash.append(targets(rows));
  dash.append(performance(rows));
}

function decisions(all, changed, unchanged) {
  const panelEl=panel("Matched replay outcomes","Joint selection against the frozen heuristic, with the same fusion pass in both arms.");
  for (const [label, group, state] of [["All configurations",all,""],["Different form",changed,"changed"],["Same form",unchanged,"unchanged"]]) {
    const track=box("barTrack");
    const text=append(box("trackLabel"),el("span",label),el("b",integer(group.length)));
    for (const o of outcomes) {
      const n=count(group,r=>r.outcome===o);
      if (!n) continue;
      const b=button(n/group.length>.08?integer(n):"",()=>{filters.change=state; filter("outcome",o);});
      b.style.setProperty("--color",palette[o]);
      b.style.width=pct(n/group.length);
      b.setAttribute("aria-label",label+" "+o+" "+n);
      track.append(b);
    }
    panelEl.append(text, track);
  }
  const legend=box("legend");
  for (const o of outcomes) {
    const b=button(o+" "+integer(count(all,r=>r.outcome===o)),()=>filter("outcome",o));
    b.style.setProperty("--color",palette[o]); legend.append(b);
  }
  panelEl.append(legend,el("p","Win or loss requires all seven ratios below 0.99 or above 1.01. Ties stay within the band every round. Mixed evidence is uncertain."));
  return panelEl;
}
function exploration(rows,valid,choices,changed) {
  const p=panel("From algebra to kernels","Distinct form IDs separate legal candidates. Fused IDs describe planned graphs. Region membership uses actual absorbed source nodes.");
  const sets=[["Examined fusion trials",r=>r.trials],["Legal algebraic forms",r=>r.forms],["Distinct fused graphs",r=>r.fused],
    ["Untimed legal forms",r=>r.unmeasured]];
  p.append(table(["Search","Total","Per case","Max"], sets.map(([k,fn])=>{
    const v=compact(valid.map(fn));
    return [k,v.length?integer(sum(v)):"—",v.length?fmt(sum(v)/v.length):"—",v.length?integer(Math.max(...v)):"—"];
  })));
  const countFused=count(rows,r=>r.fusedChange==="changed");
  const countGroup=count(rows,r=>r.groupChange==="changed");
  p.append(el("p",integer(countFused)+" fused graphs changed across candidates. "+integer(countGroup)+" measured region memberships changed against the heuristic."));
  const details=append(el("details"),el("summary","Structures, choices and pruning"));
  const removed=frequencies(valid.flatMap(r=>Object.values(r.pruned||{})));
  details.append(table(["Cases","Count","Structures","Ordered topologies"],[["All",rows],["Multiple forms",choices],["Changed form",changed]].map(([label,group])=>[label,integer(group.length),integer(distinct(group,"structure")),integer(distinct(group,"topology"))])));
  if (removed.length) details.append(table(["Candidate pruned or unavailable","Occurrences"],removed.map(([k,n])=>[k,integer(n)])));
  const selected=frequencies(valid.map(r=>r.selected || "no selection"));
  details.append(table(["Selected form","Cases"],selected.map(([k,n])=>[button(k,()=>filter("selected",k),"link"),integer(n)])));
  p.append(details);
  return p;
}
function controlsTable(rows) {
  const mode=rows[0].policy==="heuristic"?"heuristic":"joint";
  const p=panel("Measured controls","Negative changes mean shorter "+mode+" replay. Independent process comparisons use medians and never pair rounds across journals.");
  const entries=[];
  for (const k of ["primitive","algebra","fusion","heuristic","handwritten"]) {
    const valid=rows.filter(r=>r.medians?.[k]);
    if (!valid.length) continue;
    const gain=median(valid.map(r=>r.us/r.medians[k]));
    entries.push([labels[k],integer(valid.length),fmt(median(valid.map(r=>r.medians[k]))),fmt(median(valid.map(r=>r.us))),
      el("b",change(gain),signedColor(gain)), ...outcomes.slice(0,4).map(o=>integer(count(valid,r=>r.controls[k]===o)))]);
  }
  for (const [key,label] of [["baseline","Old heuristic + fusion"],["oldDefault","Old primitives"],["independent","Independent schedule"]]) {
    const valid=rows.filter(r=>r[key+"Us"]);
    if (!valid.length) continue;
    const gain=median(valid.map(r=>r[key+"Ratio"]));
    entries.push([label,integer(valid.length),fmt(median(valid.map(r=>r[key+"Us"]))),
      fmt(median(valid.map(r=>r[key+"Us"]*r[key+"Ratio"]))),el("b",change(gain),signedColor(gain)),"—","—","—","—"]);
  }
  p.append(table(["Control","Cases","Control µs",mode==="heuristic"?"Heuristic µs":"Joint µs","Median change","Wins","Ties","Uncertain","Losses"],entries));
  const anchors=rows.filter(r=>r.anchor);
  if (anchors.length) p.append(el("p",integer(count(anchors,r=>r.drift))+" of "+integer(anchors.length)+" cases have a same-binary joint anchor that differs by more than 5% between processes. Each case lists the original trial and all repeats."));
  return p;
}
function targets(rows) {
  const p=panel(rows[0].split==="held-out"?"Held-out family targets":"Measured family coverage",
    "A family meets the target when at least 31 of its 32 reserved rotating tile variants are within 5% of the fastest correct arm and no miss above 15% repeats. Credit requires a frozen build and two complete trials of the five compiler arms, old compiler and independent schedules.");
  const run=rows[0].run;
  const cases=new Map(data.compiler.filter(r=>r.run===run).map(r=>[r.id,r]));
  const groups=data.cohorts.filter(g=>g.run===run && rows.some(r=>r.lineage===g.lineage && r.size===g.size));
  p.append(table(["Family · size","Complete / required","Full repeats","Within 5%","Coverage","Misses","Median gap","Worst gap","Fastest at worst","Above 15%","Confirmed","Reversed","Needs repeat","Status"],
    groups.map(({lineage,size,target:t})=>{
      const worst=cases.get(t.worst);
      return [button(lineage+" · "+size,()=>{filters.size=size;filter("lineage",lineage);},"link"),
        integer(t.measured)+" / "+integer(t.required),integer(t.fullRepeatCases),integer(t.within),pct(t.fraction),integer(t.missed),
        change(t.median),worst?button(change(worst.worst),()=>openDetail(worst),"link"):"—",worst?.fastest,
        integer(t.tail),integer(t.confirmed),integer(t.reversed),integer(t.unresolved),
        el("b",t.status,t.status==="met"?"good":t.status==="miss"?"bad":"warn")];
    })));
  p.append(el("p","Filtering narrows the case list. Coverage uses the initial trial of each unfiltered cohort. Two trials above 15% against the same control confirm a miss, including two repeat trials. A single spike needs a later check. Missing controls prevent credit, while measured losses still count."));
  p.append(el("h3","Process drift and raw medians"),el("p","The verdict compares independent schedules to the joint arm in their own process. The raw comparison divides primary joint time by the fastest measured median across all controls. Anchor drift above 5% on any trial leaves a family inconclusive unless a miss was already established."));
  p.append(table(["Family · size","Anchor drift >5%","Raw within 5%","Raw median gap","Raw worst gap","Fastest at raw worst"],
    groups.map(({lineage,size,target:t})=>{
      const worst=cases.get(t.rawWorst);
      return [lineage+" · "+size,integer(t.drift),integer(t.rawWithin),change(t.rawMedian),
        worst?button(change(worst.rawWorst),()=>openDetail(worst),"link"):"—",worst?.rawFastest];
    })));
  return p;
}

function performance(rows) {
  const p=panel("Setup and precision","Observed compile and capture times include cache and arm-order effects. Error columns use the worst exported value per case over all checked replays.");
  const modes=unique(rows.flatMap(r=>Object.keys(r.medians||{})));
  const valid=rows.filter(r=>r.status==="validated"), changes=valid.filter(r=>r.change==="changed");
  const f=(values,suffix) => compact(values).length ? fmt(median(values),3)+suffix : "—";
  p.append(table(["Population","Cases","Compile","Capture + first launch","Total validation and timing","FP64 reference setup","Compile break-even","Setup break-even"],
    [["All validated",valid],["Changed form",changes]].map(([label,set])=>[label,integer(set.length),f(set.map(r=>r.compile)," ms"),
      f(set.map(r=>r.capture)," ms"),f(set.map(r=>r.seconds)," s"),f(set.map(r=>r.reference)," s"),
      integer(median(set.map(r=>r.compileBreakEven))),integer(median(set.map(r=>r.breakEven)))])));
  p.append(el("p","All costs are per-case medians. Estimated break-even launches divide additional compile time or full setup time by positive replay savings. Full setup includes capture and first launch. These estimates include uncertain comparisons. "+integer(modes.length)+" arms have replay timing."));
  const summary=valid.filter(r=>r.primitiveAbs!=null && r.bothAbs!=null);
  if (summary.length) {
    p.append(table(["Against FP64 / complex128","Median peak error","Worst peak error","Median relative L2","Worst relative L2"],["primitive","both"].map(k=>{
      const abs=compact(summary.map(r=>r[k+"Abs"])), rel=compact(summary.map(r=>r[k+"L2"]));
      return [labels[k],sci(median(abs)),sci(Math.max(...abs)),sci(median(rel)),sci(Math.max(...rel))];
    })));
    p.append(el("p",integer(count(summary,r=>r.bothAbs<r.primitiveAbs))+" cases reduced peak error and "+integer(count(summary,r=>r.bothAbs>r.primitiveAbs))+" increased it. Exact maps retain a second check with FP32 rounding at every operation."));
  }
  return p;
}

function renderApplications(rows) {
  const available=rows.filter(r=>r.eligible);
  const n=count(available,r=>r.gain>0), within=count(available,r=>r.gain>=-.05);
  $("dashboard").append(append(box("cards"),
    card("Comparisons",integer(rows.length),integer(distinct(rows,"family"))+" families"),
    card("Validated metric",integer(available.length),integer(rows.length-available.length)+" diagnostic or unavailable"),
    card("Improved",integer(n),fraction(n,available.length)+" of measured"),
    card("Within 5%",integer(within),fraction(within,available.length)+" of measured"),
    card("Validated",integer(count(rows,r=>r.status==="validated")),"Status assigned by the study")));
  $("dashboard").append(el("div","Only validated rows with a finite comparison and nonzero baseline count toward gains or the 5% threshold. Other rows are diagnostics. Positive gain means improvement.","note"));
}
function renderRegistry(rows) {
  const valid=rows.filter(r=>r.status==="validated");
  const colors={joined:"#00785f",separate:"#98c9d9",unsupported:"#d7e0e6",invalid:"#b8b2df",unknown:"#ce8820",failed:"#bb4337"};
  const category=r=>r.status==="validated"?(r.joint?"joined":"separate"):r.status;
  const dash=$("dashboard");
  if (rows.some(r=>r.series!=="current")) dash.append(el("div",rows.some(r=>r.series==="history")?
    "Historical registry results. Archived script hashes or pass controls differ from the current protocol.":
    "Registry screen. The candidate binary has not been pinned.","note"));
  dash.append(append(box("cards"),
    card("Ordered pairs",integer(rows.length),integer(distinct(rows,"producer"))+" producers"),
    card("Numerical witnesses",integer(valid.length),"Resident and finite execution"),
    card("Shared regions",integer(count(valid,r=>r.joint)),fraction(count(valid,r=>r.joint),valid.length)+" of validated pairs"),
    card("Inference rejections",integer(sum(rows.map(r=>r.probes))),"Individual port and dtype probes"),
    card("Open",integer(count(rows,r=>["failed","unknown"].includes(r.status))),"Unknown or failed")));
  const p=panel("Producer × consumer","One witness establishes a legal edge. Rejections cover the tested descriptors and ports. No claim extends to every possible parameter or shape.");
  const legend=box("legend");
  for (const k of Object.keys(colors)) {
    const b=button(k+" "+count(rows,r=>category(r)===k),()=>{
      if (k==="joined" || k==="separate") filter("joint",String(k==="joined"));
      else filter("status",k);
    });
    b.style.setProperty("--color",colors[k]); legend.append(b);
  }
  const hover=el("p","Move over a cell or use the keyboard to inspect its pair."); hover.id="pairHover";
  const names=unique(data.registry.map(r=>r.producer)).sort(compare);
  const matrix=box("matrix"), byKey=new Map(rows.map(r=>[r.pair,r]));
  matrix.style.gridTemplateColumns="140px repeat("+names.length+", 22px)";
  matrix.append(el("span",""),...names.map(n=>el("span",n,"vertical")));
  for (const a of names) {
    matrix.append(el("span",a));
    for (const b of names) {
      const pair=byKey.get(a+":"+b), cell=button("",()=>openDetail(pair));
      cell.disabled=!pair;
      cell.style.setProperty("--color",pair?colors[category(pair)]:"#899aa5");
      if (pair) {
        const description=a+" → "+b+" · "+category(pair)+" · "+(pair.reason||pair.backends.join(" + ")||pair.route);
        cell.onfocus=cell.onmouseenter=()=>{hover.textContent=description;};
        // An internal numeric id links the focusable cell to a plain text node.
        const text=el("span",description,"visuallyHidden"); text.id="pair-"+pair.chunk+"-"+pair.offset;
        cell.append(text);
      }
      matrix.append(cell);
    }
  }
  p.append(legend,hover,append(box("matrixScroll"),matrix));
  dash.append(p);
}
function renderRuns() {
  const dash=$("dashboard");
  dash.append(el("div","Inventory hashes include ordered exports, graph identities, family assignments and replay seeds. Compare timing within a series. Different hardware, binaries or protocols remain distinct.","note"));
  for (const run of data.runs) {
    const p=panel(run.name+" · "+run.role,[run.device,"driver "+run.driver,run.compiler,run.policy,run.cache].join(" · "));
    p.append(table(["Identity","Value"],[["Revision",run.commit],["Native binary",run.binary],["Source snapshot",run.native],
      ["Scripts",run.scripts],["Protocol",run.protocol],["Inventory",run.inventory.digest],["Manifest",run.run]].map(([k,v])=>[k,el("span",v,"code")])));
    p.append(raw("Build, target and inventory",run)); dash.append(p);
  }
}

function col(key,label,render=v=>v) {return {key,label,render};}
const trueFalse = v=>v==null?"—":v?"yes":"no";
const delta = x=>el("b",change(x),signedColor(x));
const idCell = (v,r)=>button(v,()=>openDetail(r),"link code");
const rowLayouts = {
  Timing: [col("shape","Shape"),col("change","Choice"),col("outcome","Outcome",pill),col("us","Both µs",v=>fmt(v)),
    col("ratio","vs heuristic",delta),col("saving","Saved µs",v=>signed(v)),col("compileDelta","Compile Δ ms",v=>signed(v,3)),
    col("compileBreakEven","Compile break-even",integer),col("breakEven","Setup break-even",integer),
    col("kernels","Kernels",integer),col("target","Target",pill)],
  Search: [col("trials","Trials"),col("forms","Forms"),col("fused","Fused IDs"),col("unmeasured","Untimed"),col("selected","Selected"),
    col("groupChange","Members"),col("layout","Layout"),col("regions","Regions"),col("bytes","Est. bytes",integer),
    col("launches","Est. launches",integer),col("kernels","Kernels"),col("backendKey","Backends")],
  Precision: [col("dtype","Inputs"),col("shape","Shape"),col("exports","Exports"),col("primitiveAbs","Primitive peak",sci),
    col("bothAbs","Both peak",sci),col("primitiveL2","Primitive L2",sci),col("bothL2","Both L2",sci),col("reference","Reference s",v=>fmt(v,4))],
  Costs: [col("operations","Ops"),col("layout","Layout"),col("compile","Compile ms",v=>fmt(v,3)),col("capture","Capture ms",v=>fmt(v,3)),
    col("compileDelta","Compile Δ ms",v=>signed(v,3)),col("memory","Ring MiB",v=>fmt(v/2**20,3)),
    col("reference","Reference s",v=>fmt(v,4)),col("seconds","Case s",v=>fmt(v,4))],
  Controls: [col("target","Target",pill),col("baselineStatus","Old compiler",pill),
    col("independentStatus","Independent",pill),col("worst","Anchored gap",delta),col("fastest","Fastest control"),
    col("rawWorst","Raw gap",delta),col("rawFastest","Raw fastest control"),col("drift","Drift >5%",trueFalse),
    col("supplement","Other runs"),col("baselineRatio","vs old heuristic",delta),col("oldDefaultRatio","vs old primitives",delta),
    col("independentRatio","vs independent",delta),col("anchor","Anchor drift",delta),col("repeats","Primary repeats"),
    col("baselineRepeats","Old repeats"),col("independentRepeats","Independent repeats"),col("fullRepeats","Full repeats"),
    col("repeated","Confirmed tail",trueFalse),
    col("reversed","Reversed",trueFalse),col("unresolved","Needs repeat",trueFalse)]
};
function availableColumns() {
  if (active==="applications") return [col("id","Configuration",idCell),col("application","Application"),col("family","Family"),
    col("shape","Shape"),col("source","Source"),col("precision","Precision"),col("io","I/O"),col("status","Status",pill),
    col("baseValue","Base",metricValue),col("newValue","Candidate",metricValue),
    col("gain","Gain",(v,r)=>el("b",pct(v),r.eligible?signedColor(1-v):"")),col("seconds","Duration s",v=>fmt(v))];
  if (active==="registry") return [col("pair","Ordered pair",idCell),col("status","Status",pill),col("route","Execution"),
    col("output","From port"),col("port","To port"),col("fusion","Fusion",trueFalse),col("joint","Joint",trueFalse),
    col("worst","Joint L2",sci),col("probes","Rejected ports"),col("backends","Selected hosts",v=>v?.join(" · ")),col("reason","Reason")];
  const leading=[col("id","Configuration",idCell),col("lineage","Family"),col("status","Status",pill)];
  if (!selectedRun) leading.splice(1,0,col("run","Series"));
  return [...leading,...rowLayouts[columns]];
}
function renderTable() {
  const block=box("panel");
  const heading=append(box("row"),el("h2","Evidence · "+integer(visible.length)));
  if (active==="compiler") heading.append(opt("Columns",Object.keys(rowLayouts),columns,v=>{
    columns=v; sort=""; page=0; renderTable();
  },null));
  const cols=availableColumns();
  const headers=cols.map(c=>button(c.label+(sort===c.key?(descending?" ↓":" ↑"):""),()=>{
    descending=sort===c.key?!descending:typeof visible.find(r=>r[c.key]!=null)?.[c.key]==="number";
    sort=c.key; page=0; renderTable();
  }));
  const items=visible.slice();
  if (sort) items.sort((a,b)=>{
    const x=a[sort],y=b[sort];
    if (x==null||y==null) return Number(x==null)-Number(y==null);
    return compare(x,y)*(descending?-1:1);
  });
  const start=page*pageSize, end=Math.min(start+pageSize,items.length);
  const pager=box("pager"), prev=button("Previous",()=>{--page;renderTable();}), next=button("Next",()=>{++page;renderTable();});
  prev.disabled=!page;next.disabled=end>=items.length;
  pager.append(el("p",integer(start+1)+"–"+integer(end)+" of "+integer(items.length)),prev,next);
  const listed=items.slice(start,end).map(r=>cols.map(c=>c.render(r[c.key],r)));
  block.append(heading,table(headers,listed),pager);
  $("table").replaceChildren(block);
}

function graphPanel(caseInfo) {
  const x=caseInfo.x, info=panel("Requested graph","Exports in order · "+x.outputs.join(" → ")+"   ·   Input seed "+x.input_seed);
  const inputs=Object.entries(x.inputs).map(([name,d])=>[name,d.dtype,d.shape.join(" × "),d.strides.join(", "),
    (x.constants||[]).includes(name)?"fixed":"changed",d.values]);
  info.append(table(["Input","Type","Shape","Byte strides","Replay","Fixture"],inputs));
  info.append(table(["Operation","Type","From output → input port","Attributes"],
    Object.entries(x.graph.nodes).map(([name,d])=>{
      const ports=x.graph.edges.filter(e=>e.to===name).sort((a,b)=>a.in-b.in).map(e=>e.from+"["+e.out+"] → "+e.in);
      return [name,d.type,ports.join("   ·   "),JSON.stringify(d.params)];
    })));
  info.append(raw("Graph metadata and accuracy gates",caseInfo));
  return info;
}
function recordPanel(record,label) {
  const p=panel(label);
  if (!record) {p.append(el("p","No journal row. The configuration remains in the denominator.")); return p;}
  if (!record.passed) p.append(el("div",record.reason||"A validation or execution gate failed. Inspect the raw evidence.","note"));
  p.append(el("p",[record.started || "—",fmt(record.seconds,4)+" s",integer(record.slots)+" slots",integer(record.slot_bytes)+" logical bytes per slot"].join("   ·   ")));
  const arms=Object.entries(record.results||{});
  p.append(table(["Arm","Status","Compile ms","Capture + first ms","Kernels","Median µs","Replay means µs"],
    arms.map(([k,a])=>[labels[k]||k,pill(a.status),fmt(a.compile_ms,3),fmt(a.capture_launch_ms,3),integer(a.kernels),
      fmt(median(a.samples_us||[]),3),(a.samples_us||[]).map(t=>fmt(t,3)).join(", ")||"—"])));
  const report=record.results?.both?.compiler?.joint_selection;
  if (report) {
    p.append(el("h3","Candidate search · selected "+report.selected),el("p","Estimated score adds "+integer(report.launch_bytes)+" bytes per launch to estimated traffic. These are compiler estimates."));
    p.append(table(["Candidate","Form ID","Fused ID","Bytes","Launches","Score","Regions","Search µs"],report.forms.map(f=>[
      f.label,el("span",f.id,"code"),el("span",f.fused_id,"code"),integer(f.bytes),f.launches,integer(f.score),f.regions,fmt(f.fusion_us)])));
    for (const [label,reason] of Object.entries(report.pruned||{})) p.append(el("p",label+" · "+reason));
  }
  const stages=record.results?.both?.compiler?.stages||[];
  if (stages.length) {
    p.append(el("h3","Physical stages of the selected graph"));
    p.append(table(["Stage","Implementation","Backend","Callback","Source operations","Algorithm"],
      stages.map(s=>[s.name,s.kind,s.backend,s.callback_status,s.settings?.absorbed?.join(", "),s.algorithm])));
  }
  const metrics=[];
  for (const [arm,row] of arms) {
    for (const [label,values] of Object.entries(row.fp64_errors||{})) {
      for (const [output,v] of Object.entries(values))
        metrics.push([labels[arm] || arm,label,output,integer(v.finite)+" / "+integer(v.count),
          sci(v.peak),sci(v.max_abs),sci(v.rmse),sci(v.relative_l2),sci(v.bias_real),sci(v.bias_imag)]);
    }
  }
  if (metrics.length) {
    const d=append(el("details"),el("summary","FP64 errors by replay and export · "+metrics.length+" measurements"));
    d.append(el("p","Bias is observed minus reference. A zero reference norm has undefined relative L2."),
      table(["Arm","Replay","Export","Finite","Reference peak","Absolute error","RMSE","Relative L2","Real bias","Imag. bias"],metrics));
    p.append(d);
  }
  if (record.checks) p.append(raw("Separate preflight validations",record.checks));
  p.append(raw("Full compiler record and timing samples",record));
  return p;
}
async function openDetail(r) {
  const token=++modalVersion, dialog=$("detail"), area=$("detailBody");
  $("detailLabel").textContent=r.run+"  /  "+r.id;
  $("detailTitle").textContent=[r.lineage||r.pair||r.family,r.shape].filter(Boolean).join("   ·   ");
  area.replaceChildren(el("p","Reading the local detail shard…"));
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop=0;
  try {
    const item=(await part(r.chunk))[r.offset];
    if (token!==modalVersion) return;
    area.replaceChildren();
    if (active==="compiler") {
      area.append(graphPanel(item.case),recordPanel(item.primary,"Primary measurement"));
      if (r.comparisons) {
        const t=panel("Matched controls by trial","Anchored gaps use the joint replay within the independent process. Raw gaps always use the primary process. Old compiler timings use the matched primary trial for both.");
        const controls = r.trialsByProcess.flatMap((p,i)=>Object.entries(p.comparisons).map(([name,value])=>{
          const [source,key]=name.split(":"), arm=source==="old"?p.baseline:p[source];
          return [i?"Repeat "+i:"Initial",name,fmt(arm[key],3),fmt(p.primary.both,3),
            fmt(source==="independent"?p.independent.both:p.primary.both,3),delta(value),delta(p.rawComparisons[name]),
            source==="independent"?change(p.anchor):"—",r.tails[name]||"—"];
        }));
        t.append(table(["Trial","Control","Control µs","Primary µs","Anchor µs","Anchored gap","Raw gap","Anchor drift","Tail history"],controls),
          raw("All process medians and ratios",r.trialsByProcess));
        area.append(t);
      }
      for (const s of item.supplements) {
        const panelEl=recordPanel(s.record,s.type+" · separate process");
        panelEl.append(el("p","Manifest "+s.run,"code"));
        area.append(panelEl);
      }
    } else if (active==="applications") {
      const p=panel(r.application+" · "+r.status,[r.device,r.source,r.precision,r.io].join("   ·   "));
      p.append(table(["Metric","Unit",r.baseline,r.candidate,"Preferred"],r.metrics.map(m=>[
        m.name,m.unit,metricValue(m.baseline),metricValue(m.candidate),m.lower?"lower":"higher"])));
      p.append(raw("Measurement arms, observations and trial details",item));
      area.append(p);
    } else {
      const row=item.evidence, p=panel(row.pair+" · "+row.status,row.reason||"Direct producer port "+row.producer_port+" → consumer port "+row.consumer_port);
      if (row.policies) p.append(table(["Policy","Fused","Backends","Checks","Kernels","Compile ms","Max abs","Relative L2"],
        Object.entries(row.policies).map(([k,v])=>[k,trueFalse(v.pair_fused),v.backends.join(", "),integer(v.checks),
          integer(v.kernels),fmt(v.compile_ms,3),sci(v.max_abs),sci(v.max_rel_l2)])));
      if (row.rejections) p.append(table(["From","To","Type","Shape","Reason"],row.rejections.map(v=>
        [v.producer_port,v.consumer_port,v.dtype,v.shape.join(" × "),v.reason])));
      p.append(raw("Fixture, evidence and run identity",item)); area.append(p);
    }
  } catch(e) {area.replaceChildren(el("p","Unable to read detail. "+e));}
}
window.studyIndex=async source=>{
  try {
    data=await unpack(source);
    prepare();
    $("close").onclick=()=>$("detail").close();
    $("reset").onclick=()=>selectTab(active);
    $("search").oninput=()=>{page=0;render();};
    selectTab(Object.keys(tabs).find(k=>data[k].length));
  } catch(e) {fail(e);}
};
