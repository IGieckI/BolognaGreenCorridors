const BOLOGNA_CENTER = [44.4949, 11.3426];

const map = L.map("map", { preferCanvas: true, zoomControl: false }).setView(BOLOGNA_CENTER, 13);
L.control.zoom({ position: "bottomright" }).addTo(map);

// Esri rather than CARTO: the CARTO basemap CDN now stamps "API KEY REQUIRED"
// onto keyless tiles and still returns them with HTTP 200, so Leaflet draws the
// watermark instead of failing. Light Gray rather than Dark Gray because the
// dark canvas is a deliberately featureless backdrop -- its streets sit at
// 1.06:1 against their own ground, so no amount of dimming reveals a city.
// Esri's tile path is {z}/{y}/{x} (y before x), has no {s} subdomains or {r}
// retina variant. maxNativeZoom is 16 because that is where this layer's cache
// ends -- past it Esri returns a "Map data not yet available" placeholder with
// HTTP 200 rather than a 404, so Leaflet cannot detect the gap on its own. At
// 16 it upscales the deepest real tile instead, and the vector overlays stay
// crisp at every zoom regardless.
L.tileLayer("https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
  attribution: '&copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors',
  maxZoom: 20,
  maxNativeZoom: 16,
}).addTo(map);

const canvasRenderer = L.canvas({ padding: 0.5 });

// One palette for the whole map, so the sidebar swatches and the map can't
// drift apart. Cool + desaturated for what is already there (the city, its
// junctions, the greenery), saturated for what the model proposes to change.
// Tuned against two opposite grounds at once: the #efefef basemap and the
// #11151c sidebar the swatches sit on, so every colour is a mid-tone -- darker
// would vanish in the legend, lighter would vanish on the map. Contrast rises
// monotonically from base (2.0:1, recedes) to plan (5.3:1, dominates).
const PALETTE = {
  base: "#8fa0b5", // the untouched street network: edges and nodes share it
  node: "#7d8fa6",
  candidate: "#2563eb", // may be paid for (m_e = 1)
  free: "#15803d", // already green enough to cost nothing
  park: "#0f766e", // teal, so a park never reads as a free edge
  terminal: "#b45309",
  square: "#ea580c", // excluded: crosses a large square
  building: "#9333ea", // excluded: crosses a building footprint
  plan: "#c2005f", // proposed corridors: the stretches the budget actually buys
  planFree: "#15803d", // ...and the already-green stretches they route through for free
  planCasing: "#ffffff",
};

const PLAN_STYLE = { color: PALETTE.plan, weight: 4, opacity: 1 };
// A corridor is not uniformly expensive: where it runs along an edge that is
// already green (g_e >= gamma) it costs nothing, so that stretch is drawn in
// the free-edge green and dashed. Same weight and casing as the bought part --
// it is still the plan -- but it reads as "already there" rather than "bought".
const PLAN_FREE_STYLE = { color: PALETTE.planFree, weight: 4, opacity: 1, dashArray: "6,5" };
// A light casing under the magenta so a corridor stays readable wherever it
// runs -- over parks, over the free-edge layer, over dense junctions.
const PLAN_CASING_STYLE = { color: PALETTE.planCasing, weight: 8, opacity: 0.9 };
const EXCLUDED_STYLE = { weight: 1.6, opacity: 0.85, dashArray: "3,4" };

const layers = {
  // The excluded edges live in their own layers, so the base network filters
  // them out rather than drawing them twice in the wrong colour.
  network: L.geoJSON(null, {
    renderer: canvasRenderer,
    filter: (f) => !f.properties.excluded_by,
    style: { color: PALETTE.base, weight: 1, opacity: 0.85 },
  }),
  nodes: L.layerGroup(),
  candidates: L.geoJSON(null, {
    renderer: canvasRenderer,
    filter: (f) => f.properties.m_e === 1,
    style: { color: PALETTE.candidate, weight: 1.3, opacity: 0.7 },
  }),
  free: L.geoJSON(null, {
    renderer: canvasRenderer,
    filter: (f) => f.properties.free,
    style: { color: PALETTE.free, weight: 1.5, opacity: 0.85 },
  }),
  squares: L.geoJSON(null, {
    renderer: canvasRenderer,
    filter: (f) => f.properties.excluded_by === "square",
    style: { color: PALETTE.square, ...EXCLUDED_STYLE },
  }),
  buildings: L.geoJSON(null, {
    renderer: canvasRenderer,
    filter: (f) => f.properties.excluded_by === "building",
    style: { color: PALETTE.building, ...EXCLUDED_STYLE },
  }),
  parks: L.geoJSON(null, {
    style: { color: PALETTE.park, weight: 1, fillColor: PALETTE.park, fillOpacity: 0.22 },
    onEachFeature: (f, l) => l.bindPopup(`<b>${f.properties.nome || "Green area"}</b><br/>q_p = ${f.properties.q_p}`),
  }),
  terminals: L.geoJSON(null, {
    pointToLayer: (f, latlng) => L.circleMarker(latlng, { radius: 3, color: PALETTE.terminal, fillColor: PALETTE.terminal, fillOpacity: 0.95, weight: 0 }),
  }),
  planCasing: L.geoJSON(null, { renderer: canvasRenderer, style: PLAN_CASING_STYLE }),
  planFree: L.geoJSON(null, { renderer: canvasRenderer, style: PLAN_FREE_STYLE }),
  plan: L.geoJSON(null, { renderer: canvasRenderer, style: PLAN_STYLE }),
};

layers.network.addTo(map);
layers.free.addTo(map);
layers.squares.addTo(map);
layers.buildings.addTo(map);
layers.parks.addTo(map);
layers.planCasing.addTo(map);
layers.planFree.addTo(map);
layers.plan.addTo(map);

const layerToggleIds = {
  network: "layer-network",
  nodes: "layer-nodes",
  candidates: "layer-candidates",
  free: "layer-free",
  parks: "layer-parks",
  terminals: "layer-terminals",
  plan: "layer-plan",
};

for (const [key, id] of Object.entries(layerToggleIds)) {
  const el = document.getElementById(id);
  el.addEventListener("change", async () => {
    if (!el.checked) {
      map.removeLayer(layers[key]);
      if (key === "plan") {
        map.removeLayer(layers.planCasing);
        map.removeLayer(layers.planFree);
      }
      return;
    }
    if (key === "nodes") await loadNodes();
    layers[key].addTo(map);
    if (key === "plan") {
      layers.planCasing.addTo(map).bringToBack();
      layers.planFree.addTo(map);
    }
  });
}

// The two exclusion rules: checked means "draw these edges, and let the solver
// fund them"; unchecked hides them and drops every corridor that needs work on
// one (see eligible_pool in app.py).
const exclusionToggles = { squares: "excl-squares", buildings: "excl-buildings" };

for (const [key, id] of Object.entries(exclusionToggles)) {
  const el = document.getElementById(id);
  el.addEventListener("change", () => {
    if (el.checked) layers[key].addTo(map);
    else map.removeLayer(layers[key]);
  });
}

const includeSquares = () => document.getElementById("excl-squares").checked;
const includeBuildings = () => document.getElementById("excl-buildings").checked;

// 24k dots is a lot to draw for a layer that starts off, so the payload is
// only fetched the first time someone asks for it.
let nodesLoaded = false;
async function loadNodes() {
  if (nodesLoaded) return;
  const points = await fetchJSON("/api/nodes");
  for (const [x, y] of points) {
    layers.nodes.addLayer(
      L.circleMarker([y, x], { renderer: canvasRenderer, radius: 1.2, color: PALETTE.node, fillColor: PALETTE.node, fillOpacity: 0.55, weight: 0 })
    );
  }
  nodesLoaded = true;
}

let edgeLayerIndex = {}; // id -> leaflet layer, for highlighting the plan without re-adding a whole geojson

async function fetchJSON(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`${url} -> ${res.status}`);
  return res.json();
}

// Draw an edge-id list as the current plan. Split by what it cost: the free
// stretches carry c_e = 0 (and micro_e = 0), so they move neither the budget
// nor the benefit -- drawing them in the same magenta as the bought stretches
// made a plan look far bigger than the money behind it.
function renderPlan(edgeIds) {
  layers.plan.clearLayers();
  layers.planFree.clearLayers();
  layers.planCasing.clearLayers();
  const idSet = new Set(edgeIds);
  let boughtCount = 0;
  let freeCount = 0;
  let boughtCost = 0;
  for (const id of idSet) {
    const l = edgeLayerIndex[id];
    if (!l) continue;
    const isFree = l.feature.properties.free;
    layers.planCasing.addLayer(L.geoJSON(l.feature, { style: PLAN_CASING_STYLE }));
    if (isFree) {
      layers.planFree.addLayer(L.geoJSON(l.feature, { style: PLAN_FREE_STYLE }));
      freeCount += 1;
    } else {
      layers.plan.addLayer(L.geoJSON(l.feature, { style: PLAN_STYLE }));
      boughtCount += 1;
      boughtCost += l.feature.properties.c_e || 0;
    }
  }
  layers.planCasing.bringToFront();
  layers.planFree.bringToFront();
  layers.plan.bringToFront();
  return { boughtCount, freeCount, boughtCost, idSet };
}

// Every edge layer is rebuilt from scratch, because gamma changes which edges
// are free and what they cost -- the payload is not the same between pools.
async function loadEdges() {
  for (const key of ["network", "candidates", "free", "squares", "buildings"]) {
    layers[key].clearLayers();
  }
  edgeLayerIndex = {};
  const edgesData = await fetchJSON("/api/edges");
  layers.network.addData(edgesData);
  layers.candidates.addData(edgesData);
  layers.free.addData(edgesData);
  layers.squares.addData(edgesData);
  layers.buildings.addData(edgesData);
  // Both orientations: the graph is undirected, but a corridor stores each edge
  // in the order its path traverses it, so ~half of a solve's edge_ids come back
  // as "v_u_k" against the "u_v_k" /api/edges emitted -- keying only one way
  // silently dropped half of every plan from the map.
  for (const layer of [layers.network, layers.squares, layers.buildings]) {
    layer.eachLayer((l) => {
      const [u, v, k] = l.feature.properties.id.split("_");
      edgeLayerIndex[`${u}_${v}_${k}`] = l;
      edgeLayerIndex[`${v}_${u}_${k}`] = l;
    });
  }
}

function setMetrics(m) {
  const el = document.getElementById("metrics");
  if (!m) {
    el.innerHTML = "";
    return;
  }
  // A missing figure reads as an em dash, not as zero: the alpha sweep reports
  // welfare per alpha but not the shape of each plan, and "0.0 km" would be a
  // claim rather than a gap.
  const has = (v) => v !== null && v !== undefined && !Number.isNaN(v);
  const or = (v, f) => (has(v) ? f(v) : null);
  const items = [
    ["Cost", or(m.cost, (v) => v.toFixed(0))],
    ["Benefit", or(m.total_benefit, (v) => v.toFixed(2))],
    ["Corridors", has(m.n_corridors) ? m.n_corridors : null],
    ["Length (km)", or(m.total_length_m, (v) => (v / 1000).toFixed(1))],
    ["Shared %", or(m.shared_edge_cost_share, (v) => (v * 100).toFixed(0) + "%")],
    ["Gini (levels)", or(m.gini_levels, (v) => v.toFixed(3))],
    ["Free-edge %", or(m.mean_free_edge_share, (v) => (v * 100).toFixed(0) + "%")],
  ];
  el.innerHTML = items
    .map(([lbl, num]) => `<div class="metric"><div class="num">${num ?? "&mdash;"}</div><div class="lbl">${lbl}</div></div>`)
    .join("");
}

let currentMode = "greedy";

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
    const isGreedy = currentMode === "greedy";
    document.getElementById("alpha").disabled = !isGreedy;
    document.getElementById("lambda").disabled = !isGreedy;
    document.getElementById("alpha-control").style.opacity = isGreedy ? 1 : 0.4;
    document.getElementById("lambda-control").style.opacity = isGreedy ? 1 : 0.4;
  });
});

const alphaInput = document.getElementById("alpha");
const alphaValue = document.getElementById("alpha-value");
alphaInput.addEventListener("input", () => (alphaValue.textContent = parseFloat(alphaInput.value).toFixed(2)));

const lambdaInput = document.getElementById("lambda");
const lambdaValue = document.getElementById("lambda-value");
lambdaInput.addEventListener("input", () => (lambdaValue.textContent = parseFloat(lambdaInput.value).toFixed(2)));

const budgetInput = document.getElementById("budget");
const budgetValue = document.getElementById("budget-value");
budgetInput.addEventListener("input", () => (budgetValue.textContent = Math.round(parseFloat(budgetInput.value))));

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function pollJob(jobId, onProgress) {
  while (true) {
    const job = await fetchJSON(`/api/solve/status/${jobId}`);
    if (job.status === "done") return job.result;
    if (job.status === "error") throw new Error(job.error || "solve failed");
    if (job.status === "not_found") throw new Error("job not found (server restarted?)");
    onProgress(job.progress);
    await sleep(350);
  }
}

async function solve() {
  const btn = document.getElementById("solve-btn");
  const status = document.getElementById("solve-status");
  btn.disabled = true;
  status.textContent = "Solving…";
  status.className = "hint";
  try {
    const body = {
      mode: currentMode,
      alpha: parseFloat(alphaInput.value),
      budget: parseFloat(budgetInput.value),
      lambda: parseFloat(lambdaInput.value),
      include_squares: includeSquares(),
      include_buildings: includeBuildings(),
    };
    // Returns almost instantly with a job id -- the actual solve runs in a
    // background thread server-side and can take anywhere from a couple
    // seconds to a couple minutes for a large budget (greedy re-scores every
    // remaining corridor every round; see selection.py::greedy's docstring).
    const { job_id } = await fetchJSON("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    const data = await pollJob(job_id, (progress) => {
      if (progress && progress.round) {
        const pct = progress.budget ? Math.min(100, Math.round((100 * progress.cost) / progress.budget)) : 0;
        status.textContent = `Solving… round ${progress.round}, ${progress.n_selected} corridors funded (${pct}% of budget used)`;
      } else {
        status.textContent = "Solving…";
      }
    });

    setMetrics(data.metrics);

    const { boughtCount, freeCount, boughtCost, idSet } = renderPlan(data.edge_ids);

    if (data.n_pool === 0) {
      // Not a failure: every corridor in the pool needs work on an edge whose
      // rule is switched off, so there is nothing left that may be funded.
      status.textContent = "No corridor can be built with those exclusions — the whole pool needs work on the edges you switched off.";
      status.className = "hint error";
    } else {
      const poolNote = data.n_pool < data.n_pool_total ? ` (${data.n_pool} of ${data.n_pool_total} corridors eligible)` : "";
      // "N edges funded" counted the free stretches as purchases, which is how
      // a 3201-euro plan came to look like 6684 bought edges.
      const freeNote = freeCount ? `, ${freeCount} already-green carried along free` : "";
      status.textContent = `Done — ${boughtCount} edges bought for ${Math.round(boughtCost).toLocaleString()}${freeNote}${poolNote}.`;
      status.className = "hint ok";
    }
  } catch (err) {
    status.textContent = "Solve failed: " + err.message;
    status.className = "hint error";
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("solve-btn").addEventListener("click", solve);

function paintSwatches() {
  for (const el of document.querySelectorAll("[data-swatch]")) {
    el.style.background = PALETTE[el.dataset.swatch];
  }
}

let currentMeta = null;

// ---------------------------------------------------------------- gamma
// gamma is not a solve parameter: it decides which edges are free, which
// changes what a corridor costs and so where it was routed. Each percentile
// has its own pre-generated pool, and switching swaps the whole thing.
function renderGammaButtons(meta) {
  const box = document.getElementById("gamma-buttons");
  const available = meta.gammas_available || [meta.gamma_percentile];
  document.getElementById("gamma-value").textContent = meta.gamma.toFixed(3);
  box.innerHTML = "";
  for (const p of available) {
    const btn = document.createElement("button");
    btn.className = "mode-btn" + (p === meta.gamma_percentile ? " active" : "");
    btn.textContent = `p${p}`;
    btn.addEventListener("click", () => switchGamma(p));
    box.appendChild(btn);
  }
  if (available.length < 2) {
    const note = document.createElement("span");
    note.className = "muted";
    note.textContent = " only p" + meta.gamma_percentile + " built";
    box.appendChild(note);
  }
}

async function switchGamma(percentile) {
  if (!currentMeta || percentile === currentMeta.gamma_percentile) return;
  const status = document.getElementById("solve-status");
  status.textContent = `Loading the \u03b3 p${percentile} pool\u2026`;
  status.className = "hint";
  setBusy(true);
  try {
    await fetchJSON("/api/gamma", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ percentile }),
    });
    const meta = await fetchJSON("/api/meta");
    currentMeta = meta;
    renderGammaButtons(meta);
    document.getElementById("about-text").innerHTML =
      `${meta.n_parks} parks, ${meta.n_corridors} candidate corridors in this demo pool.<br/>` +
      `&gamma; = ${meta.gamma.toFixed(3)} (NDVI free-edge threshold, p${meta.gamma_percentile}).<br/>` +
      `Budget range: ${meta.budget_low.toFixed(0)} &ndash; ${meta.budget_high.toFixed(0)}.`;

    // The budget range moves with the pool, so keep the slider's position
    // within the range rather than its absolute value, which may now be out of
    // bounds either way.
    const frac = Math.min(1, Math.max(0, (budgetInput.value - budgetInput.min) / (budgetInput.max - budgetInput.min || 1)));
    budgetInput.min = meta.budget_low;
    budgetInput.max = meta.budget_high;
    budgetInput.step = Math.max(1, (meta.budget_high - meta.budget_low) / 200);
    budgetInput.value = meta.budget_low + frac * (meta.budget_high - meta.budget_low);
    budgetValue.textContent = Math.round(budgetInput.value);

    await loadEdges();
    await loadParkGraph();
    document.getElementById("sweep-out").innerHTML = "";
    document.getElementById("exact-out").innerHTML = "";
    setMetrics(null);
    renderPlan([]);
    status.textContent = `Pool for \u03b3 p${percentile} loaded. Press Solve.`;
  } catch (err) {
    status.textContent = "Could not switch \u03b3: " + err.message;
    status.className = "hint error";
  } finally {
    setBusy(false);
  }
}

async function loadParkGraph() {
  try {
    const r = await fetchJSON("/api/parkgraph");
    const el = document.getElementById("about-text");
    el.innerHTML +=
      `<br/>Park graph: ${r.n_corridors} corridors over ${r.n_parks} parks, ` +
      `${r.n_components} component${r.n_components === 1 ? "" : "s"}` +
      (r.largest_component ? ` (largest ${r.largest_component} parks).` : ".");
  } catch (err) {
    /* the pool summary is not worth failing the page over */
  }
}

function setBusy(busy) {
  for (const id of ["solve-btn", "sweep-btn", "exact-btn"]) {
    document.getElementById(id).disabled = busy;
  }
}

const fmt = (x, d = 2) => (x === null || x === undefined ? "\u2014" : Number(x).toFixed(d));

// ---------------------------------------------------------------- alpha sweep
async function runSweep() {
  const out = document.getElementById("sweep-out");
  setBusy(true);
  out.innerHTML = '<p class="caveat">Solving\u2026</p>';
  try {
    const { job_id } = await fetchJSON("/api/sweep", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        budget: parseFloat(budgetInput.value),
        lambda: parseFloat(lambdaInput.value),
        include_squares: includeSquares(),
        include_buildings: includeBuildings(),
      }),
    });
    const data = await pollJob(job_id, (pr) => {
      if (pr && pr.n_steps) {
        out.innerHTML = `<p class="caveat">Solving \u03b1 = ${pr.alpha} (${pr.step} of ${pr.n_steps})\u2026</p>`;
      }
    });
    renderSweep(data, out);
  } catch (err) {
    out.innerHTML = `<p class="caveat">\u03b1 sweep failed: ${err.message}</p>`;
  } finally {
    setBusy(false);
  }
}

function renderSweep(data, out) {
  const rows = data.rows
    .map(
      (r) =>
        `<tr><td>${fmt(r.alpha, 2)}</td><td>${fmt(r.total_benefit, 1)}</td>` +
        `<td>${(100 * r.price_of_fairness).toFixed(1)}%</td><td>${fmt(r.gini_levels, 3)}</td></tr>`
    )
    .join("");
  const movers = (list, cls) =>
    list.length
      ? list.map((m) => `<span class="${cls}">${m.area} ${m.delta_b >= 0 ? "+" : ""}${fmt(m.delta_b, 3)}</span>`).join(", ")
      : "none";

  out.innerHTML =
    `<table><thead><tr><th>&alpha;</th><th>Benefit</th><th>PoF</th><th>Gini</th></tr></thead><tbody>${rows}</tbody></table>` +
    `<p class="headline">Fairness cost ${(100 * data.rows[data.rows.length - 1].price_of_fairness).toFixed(1)}% of total benefit</p>` +
    `<p class="caveat">From &alpha; = ${data.compared[0]} to &alpha; = ${data.compared[1]}, ${data.n_moved} areas changed.<br/>` +
    `Gained: ${movers(data.gainers, "gain")}<br/>Lost: ${movers(data.losers, "loss")}</p>` +
    `<div class="draw-row">` +
    data.rows
      .map((r, i) => `<button class="draw-btn" data-sweep="${i}">&alpha;=${r.alpha}</button>`)
      .join("") +
    `</div>`;

  out.querySelectorAll("[data-sweep]").forEach((b) => {
    b.addEventListener("click", () => {
      const row = data.rows[Number(b.dataset.sweep)];
      const { boughtCount, freeCount, boughtCost } = renderPlan(row.edge_ids);
      const status = document.getElementById("solve-status");
      status.className = "hint ok";
      status.textContent =
        `\u03b1 = ${row.alpha}: ${boughtCount} edges bought for ${Math.round(boughtCost).toLocaleString()}` +
        (freeCount ? `, ${freeCount} already-green carried along free` : "") + ".";
      setMetrics({
        cost: row.cost,
        total_benefit: row.total_benefit,
        n_corridors: row.n_corridors,
        gini_levels: row.gini_levels,
      });
    });
  });
}

// ---------------------------------------------------------------- exact check
async function runExact() {
  const out = document.getElementById("exact-out");
  setBusy(true);
  out.innerHTML = '<p class="caveat">Ranking corridors\u2026</p>';
  try {
    const { job_id } = await fetchJSON("/api/exact", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        budget: parseFloat(budgetInput.value),
        lambda: parseFloat(lambdaInput.value),
        n_top: parseInt(document.getElementById("ntop").value, 10),
        include_squares: includeSquares(),
        include_buildings: includeBuildings(),
      }),
    });
    const data = await pollJob(job_id, (pr) => {
      const phase = { ranking: "Ranking corridors", greedy: "Running greedy", cbc: "Solving with CBC" }[pr && pr.phase];
      if (phase) out.innerHTML = `<p class="caveat">${phase}\u2026</p>`;
    });
    renderExact(data, out);
  } catch (err) {
    out.innerHTML = `<p class="caveat">Exact check failed: ${err.message}</p>`;
  } finally {
    setBusy(false);
  }
}

function renderExact(data, out) {
  out.innerHTML =
    `<table><thead><tr><th></th><th>Objective</th><th>Corridors</th><th>Cost</th></tr></thead><tbody>` +
    `<tr><td>Greedy</td><td>${fmt(data.greedy.objective_value, 1)}</td><td>${data.greedy.n_corridors}</td><td>${Math.round(data.greedy.cost).toLocaleString()}</td></tr>` +
    `<tr><td>Exact</td><td>${fmt(data.exact.objective_value, 1)}</td><td>${data.exact.n_corridors}</td><td>${Math.round(data.exact.cost).toLocaleString()}</td></tr>` +
    `</tbody></table>` +
    `<p class="headline">Greedy is within ${(100 * data.gap).toFixed(2)}% of optimal</p>` +
    `<p class="caveat">On the top ${data.n_subset} of ${data.n_pool} corridors only \u2014 not the whole pool. ` +
    `Both measured on ${data.objective}, which is what CBC maximises; it ignores &alpha;, vulnerability and the park bonus, so this is not a W&alpha; gap.</p>` +
    `<div class="draw-row">` +
    `<button class="draw-btn" data-exact="greedy">Draw greedy</button>` +
    `<button class="draw-btn" data-exact="exact">Draw exact</button>` +
    `</div>`;

  out.querySelectorAll("[data-exact]").forEach((b) => {
    b.addEventListener("click", () => {
      const which = b.dataset.exact;
      const { boughtCount, freeCount, boughtCost } = renderPlan(data[which].edge_ids);
      const status = document.getElementById("solve-status");
      status.className = "hint ok";
      status.textContent =
        `${which === "exact" ? "Exact" : "Greedy"} plan on the top ${data.n_subset}: ` +
        `${boughtCount} edges bought for ${Math.round(boughtCost).toLocaleString()}` +
        (freeCount ? `, ${freeCount} free` : "") + ".";
    });
  });
}

document.getElementById("sweep-btn").addEventListener("click", runSweep);
document.getElementById("exact-btn").addEventListener("click", runExact);

const ntopInput = document.getElementById("ntop");
ntopInput.addEventListener("input", () => {
  document.getElementById("ntop-value").textContent = ntopInput.value;
});

async function boot() {
  const status = document.getElementById("solve-status");
  status.textContent = "Loading network…";
  paintSwatches();

  const meta = await fetchJSON("/api/meta");
  currentMeta = meta;
  document.getElementById("about-text").innerHTML =
    `${meta.n_parks} parks, ${meta.n_corridors} candidate corridors in this demo pool.<br/>` +
    `&gamma; = ${meta.gamma.toFixed(3)} (NDVI free-edge threshold).<br/>` +
    `Budget range: ${meta.budget_low.toFixed(0)} &ndash; ${meta.budget_high.toFixed(0)}.`;

  budgetInput.min = meta.budget_low;
  budgetInput.max = meta.budget_high;
  budgetInput.step = Math.max(1, (meta.budget_high - meta.budget_low) / 200);
  // A modest starting fraction, not the midpoint: greedy re-scores every
  // remaining corridor every round, so solve time grows with how many
  // corridors a budget ends up funding -- start small so the first solve on
  // page load feels instant, not "the biggest number in the range".
  budgetInput.value = meta.budget_low + 0.05 * (meta.budget_high - meta.budget_low);
  budgetValue.textContent = Math.round(budgetInput.value);
  lambdaInput.value = meta.lambda_default;
  lambdaValue.textContent = meta.lambda_default.toFixed(2);

  renderGammaButtons(meta);
  await loadEdges();

  const parksData = await fetchJSON("/api/parks");
  layers.parks.addData(parksData);

  const terminalsData = await fetchJSON("/api/terminals");
  layers.terminals.addData(terminalsData);

  await loadParkGraph();

  status.textContent = "Ready. Adjust parameters and press Solve.";
  status.className = "hint";

  await solve();
}

boot().catch((err) => {
  document.getElementById("solve-status").textContent = "Failed to load: " + err.message;
  document.getElementById("solve-status").className = "hint error";
});
