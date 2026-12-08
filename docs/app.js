const state = {
  record: null,
  result: null,
  live: false,
  busy: false,
};

const elements = Object.fromEntries([
  "query-form", "event", "stage", "executor", "start", "end", "window-value",
  "narrow", "runtime", "timeline", "record-state", "candidates", "candidate-count",
  "packet", "packet-state", "agreement", "query-status", "copy-packet",
].map(id => [id, document.getElementById(id)]));

function generatedRecord() {
  const states = [];
  const scores = [];
  const observed = [];
  const schedule = [0, 1, 2, 3, 2, 4, 2, 3, 4, 2, 1, 0];
  const peaks = [[72, 143, 226, 318, 399], [105, 179, 287, 351], [51, 166, 255, 428]];
  for (let epoch = 0; epoch < 480; epoch += 1) {
    states.push(schedule[Math.floor(epoch / 40)]);
    scores.push(peaks.map((positions, event) => {
      const base = 0.13 * Math.sin(epoch * 1.53 + event) + 0.08 * Math.cos(epoch * 0.39);
      return positions.reduce((value, peak) => value + Math.exp(-0.5 * ((epoch - peak) / 5) ** 2), base);
    }));
    observed.push([epoch < 200 || epoch >= 240, epoch < 340 || epoch >= 355, true]);
  }
  return {
    epochs: 480,
    epoch_seconds: 30,
    states,
    state_names: ["W", "N1", "N2", "N3", "REM", "UNKNOWN"],
    scores,
    observed,
    modalities: ["respiration", "spo2", "eeg"],
    events: ["apnea", "hypopnea", "arousal"],
  };
}

function currentQuery() {
  return {
    event: elements.event.value,
    interval: [Number(elements.start.value), Number(elements.end.value)],
    states: elements.stage.value ? [elements.stage.value] : [],
    modalities: [...document.querySelectorAll('input[name="modality"]:checked')].map(input => input.value),
    executor: elements.executor.value,
    k: 5,
  };
}

function browserQuery(query) {
  const record = state.record;
  const event = record.events.indexOf(query.event);
  const columns = query.modalities.map(name => record.modalities.indexOf(name));
  const rows = [];
  for (let epoch = query.interval[0]; epoch < query.interval[1]; epoch += 1) {
    const stage = record.state_names[record.states[epoch]];
    if (query.states.length && !query.states.includes(stage)) continue;
    if (!columns.every(column => record.observed[epoch][column])) continue;
    rows.push({
      evidence_id: `example:v0:${query.event}:${epoch}`,
      epoch,
      score: record.scores[epoch][event],
      event: query.event,
      state: stage,
      start_s: epoch * record.epoch_seconds,
      end_s: (epoch + 1) * record.epoch_seconds,
    });
  }
  rows.sort((a, b) => b.score - a.score || a.epoch - b.epoch);
  const evidence = rows.slice(0, query.k);
  return {
    status: evidence.length ? "ok" : "no_candidates",
    evidence,
    executor: "browser_scan",
    eligible_count: rows.length,
    packet: {status: evidence.length ? "ok" : "no_candidates", citation_budget: 3, evidence},
  };
}

function syncBounds(changed) {
  if (Number(elements.start.value) >= Number(elements.end.value)) {
    if (changed === "start") elements.end.value = Number(elements.start.value) + 1;
    else elements.start.value = Number(elements.end.value) - 1;
  }
  elements["window-value"].textContent = `${elements.start.value} — ${elements.end.value}`;
  if (state.record) invalidateResult();
}

function invalidateResult() {
  state.result = null;
  elements.candidates.replaceChildren();
  elements["candidate-count"].textContent = "0";
  elements.packet.textContent = "{}";
  elements["packet-state"].textContent = "READY";
  elements["copy-packet"].textContent = "Copy JSON";
  const query = currentQuery();
  elements["record-state"].textContent = `${query.states[0] || "All states"} · epochs ${query.interval.join("–")}`;
  elements.agreement.textContent = "Execute the updated query to compare against scanning.";
  elements["query-status"].textContent = "Query updated · execute to refresh candidates.";
  drawTimeline();
}

function cell(value) {
  const td = document.createElement("td");
  td.textContent = value;
  return td;
}

function renderResult() {
  const result = state.result;
  const query = currentQuery();
  elements.candidates.replaceChildren();
  for (const [index, row] of result.evidence.entries()) {
    const tr = document.createElement("tr");
    const stage = cell("");
    const chip = document.createElement("span");
    chip.className = "state-chip";
    chip.textContent = row.state;
    stage.append(chip);
    tr.append(cell(String(index + 1).padStart(2, "0")), cell(row.evidence_id),
      stage, cell(row.score.toFixed(3)), cell(row.epoch));
    elements.candidates.append(tr);
  }
  if (!result.evidence.length) {
    const tr = document.createElement("tr");
    const td = cell("No eligible candidates in this scope.");
    td.colSpan = 5;
    tr.append(td);
    elements.candidates.append(tr);
  }
  elements["candidate-count"].textContent = result.evidence.length;
  elements.packet.textContent = JSON.stringify(result.packet, null, 2);
  elements["packet-state"].textContent = result.status.toUpperCase().replaceAll("_", " ");
  elements.agreement.textContent = state.live
    ? (result.matches_scan ? "Top-K scores match the exhaustive scan." : "Score agreement check failed.")
    : "Browser walkthrough · scan-based illustration";
  elements["record-state"].textContent = `${query.states[0] || "All states"} · epochs ${query.interval.join("–")}`;
  const route = result.executor.replaceAll("_", " ");
  elements["query-status"].textContent = state.live
    ? `${result.eligible_count ?? 0} eligible epochs · executed via ${route}`
    : `${result.eligible_count} eligible epochs · run the Python package to use the research execution kernels`;
  drawTimeline();
}

async function executeQuery(event) {
  if (event) event.preventDefault();
  if (state.busy) return;
  state.busy = true;
  const button = document.querySelector(".run-button");
  button.disabled = true;
  try {
    const query = currentQuery();
    if (state.live) {
      const response = await fetch("./api/query", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(query),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Query failed");
      state.result = result;
    } else {
      state.result = browserQuery(query);
    }
    renderResult();
  } catch (error) {
    elements["query-status"].textContent = error.message;
  } finally {
    state.busy = false;
    button.disabled = false;
  }
}

function drawTimeline() {
  const canvas = elements.timeline;
  const bounds = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * scale);
  canvas.height = Math.round(bounds.height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const width = bounds.width;
  const height = bounds.height;
  const left = 43;
  const right = width - 18;
  const top = 13;
  const bottom = height - 33;
  const record = state.record;
  const query = currentQuery();
  const event = record.events.indexOf(query.event);
  const values = record.scores.map(row => row[event]);
  const max = Math.max(...values) + 0.15;
  const min = Math.min(...values) - 0.1;
  const x = epoch => left + epoch / record.epochs * (right - left);
  const y = value => bottom - (value - min) / (max - min) * (bottom - top);
  ctx.clearRect(0, 0, width, height);
  ctx.font = "9px 'Instrument Sans', sans-serif";
  ctx.fillStyle = "#98a28f";
  ctx.textAlign = "right";
  for (let tick = 0; tick < 4; tick += 1) {
    const value = min + tick * (max - min) / 3;
    const yy = y(value);
    ctx.strokeStyle = "#eef1e8";
    ctx.beginPath();
    ctx.moveTo(left, yy);
    ctx.lineTo(right, yy);
    ctx.stroke();
    ctx.fillText(value.toFixed(1), left - 11, yy + 3);
  }
  const columns = query.modalities.map(name => record.modalities.indexOf(name));
  for (let epoch = 0; epoch < record.epochs; epoch += 1) {
    if (!columns.every(column => record.observed[epoch][column])) {
      ctx.fillStyle = "#efede3";
      ctx.fillRect(x(epoch), top, Math.max(1, x(epoch + 1) - x(epoch)), bottom - top);
    }
  }
  ctx.fillStyle = "#dfe8d444";
  ctx.fillRect(x(query.interval[0]), top, x(query.interval[1]) - x(query.interval[0]), bottom - top);
  ctx.strokeStyle = "#bbcab0";
  ctx.setLineDash([3, 4]);
  for (const bound of query.interval) {
    ctx.beginPath();
    ctx.moveTo(x(bound), top);
    ctx.lineTo(x(bound), bottom);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.beginPath();
  values.forEach((value, epoch) => {
    if (epoch === 0) ctx.moveTo(x(epoch), y(value));
    else ctx.lineTo(x(epoch), y(value));
  });
  ctx.strokeStyle = "#73907b";
  ctx.lineWidth = 1.2;
  ctx.stroke();
  for (const row of state.result?.evidence || []) {
    ctx.beginPath();
    ctx.arc(x(row.epoch), y(row.score), 4, 0, Math.PI * 2);
    ctx.fillStyle = "#3e6952";
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.textAlign = "center";
  ctx.fillStyle = "#99a58f";
  for (let tick = 0; tick <= 4; tick += 1) {
    const epoch = tick * 120;
    ctx.fillText(`${tick}:00`, x(epoch), bottom + 18);
  }
  ctx.font = "8px 'Instrument Sans', sans-serif";
  ctx.fillText("Time from recording start (hours)", (left + right) / 2, height - 1);
  ctx.save();
  ctx.translate(9, (top + bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Local event score", 0, 0);
  ctx.restore();
}

elements["query-form"].addEventListener("submit", executeQuery);
elements.start.addEventListener("input", () => syncBounds("start"));
elements.end.addEventListener("input", () => syncBounds("end"));
for (const input of document.querySelectorAll("select, input[name='modality']")) {
  input.addEventListener("change", invalidateResult);
}
elements.narrow.addEventListener("click", async () => {
  elements.start.value = 80;
  elements.end.value = 320;
  elements.stage.value = "N2";
  syncBounds("start");
  await executeQuery();
});
elements["copy-packet"].addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(elements.packet.textContent);
    elements["copy-packet"].textContent = "Copied";
    setTimeout(() => { elements["copy-packet"].textContent = "Copy JSON"; }, 1500);
  } catch {
    elements["query-status"].textContent = "Select the packet text to copy it in this browser.";
  }
});
new ResizeObserver(() => { if (state.record) drawTimeline(); }).observe(elements.timeline);

async function initialize() {
  try {
    const response = await fetch("./api/record");
    if (!response.ok) throw new Error("Python runtime unavailable");
    state.record = await response.json();
    state.live = true;
  } catch {
    state.record = generatedRecord();
    state.live = false;
  }
  elements.runtime.textContent = state.live ? "Python runtime connected" : "Browser walkthrough";
  if (!state.live) {
    elements.executor.value = "scan";
    elements.executor.disabled = true;
  }
  await executeQuery();
}

initialize();
