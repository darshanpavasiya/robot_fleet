/**
 * Warehouse Robot Fleet Simulation
 * MSc AI Dissertation
 *
 * Algorithms:
 * GREEDY      — assign task to nearest idle robot (distance only)
 * AUCTION     — static multi-attribute bid: α·dist + β·(1/battery) + γ·payload_penalty
 * ML_AUCTION  — DQN (TensorFlow.js) dynamically tunes (α, β, γ) weights
 *
 * Energy model (Ch.3 §3.6.1): E_i,j = d_i,j × (φ + λ·M_j)
 * Bid model    (Ch.3 §3.4.1): G_i,j = α·D_i,j + β·(1/B_i) + γ·P_i,j
 */

'use strict';

// ── CONSTANTS ────────────────────────────────────────────────────────────────
const G       = 25;        // grid size (25×25)
const PHI     = 0.5;       // base energy per step
const LAMBDA  = 0.02;      // payload energy coefficient
const TASK_P  = 0.08;      // task arrival probability per tick

// Bidding weight presets
const W_GREEDY  = [1.0,  0.0,  0.0];   // distance only
const W_STATIC  = [1.0, 50.0,  5.0];   // balanced multi-attribute

// ── STATE ────────────────────────────────────────────────────────────────────
let grid, fleet, taskStore, dqnAgent;
let tick = 0;
let mode = 'ML_AUCTION';
let running = true;
let simSpeed = 6;
let rafId = null;

const benchmarkSequence = ['GREEDY', 'AUCTION', 'ML_AUCTION'];
let benchmarkIndex = 0;
let isBenchmarking = false;

// Chart histories
let throughputHistory = [];
let batteryHistory    = [];
let qvalHistory       = [];

// RL step tracking
let dqnState  = null;
let dqnAction = 0;
let prevDone  = 0;
let trainTimer = 0;

// Log buffer
let logBuf = [];

// Data Export State
let simulationResults = [];
let runId = 1;
let isRunComplete = false;

// ── GRID GENERATION ──────────────────────────────────────────────────────────
function makeGrid() {
  const g = new Uint8Array(G * G);
  // Rack-style obstacles (horizontal shelves with gaps for aisles)
  for (let r = 3; r < G - 2; r += 5) {
    for (let c = 2; c < Math.floor(G * 0.4); c++) g[r * G + c] = 1;
    for (let c = Math.floor(G * 0.6); c < G - 2; c++) g[r * G + c] = 1;
  }
  return g;
}

function startBenchmark() {
    log('🚀 Starting Full Benchmark Suite...', 'mode');
    isBenchmarking = true;
    benchmarkIndex = 0;
    simulationResults = []; // Clear old data so the CSV is clean
    runId = 1;
    
    // Automatically switch to the first algorithm and start
    setMode(benchmarkSequence[benchmarkIndex]);
}

// ── A* PATHFINDING ────────────────────────────────────────────────────────────
function astar(grid, sx, sy, gx, gy) {
  if (sx === gx && sy === gy) return [];
  const key = (x, y) => y * G + x;
  const h   = (x, y) => Math.abs(x - gx) + Math.abs(y - gy);
  const dirs = [[1,0],[-1,0],[0,1],[0,-1]];
  const open = [[h(sx, sy), sx, sy, 0, []]];
  const dist = new Map(); dist.set(key(sx, sy), 0);
  let iters = 0;
  while (open.length && iters++ < 2000) {
    open.sort((a, b) => a[0] - b[0]);
    const [, cx, cy, g, path] = open.shift();
    if (cx === gx && cy === gy) return path;
    for (const [dx, dy] of dirs) {
      const nx = cx + dx, ny = cy + dy;
      if (nx < 0 || ny < 0 || nx >= G || ny >= G || grid[key(nx, ny)]) continue;
      const ng = g + 1, k = key(nx, ny);
      if (ng < (dist.get(k) ?? 9999)) {
        dist.set(k, ng);
        open.push([ng + h(nx, ny), nx, ny, ng, [...path, [nx, ny]]]);
      }
    }
  }
  return []; // no path found
}

// ── TASK STORE ────────────────────────────────────────────────────────────────
class TaskStore {
  constructor() { this.tasks = []; this.completed = 0; this._id = 0; }

  tick() {
    if (Math.random() < TASK_P) {
      const free = () => {
        let x, y;
        do { x = Math.floor(Math.random() * G); y = Math.floor(Math.random() * G); }
        while (grid[y * G + x]);
        return [x, y];
      };
      const [px, py] = free(), [dx, dy] = free();
      this.tasks.push({
        id:   ++this._id,
        px, py, dx, dy,
        mass: 5 + Math.random() * 40,
      });
    }
  }
}

// ── ROBOT AGENT ───────────────────────────────────────────────────────────────
class Robot {
  constructor(id, type, x, y) {
    this.id     = id;
    this.type   = type;
    this.x      = x;
    this.y      = y;
    this.path   = [];
    this.task   = null;
    this.status = 'IDLE';   // IDLE | PICKUP | DELIVER

    // Type-specific physical parameters
    this.bmax   = type === 'Light' ? 500 : 1200;
    this.speed  = type === 'Light' ? 2   : 1;
    this.lmax   = type === 'Light' ? 10  : 50;
    this.color  = type === 'Light' ? '#60a5fa' : '#facc15';

    this.battery = this.bmax;
    this.energy  = 0;
    this.done    = 0;
    this.failTick = null;
    this.trail   = [];
  }

  /** Ch.3 §3.4.1 — formal bid function */
  bid(task, w) {
    if (this.battery <= 0 || this.status !== 'IDLE') return [Infinity, []];
    const path = astar(grid, this.x, this.y, task.px, task.py);
    if (!path.length) return [Infinity, []];
    const bh = Math.max(this.battery / this.bmax, 1e-6);
    const pp = Math.max(0, (task.mass - this.lmax) * 5);
    const b  = w[0] * path.length + w[1] * (1 / bh) + w[2] * pp;
    return [b, path];
  }

  /** Move one simulation tick */
  step(t) {
    if (this.battery <= 0) {
      if (!this.failTick) this.failTick = t;
      return;
    }
    for (let i = 0; i < this.speed; i++) {
      if (!this.path.length) break;
      const [nx, ny] = this.path.shift();
      this.trail.push([this.x, this.y]);
      if (this.trail.length > 10) this.trail.shift();
      this.x = nx; this.y = ny;

      // Energy: E = φ + λ·mass  (Ch.3 §3.6.1)
      const mass = this.task ? this.task.mass : 0;
      const e = PHI + LAMBDA * mass;
      this.battery -= e;
      this.energy  += e;

      if (!this.path.length) {
        if (this.status === 'PICKUP') {
          // Reached pickup — route to delivery
          const emptyGrid = new Uint8Array(G * G);
          this.path   = astar(emptyGrid, this.x, this.y, this.task.dx, this.task.dy);
          this.status = 'DELIVER';
        } else if (this.status === 'DELIVER') {
          this.done++;
          taskStore.completed++;
          this.task   = null;
          this.status = 'IDLE';
        }
      }
    }
  }
}

// ── DQN AGENT (TensorFlow.js) ─────────────────────────────────────────────────
class DQNAgent {
  constructor() {
    this.actions = [
      { name: 'Balanced',        w: [1.0, 30.0,  3.0] },
      { name: 'Eco-Saver',       w: [0.5, 80.0,  8.0] },
      { name: 'Speed-Rush',      w: [2.5,  8.0,  1.0] },
      { name: 'Payload-Aware',   w: [1.0, 50.0, 10.0] },
    ];
    this.eps      = 1.0;
    this.epsMin   = 0.05;
    this.epsDecay = 0.997;
    this.gamma    = 0.9;
    this.lr       = 0.002;
    this.batchSz  = 32;
    this.buffer   = [];
    this.maxBuf   = 3000;
    this.trainSteps = 0;
    this.lastQvals  = new Array(this.actions.length).fill(0);
    this.currentAction = 0;

    if(window.tf) {
      this.net    = this._buildNet();
      this.target = this._buildNet();
      this._syncTarget();
      this.optimizer = tf.train.adam(this.lr);
    }
  }

  _buildNet() {
    const m = tf.sequential();
    m.add(tf.layers.dense({ inputShape: [7], units: 64, activation: 'relu' }));
    m.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    m.add(tf.layers.dense({ units: this.actions.length }));
    return m;
  }

  _syncTarget() {
    this.target.setWeights(this.net.getWeights());
  }

  getState() {
    const alive   = fleet.filter(r => r.battery > 0);
    const avgBat  = alive.length ? alive.reduce((s, r) => s + r.battery / r.bmax, 0) / alive.length : 0;
    const minBat  = alive.length ? Math.min(...alive.map(r => r.battery / r.bmax)) : 0;
    const idle    = alive.filter(r => r.status === 'IDLE').length / fleet.length;
    const qLen    = Math.min(taskStore.tasks.length / 10, 1);
    const done    = Math.min(taskStore.completed / 200, 1);
    const tickN   = tick / 2000;
    const aliveN  = alive.length / fleet.length;
    return [avgBat, minBat, idle, qLen, done, tickN, aliveN];
  }

  choose(state) {
    if (!window.tf) return 0;
    if (Math.random() < this.eps) {
      return Math.floor(Math.random() * this.actions.length);
    }
    return tf.tidy(() => {
      const q    = this.net.predict(tf.tensor2d([state]));
      const vals = q.dataSync();
      this.lastQvals = Array.from(vals);
      return vals.indexOf(Math.max(...vals));
    });
  }

  store(s, a, r, ns, done) {
    if (this.buffer.length >= this.maxBuf) this.buffer.shift();
    this.buffer.push({ s, a, r, ns, done });
  }

  async train() {
    if (!window.tf || this.buffer.length < this.batchSz) return;
    const batch = [];
    for (let i = 0; i < this.batchSz; i++) {
      batch.push(this.buffer[Math.floor(Math.random() * this.buffer.length)]);
    }
    const states     = batch.map(b => b.s);
    const nextStates = batch.map(b => b.ns);

    await tf.tidy(() => {
      const sTensor  = tf.tensor2d(states);
      const nsTensor = tf.tensor2d(nextStates);

      return this.optimizer.minimize(() => {
        const qPred = this.net.predict(sTensor);
        const qNext = this.target.predict(nsTensor);
        const qNextVals = qNext.dataSync();
        const qPredVals = qPred.dataSync().slice();

        batch.forEach((b, i) => {
          const offset = i * this.actions.length;
          const maxQ   = Math.max(...qNextVals.slice(offset, offset + this.actions.length));
          qPredVals[offset + b.a] = b.done ? b.r : b.r + this.gamma * maxQ;
        });

        const target = tf.tensor2d(qPredVals, [this.batchSz, this.actions.length]);
        return tf.losses.meanSquaredError(target, qPred);
      });
    });

    this.trainSteps++;
    if (this.trainSteps % 100 === 0) this._syncTarget();
    this.eps = Math.max(this.epsMin, this.eps * this.epsDecay);
  }
}

// ── AUCTIONEER ────────────────────────────────────────────────────────────────
function runAuction(w) {
  for (const task of [...taskStore.tasks]) {
    let best = Infinity, winner = null, bestPath = [];
    for (const r of fleet) {
      const [b, p] = r.bid(task, w);
      if (b < best) { best = b; winner = r; bestPath = p; }
    }
    if (winner) {
      winner.task   = task;
      winner.path   = bestPath;
      winner.status = 'PICKUP';
      taskStore.tasks = taskStore.tasks.filter(t => t.id !== task.id);
    }
  }
}

// ── CSV EXPORT ────────────────────────────────────────────────────────────────
function exportCSV() {
    if (simulationResults.length === 0) return;

    // Updated headers to match Python requirements exactly
    const headers = ['Algorithm', 'Robot_Name', 'Tick', 'Tasks_Completed', 'Energy_Consumed'];
    const rows = simulationResults.map(r => [
        r.Algorithm, 
        r.Robot_Name, 
        r.Tick, 
        r.Tasks_Completed, 
        r.Energy_Consumed
    ].join(','));

    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', `simulation_comparison.csv`);
    link.style.visibility = 'hidden';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    log('Data Exported to CSV successfully.', 'info');
}

// ── SIMULATION STEP ───────────────────────────────────────────────────────────
async function simStep() {
  tick++;
  taskStore.tick();

  let w = W_GREEDY;

  if (mode === 'ML_AUCTION') {
    const state = dqnAgent.getState();

    // Store previous transition
    if (dqnState !== null) {
      const curDone = taskStore.completed;
      let reward = (curDone - prevDone) * 15;
      fleet.forEach(r => { if (r.battery <= 0 && r.failTick === tick) reward -= 50; });
      dqnAgent.store(dqnState, dqnAction, reward, state, false);
    }

    dqnAction = dqnAgent.choose(state);
    dqnAgent.currentAction = dqnAction;
    dqnState  = state;
    w         = dqnAgent.actions[dqnAction].w;
    prevDone  = taskStore.completed;

    const qv = Math.max(...dqnAgent.lastQvals);
    qvalHistory.push(isNaN(qv) ? 0 : qv);
    if (qvalHistory.length > 200) qvalHistory.shift();

  } else if (mode === 'AUCTION') {
    w = W_STATIC;
  }
  // GREEDY: w = W_GREEDY (already set)

  const beforeDone = taskStore.completed;
  runAuction(w);
  fleet.forEach(r => r.step(tick));

  // Logging
  if (taskStore.completed > beforeDone) {
    log(`Task done — total: <b>${taskStore.completed}</b>`, 'done');
  }
  fleet.forEach(r => {
    if (r.failTick === tick) log(`Robot ${r.id} (${r.type}) battery depleted!`, 'fail');
  });

  // Chart histories
  throughputHistory.push(taskStore.completed);
  if (throughputHistory.length > 200) throughputHistory.shift();

  const alive = fleet.filter(r => r.battery > 0);
  const avgBat = alive.length ? alive.reduce((s, r) => s + r.battery / r.bmax, 0) / alive.length : 0;
  batteryHistory.push(avgBat * 100);
  if (batteryHistory.length > 200) batteryHistory.shift();

  // Train DQN every 5 ticks
  trainTimer++;
  if (mode === 'ML_AUCTION' && trainTimer % 5 === 0) {
    await dqnAgent.train();
  }

  // --- EARLY STOP & EXPORT CHECK ---
  if (alive.length === 0 && !isRunComplete) {
      isRunComplete = true;
      running = false; 
      
      const btn = document.getElementById('btnPlay');
      if(btn) btn.textContent = '▶ Play';

      log(`[Run ${runId} - ${mode}] All robots depleted.`, 'fail');

      // Record data for CSV matching Python variable names
      fleet.forEach(r => {
          simulationResults.push({
              Algorithm: mode,
              Robot_Name: `Robot_${r.id}_${r.type}`,
              Tick: r.failTick || tick,
              Tasks_Completed: r.done,
              Energy_Consumed: r.energy.toFixed(2)
          });
      });

      // If we are running the Automated Suite
      if (isBenchmarking) {
          benchmarkIndex++;
          // Check if there are more algorithms in the queue
          if (benchmarkIndex < benchmarkSequence.length) {
              log(`Auto-starting next algorithm in 2 seconds...`, 'info');
              
              // Brief 2-second pause so you can see the final state before it clears
              setTimeout(() => {
                  setMode(benchmarkSequence[benchmarkIndex]);
              }, 2000);
              
          } else {
              // All algorithms have finished running
              log(`✅ Benchmark Suite Complete! Exporting combined CSV.`, 'done');
              exportCSV();
              isBenchmarking = false; // Turn off benchmarking mode
              runId++;
          }
      } else {
          // Standard single-run behavior (If you just clicked Play normally)
          exportCSV();
          runId++;
      }
  }
}

// ── CANVAS RENDERING ──────────────────────────────────────────────────────────
const canvas = document.getElementById('grid');
const ctx    = canvas.getContext('2d');

function resizeCanvas() {
  if(!canvas) return;
  const size = Math.min(canvas.parentElement.clientWidth - 32, canvas.parentElement.clientHeight - 32);
  canvas.width = canvas.height = Math.max(size, 300);
}

function drawSim() {
  if(!ctx) return;
  resizeCanvas();
  const W  = canvas.width;
  const cw = W / G, ch = W / G;

  // Background
  ctx.fillStyle = '#0a0e1a';
  ctx.fillRect(0, 0, W, W);

  // Grid lines
  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  ctx.lineWidth   = 0.5;
  for (let i = 0; i <= G; i++) {
    ctx.beginPath(); ctx.moveTo(i * cw, 0); ctx.lineTo(i * cw, W); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * ch); ctx.lineTo(W, i * ch); ctx.stroke();
  }

  // Obstacles
  ctx.fillStyle = '#1e2640';
  for (let y = 0; y < G; y++) {
    for (let x = 0; x < G; x++) {
      if (grid[y * G + x]) {
        ctx.fillRect(x * cw + 1, y * ch + 1, cw - 2, ch - 2);
      }
    }
  }

  // Tasks — pickup (green) + delivery (red)
  for (const t of taskStore.tasks) {
    ctx.fillStyle   = 'rgba(74,222,128,0.25)';
    ctx.strokeStyle = '#4ade80';
    ctx.lineWidth   = 1.5;
    ctx.beginPath();
    ctx.arc(t.px * cw + cw / 2, t.py * ch + ch / 2, cw * 0.33, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();

    ctx.fillStyle   = 'rgba(248,113,113,0.2)';
    ctx.strokeStyle = '#f87171';
    ctx.lineWidth   = 1;
    ctx.beginPath();
    ctx.arc(t.dx * cw + cw / 2, t.dy * ch + ch / 2, cw * 0.25, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();

    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth   = 0.5;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(t.px * cw + cw / 2, t.py * ch + ch / 2);
    ctx.lineTo(t.dx * cw + cw / 2, t.dy * ch + ch / 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Robot trails
  for (const r of fleet) {
    if (r.battery <= 0 || r.trail.length < 2) continue;
    for (let i = 0; i < r.trail.length; i++) {
      const [tx, ty] = r.trail[i];
      const alpha = (i / r.trail.length) * 0.3;
      ctx.fillStyle = r.color.replace(')', `,${alpha})`).replace('#', 'rgba(').replace(/([0-9a-f]{2})/gi, m => parseInt(m, 16) + ',').slice(0, -1) + `)`;
      ctx.fillRect(tx * cw + cw * 0.3, ty * ch + ch * 0.3, cw * 0.4, ch * 0.4);
    }
  }

  // Robots
  for (const r of fleet) {
    const cx  = r.x * cw + cw / 2;
    const cy  = r.y * ch + ch / 2;
    const rad = cw * 0.38;
    const batFrac = Math.max(0, r.battery / r.bmax);

    if (r.path.length > 0 && r.status !== 'IDLE') {
      ctx.strokeStyle = r.type === 'Light' ? 'rgba(96,165,250,0.2)' : 'rgba(250,204,21,0.2)';
      ctx.lineWidth   = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath(); ctx.moveTo(cx, cy);
      r.path.slice(0, 12).forEach(([px, py]) => ctx.lineTo(px * cw + cw / 2, py * ch + ch / 2));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (r.battery > 0) {
      const arcColor = batFrac > 0.5 ? '#3fb950' : batFrac > 0.25 ? '#d29922' : '#f85149';
      ctx.strokeStyle = arcColor;
      ctx.lineWidth   = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, rad + 3, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * batFrac);
      ctx.stroke();
    }

    ctx.fillStyle = r.battery <= 0 ? '#374151' : r.color;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle    = '#0a0e1a';
    ctx.font         = `bold ${Math.floor(cw * 0.5)}px Consolas, monospace`;
    ctx.textAlign    = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(r.id, cx, cy);
  }

  for (const r of fleet) {
    if (r.task && r.status === 'PICKUP') {
      ctx.strokeStyle = r.color.replace(')', ',0.4)').replace('#60a5fa', 'rgba(96,165,250,0.4)').replace('#facc15', 'rgba(250,204,21,0.4)');
      ctx.lineWidth   = 1;
      ctx.beginPath();
      ctx.moveTo(r.x * cw + cw / 2, r.y * ch + ch / 2);
      ctx.lineTo(r.task.px * cw + cw / 2, r.task.py * ch + ch / 2);
      ctx.stroke();
    }
  }
}

// ── MINI CHARTS ───────────────────────────────────────────────────────────────
function drawMini(id, data, color, fillColor) {
  const c = document.getElementById(id);
  if (!c) return;
  const W = c.clientWidth || 260, H = 55;
  c.width = W; c.height = H;
  const ctx2 = c.getContext('2d');
  ctx2.clearRect(0, 0, W, H);
  if (data.length < 2) return;
  const mn = Math.min(...data), mx = Math.max(...data), rng = mx - mn || 1;
  ctx2.strokeStyle = color;
  ctx2.lineWidth   = 1.5;
  ctx2.beginPath();
  data.forEach((v, i) => {
    const x = (i / (data.length - 1)) * W;
    const y = H - ((v - mn) / rng) * (H - 6) - 3;
    i === 0 ? ctx2.moveTo(x, y) : ctx2.lineTo(x, y);
  });
  ctx2.stroke();
  ctx2.fillStyle = fillColor;
  ctx2.lineTo(W, H); ctx2.lineTo(0, H); ctx2.closePath(); ctx2.fill();
}

// ── UI UPDATES ────────────────────────────────────────────────────────────────
function updateUI() {
  const alive   = fleet.filter(r => r.battery > 0);
  const avgBat  = alive.length ? alive.reduce((s, r) => s + r.battery / r.bmax, 0) / alive.length : 0;
  const totalE  = fleet.reduce((s, r) => s + r.energy, 0);

  // HUD
  const elTick = document.getElementById('hud-tick');
  if(elTick) elTick.textContent  = `Tick: ${tick}`;
  
  const elDone = document.getElementById('hud-done');
  if(elDone) elDone.textContent  = `Done: ${taskStore.completed}`;
  
  const elQueue = document.getElementById('hud-queue');
  if(elQueue) elQueue.textContent = `Queue: ${taskStore.tasks.length}`;
  
  const elMode = document.getElementById('hud-mode');
  if(elMode) elMode.textContent  = mode;

  // KPIs
  const kTasks = document.getElementById('k-tasks');
  if(kTasks) kTasks.textContent  = taskStore.completed;

  const kQueue = document.getElementById('k-queue');
  if(kQueue) kQueue.textContent  = taskStore.tasks.length;

  const kEnergy = document.getElementById('k-energy');
  if(kEnergy) kEnergy.textContent = totalE.toFixed(0);

  const kBat = document.getElementById('k-bat');
  if(kBat) kBat.textContent    = (avgBat * 100).toFixed(0) + '%';

  const kAlive = document.getElementById('k-alive');
  if(kAlive) kAlive.textContent  = alive.length + '/' + fleet.length;

  const kTick = document.getElementById('k-tick');
  if(kTick) kTick.textContent   = tick;

  // Badge
  const modeNames = { ML_AUCTION: 'DQN Auction', AUCTION: 'Static Auction', GREEDY: 'Greedy' };
  const badge = document.getElementById('mode-badge');
  if(badge) badge.textContent = modeNames[mode];

  // Robot status panel
  const rsEl = document.getElementById('robot-status');
  if(rsEl) {
    rsEl.innerHTML = fleet.map(r => {
      const batPct  = Math.max(0, (r.battery / r.bmax) * 100);
      const barCol  = batPct > 50 ? '#3fb950' : batPct > 25 ? '#d29922' : '#f85149';
      const statusLabel = r.failTick ? 'FAILED' : r.status;
      return `
        <div class="robot-row">
          <div class="r-id" style="background:${r.battery > 0 ? r.color : '#374151'};color:#0a0e1a">${r.id}</div>
          <div style="flex:1">
            <div style="display:flex;justify-content:space-between;font-size:10px;color:#8b949e;margin-bottom:3px">
              <span>${r.type}</span>
              <span class="mono">${batPct.toFixed(0)}%</span>
            </div>
            <div class="r-bat-bar">
              <div class="r-bat-fill" style="width:${batPct}%;background:${barCol}"></div>
            </div>
          </div>
          <div style="font-size:9px;color:#8b949e;font-family:monospace;min-width:52px;text-align:right">${statusLabel}</div>
          <div style="font-size:9px;color:#58a6ff;font-family:monospace;min-width:28px;text-align:right">${r.done}✓</div>
        </div>`;
    }).join('');
  }

  // DQN panel
  const dqnCard = document.getElementById('dqn-card');
  if(dqnCard) {
    dqnCard.style.opacity = mode === 'ML_AUCTION' ? '1' : '0.4';

    if (mode === 'ML_AUCTION' && window.tf) {
      const eps   = dqnAgent.eps;
      const phase = eps > 0.6 ? 'exploring' : eps > 0.2 ? 'learning' : 'converged';
      const phEl  = document.getElementById('dqn-phase');
      if(phEl) {
        phEl.textContent = phase;
        phEl.className   = 'badge-sm ' + phase;
      }

      document.getElementById('s-eps').textContent   = (eps * 100).toFixed(0) + '%';
      document.getElementById('s-steps').textContent = dqnAgent.trainSteps;
      document.getElementById('s-buf').textContent   = dqnAgent.buffer.length;

      const act = dqnAgent.actions[dqnAgent.currentAction];
      document.getElementById('s-strat').textContent = act.name;
      document.getElementById('w-alpha').textContent = act.w[0].toFixed(1);
      document.getElementById('w-beta').textContent  = act.w[1].toFixed(1);
      document.getElementById('w-gamma').textContent = act.w[2].toFixed(1);

      drawMini('chart-qval', qvalHistory, '#60a5fa', 'rgba(96,165,250,0.1)');
    }
  }

  // Charts
  drawMini('chart-throughput', throughputHistory, '#4ade80', 'rgba(74,222,128,0.1)');
  drawMini('chart-battery',    batteryHistory,    '#facc15', 'rgba(250,204,21,0.08)');
}

// ── LOGGING ───────────────────────────────────────────────────────────────────
function log(msg, type = 'info') {
  logBuf.push({ tick, msg, type });
  if (logBuf.length > 40) logBuf.shift();
  const el = document.getElementById('log');
  if(el) {
    el.innerHTML = logBuf.slice(-10).reverse()
      .map(l => `<div class="log-${l.type}">[${l.tick}] ${l.msg}</div>`)
      .join('');
  }
}

// ── MAIN LOOP ─────────────────────────────────────────────────────────────────
async function loop() {
  if (running) {
    for (let i = 0; i < simSpeed; i++) await simStep();
    drawSim();
    updateUI();
  }
  rafId = requestAnimationFrame(loop);
}

// ── INIT ──────────────────────────────────────────────────────────────────────
function initSim() {
  grid      = makeGrid();
  taskStore = new TaskStore();
  if(!dqnAgent) dqnAgent  = new DQNAgent();
  fleet     = [
    new Robot(1, 'Light', 1,     1    ),
    new Robot(2, 'Light', 1,     3    ),
    new Robot(3, 'Heavy', 1,     G - 2),
    new Robot(4, 'Heavy', 3,     G - 2),
  ];
  tick      = 0;
  dqnState  = null;
  prevDone  = 0;
  trainTimer = 0;
  isRunComplete = false;
  throughputHistory = [];
  batteryHistory    = [];
  qvalHistory       = [];
  logBuf            = [];
  log('Simulation initialised', 'mode');
  log(`Mode: ${mode} | Grid: ${G}×${G} | Robots: ${fleet.length}`, 'info');
}

// ── CONTROL FUNCTIONS (called from HTML) ─────────────────────────────────────
function togglePlay() {
  if(isRunComplete) {
    // If the run finished and the user hits play again, auto-reset and go
    resetSim();
    return;
  }
  running = !running;
  const btn = document.getElementById('btnPlay');
  if(btn) btn.textContent = running ? '⏸ Pause' : '▶ Play';
}

function resetSim() {
  if(rafId) cancelAnimationFrame(rafId);
  initSim();
  drawSim();
  updateUI();
  running = true;
  const btn = document.getElementById('btnPlay');
  if(btn) btn.textContent = '⏸ Pause';
  rafId = requestAnimationFrame(loop);
}

function setMode(m) {
  mode     = m;
  dqnState = null;
  prevDone = 0;
  log(`Algorithm → ${m}`, 'mode');
  resetSim(); // automatically restart with new algorithm for accurate comparison
}

// ── BOOT ──────────────────────────────────────────────────────────────────────
window.addEventListener('load', () => {
  initSim();
  drawSim();
  updateUI();
  rafId = requestAnimationFrame(loop);
});

window.addEventListener('resize', () => { drawSim(); });