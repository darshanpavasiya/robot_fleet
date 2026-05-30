# Warehouse Robot AI Simulation
### MSc Artificial Intelligence Dissertation
**Author:** Darshan Ranchhodbhai Pavasiya | **Year:** 2025-26

---

## What this is

A live browser-based warehouse simulation with:
- **Real TensorFlow.js DQN neural network** that learns auction bidding weights
- **3 algorithms**: DQN Auction (AI), Static Auction, Greedy baseline
- **Live charts**: throughput, battery levels, Q-values
- **A* pathfinding** with obstacle avoidance
- **Heterogeneous fleet**: Light robots (fast, low payload) + Heavy robots (slow, high payload)

All aligned with your dissertation's formal models (Ch.3 §3.4.1 bid function, §3.6.1 energy model).

---

## Setup (3 steps)

### Step 1 — Install Node.js
Download from https://nodejs.org (choose LTS version)

Verify it works:
```
node --version
npm --version
```

### Step 2 — Install dependencies
Open a terminal in this folder and run:
```
npm install
```

### Step 3 — Start the simulation
```
npm start
```

Then open your browser and go to:
```
http://localhost:3000
```

---

## File Structure

```
warehouse_sim/
├── server.js              ← Express web server (just serves files)
├── package.json           ← Node.js dependencies
├── README.md              ← This file
└── public/
    ├── index.html         ← Main simulation page
    ├── style.css          ← Dark-themed UI styles
    └── simulation.js      ← ALL simulation logic:
                              · A* pathfinding
                              · Robot agents
                              · Task store
                              · DQN agent (TensorFlow.js)
                              · Auctioneer
                              · Canvas rendering
                              · Chart drawing
```

---

## How to use for your dissertation

### Comparing algorithms
1. Start with **DQN Auction** — watch epsilon decay from 100% → 5%
2. Let it run ~500 ticks, note throughput and battery charts
3. Click **Reset** → switch to **Static Auction** → run same ticks
4. Click **Reset** → switch to **Greedy** → run same ticks
5. Screenshot the charts — use as Figure 4.1, 4.2, 4.3 in Chapter 4

### Key observations to write about
- **DQN Auction**: The AI switches strategies dynamically. Early on it explores
  randomly (epsilon=100%), then gradually exploits the best-learned policy.
  Watch the "Current strategy" field change based on fleet state.

- **Static Auction**: Uses fixed weights (α=1, β=50, γ=5). More predictable
  but cannot adapt to changing battery/queue conditions.

- **Greedy**: Distance-only. Fast to assign but ignores battery health —
  you'll see robots fail earlier (red battery arcs appear sooner).

### DQN State vector (7 features fed to neural network)
| Feature | Description |
|---------|-------------|
| avgBattery | Mean battery across fleet (0-1) |
| minBattery | Weakest robot battery (0-1) |
| idleFraction | % of robots currently idle |
| queueLen | Normalised task queue length |
| doneRate | Normalised tasks completed |
| tickNorm | Normalised simulation time |
| aliveCount | % of robots still functional |

### DQN Action space (weight triplets)
| Action | α | β | γ | Strategy |
|--------|---|---|---|----------|
| Balanced | 1.0 | 30.0 | 3.0 | Equal priority |
| Eco-Saver | 0.5 | 80.0 | 8.0 | Protects battery |
| Speed-Rush | 2.5 | 8.0 | 1.0 | Prioritises distance |
| Payload-Aware | 1.0 | 50.0 | 10.0 | Matches robot capacity |

---

## Modifying the simulation

All parameters are at the top of `public/simulation.js`:

```javascript
const G       = 25;    // grid size (increase for larger warehouse)
const PHI     = 0.5;   // base energy per step
const LAMBDA  = 0.02;  // payload energy coefficient
const TASK_P  = 0.08;  // task arrival probability per tick
```

To add more robots, edit the `fleet` array in `initSim()`:
```javascript
fleet = [
  new Robot(1, 'Light', 1, 1),
  new Robot(2, 'Light', 1, 3),
  new Robot(3, 'Heavy', 1, G-2),
  new Robot(4, 'Heavy', 3, G-2),
  // Add more here...
];
```

---

## No internet? (Offline mode)

The simulation loads TensorFlow.js from a CDN. For offline use:
1. Download TF.js: https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.17.0/dist/tf.min.js
2. Save it to `public/tf.min.js`
3. In `index.html`, change:
   ```html
   <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.17.0/dist/tf.min.js">
   ```
   to:
   ```html
   <script src="tf.min.js">
   ```
