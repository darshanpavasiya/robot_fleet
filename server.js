/**
 * Warehouse Robot Simulation - Local Dev Server
 * Run: node server.js
 * Open: http://localhost:3000
 */
const express = require('express');
const path = require('path');
const app = express();
const PORT = 3000;

app.use(express.static(path.join(__dirname, 'public')));

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, () => {
  console.log('\n╔══════════════════════════════════════════════════╗');
  console.log('║   Warehouse Robot AI Simulation - Ready!         ║');
  console.log('╠══════════════════════════════════════════════════╣');
  console.log(`║   Open in browser: http://localhost:${PORT}          ║`);
  console.log('║   Press Ctrl+C to stop                           ║');
  console.log('╚══════════════════════════════════════════════════╝\n');
});
