// server.js
const express = require('express');
const { exec } = require('child_process');
const path = require('path');

const app = express();
const PORT = 3000;

// Middleware
app.use(express.static('public'));
app.use(express.json()); // Allows parsing JSON requests from the frontend

// API Endpoint to Trigger Python AI
app.post('/api/run-simulation', (req, res) => {
    const ticks = req.body.ticks || 1000;
    const runs = req.body.runs || 50;

    console.log(`Starting simulation with ${ticks} ticks and ${runs} runs...`);

    // Execute the Python script, passing the variables as command line arguments
    exec(`python ml_simulation_engine.py ${ticks} ${runs}`, (error, stdout, stderr) => {
        if (error) {
            console.error(`Simulation Error: ${error.message}`);
            return res.status(500).json({ error: 'Failed to run simulation' });
        }
        if (stderr) console.error(`Simulation Stderr: ${stderr}`);
        
        console.log(`Simulation stdout: ${stdout}`);
        res.json({ message: 'Simulation complete', output: stdout });
    });
});

app.listen(PORT, () => {
    console.log(`🚀 Fleet Dashboard running at http://localhost:${PORT}`);
});