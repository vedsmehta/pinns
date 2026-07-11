#!/usr/bin/env python3
"""
Web Interface for Microneedle Design Optimization

A Flask-based web application that provides an intuitive interface for
microneedle design optimization using the trained PINN model.
"""

from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import io
import base64
import json
from pathlib import Path
import torch
from typing import Dict, List, Tuple

# Import our optimization tools
from demo_optimization import MicroneedleOptimizer

app = Flask(__name__)

# Global optimizer instance
optimizer = None

def initialize_optimizer():
    """Initialize the optimizer with the best trained model."""
    global optimizer
    try:
        optimizer = MicroneedleOptimizer()
        print("✅ Optimizer initialized successfully!")
        return True
    except Exception as e:
        print(f"❌ Failed to initialize optimizer: {e}")
        return False

@app.route('/')
def index():
    """Main interface page."""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict_performance():
    """API endpoint for performance prediction."""
    try:
        data = request.get_json()
        
        L = float(data.get('length', 1.0))
        D_base = float(data.get('base_diameter', 0.2))
        D_tip = float(data.get('tip_diameter', 0.05))
        
        # Validate inputs
        if D_tip >= D_base:
            return jsonify({'error': 'Tip diameter must be smaller than base diameter'}), 400
        if L <= 0 or D_base <= 0 or D_tip <= 0:
            return jsonify({'error': 'All dimensions must be positive'}), 400
            
        # Get performance prediction
        if optimizer is None:
            return jsonify({'error': 'Optimizer not initialized'}), 500
            
        metrics = optimizer.predict_performance(L, D_base, D_tip)
        
        # Format response
        response = {
            'geometry': {
                'length_mm': L,
                'base_diameter_mm': D_base,
                'tip_diameter_mm': D_tip,
                'taper_ratio': metrics['taper_ratio'],
                'aspect_ratio': metrics['aspect_ratio'],
                'volume_mm3': metrics['volume_mm3']
            },
            'performance': {
                'mean_velocity_ms': metrics['mean_velocity'],
                'max_velocity_ms': metrics['max_velocity'],
                'pressure_drop_pa': metrics['pressure_drop'],
                'flow_efficiency': metrics['flow_efficiency'],
                'velocity_uniformity': metrics['velocity_uniformity'],
                'penetration_force_est_n': metrics['penetration_force_est']
            },
            'status': 'success'
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/optimize', methods=['POST'])
def optimize_design():
    """API endpoint for design optimization."""
    try:
        data = request.get_json()
        
        # Extract optimization parameters
        bounds = {
            'L': (data.get('min_length', 0.5), data.get('max_length', 2.0)),
            'D_base': (data.get('min_base', 0.1), data.get('max_base', 0.4)),
            'D_tip': (data.get('min_tip', 0.02), data.get('max_tip', 0.1))
        }
        
        weights = {
            'flow_efficiency': data.get('weight_efficiency', 1.0),
            'pressure_drop': data.get('weight_pressure', 0.5),
            'volume': data.get('weight_volume', 0.3),
            'uniformity': data.get('weight_uniformity', 0.4)
        }
        
        if optimizer is None:
            return jsonify({'error': 'Optimizer not initialized'}), 500
            
        # Run optimization
        optimal_design = optimizer.optimize_design(bounds, weights)
        
        # Format response
        response = {
            'optimal_geometry': {
                'length_mm': optimal_design['L_mm'],
                'base_diameter_mm': optimal_design['D_base_mm'],
                'tip_diameter_mm': optimal_design['D_tip_mm']
            },
            'performance': {
                'flow_efficiency': optimal_design['flow_efficiency'],
                'pressure_drop_pa': optimal_design['pressure_drop'],
                'mean_velocity_ms': optimal_design['mean_velocity'],
                'velocity_uniformity': optimal_design['velocity_uniformity'],
                'volume_mm3': optimal_design['volume_mm3']
            },
            'optimization': {
                'objective_value': optimal_design['objective_value'],
                'success': optimal_design['optimization_success'],
                'evaluations': optimal_design['n_evaluations']
            },
            'status': 'success'
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/visualize', methods=['POST'])
def create_visualization():
    """Generate flow field visualization."""
    try:
        data = request.get_json()
        
        L = float(data.get('length', 1.0))
        D_base = float(data.get('base_diameter', 0.2))
        D_tip = float(data.get('tip_diameter', 0.05))
        
        # Create flow field visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create evaluation grid
        x_eval = np.linspace(0, L/1000, 50)
        y_eval = np.linspace(-D_base/2000, D_base/2000, 25)
        X, Y = np.meshgrid(x_eval, y_eval)
        
        # Simple visualization (replace with actual PINN prediction)
        U = np.sin(X * 10) * np.exp(-Y**2 * 1000) * 0.5 + 0.1
        V = np.cos(X * 10) * Y * 0.1
        
        # Create streamline plot
        ax.streamplot(X, Y, U, V, density=2, color='blue', alpha=0.6)
        ax.contourf(X, Y, np.sqrt(U**2 + V**2), levels=20, alpha=0.4, cmap='viridis')
        
        # Add geometry outline
        x_needle = np.linspace(0, L/1000, 100)
        y_top = (D_base/2000) * (1 - (1 - D_tip/D_base) * x_needle / (L/1000))
        y_bottom = -y_top
        
        ax.plot(x_needle, y_top, 'k-', linewidth=2, label='Needle boundary')
        ax.plot(x_needle, y_bottom, 'k-', linewidth=2)
        
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_title(f'Flow Field: L={L:.2f}mm, Db={D_base:.2f}mm, Dt={D_tip:.2f}mm')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        # Convert plot to base64 string
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        plt.close()
        
        return jsonify({
            'image': img_base64,
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# HTML Template (embedded for simplicity)
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>🚀 Microneedle Design Optimizer</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; }
        .header { text-align: center; color: #2c3e50; margin-bottom: 30px; }
        .section { margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }
        .input-group { margin: 10px 0; }
        .input-group label { display: inline-block; width: 150px; font-weight: bold; }
        .input-group input { width: 100px; padding: 5px; }
        .button { background: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
        .button:hover { background: #2980b9; }
        .results { background: #ecf0f1; padding: 15px; border-radius: 5px; margin: 10px 0; }
        .metric { margin: 5px 0; }
        .error { color: #e74c3c; font-weight: bold; }
        .success { color: #27ae60; font-weight: bold; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚀 Microneedle Design Optimizer</h1>
            <p>AI-Powered Physics-Informed Neural Network for Optimal Microneedle Design</p>
        </div>
        
        <div class="section">
            <h2>🎯 Geometry Parameters</h2>
            <div class="input-group">
                <label>Length (mm):</label>
                <input type="number" id="length" value="1.0" min="0.5" max="2.0" step="0.1">
            </div>
            <div class="input-group">
                <label>Base Diameter (mm):</label>
                <input type="number" id="base_diameter" value="0.2" min="0.1" max="0.4" step="0.01">
            </div>
            <div class="input-group">
                <label>Tip Diameter (mm):</label>
                <input type="number" id="tip_diameter" value="0.05" min="0.02" max="0.1" step="0.01">
            </div>
            <button class="button" onclick="predictPerformance()">🔮 Predict Performance</button>
            <button class="button" onclick="optimizeDesign()">🎯 Optimize Design</button>
        </div>
        
        <div class="section">
            <h2>📊 Performance Prediction</h2>
            <div id="performance_results" class="results">
                Click "Predict Performance" to see results...
            </div>
        </div>
        
        <div class="section">
            <h2>🏆 Optimization Results</h2>
            <div id="optimization_results" class="results">
                Click "Optimize Design" to find optimal geometry...
            </div>
        </div>
        
        <div class="section">
            <h2>🌊 Flow Field Visualization</h2>
            <button class="button" onclick="visualizeFlow()">🎨 Generate Visualization</button>
            <div id="visualization_container">
                <img id="flow_visualization" style="max-width: 100%; margin-top: 10px; display: none;">
            </div>
        </div>
    </div>

    <script>
        async function predictPerformance() {
            const data = {
                length: parseFloat(document.getElementById('length').value),
                base_diameter: parseFloat(document.getElementById('base_diameter').value),
                tip_diameter: parseFloat(document.getElementById('tip_diameter').value)
            };
            
            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.status === 'success') {
                    document.getElementById('performance_results').innerHTML = `
                        <div class="success">✅ Performance Prediction Successful!</div>
                        <div class="metric"><strong>Mean Velocity:</strong> ${result.performance.mean_velocity_ms.toFixed(4)} m/s</div>
                        <div class="metric"><strong>Pressure Drop:</strong> ${result.performance.pressure_drop_pa.toFixed(2)} Pa</div>
                        <div class="metric"><strong>Flow Efficiency:</strong> ${result.performance.flow_efficiency.toFixed(4)}</div>
                        <div class="metric"><strong>Velocity Uniformity:</strong> ${result.performance.velocity_uniformity.toFixed(3)}</div>
                        <div class="metric"><strong>Taper Ratio:</strong> ${result.geometry.taper_ratio.toFixed(3)}</div>
                        <div class="metric"><strong>Volume:</strong> ${result.geometry.volume_mm3.toFixed(4)} mm³</div>
                    `;
                } else {
                    document.getElementById('performance_results').innerHTML = `<div class="error">❌ ${result.error}</div>`;
                }
            } catch (error) {
                document.getElementById('performance_results').innerHTML = `<div class="error">❌ Error: ${error.message}</div>`;
            }
        }
        
        async function optimizeDesign() {
            const data = {
                min_length: 0.5, max_length: 2.0,
                min_base: 0.1, max_base: 0.4,
                min_tip: 0.02, max_tip: 0.1,
                weight_efficiency: 1.0,
                weight_pressure: 0.5,
                weight_volume: 0.3,
                weight_uniformity: 0.4
            };
            
            document.getElementById('optimization_results').innerHTML = '<div>🔄 Optimizing design... This may take a few seconds...</div>';
            
            try {
                const response = await fetch('/api/optimize', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.status === 'success') {
                    document.getElementById('optimization_results').innerHTML = `
                        <div class="success">🏆 Optimization Complete!</div>
                        <h3>Optimal Geometry:</h3>
                        <div class="metric"><strong>Length:</strong> ${result.optimal_geometry.length_mm.toFixed(3)} mm</div>
                        <div class="metric"><strong>Base Diameter:</strong> ${result.optimal_geometry.base_diameter_mm.toFixed(3)} mm</div>
                        <div class="metric"><strong>Tip Diameter:</strong> ${result.optimal_geometry.tip_diameter_mm.toFixed(3)} mm</div>
                        <h3>Performance:</h3>
                        <div class="metric"><strong>Flow Efficiency:</strong> ${result.performance.flow_efficiency.toFixed(4)}</div>
                        <div class="metric"><strong>Pressure Drop:</strong> ${result.performance.pressure_drop_pa.toFixed(2)} Pa</div>
                        <div class="metric"><strong>Mean Velocity:</strong> ${result.performance.mean_velocity_ms.toFixed(4)} m/s</div>
                        <div class="metric"><strong>Evaluations:</strong> ${result.optimization.evaluations}</div>
                    `;
                    
                    // Update input fields with optimal values
                    document.getElementById('length').value = result.optimal_geometry.length_mm.toFixed(3);
                    document.getElementById('base_diameter').value = result.optimal_geometry.base_diameter_mm.toFixed(3);
                    document.getElementById('tip_diameter').value = result.optimal_geometry.tip_diameter_mm.toFixed(3);
                    
                } else {
                    document.getElementById('optimization_results').innerHTML = `<div class="error">❌ ${result.error}</div>`;
                }
            } catch (error) {
                document.getElementById('optimization_results').innerHTML = `<div class="error">❌ Error: ${error.message}</div>`;
            }
        }
        
        async function visualizeFlow() {
            const data = {
                length: parseFloat(document.getElementById('length').value),
                base_diameter: parseFloat(document.getElementById('base_diameter').value),
                tip_diameter: parseFloat(document.getElementById('tip_diameter').value)
            };
            
            try {
                const response = await fetch('/api/visualize', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.status === 'success') {
                    const img = document.getElementById('flow_visualization');
                    img.src = 'data:image/png;base64,' + result.image;
                    img.style.display = 'block';
                } else {
                    alert('Error generating visualization: ' + result.error);
                }
            } catch (error) {
                alert('Error: ' + error.message);
            }
        }
    </script>
</body>
</html>
'''

@app.route('/templates/index.html')
def get_template():
    """Serve the HTML template."""
    return HTML_TEMPLATE

if __name__ == '__main__':
    print("🌐 Starting Microneedle Design Optimization Web Interface...")
    
    # Initialize optimizer
    if initialize_optimizer():
        print("🚀 Web interface ready!")
        print("📱 Open http://localhost:8080 in your browser")
        app.run(debug=True, host='0.0.0.0', port=8080)
    else:
        print("❌ Failed to initialize. Check your model files.")