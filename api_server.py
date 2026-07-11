#!/usr/bin/env python3
"""
FastAPI Server for Microneedle Design Optimization

High-performance API server for real-time microneedle design optimization
and flow field predictions using trained PINN models.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import numpy as np
import uvicorn
import torch
from pathlib import Path

# Import optimization tools
from demo_optimization import MicroneedleOptimizer

app = FastAPI(
    title="🚀 Microneedle Design API",
    description="AI-powered microneedle design optimization using Physics-Informed Neural Networks",
    version="1.0.0"
)

# Enable CORS for web interface integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global optimizer instance
optimizer = None

class GeometryInput(BaseModel):
    """Input model for geometry parameters."""
    length_mm: float = Field(..., ge=0.5, le=2.0, description="Length in millimeters")
    base_diameter_mm: float = Field(..., ge=0.1, le=0.4, description="Base diameter in millimeters")
    tip_diameter_mm: float = Field(..., ge=0.02, le=0.1, description="Tip diameter in millimeters")

class OptimizationInput(BaseModel):
    """Input model for optimization parameters."""
    bounds: Dict[str, List[float]] = Field(
        default={
            "L": [0.5, 2.0],
            "D_base": [0.1, 0.4], 
            "D_tip": [0.02, 0.1]
        },
        description="Optimization bounds for each parameter"
    )
    weights: Dict[str, float] = Field(
        default={
            "flow_efficiency": 1.0,
            "pressure_drop": 0.5,
            "volume": 0.3,
            "uniformity": 0.4
        },
        description="Optimization objective weights"
    )

class PerformanceResponse(BaseModel):
    """Response model for performance predictions."""
    geometry: Dict[str, float]
    performance: Dict[str, float]
    status: str

class OptimizationResponse(BaseModel):
    """Response model for optimization results."""
    optimal_geometry: Dict[str, float]
    performance: Dict[str, float]
    optimization_info: Dict[str, any]
    status: str

@app.on_event("startup")
async def startup_event():
    """Initialize the optimizer on startup."""
    global optimizer
    try:
        optimizer = MicroneedleOptimizer()
        print("✅ API server initialized with PINN optimizer!")
    except Exception as e:
        print(f"❌ Failed to initialize optimizer: {e}")

@app.get("/")
async def root():
    """API root endpoint."""
    return {
        "message": "🚀 Microneedle Design Optimization API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/api/predict - Predict performance for given geometry",
            "optimize": "/api/optimize - Find optimal geometry",
            "health": "/health - API health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy" if optimizer is not None else "unhealthy",
        "optimizer_loaded": optimizer is not None
    }

@app.post("/api/predict", response_model=PerformanceResponse)
async def predict_performance(geometry: GeometryInput):
    """Predict performance metrics for given geometry."""
    
    if optimizer is None:
        raise HTTPException(status_code=500, detail="Optimizer not initialized")
    
    # Validate geometry constraints
    if geometry.tip_diameter_mm >= geometry.base_diameter_mm:
        raise HTTPException(status_code=400, detail="Tip diameter must be smaller than base diameter")
    
    try:
        # Get performance prediction
        metrics = optimizer.predict_performance(
            geometry.length_mm,
            geometry.base_diameter_mm, 
            geometry.tip_diameter_mm
        )
        
        return PerformanceResponse(
            geometry={
                "length_mm": geometry.length_mm,
                "base_diameter_mm": geometry.base_diameter_mm,
                "tip_diameter_mm": geometry.tip_diameter_mm,
                "taper_ratio": metrics['taper_ratio'],
                "aspect_ratio": metrics['aspect_ratio'],
                "volume_mm3": metrics['volume_mm3']
            },
            performance={
                "mean_velocity_ms": metrics['mean_velocity'],
                "max_velocity_ms": metrics['max_velocity'],
                "pressure_drop_pa": metrics['pressure_drop'],
                "flow_efficiency": metrics['flow_efficiency'],
                "velocity_uniformity": metrics['velocity_uniformity'],
                "penetration_force_est_n": metrics['penetration_force_est']
            },
            status="success"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/api/optimize", response_model=OptimizationResponse)
async def optimize_design(params: OptimizationInput):
    """Find optimal microneedle geometry."""
    
    if optimizer is None:
        raise HTTPException(status_code=500, detail="Optimizer not initialized")
    
    try:
        # Convert bounds format
        bounds = {
            'L': tuple(params.bounds['L']),
            'D_base': tuple(params.bounds['D_base']),
            'D_tip': tuple(params.bounds['D_tip'])
        }
        
        # Run optimization
        optimal_design = optimizer.optimize_design(bounds, params.weights)
        
        return OptimizationResponse(
            optimal_geometry={
                "length_mm": optimal_design['L_mm'],
                "base_diameter_mm": optimal_design['D_base_mm'],
                "tip_diameter_mm": optimal_design['D_tip_mm']
            },
            performance={
                "flow_efficiency": optimal_design['flow_efficiency'],
                "pressure_drop_pa": optimal_design['pressure_drop'],
                "mean_velocity_ms": optimal_design['mean_velocity'],
                "velocity_uniformity": optimal_design['velocity_uniformity'],
                "volume_mm3": optimal_design['volume_mm3']
            },
            optimization_info={
                "objective_value": optimal_design['objective_value'],
                "success": optimal_design['optimization_success'],
                "evaluations": optimal_design['n_evaluations']
            },
            status="success"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {str(e)}")

@app.get("/api/parameter_ranges")
async def get_parameter_ranges():
    """Get valid parameter ranges for the model."""
    return {
        "length_mm": {"min": 0.5, "max": 2.0, "unit": "mm"},
        "base_diameter_mm": {"min": 0.1, "max": 0.4, "unit": "mm"},
        "tip_diameter_mm": {"min": 0.02, "max": 0.1, "unit": "mm"},
        "constraints": [
            "tip_diameter < base_diameter",
            "all dimensions > 0"
        ]
    }

if __name__ == "__main__":
    print("🚀 Starting Microneedle Design API Server...")
    print("📱 API will be available at: http://localhost:8000")
    print("📖 Interactive docs at: http://localhost:8000/docs")
    
    uvicorn.run(
        "api_server:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )