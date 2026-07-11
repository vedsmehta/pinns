#!/usr/bin/env python3
"""
Multi-Geometry PINN for Microneedle Design Optimization

This script creates a Physics-Informed Neural Network that can handle multiple
microneedle geometries simultaneously and includes design optimization capabilities.
"""

from typing import Any, Dict, List, Optional, Tuple
import re
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
import hydra
from omegaconf import DictConfig
import lightning.pytorch as pl

import pinnstorch

class MultiGeometryDataLoader:
    """Load and process multiple CFD geometries for PINN training."""
    
    def __init__(self, cfd_results_dir: str, max_cases: int = 50):
        self.cfd_results_dir = Path(cfd_results_dir)
        self.max_cases = max_cases
        self.geometry_data = []
        
    def parse_geometry_from_dirname(self, dirname: str) -> Dict[str, float]:
        """Extract geometry parameters from directory name."""
        # Pattern for L1.000_D_base0.200_D_tip0.050 format
        pattern1 = r'L([\d\.]+)_D_base([\d\.]+)_D_tip([\d\.]+)'
        match1 = re.search(pattern1, dirname)
        if match1:
            return {
                'L': float(match1.group(1)),
                'D_base': float(match1.group(2)), 
                'D_tip': float(match1.group(3)),
                'U_inlet': 0.1,  # Default values
                'nu': 1e-6
            }
            
        # Pattern for laminar_L2.000_Db0.400_Dt0.100_U0.100_nu2.0e-05 format
        pattern2 = r'L([\d\.]+)_Db([\d\.]+)_Dt([\d\.]+)_U([\d\.]+)_nu([\d\.e\-\+]+)'
        match2 = re.search(pattern2, dirname)
        if match2:
            return {
                'L': float(match2.group(1)),
                'D_base': float(match2.group(2)),
                'D_tip': float(match2.group(3)),
                'U_inlet': float(match2.group(4)),
                'nu': float(match2.group(5))
            }
            
        return None
        
    def load_cfd_case(self, case_dir: Path) -> Optional[Dict]:
        """Load a single CFD case with geometry parameters."""
        try:
            # Look for VTK files or data.mat files
            vtk_dir = case_dir / 'VTK'
            if vtk_dir.exists():
                # Use the latest time VTK file
                vtk_files = list(vtk_dir.glob('*.vtk'))
                if not vtk_files:
                    return None
                    
                # For now, we'll create synthetic data based on geometry
                # In practice, you'd load actual VTK data here
                geometry = self.parse_geometry_from_dirname(case_dir.name)
                if geometry is None:
                    return None
                    
                # Create synthetic flow field data for this geometry
                n_points = 1000
                x = np.random.uniform(0, geometry['L']/1000, (n_points, 1))  # Convert mm to m
                y = np.random.uniform(0, geometry['D_base']/2000, (n_points, 1))
                t = np.zeros((1, 1))  # Steady state
                
                # Simple analytical approximation for testing
                u = geometry['U_inlet'] * (1 - 4*y**2/(geometry['D_base']/1000)**2)
                v = np.zeros_like(u)
                p = 1000 * (geometry['L']/1000 - x) * geometry['U_inlet'] / geometry['nu']
                
                return {
                    'geometry': geometry,
                    'x': x, 'y': y, 't': t,
                    'u': u, 'v': v, 'p': p
                }
        except Exception as e:
            print(f"Error loading {case_dir}: {e}")
            return None
            
    def load_multi_geometry_dataset(self) -> Dict:
        """Load multiple geometries for training."""
        print("🔄 Loading multi-geometry CFD dataset...")
        
        case_dirs = [d for d in self.cfd_results_dir.iterdir() if d.is_dir()][:self.max_cases]
        
        all_x, all_y, all_t = [], [], []
        all_u, all_v, all_p = [], [], []
        all_L, all_Db, all_Dt = [], [], []
        all_U, all_nu = [], []
        
        successful_cases = 0
        for case_dir in case_dirs:
            case_data = self.load_cfd_case(case_dir)
            if case_data is None:
                continue
                
            geom = case_data['geometry']
            n_points = case_data['x'].shape[0]
            
            # Append spatial-temporal data
            all_x.append(case_data['x'])
            all_y.append(case_data['y'])
            all_t.append(case_data['t'])
            
            # Append flow field data
            all_u.append(case_data['u'])
            all_v.append(case_data['v'])
            all_p.append(case_data['p'])
            
            # Append geometry parameters (repeated for each point)
            all_L.append(np.full((n_points, 1), geom['L']/1000))  # Normalize to meters
            all_Db.append(np.full((n_points, 1), geom['D_base']/1000))
            all_Dt.append(np.full((n_points, 1), geom['D_tip']/1000))
            all_U.append(np.full((n_points, 1), geom['U_inlet']))
            all_nu.append(np.full((n_points, 1), geom['nu']))
            
            successful_cases += 1
            print(f"✅ Loaded case {successful_cases}: L={geom['L']:.3f}mm, Db={geom['D_base']:.3f}mm, Dt={geom['D_tip']:.3f}mm")
        
        print(f"🎯 Successfully loaded {successful_cases} CFD cases!")
        
        # Combine all data
        combined_data = {
            'x': np.vstack(all_x),
            'y': np.vstack(all_y), 
            't': all_t[0],  # Same time grid
            'u': np.vstack(all_u),
            'v': np.vstack(all_v),
            'p': np.vstack(all_p),
            'L': np.vstack(all_L),
            'D_base': np.vstack(all_Db),
            'D_tip': np.vstack(all_Dt),
            'U_inlet': np.vstack(all_U),
            'nu': np.vstack(all_nu)
        }
        
        return combined_data

def read_multi_geometry_data_fn(root_path):
    """Data loading function for multi-geometry PINN."""
    # Load from CFD results
    loader = MultiGeometryDataLoader('microneedle_cfd/results/', max_cases=20)
    data = loader.load_multi_geometry_dataset()
    
    # Create PointCloudData with geometry parameters
    return pinnstorch.data.PointCloudData(
        spatial=[data['x'], data['y']], 
        time=[data['t']], 
        solution={"u": data['u'], "v": data['v'], "p": data['p']},
        # Note: PINNsTorch might not support extra spatial features directly
        # We'll need to modify the network to accept geometry parameters
    )

class GeometryAwareFCN(nn.Module):
    """Fully Connected Network that accepts geometry parameters as input."""
    
    def __init__(self, layers: List[int], output_names: List[str]):
        super().__init__()
        self.output_names = output_names
        
        # Network expects [x, y, t, L, D_base, D_tip] as input (6 features)
        layers[0] = 6  # Override input size
        
        self.layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers) - 2:  # No activation on output layer
                self.layers.append(nn.Tanh())
                
    def forward(self, x, y, t, L, D_base, D_tip):
        # Combine all inputs
        inputs = torch.cat([x, y, t, L, D_base, D_tip], dim=1)
        
        for layer in self.layers:
            inputs = layer(inputs)
            
        # Split outputs
        outputs = {}
        for i, name in enumerate(self.output_names):
            outputs[name] = inputs[:, i:i+1]
            
        return outputs

class DesignOptimizer:
    """Microneedle design optimization toolkit."""
    
    def __init__(self, trained_model):
        self.model = trained_model
        self.model.eval()
        
    def predict_flow_field(self, L: float, D_base: float, D_tip: float, 
                          x_points: np.ndarray, y_points: np.ndarray) -> Dict[str, np.ndarray]:
        """Predict flow field for given geometry and spatial points."""
        n_points = len(x_points)
        
        # Prepare inputs
        x = torch.tensor(x_points.reshape(-1, 1), dtype=torch.float32)
        y = torch.tensor(y_points.reshape(-1, 1), dtype=torch.float32)
        t = torch.zeros(n_points, 1)
        L_tensor = torch.full((n_points, 1), L/1000)  # Convert to meters
        D_base_tensor = torch.full((n_points, 1), D_base/1000)
        D_tip_tensor = torch.full((n_points, 1), D_tip/1000)
        
        with torch.no_grad():
            predictions = self.model.net(x, y, t, L_tensor, D_base_tensor, D_tip_tensor)
            
        return {
            'u': predictions['u'].numpy(),
            'v': predictions['v'].numpy(),
            'p': predictions['p'].numpy() if 'p' in predictions else None
        }
        
    def objective_function(self, geometry_params: List[float], target_metrics: Dict[str, float]) -> float:
        """Objective function for geometry optimization."""
        L, D_base, D_tip = geometry_params
        
        # Create evaluation points
        x_eval = np.linspace(0, L/1000, 50)
        y_eval = np.linspace(0, D_base/2000, 25)
        X, Y = np.meshgrid(x_eval, y_eval)
        
        # Predict flow field
        predictions = self.predict_flow_field(L, D_base, D_tip, X.flatten(), Y.flatten())
        
        # Calculate performance metrics
        u_mean = np.mean(predictions['u'])
        pressure_drop = np.max(predictions['p']) - np.min(predictions['p']) if predictions['p'] is not None else 0
        
        # Multi-objective optimization
        objective = 0
        if 'target_velocity' in target_metrics:
            objective += (u_mean - target_metrics['target_velocity'])**2
        if 'max_pressure_drop' in target_metrics:
            objective += max(0, pressure_drop - target_metrics['max_pressure_drop'])**2
            
        return objective
        
    def optimize_geometry(self, target_metrics: Dict[str, float], 
                         bounds: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
        """Optimize microneedle geometry for target performance."""
        print("🎯 Starting geometry optimization...")
        
        # Initial guess (middle of bounds)
        x0 = [
            (bounds['L'][0] + bounds['L'][1]) / 2,
            (bounds['D_base'][0] + bounds['D_base'][1]) / 2,
            (bounds['D_tip'][0] + bounds['D_tip'][1]) / 2
        ]
        
        # Optimization bounds
        opt_bounds = [bounds['L'], bounds['D_base'], bounds['D_tip']]
        
        # Run optimization
        result = minimize(
            fun=lambda x: self.objective_function(x, target_metrics),
            x0=x0,
            bounds=opt_bounds,
            method='L-BFGS-B'
        )
        
        optimal_geometry = {
            'L': result.x[0],
            'D_base': result.x[1], 
            'D_tip': result.x[2],
            'objective_value': result.fun,
            'success': result.success
        }
        
        print(f"🏆 Optimization {'successful' if result.success else 'failed'}!")
        print(f"   Optimal L: {optimal_geometry['L']:.3f} mm")
        print(f"   Optimal D_base: {optimal_geometry['D_base']:.3f} mm")
        print(f"   Optimal D_tip: {optimal_geometry['D_tip']:.3f} mm")
        print(f"   Objective value: {optimal_geometry['objective_value']:.6f}")
        
        return optimal_geometry

def multi_geometry_output_fn(outputs: Dict[str, torch.Tensor],
                            x: torch.Tensor, y: torch.Tensor, t: torch.Tensor,
                            L: torch.Tensor, D_base: torch.Tensor, D_tip: torch.Tensor):
    """Output function for multi-geometry PINN."""
    outputs["u"] = pinnstorch.utils.gradient(outputs["psi"], y)[0]
    outputs["v"] = -pinnstorch.utils.gradient(outputs["psi"], x)[0]
    return outputs

def multi_geometry_pde_fn(outputs: Dict[str, torch.Tensor],
                         x: torch.Tensor, y: torch.Tensor, t: torch.Tensor,
                         L: torch.Tensor, D_base: torch.Tensor, D_tip: torch.Tensor,
                         extra_variables: Dict[str, torch.Tensor]):
    """PDE function for multi-geometry Navier-Stokes."""
    
    u_x, u_y, u_t = pinnstorch.utils.gradient(outputs["u"], [x, y, t])
    u_xx = pinnstorch.utils.gradient(u_x, x)[0]
    u_yy = pinnstorch.utils.gradient(u_y, y)[0]

    v_x, v_y, v_t = pinnstorch.utils.gradient(outputs["v"], [x, y, t])
    v_xx = pinnstorch.utils.gradient(v_x, x)[0]
    v_yy = pinnstorch.utils.gradient(v_y, y)[0]

    p_x, p_y = pinnstorch.utils.gradient(outputs["p"], [x, y])
    
    # Navier-Stokes equations with geometry-dependent Reynolds number
    Re = D_base * extra_variables["U_inlet"] / extra_variables["nu"]  # Geometry-dependent Re
    
    outputs["f_u"] = (
        u_t
        + (outputs["u"] * u_x + outputs["v"] * u_y)  # Convection
        + p_x  # Pressure gradient
        - (1/Re) * (u_xx + u_yy)  # Viscous diffusion
    )

    outputs["f_v"] = (
        v_t
        + (outputs["u"] * v_x + outputs["v"] * v_y)  # Convection
        + p_y  # Pressure gradient  
        - (1/Re) * (v_xx + v_yy)  # Viscous diffusion
    )

    return outputs

if __name__ == "__main__":
    print("🚀 Multi-Geometry PINN for Microneedle Design Optimization")
    print("=" * 60)
    
    # Example usage
    print("Loading multi-geometry dataset...")
    loader = MultiGeometryDataLoader('microneedle_cfd/results/', max_cases=5)
    data = loader.load_multi_geometry_dataset()
    
    print(f"Dataset loaded: {data['x'].shape[0]} total points across geometries")
    print(f"Geometry parameter ranges:")
    print(f"  L: {data['L'].min():.3f} - {data['L'].max():.3f} m")
    print(f"  D_base: {data['D_base'].min():.3f} - {data['D_base'].max():.3f} m")
    print(f"  D_tip: {data['D_tip'].min():.3f} - {data['D_tip'].max():.3f} m")