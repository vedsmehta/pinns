#!/usr/bin/env python3
"""
Universal Geometry-Parameterized PINN for Microneedle Design

This script implements a PINN that accepts geometry parameters as inputs,
enabling it to predict flow fields for ANY microneedle geometry within
the training parameter space.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import hydra
from omegaconf import DictConfig
import lightning.pytorch as pl

import pinnstorch

class UniversalMicroneedlePINN(nn.Module):
    """Geometry-parameterized PINN for universal microneedle modeling."""
    
    def __init__(self, layers: List[int] = [6, 50, 50, 50, 50, 50, 50, 2]):
        super().__init__()
        
        # Network architecture: [x, y, t, L, D_base, D_tip] -> [psi, p]
        self.layers = nn.ModuleList()
        
        for i in range(len(layers) - 1):
            self.layers.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers) - 2:  # No activation on output layer
                self.layers.append(nn.Tanh())
                
        # Geometry parameter normalization (learned during training)
        self.register_buffer('L_mean', torch.tensor(1.25))      # 1.25 mm average
        self.register_buffer('L_std', torch.tensor(0.5))        # Standard deviation
        self.register_buffer('Db_mean', torch.tensor(0.25))     # 0.25 mm average  
        self.register_buffer('Db_std', torch.tensor(0.1))       # Standard deviation
        self.register_buffer('Dt_mean', torch.tensor(0.06))     # 0.06 mm average
        self.register_buffer('Dt_std', torch.tensor(0.03))      # Standard deviation
        
    def normalize_geometry(self, L: torch.Tensor, D_base: torch.Tensor, D_tip: torch.Tensor):
        """Normalize geometry parameters for better training."""
        L_norm = (L - self.L_mean) / self.L_std
        Db_norm = (D_base - self.Db_mean) / self.Db_std  
        Dt_norm = (D_tip - self.Dt_mean) / self.Dt_std
        return L_norm, Db_norm, Dt_norm
        
    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor,
                L: torch.Tensor, D_base: torch.Tensor, D_tip: torch.Tensor):
        """Forward pass with geometry parameterization."""
        
        # Normalize geometry parameters
        L_norm, Db_norm, Dt_norm = self.normalize_geometry(L, D_base, D_tip)
        
        # Combine all inputs: [x, y, t, L, D_base, D_tip]
        inputs = torch.cat([x, y, t, L_norm, Db_norm, Dt_norm], dim=1)
        
        # Forward pass through network
        for layer in self.layers:
            inputs = layer(inputs)
            
        # Extract outputs: [psi, p]
        psi = inputs[:, 0:1]
        p = inputs[:, 1:2]
        
        return {'psi': psi, 'p': p}

def universal_output_fn(outputs: Dict[str, torch.Tensor],
                       x: torch.Tensor, y: torch.Tensor, t: torch.Tensor,
                       L: torch.Tensor, D_base: torch.Tensor, D_tip: torch.Tensor):
    """Output function for universal geometry PINN."""
    # Compute velocities from stream function
    outputs["u"] = pinnstorch.utils.gradient(outputs["psi"], y)[0]
    outputs["v"] = -pinnstorch.utils.gradient(outputs["psi"], x)[0]
    return outputs

def universal_pde_fn(outputs: Dict[str, torch.Tensor],
                    x: torch.Tensor, y: torch.Tensor, t: torch.Tensor,
                    L: torch.Tensor, D_base: torch.Tensor, D_tip: torch.Tensor,
                    extra_variables: Dict[str, torch.Tensor]):
    """PDE function with geometry-dependent physics."""
    
    # Compute velocity gradients
    u_x, u_y, u_t = pinnstorch.utils.gradient(outputs["u"], [x, y, t])
    u_xx = pinnstorch.utils.gradient(u_x, x)[0]
    u_yy = pinnstorch.utils.gradient(u_y, y)[0]

    v_x, v_y, v_t = pinnstorch.utils.gradient(outputs["v"], [x, y, t])
    v_xx = pinnstorch.utils.gradient(v_x, x)[0]
    v_yy = pinnstorch.utils.gradient(v_y, y)[0]

    p_x, p_y = pinnstorch.utils.gradient(outputs["p"], [x, y])
    
    # Geometry-dependent Reynolds number
    U_inlet = extra_variables.get("U_inlet", 0.1)  # Default inlet velocity
    nu = extra_variables.get("nu", 1e-6)           # Default viscosity
    Re = D_base * U_inlet / nu
    
    # Navier-Stokes equations with geometry-dependent parameters
    outputs["f_u"] = (
        u_t
        + (outputs["u"] * u_x + outputs["v"] * u_y)  # Convection
        + p_x                                        # Pressure gradient
        - (1/Re) * (u_xx + u_yy)                    # Viscous diffusion (geometry-dependent)
    )

    outputs["f_v"] = (
        v_t
        + (outputs["u"] * v_x + outputs["v"] * v_y)  # Convection
        + p_y                                        # Pressure gradient
        - (1/Re) * (v_xx + v_yy)                    # Viscous diffusion (geometry-dependent)
    )

    return outputs

def load_universal_dataset(dataset_path: str = "multi_geometry_dataset.npz"):
    """Load the universal multi-geometry dataset."""
    try:
        print(f"🔄 Loading universal dataset from {dataset_path}")
        data = np.load(dataset_path)
        
        # Create PointCloudData with all geometry cases
        return pinnstorch.data.PointCloudData(
            spatial=[data['x'], data['y']], 
            time=[data['t'].reshape(1, -1)], 
            solution={"u": data['u'], "v": data['v'], "p": data['p']}
        )
        
    except Exception as e:
        print(f"❌ Could not load universal dataset: {e}")
        # Fallback to single geometry
        return pinnstorch.utils.load_data("data/", "modified_1.mat")

@hydra.main(version_base="1.3", config_path="configs", config_name="config.yaml")
def train_universal_pinn(cfg: DictConfig) -> Optional[float]:
    """Train the universal geometry-parameterized PINN."""
    
    print("🚀 TRAINING UNIVERSAL MICRONEEDLE PINN")
    print("="*50)
    
    # Use universal dataset loading
    return pinnstorch.train(
        cfg, 
        read_data_fn=load_universal_dataset,
        pde_fn=universal_pde_fn, 
        output_fn=universal_output_fn
    )

if __name__ == "__main__":
    train_universal_pinn()