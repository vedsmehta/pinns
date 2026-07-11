#!/usr/bin/env python3
"""
PINN Model Validation Against CFD Ground Truth

This script validates trained PINN models against CFD reference data
and provides comprehensive performance metrics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from typing import Dict, List, Tuple
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import scipy.io as sio

import pinnstorch

class PINNValidator:
    """Comprehensive validation of PINN models against CFD ground truth."""
    
    def __init__(self, model_checkpoint_path: str):
        """Initialize validator with trained model."""
        self.model = pinnstorch.models.PINNModule.load_from_checkpoint(model_checkpoint_path)
        self.model.eval()
        print(f"✅ Loaded model from {model_checkpoint_path}")
        
    def load_cfd_reference_data(self, data_path: str) -> Dict[str, np.ndarray]:
        """Load CFD reference data for validation."""
        try:
            data = sio.loadmat(data_path)
            
            return {
                'x': data["X_star_1_taper"][:, 0:1],
                'y': data["X_star_1_taper"][:, 1:2], 
                't': data["t"],
                'u_cfd': data["U_star"][:, 0, :],
                'v_cfd': data["U_star"][:, 1, :],
                'p_cfd': data["p_star"]
            }
        except Exception as e:
            print(f"❌ Error loading CFD data: {e}")
            return None
            
    def predict_pinn(self, x: np.ndarray, y: np.ndarray, t: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate PINN predictions for given spatial-temporal points."""
        with torch.no_grad():
            x_tensor = torch.tensor(x, dtype=torch.float32)
            y_tensor = torch.tensor(y, dtype=torch.float32)
            t_tensor = torch.tensor(t, dtype=torch.float32)
            
            # Predict using the model's forward pass
            # Note: This assumes single-geometry model. For multi-geometry, add geometry params
            predictions = self.model.net(x_tensor, y_tensor, t_tensor)
            
            return {
                'u_pinn': predictions['u'].numpy() if 'u' in predictions else predictions['psi'].numpy(),
                'v_pinn': predictions['v'].numpy() if 'v' in predictions else predictions['psi'].numpy(),
                'p_pinn': predictions['p'].numpy() if 'p' in predictions else np.zeros_like(x)
            }
            
    def calculate_metrics(self, cfd_data: np.ndarray, pinn_data: np.ndarray, 
                         field_name: str) -> Dict[str, float]:
        """Calculate validation metrics for a field variable."""
        # Flatten arrays for metric calculation
        cfd_flat = cfd_data.flatten()
        pinn_flat = pinn_data.flatten()
        
        metrics = {
            'mse': mean_squared_error(cfd_flat, pinn_flat),
            'rmse': np.sqrt(mean_squared_error(cfd_flat, pinn_flat)),
            'mae': mean_absolute_error(cfd_flat, pinn_flat),
            'r2': r2_score(cfd_flat, pinn_flat),
            'max_error': np.max(np.abs(cfd_flat - pinn_flat)),
            'mean_relative_error': np.mean(np.abs((cfd_flat - pinn_flat) / (cfd_flat + 1e-10)))
        }
        
        return metrics
        
    def validate_model(self, cfd_data_path: str, output_dir: str = "validation_results") -> Dict[str, Dict[str, float]]:
        """Comprehensive model validation."""
        print("🔬 Starting PINN model validation...")
        
        # Load reference CFD data
        cfd_data = self.load_cfd_reference_data(cfd_data_path)
        if cfd_data is None:
            return None
            
        print(f"📊 CFD data loaded: {cfd_data['x'].shape[0]} points")
        
        # Generate PINN predictions
        print("🧠 Generating PINN predictions...")
        pinn_predictions = self.predict_pinn(cfd_data['x'], cfd_data['y'], 
                                           np.zeros_like(cfd_data['x']))  # Steady state
        
        # Calculate metrics for each field
        validation_results = {}
        
        # Velocity components
        if 'u_cfd' in cfd_data and 'u_pinn' in pinn_predictions:
            validation_results['u_velocity'] = self.calculate_metrics(
                cfd_data['u_cfd'], pinn_predictions['u_pinn'], 'u'
            )
            
        if 'v_cfd' in cfd_data and 'v_pinn' in pinn_predictions:
            validation_results['v_velocity'] = self.calculate_metrics(
                cfd_data['v_cfd'], pinn_predictions['v_pinn'], 'v'
            )
            
        # Pressure
        if 'p_cfd' in cfd_data and 'p_pinn' in pinn_predictions:
            validation_results['pressure'] = self.calculate_metrics(
                cfd_data['p_cfd'], pinn_predictions['p_pinn'], 'p'
            )
            
        # Print results
        self.print_validation_summary(validation_results)
        
        # Generate validation plots
        self.create_validation_plots(cfd_data, pinn_predictions, output_dir)
        
        return validation_results
        
    def print_validation_summary(self, results: Dict[str, Dict[str, float]]):
        """Print validation results summary."""
        print("\n" + "="*60)
        print("🎯 PINN VALIDATION RESULTS")
        print("="*60)
        
        for field_name, metrics in results.items():
            print(f"\n📈 {field_name.upper()}:")
            print(f"   RMSE: {metrics['rmse']:.6f}")
            print(f"   MAE:  {metrics['mae']:.6f}")
            print(f"   R²:   {metrics['r2']:.4f}")
            print(f"   Max Error: {metrics['max_error']:.6f}")
            print(f"   Mean Rel Error: {metrics['mean_relative_error']:.2%}")
            
            # Performance assessment
            if metrics['r2'] > 0.95:
                print("   ✅ EXCELLENT agreement with CFD!")
            elif metrics['r2'] > 0.9:
                print("   ✅ VERY GOOD agreement with CFD!")
            elif metrics['r2'] > 0.8:
                print("   ⚠️  GOOD agreement with CFD")
            else:
                print("   ❌ POOR agreement with CFD - needs improvement")
                
    def create_validation_plots(self, cfd_data: Dict, pinn_data: Dict, output_dir: str):
        """Create comprehensive validation plots."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        plt.style.use('seaborn-v0_8')
        
        # 1. Scatter plots: PINN vs CFD
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        fields = [('u_cfd', 'u_pinn', 'U-Velocity'), 
                  ('v_cfd', 'v_pinn', 'V-Velocity'),
                  ('p_cfd', 'p_pinn', 'Pressure')]
        
        for i, (cfd_key, pinn_key, title) in enumerate(fields):
            if cfd_key in cfd_data and pinn_key in pinn_data:
                cfd_vals = cfd_data[cfd_key].flatten()
                pinn_vals = pinn_data[pinn_key].flatten()
                
                axes[i].scatter(cfd_vals, pinn_vals, alpha=0.6, s=1)
                
                # Perfect prediction line
                min_val = min(cfd_vals.min(), pinn_vals.min())
                max_val = max(cfd_vals.max(), pinn_vals.max())
                axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
                
                axes[i].set_xlabel(f'CFD {title}')
                axes[i].set_ylabel(f'PINN {title}')
                axes[i].set_title(f'{title} Validation')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
                
        plt.tight_layout()
        plt.savefig(output_path / 'pinn_vs_cfd_scatter.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Error distribution plots
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (cfd_key, pinn_key, title) in enumerate(fields):
            if cfd_key in cfd_data and pinn_key in pinn_data:
                cfd_vals = cfd_data[cfd_key].flatten()
                pinn_vals = pinn_data[pinn_key].flatten()
                errors = cfd_vals - pinn_vals
                
                axes[i].hist(errors, bins=50, alpha=0.7, edgecolor='black')
                axes[i].axvline(0, color='red', linestyle='--', linewidth=2)
                axes[i].set_xlabel(f'Error (CFD - PINN) [{title}]')
                axes[i].set_ylabel('Frequency')
                axes[i].set_title(f'{title} Error Distribution')
                axes[i].grid(True, alpha=0.3)
                
        plt.tight_layout()
        plt.savefig(output_path / 'error_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Spatial error maps (if spatial coordinates available)
        if 'x' in cfd_data and 'y' in cfd_data:
            self.create_spatial_error_maps(cfd_data, pinn_data, output_path)
            
        print(f"📊 Validation plots saved to {output_path}/")
        
    def create_spatial_error_maps(self, cfd_data: Dict, pinn_data: Dict, output_path: Path):
        """Create spatial error distribution maps."""
        x = cfd_data['x'].flatten()
        y = cfd_data['y'].flatten()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        fields = [('u_cfd', 'u_pinn', 'U-Velocity'), 
                  ('v_cfd', 'v_pinn', 'V-Velocity'),
                  ('p_cfd', 'p_pinn', 'Pressure')]
        
        for i, (cfd_key, pinn_key, title) in enumerate(fields):
            if cfd_key in cfd_data and pinn_key in pinn_data:
                cfd_vals = cfd_data[cfd_key].flatten()
                pinn_vals = pinn_data[pinn_key].flatten()
                relative_errors = np.abs((cfd_vals - pinn_vals) / (np.abs(cfd_vals) + 1e-10))
                
                scatter = axes[i].scatter(x, y, c=relative_errors, cmap='viridis', s=1)
                axes[i].set_xlabel('X [m]')
                axes[i].set_ylabel('Y [m]')
                axes[i].set_title(f'{title} Relative Error')
                plt.colorbar(scatter, ax=axes[i])
                
        plt.tight_layout()
        plt.savefig(output_path / 'spatial_error_maps.png', dpi=300, bbox_inches='tight')
        plt.close()

def run_comprehensive_validation():
    """Run comprehensive validation on the best trained model."""
    print("🚀 PINN Model Comprehensive Validation")
    print("=" * 50)
    
    # Use your best model
    best_model_path = "examples/navier_stokes/outputs/22-08-32/checkpoints/epoch_99999_225174.953125.ckpt"
    
    # Initialize validator
    validator = PINNValidator(best_model_path)
    
    # Run validation against reference data
    validation_results = validator.validate_model(
        cfd_data_path="data/modified_1.mat",
        output_dir="validation_results"
    )
    
    return validation_results

if __name__ == "__main__":
    results = run_comprehensive_validation()