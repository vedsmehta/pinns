#!/usr/bin/env python3
"""
Microneedle Design Optimization Toolkit

Advanced optimization toolkit for microneedle geometry design using trained PINN models.
Includes multi-objective optimization, sensitivity analysis, and design space exploration.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from typing import Dict, List, Tuple, Callable, Optional
from scipy.optimize import minimize, differential_evolution
from scipy.optimize import NonlinearConstraint
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

import pinnstorch

class MicroneedleDesignOptimizer:
    """Advanced microneedle design optimization toolkit."""
    
    def __init__(self, model_checkpoint_path: str):
        """Initialize optimizer with trained PINN model."""
        self.model = pinnstorch.models.PINNModule.load_from_checkpoint(model_checkpoint_path)
        self.model.eval()
        self.optimization_history = []
        print(f"🎯 Design optimizer initialized with model: {model_checkpoint_path}")
        
    def predict_performance(self, L: float, D_base: float, D_tip: float, 
                          n_eval_points: int = 100) -> Dict[str, float]:
        """Predict performance metrics for given geometry."""
        
        # Create evaluation grid
        x_eval = np.linspace(0, L/1000, int(np.sqrt(n_eval_points)))  # Convert mm to m
        y_eval = np.linspace(0, D_base/2000, int(np.sqrt(n_eval_points)))  # Half diameter
        X, Y = np.meshgrid(x_eval, y_eval)
        
        x_flat = X.flatten().reshape(-1, 1)
        y_flat = Y.flatten().reshape(-1, 1)
        t_flat = np.zeros_like(x_flat)
        
        # PINN prediction
        with torch.no_grad():
            x_tensor = torch.tensor(x_flat, dtype=torch.float32)
            y_tensor = torch.tensor(y_flat, dtype=torch.float32)
            t_tensor = torch.tensor(t_flat, dtype=torch.float32)
            
            predictions = self.model.net(x_tensor, y_tensor, t_tensor)
            
            u_pred = predictions['u'].numpy() if 'u' in predictions else predictions['psi'].numpy()
            v_pred = predictions['v'].numpy() if 'v' in predictions else np.zeros_like(u_pred)
            p_pred = predictions['p'].numpy() if 'p' in predictions else np.zeros_like(u_pred)
        
        # Calculate performance metrics
        metrics = {
            # Flow efficiency metrics
            'mean_velocity': np.mean(u_pred),
            'max_velocity': np.max(u_pred),
            'velocity_uniformity': 1 - (np.std(u_pred) / (np.mean(u_pred) + 1e-10)),
            
            # Pressure metrics
            'pressure_drop': np.max(p_pred) - np.min(p_pred),
            'mean_pressure': np.mean(p_pred),
            
            # Geometric metrics
            'taper_ratio': D_tip / D_base,
            'aspect_ratio': L / D_base,
            'volume_mm3': np.pi * L * (D_base**2 + D_base*D_tip + D_tip**2) / 12,  # Cone volume
            
            # Combined performance indices
            'flow_efficiency': np.mean(u_pred) / (np.max(p_pred) - np.min(p_pred) + 1e-6),
            'penetration_force_est': np.pi * D_tip**2 / 4 * np.max(p_pred),  # Simplified estimate
        }
        
        return metrics
        
    def multi_objective_function(self, geometry_params: np.ndarray, 
                                weights: Dict[str, float]) -> float:
        """Multi-objective optimization function."""
        L, D_base, D_tip = geometry_params
        
        # Constraint checks
        if D_tip >= D_base:  # Tip must be smaller than base
            return 1e6
        if L <= 0 or D_base <= 0 or D_tip <= 0:  # All dimensions must be positive
            return 1e6
            
        try:
            metrics = self.predict_performance(L, D_base, D_tip)
            
            # Multi-objective formulation
            objective = 0
            
            # Maximize flow efficiency (minimize negative)
            if 'flow_efficiency' in weights:
                objective -= weights['flow_efficiency'] * metrics['flow_efficiency']
                
            # Minimize pressure drop
            if 'pressure_drop' in weights:
                objective += weights['pressure_drop'] * metrics['pressure_drop']
                
            # Minimize penetration force
            if 'penetration_force' in weights:
                objective += weights['penetration_force'] * metrics['penetration_force_est']
                
            # Minimize volume (material usage)
            if 'volume' in weights:
                objective += weights['volume'] * metrics['volume_mm3']
                
            # Maximize velocity uniformity (minimize negative)
            if 'uniformity' in weights:
                objective -= weights['uniformity'] * metrics['velocity_uniformity']
                
            # Store optimization history
            self.optimization_history.append({
                'L': L, 'D_base': D_base, 'D_tip': D_tip,
                'objective': objective, **metrics
            })
            
            return objective
            
        except Exception as e:
            print(f"Error in objective function: {e}")
            return 1e6
            
    def optimize_design(self, 
                       bounds: Dict[str, Tuple[float, float]],
                       weights: Dict[str, float],
                       method: str = 'differential_evolution',
                       n_trials: int = 100) -> Dict[str, float]:
        """Optimize microneedle design using specified method."""
        
        print(f"🚀 Starting design optimization with {method}...")
        print(f"   Bounds: {bounds}")
        print(f"   Weights: {weights}")
        
        # Clear optimization history
        self.optimization_history = []
        
        # Optimization bounds
        opt_bounds = [bounds['L'], bounds['D_base'], bounds['D_tip']]
        
        if method == 'differential_evolution':
            # Global optimization - good for multimodal problems
            result = differential_evolution(
                func=lambda x: self.multi_objective_function(x, weights),
                bounds=opt_bounds,
                maxiter=n_trials,
                popsize=15,
                seed=42,
                disp=True
            )
        else:
            # Local optimization
            x0 = [(b[0] + b[1])/2 for b in opt_bounds]  # Start at center
            result = minimize(
                fun=lambda x: self.multi_objective_function(x, weights),
                x0=x0,
                bounds=opt_bounds,
                method='L-BFGS-B'
            )
        
        # Extract optimal design
        optimal_design = {
            'L_mm': result.x[0],
            'D_base_mm': result.x[1],
            'D_tip_mm': result.x[2],
            'objective_value': result.fun,
            'optimization_success': result.success,
            'n_evaluations': len(self.optimization_history)
        }
        
        # Get performance metrics for optimal design
        optimal_metrics = self.predict_performance(
            optimal_design['L_mm'], 
            optimal_design['D_base_mm'], 
            optimal_design['D_tip_mm']
        )
        optimal_design.update(optimal_metrics)
        
        # Print results
        self.print_optimization_results(optimal_design)
        
        return optimal_design
        
    def print_optimization_results(self, optimal_design: Dict[str, float]):
        """Print optimization results summary."""
        print("\n" + "="*60)
        print("🏆 OPTIMAL MICRONEEDLE DESIGN")
        print("="*60)
        print(f"📏 Geometry:")
        print(f"   Length (L): {optimal_design['L_mm']:.3f} mm")
        print(f"   Base Diameter (D_base): {optimal_design['D_base_mm']:.3f} mm")
        print(f"   Tip Diameter (D_tip): {optimal_design['D_tip_mm']:.3f} mm")
        print(f"   Taper Ratio: {optimal_design['taper_ratio']:.3f}")
        print(f"   Aspect Ratio: {optimal_design['aspect_ratio']:.2f}")
        
        print(f"\n⚡ Performance Metrics:")
        print(f"   Flow Efficiency: {optimal_design['flow_efficiency']:.6f}")
        print(f"   Mean Velocity: {optimal_design['mean_velocity']:.4f} m/s")
        print(f"   Pressure Drop: {optimal_design['pressure_drop']:.2f} Pa")
        print(f"   Velocity Uniformity: {optimal_design['velocity_uniformity']:.3f}")
        print(f"   Volume: {optimal_design['volume_mm3']:.4f} mm³")
        
        print(f"\n🎯 Optimization:")
        print(f"   Objective Value: {optimal_design['objective_value']:.6f}")
        print(f"   Success: {'✅' if optimal_design['optimization_success'] else '❌'}")
        print(f"   Evaluations: {optimal_design['n_evaluations']}")
        
    def sensitivity_analysis(self, baseline_design: Dict[str, float], 
                           perturbation: float = 0.1) -> pd.DataFrame:
        """Perform sensitivity analysis around baseline design."""
        print(f"🔍 Performing sensitivity analysis (±{perturbation*100:.1f}% perturbation)...")
        
        L_base = baseline_design['L_mm']
        D_base_base = baseline_design['D_base_mm'] 
        D_tip_base = baseline_design['D_tip_mm']
        
        # Baseline performance
        baseline_metrics = self.predict_performance(L_base, D_base_base, D_tip_base)
        
        sensitivity_results = []
        
        # Perturb each parameter
        for param, base_val in [('L', L_base), ('D_base', D_base_base), ('D_tip', D_tip_base)]:
            for direction in [-1, 1]:
                perturbed_val = base_val * (1 + direction * perturbation)
                
                if param == 'L':
                    metrics = self.predict_performance(perturbed_val, D_base_base, D_tip_base)
                elif param == 'D_base':
                    metrics = self.predict_performance(L_base, perturbed_val, D_tip_base)
                else:  # D_tip
                    metrics = self.predict_performance(L_base, D_base_base, perturbed_val)
                
                # Calculate sensitivities
                for metric_name, metric_val in metrics.items():
                    if metric_name in baseline_metrics:
                        sensitivity = (metric_val - baseline_metrics[metric_name]) / baseline_metrics[metric_name]
                        sensitivity_results.append({
                            'parameter': param,
                            'direction': 'increase' if direction > 0 else 'decrease',
                            'perturbation': direction * perturbation * 100,
                            'metric': metric_name,
                            'baseline_value': baseline_metrics[metric_name],
                            'perturbed_value': metric_val,
                            'sensitivity': sensitivity
                        })
        
        df_sensitivity = pd.DataFrame(sensitivity_results)
        
        # Print most sensitive parameters
        print("\n📊 Most Sensitive Parameters:")
        for metric in ['flow_efficiency', 'pressure_drop', 'mean_velocity']:
            if metric in df_sensitivity['metric'].values:
                metric_data = df_sensitivity[df_sensitivity['metric'] == metric]
                max_sensitivity = metric_data.loc[metric_data['sensitivity'].abs().idxmax()]
                print(f"   {metric}: {max_sensitivity['parameter']} "
                      f"({max_sensitivity['sensitivity']:.2%} per {perturbation*100:.0f}% change)")
        
        return df_sensitivity
        
    def design_space_exploration(self, bounds: Dict[str, Tuple[float, float]], 
                                n_samples: int = 1000) -> pd.DataFrame:
        """Explore design space with random sampling."""
        print(f"🌐 Exploring design space with {n_samples} samples...")
        
        # Random sampling
        L_samples = np.random.uniform(bounds['L'][0], bounds['L'][1], n_samples)
        D_base_samples = np.random.uniform(bounds['D_base'][0], bounds['D_base'][1], n_samples)
        D_tip_samples = np.random.uniform(bounds['D_tip'][0], bounds['D_tip'][1], n_samples)
        
        exploration_results = []
        
        for i in range(n_samples):
            if i % 100 == 0:
                print(f"   Progress: {i/n_samples*100:.1f}%")
                
            L, D_base, D_tip = L_samples[i], D_base_samples[i], D_tip_samples[i]
            
            # Skip invalid geometries
            if D_tip >= D_base:
                continue
                
            try:
                metrics = self.predict_performance(L, D_base, D_tip)
                exploration_results.append({
                    'L_mm': L,
                    'D_base_mm': D_base, 
                    'D_tip_mm': D_tip,
                    **metrics
                })
            except Exception:
                continue
        
        df_exploration = pd.DataFrame(exploration_results)
        print(f"✅ Completed exploration: {len(df_exploration)} valid designs")
        
        return df_exploration
        
    def create_optimization_plots(self, optimal_design: Dict, 
                                 sensitivity_df: pd.DataFrame,
                                 exploration_df: pd.DataFrame,
                                 output_dir: str = "optimization_results"):
        """Create comprehensive optimization visualization."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # 1. Optimization convergence
        if self.optimization_history:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            history_df = pd.DataFrame(self.optimization_history)
            
            # Objective function convergence
            axes[0,0].plot(history_df['objective'])
            axes[0,0].set_title('Optimization Convergence')
            axes[0,0].set_xlabel('Iteration')
            axes[0,0].set_ylabel('Objective Value')
            axes[0,0].grid(True)
            
            # Parameter evolution
            axes[0,1].plot(history_df['L'], label='Length', alpha=0.7)
            axes[0,1].plot(history_df['D_base'], label='Base Diameter', alpha=0.7)
            axes[0,1].plot(history_df['D_tip'], label='Tip Diameter', alpha=0.7)
            axes[0,1].set_title('Parameter Evolution')
            axes[0,1].set_xlabel('Iteration')
            axes[0,1].set_ylabel('Dimension [mm]')
            axes[0,1].legend()
            axes[0,1].grid(True)
            
            # Performance metrics evolution
            axes[1,0].plot(history_df['flow_efficiency'], label='Flow Efficiency', alpha=0.7)
            axes[1,0].plot(history_df['pressure_drop']/1000, label='Pressure Drop/1000', alpha=0.7)
            axes[1,0].set_title('Performance Evolution')
            axes[1,0].set_xlabel('Iteration')
            axes[1,0].set_ylabel('Normalized Metrics')
            axes[1,0].legend()
            axes[1,0].grid(True)
            
            # Final design visualization
            axes[1,1].barh(['Length', 'Base Ø', 'Tip Ø'], 
                          [optimal_design['L_mm'], optimal_design['D_base_mm'], optimal_design['D_tip_mm']])
            axes[1,1].set_title('Optimal Geometry')
            axes[1,1].set_xlabel('Dimension [mm]')
            
            plt.tight_layout()
            plt.savefig(output_path / 'optimization_convergence.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 2. Sensitivity analysis heatmap
        if not sensitivity_df.empty:
            pivot_sensitivity = sensitivity_df.pivot_table(
                values='sensitivity', 
                index='parameter', 
                columns='metric',
                aggfunc='mean'
            )
            
            plt.figure(figsize=(12, 6))
            sns.heatmap(pivot_sensitivity, annot=True, cmap='RdBu_r', center=0, fmt='.3f')
            plt.title('Parameter Sensitivity Analysis')
            plt.ylabel('Design Parameters')
            plt.xlabel('Performance Metrics')
            plt.tight_layout()
            plt.savefig(output_path / 'sensitivity_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Design space exploration
        if not exploration_df.empty:
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            
            # Scatter plots of key relationships
            axes[0,0].scatter(exploration_df['taper_ratio'], exploration_df['flow_efficiency'], alpha=0.6)
            axes[0,0].set_xlabel('Taper Ratio')
            axes[0,0].set_ylabel('Flow Efficiency')
            axes[0,0].set_title('Flow Efficiency vs Taper Ratio')
            
            axes[0,1].scatter(exploration_df['aspect_ratio'], exploration_df['pressure_drop'], alpha=0.6)
            axes[0,1].set_xlabel('Aspect Ratio')
            axes[0,1].set_ylabel('Pressure Drop [Pa]')
            axes[0,1].set_title('Pressure Drop vs Aspect Ratio')
            
            axes[0,2].scatter(exploration_df['volume_mm3'], exploration_df['mean_velocity'], alpha=0.6)
            axes[0,2].set_xlabel('Volume [mm³]')
            axes[0,2].set_ylabel('Mean Velocity [m/s]')
            axes[0,2].set_title('Velocity vs Volume')
            
            # Distribution plots
            axes[1,0].hist(exploration_df['flow_efficiency'], bins=30, alpha=0.7)
            axes[1,0].axvline(optimal_design['flow_efficiency'], color='red', linestyle='--', 
                             label='Optimal')
            axes[1,0].set_xlabel('Flow Efficiency')
            axes[1,0].set_ylabel('Count')
            axes[1,0].set_title('Flow Efficiency Distribution')
            axes[1,0].legend()
            
            axes[1,1].hist(exploration_df['pressure_drop'], bins=30, alpha=0.7)
            axes[1,1].axvline(optimal_design['pressure_drop'], color='red', linestyle='--', 
                             label='Optimal')
            axes[1,1].set_xlabel('Pressure Drop [Pa]')
            axes[1,1].set_ylabel('Count')
            axes[1,1].set_title('Pressure Drop Distribution')
            axes[1,1].legend()
            
            axes[1,2].hist(exploration_df['velocity_uniformity'], bins=30, alpha=0.7)
            axes[1,2].axvline(optimal_design['velocity_uniformity'], color='red', linestyle='--', 
                             label='Optimal')
            axes[1,2].set_xlabel('Velocity Uniformity')
            axes[1,2].set_ylabel('Count')
            axes[1,2].set_title('Velocity Uniformity Distribution')
            axes[1,2].legend()
            
            plt.tight_layout()
            plt.savefig(output_path / 'design_space_exploration.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"📊 Optimization plots saved to {output_path}/")

def run_design_optimization():
    """Run comprehensive design optimization workflow."""
    print("🚀 MICRONEEDLE DESIGN OPTIMIZATION TOOLKIT")
    print("="*60)
    
    # Initialize optimizer with best model
    optimizer = MicroneedleDesignOptimizer(
        "examples/navier_stokes/outputs/22-08-32/checkpoints/epoch_99999_225174.953125.ckpt"
    )
    
    # Define optimization parameters
    bounds = {
        'L': (0.5, 2.0),           # Length: 0.5-2.0 mm
        'D_base': (0.1, 0.4),      # Base diameter: 0.1-0.4 mm
        'D_tip': (0.02, 0.1)       # Tip diameter: 0.02-0.1 mm
    }
    
    weights = {
        'flow_efficiency': 1.0,    # Maximize flow efficiency
        'pressure_drop': 0.5,      # Minimize pressure drop
        'penetration_force': 0.3,  # Minimize penetration force
        'volume': 0.2,             # Minimize material usage
        'uniformity': 0.4          # Maximize velocity uniformity
    }
    
    # Run optimization
    optimal_design = optimizer.optimize_design(bounds, weights, method='differential_evolution')
    
    # Sensitivity analysis
    sensitivity_df = optimizer.sensitivity_analysis(optimal_design)
    
    # Design space exploration
    exploration_df = optimizer.design_space_exploration(bounds, n_samples=500)
    
    # Create comprehensive plots
    optimizer.create_optimization_plots(optimal_design, sensitivity_df, exploration_df)
    
    return optimal_design, sensitivity_df, exploration_df

if __name__ == "__main__":
    optimal_design, sensitivity_df, exploration_df = run_design_optimization()