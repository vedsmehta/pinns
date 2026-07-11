#!/usr/bin/env python3
"""
Comprehensive Sensitivity Analysis for Microneedle PINN Model

This script performs detailed sensitivity analysis on the trained PINN model
to understand how geometry parameters affect flow field predictions and
design optimization outcomes.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from typing import Dict, List, Tuple
from itertools import product
from tqdm import tqdm
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# Import optimization tools
from demo_optimization import MicroneedleOptimizer

class PINNSensitivityAnalyzer:
    """Comprehensive sensitivity analysis for PINN model predictions."""
    
    def __init__(self):
        """Initialize sensitivity analyzer."""
        self.optimizer = MicroneedleOptimizer()
        self.baseline_design = {
            'L_mm': 1.0,
            'D_base_mm': 0.2, 
            'D_tip_mm': 0.05
        }
        self.results = {}
        print("🔍 Sensitivity analyzer initialized!")
        
    def local_sensitivity_analysis(self, perturbation_levels: List[float] = [-0.2, -0.1, -0.05, 0.05, 0.1, 0.2]) -> pd.DataFrame:
        """Perform local sensitivity analysis around baseline design."""
        
        print(f"🔍 Running local sensitivity analysis...")
        print(f"   Baseline: L={self.baseline_design['L_mm']:.2f}, Db={self.baseline_design['D_base_mm']:.2f}, Dt={self.baseline_design['D_tip_mm']:.2f}")
        print(f"   Perturbation levels: {perturbation_levels}")
        
        # Get baseline performance
        baseline_metrics = self.optimizer.predict_performance(
            self.baseline_design['L_mm'],
            self.baseline_design['D_base_mm'],
            self.baseline_design['D_tip_mm']
        )
        
        sensitivity_results = []
        
        parameters = ['L_mm', 'D_base_mm', 'D_tip_mm']
        
        for param in parameters:
            for perturbation in perturbation_levels:
                if perturbation == 0:
                    continue
                    
                # Create perturbed geometry
                perturbed_design = self.baseline_design.copy()
                perturbed_design[param] *= (1 + perturbation)
                
                # Skip invalid geometries
                if (perturbed_design['D_tip_mm'] >= perturbed_design['D_base_mm'] or 
                    any(v <= 0 for v in perturbed_design.values())):
                    continue
                
                try:
                    # Get perturbed performance
                    perturbed_metrics = self.optimizer.predict_performance(
                        perturbed_design['L_mm'],
                        perturbed_design['D_base_mm'],
                        perturbed_design['D_tip_mm']
                    )
                    
                    # Calculate sensitivities for each metric
                    for metric_name, baseline_val in baseline_metrics.items():
                        if metric_name in perturbed_metrics and baseline_val != 0:
                            perturbed_val = perturbed_metrics[metric_name]
                            
                            # Relative sensitivity: (ΔMetric/Metric) / (ΔParam/Param)
                            relative_change_metric = (perturbed_val - baseline_val) / baseline_val
                            relative_sensitivity = relative_change_metric / perturbation
                            
                            # Absolute sensitivity: ΔMetric / ΔParam
                            param_change = self.baseline_design[param] * perturbation
                            absolute_sensitivity = (perturbed_val - baseline_val) / param_change
                            
                            sensitivity_results.append({
                                'parameter': param,
                                'perturbation_percent': perturbation * 100,
                                'metric': metric_name,
                                'baseline_value': baseline_val,
                                'perturbed_value': perturbed_val,
                                'absolute_change': perturbed_val - baseline_val,
                                'relative_change_percent': relative_change_metric * 100,
                                'relative_sensitivity': relative_sensitivity,
                                'absolute_sensitivity': absolute_sensitivity
                            })
                            
                except Exception as e:
                    print(f"   Warning: Failed for {param} + {perturbation*100:.1f}%: {e}")
                    continue
        
        df_sensitivity = pd.DataFrame(sensitivity_results)
        
        # Save results
        df_sensitivity.to_csv('sensitivity_analysis_local.csv', index=False)
        print(f"✅ Local sensitivity analysis completed: {len(df_sensitivity)} data points")
        
        return df_sensitivity
        
    def global_sensitivity_analysis(self, n_samples: int = 1000) -> pd.DataFrame:
        """Perform global sensitivity analysis using Sobol sampling."""
        
        print(f"🌐 Running global sensitivity analysis with {n_samples} samples...")
        
        # Define parameter bounds
        bounds = {
            'L_mm': (0.5, 2.0),
            'D_base_mm': (0.1, 0.4),
            'D_tip_mm': (0.02, 0.1)
        }
        
        # Generate quasi-random samples (simplified Sobol-like)
        np.random.seed(42)
        samples = []
        
        for i in range(n_samples):
            L = np.random.uniform(bounds['L_mm'][0], bounds['L_mm'][1])
            D_base = np.random.uniform(bounds['D_base_mm'][0], bounds['D_base_mm'][1])
            D_tip = np.random.uniform(bounds['D_tip_mm'][0], bounds['D_tip_mm'][1])
            
            # Skip invalid geometries
            if D_tip >= D_base:
                continue
                
            samples.append({'L_mm': L, 'D_base_mm': D_base, 'D_tip_mm': D_tip})
        
        print(f"   Generated {len(samples)} valid geometry samples")
        
        # Evaluate all samples
        global_results = []
        
        for i, sample in enumerate(tqdm(samples, desc="Evaluating samples")):
            try:
                metrics = self.optimizer.predict_performance(
                    sample['L_mm'], sample['D_base_mm'], sample['D_tip_mm']
                )
                
                result = {**sample, **metrics}
                global_results.append(result)
                
            except Exception:
                continue
        
        df_global = pd.DataFrame(global_results)
        
        # Calculate Sobol indices (simplified)
        sobol_indices = self.calculate_sobol_indices(df_global)
        
        # Save results
        df_global.to_csv('sensitivity_analysis_global.csv', index=False)
        sobol_indices.to_csv('sobol_sensitivity_indices.csv', index=False)
        
        print(f"✅ Global sensitivity analysis completed: {len(df_global)} evaluations")
        
        return df_global, sobol_indices
        
    def calculate_sobol_indices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate simplified Sobol sensitivity indices."""
        
        parameters = ['L_mm', 'D_base_mm', 'D_tip_mm']
        metrics = ['mean_velocity', 'pressure_drop', 'flow_efficiency', 'velocity_uniformity']
        
        sobol_results = []
        
        for metric in metrics:
            if metric not in df.columns:
                continue
                
            y = df[metric].values
            total_variance = np.var(y)
            
            for param in parameters:
                if param not in df.columns:
                    continue
                    
                x = df[param].values
                
                # Calculate first-order Sobol index (simplified)
                # This is a simplified approximation - full Sobol requires specific sampling
                correlation = np.corrcoef(x, y)[0, 1]
                first_order_index = correlation**2  # Simplified approximation
                
                sobol_results.append({
                    'parameter': param,
                    'metric': metric,
                    'first_order_index': first_order_index,
                    'correlation': correlation,
                    'variance_explained': first_order_index * 100
                })
        
        return pd.DataFrame(sobol_results)
        
    def create_sensitivity_visualizations(self, df_local: pd.DataFrame, 
                                        df_global: pd.DataFrame, 
                                        sobol_indices: pd.DataFrame):
        """Create comprehensive sensitivity analysis visualizations."""
        
        print("📊 Creating sensitivity analysis visualizations...")
        
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # 1. Local Sensitivity Heatmap
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Relative sensitivity heatmap
        pivot_rel = df_local.pivot_table(
            values='relative_sensitivity', 
            index='parameter', 
            columns='metric',
            aggfunc='mean'
        )
        
        sns.heatmap(pivot_rel, annot=True, cmap='RdBu_r', center=0, fmt='.2f', ax=axes[0,0])
        axes[0,0].set_title('Relative Sensitivity (Local Analysis)')
        axes[0,0].set_ylabel('Design Parameters')
        
        # Absolute sensitivity heatmap
        pivot_abs = df_local.pivot_table(
            values='absolute_sensitivity',
            index='parameter',
            columns='metric', 
            aggfunc='mean'
        )
        
        sns.heatmap(pivot_abs, annot=True, cmap='viridis', fmt='.3f', ax=axes[0,1])
        axes[0,1].set_title('Absolute Sensitivity (Local Analysis)')
        axes[0,1].set_ylabel('Design Parameters')
        
        # Parameter correlation matrix
        params = ['L_mm', 'D_base_mm', 'D_tip_mm']
        metrics = ['mean_velocity', 'pressure_drop', 'flow_efficiency', 'velocity_uniformity']
        
        if all(col in df_global.columns for col in params + metrics):
            corr_matrix = df_global[params + metrics].corr()
            
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', ax=axes[1,0])
            axes[1,0].set_title('Parameter-Metric Correlation Matrix')
        
        # Sobol indices bar plot
        if not sobol_indices.empty:
            # Select a key metric for visualization
            key_metric_data = sobol_indices[sobol_indices['metric'] == 'flow_efficiency']
            if not key_metric_data.empty:
                axes[1,1].bar(key_metric_data['parameter'], key_metric_data['variance_explained'])
                axes[1,1].set_title('Variance Explained - Flow Efficiency')
                axes[1,1].set_ylabel('Variance Explained (%)')
                axes[1,1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('sensitivity_analysis_comprehensive.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Parameter sweep visualizations
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Length sensitivity
        length_data = df_local[df_local['parameter'] == 'L_mm']
        if not length_data.empty:
            for i, metric in enumerate(['mean_velocity', 'pressure_drop', 'flow_efficiency']):
                metric_data = length_data[length_data['metric'] == metric]
                if not metric_data.empty:
                    axes[0,i].plot(metric_data['perturbation_percent'], metric_data['relative_change_percent'], 'o-')
                    axes[0,i].set_xlabel('Length Perturbation (%)')
                    axes[0,i].set_ylabel(f'{metric} Change (%)')
                    axes[0,i].set_title(f'Length Sensitivity - {metric}')
                    axes[0,i].grid(True, alpha=0.3)
                    axes[0,i].axhline(y=0, color='r', linestyle='--', alpha=0.5)
                    axes[0,i].axvline(x=0, color='r', linestyle='--', alpha=0.5)
        
        # Diameter sensitivity
        diameter_data = df_local[df_local['parameter'] == 'D_base_mm']
        if not diameter_data.empty:
            for i, metric in enumerate(['mean_velocity', 'pressure_drop', 'flow_efficiency']):
                metric_data = diameter_data[diameter_data['metric'] == metric]
                if not metric_data.empty:
                    axes[1,i].plot(metric_data['perturbation_percent'], metric_data['relative_change_percent'], 's-', color='orange')
                    axes[1,i].set_xlabel('Base Diameter Perturbation (%)')
                    axes[1,i].set_ylabel(f'{metric} Change (%)')
                    axes[1,i].set_title(f'Base Diameter Sensitivity - {metric}')
                    axes[1,i].grid(True, alpha=0.3)
                    axes[1,i].axhline(y=0, color='r', linestyle='--', alpha=0.5)
                    axes[1,i].axvline(x=0, color='r', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig('parameter_sweep_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Global sensitivity scatter plots
        if not df_global.empty:
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            
            # Scatter plots for each parameter vs key metrics
            params = ['L_mm', 'D_base_mm', 'D_tip_mm']
            
            for i, param in enumerate(params):
                # Flow efficiency vs parameter
                axes[0,i].scatter(df_global[param], df_global['flow_efficiency'], alpha=0.6, s=10)
                axes[0,i].set_xlabel(f'{param}')
                axes[0,i].set_ylabel('Flow Efficiency')
                axes[0,i].set_title(f'Flow Efficiency vs {param}')
                axes[0,i].grid(True, alpha=0.3)
                
                # Pressure drop vs parameter
                axes[1,i].scatter(df_global[param], df_global['pressure_drop'], alpha=0.6, s=10, color='orange')
                axes[1,i].set_xlabel(f'{param}')
                axes[1,i].set_ylabel('Pressure Drop (Pa)')
                axes[1,i].set_title(f'Pressure Drop vs {param}')
                axes[1,i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('global_sensitivity_scatter.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print("📊 Sensitivity visualizations saved!")
        
    def interaction_analysis(self, n_samples: int = 500) -> pd.DataFrame:
        """Analyze parameter interactions."""
        
        print(f"🔄 Analyzing parameter interactions with {n_samples} samples...")
        
        # Generate samples for interaction analysis
        np.random.seed(42)
        
        L_samples = np.random.uniform(0.5, 2.0, n_samples)
        Db_samples = np.random.uniform(0.1, 0.4, n_samples)
        Dt_samples = np.random.uniform(0.02, 0.1, n_samples)
        
        interaction_results = []
        
        for i in tqdm(range(n_samples), desc="Evaluating interactions"):
            L, Db, Dt = L_samples[i], Db_samples[i], Dt_samples[i]
            
            # Skip invalid geometries
            if Dt >= Db:
                continue
                
            try:
                metrics = self.optimizer.predict_performance(L, Db, Dt)
                
                # Calculate derived parameters
                taper_ratio = Dt / Db
                aspect_ratio = L / Db
                volume = np.pi * L * (Db**2 + Db*Dt + Dt**2) / 12
                
                interaction_results.append({
                    'L_mm': L,
                    'D_base_mm': Db,
                    'D_tip_mm': Dt,
                    'taper_ratio': taper_ratio,
                    'aspect_ratio': aspect_ratio,
                    'volume_mm3': volume,
                    **metrics
                })
                
            except Exception:
                continue
        
        df_interactions = pd.DataFrame(interaction_results)
        
        # Calculate interaction effects
        if len(df_interactions) > 100:
            self.analyze_interactions(df_interactions)
        
        df_interactions.to_csv('interaction_analysis.csv', index=False)
        print(f"✅ Interaction analysis completed: {len(df_interactions)} samples")
        
        return df_interactions
        
    def analyze_interactions(self, df: pd.DataFrame):
        """Analyze and visualize parameter interactions."""
        
        # Create interaction plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Taper ratio vs Aspect ratio colored by flow efficiency
        if all(col in df.columns for col in ['taper_ratio', 'aspect_ratio', 'flow_efficiency']):
            scatter = axes[0,0].scatter(df['taper_ratio'], df['aspect_ratio'], 
                                      c=df['flow_efficiency'], cmap='viridis', alpha=0.7)
            axes[0,0].set_xlabel('Taper Ratio (Dt/Db)')
            axes[0,0].set_ylabel('Aspect Ratio (L/Db)')
            axes[0,0].set_title('Flow Efficiency in Design Space')
            plt.colorbar(scatter, ax=axes[0,0], label='Flow Efficiency')
        
        # Volume vs Pressure drop
        if all(col in df.columns for col in ['volume_mm3', 'pressure_drop']):
            axes[0,1].scatter(df['volume_mm3'], df['pressure_drop'], alpha=0.6)
            axes[0,1].set_xlabel('Volume (mm³)')
            axes[0,1].set_ylabel('Pressure Drop (Pa)')
            axes[0,1].set_title('Pressure Drop vs Volume')
            axes[0,1].grid(True, alpha=0.3)
        
        # 3D parameter space (projected to 2D)
        if all(col in df.columns for col in ['L_mm', 'D_base_mm', 'mean_velocity']):
            scatter = axes[1,0].scatter(df['L_mm'], df['D_base_mm'], 
                                      c=df['mean_velocity'], cmap='plasma', alpha=0.7)
            axes[1,0].set_xlabel('Length (mm)')
            axes[1,0].set_ylabel('Base Diameter (mm)')
            axes[1,0].set_title('Mean Velocity in Geometry Space')
            plt.colorbar(scatter, ax=axes[1,0], label='Mean Velocity (m/s)')
        
        # Performance trade-offs
        if all(col in df.columns for col in ['flow_efficiency', 'pressure_drop']):
            axes[1,1].scatter(df['flow_efficiency'], df['pressure_drop'], alpha=0.6)
            axes[1,1].set_xlabel('Flow Efficiency')
            axes[1,1].set_ylabel('Pressure Drop (Pa)')
            axes[1,1].set_title('Performance Trade-offs')
            axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('interaction_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def uncertainty_analysis(self, n_monte_carlo: int = 1000) -> pd.DataFrame:
        """Perform uncertainty analysis with Monte Carlo sampling."""
        
        print(f"🎲 Running uncertainty analysis with {n_monte_carlo} Monte Carlo samples...")
        
        # Define uncertainty in baseline design (manufacturing tolerances)
        uncertainties = {
            'L_mm': 0.02,      # ±0.02 mm manufacturing tolerance
            'D_base_mm': 0.005, # ±0.005 mm tolerance
            'D_tip_mm': 0.002   # ±0.002 mm tolerance
        }
        
        np.random.seed(42)
        uncertainty_results = []
        
        for i in tqdm(range(n_monte_carlo), desc="Monte Carlo sampling"):
            # Sample with normal distribution around baseline
            L_sample = np.random.normal(self.baseline_design['L_mm'], uncertainties['L_mm'])
            Db_sample = np.random.normal(self.baseline_design['D_base_mm'], uncertainties['D_base_mm'])
            Dt_sample = np.random.normal(self.baseline_design['D_tip_mm'], uncertainties['D_tip_mm'])
            
            # Ensure valid geometry
            L_sample = max(0.5, min(2.0, L_sample))
            Db_sample = max(0.1, min(0.4, Db_sample))
            Dt_sample = max(0.02, min(0.1, Dt_sample))
            
            if Dt_sample >= Db_sample:
                continue
                
            try:
                metrics = self.optimizer.predict_performance(L_sample, Db_sample, Dt_sample)
                
                uncertainty_results.append({
                    'sample_id': i,
                    'L_mm': L_sample,
                    'D_base_mm': Db_sample,
                    'D_tip_mm': Dt_sample,
                    **metrics
                })
                
            except Exception:
                continue
        
        df_uncertainty = pd.DataFrame(uncertainty_results)
        
        # Calculate uncertainty statistics
        if not df_uncertainty.empty:
            self.calculate_uncertainty_statistics(df_uncertainty)
        
        df_uncertainty.to_csv('uncertainty_analysis.csv', index=False)
        print(f"✅ Uncertainty analysis completed: {len(df_uncertainty)} samples")
        
        return df_uncertainty
        
    def calculate_uncertainty_statistics(self, df: pd.DataFrame):
        """Calculate and visualize uncertainty statistics."""
        
        metrics = ['mean_velocity', 'pressure_drop', 'flow_efficiency', 'velocity_uniformity']
        
        print("\n📊 UNCERTAINTY ANALYSIS RESULTS")
        print("="*40)
        
        uncertainty_stats = []
        
        for metric in metrics:
            if metric in df.columns:
                values = df[metric]
                
                stats = {
                    'metric': metric,
                    'mean': values.mean(),
                    'std': values.std(),
                    'cv_percent': (values.std() / values.mean()) * 100,  # Coefficient of variation
                    'min': values.min(),
                    'max': values.max(),
                    'p5': values.quantile(0.05),
                    'p95': values.quantile(0.95)
                }
                
                uncertainty_stats.append(stats)
                
                print(f"\n{metric.upper()}:")
                print(f"   Mean ± Std: {stats['mean']:.4f} ± {stats['std']:.4f}")
                print(f"   Coefficient of Variation: {stats['cv_percent']:.2f}%")
                print(f"   90% Confidence Interval: [{stats['p5']:.4f}, {stats['p95']:.4f}]")
        
        # Create uncertainty visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        for i, metric in enumerate(metrics[:4]):
            if metric in df.columns:
                row, col = i // 2, i % 2
                
                # Histogram with confidence intervals
                axes[row,col].hist(df[metric], bins=30, alpha=0.7, edgecolor='black')
                
                mean_val = df[metric].mean()
                std_val = df[metric].std()
                
                axes[row,col].axvline(mean_val, color='red', linestyle='-', linewidth=2, label='Mean')
                axes[row,col].axvline(mean_val - std_val, color='red', linestyle='--', alpha=0.7, label='±1σ')
                axes[row,col].axvline(mean_val + std_val, color='red', linestyle='--', alpha=0.7)
                
                axes[row,col].set_xlabel(f'{metric}')
                axes[row,col].set_ylabel('Frequency')
                axes[row,col].set_title(f'{metric} Uncertainty Distribution')
                axes[row,col].legend()
                axes[row,col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('uncertainty_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Save uncertainty statistics
        pd.DataFrame(uncertainty_stats).to_csv('uncertainty_statistics.csv', index=False)

def run_comprehensive_sensitivity_analysis():
    """Run complete sensitivity analysis workflow."""
    
    print("🔍 COMPREHENSIVE PINN SENSITIVITY ANALYSIS")
    print("="*60)
    
    # Initialize analyzer
    analyzer = PINNSensitivityAnalyzer()
    
    # 1. Local sensitivity analysis
    print("\n1️⃣ LOCAL SENSITIVITY ANALYSIS")
    df_local = analyzer.local_sensitivity_analysis()
    
    # 2. Global sensitivity analysis  
    print("\n2️⃣ GLOBAL SENSITIVITY ANALYSIS")
    df_global, sobol_indices = analyzer.global_sensitivity_analysis(n_samples=500)
    
    # 3. Interaction analysis
    print("\n3️⃣ PARAMETER INTERACTION ANALYSIS")
    df_interactions = analyzer.interaction_analysis(n_samples=300)
    
    # 4. Uncertainty analysis
    print("\n4️⃣ UNCERTAINTY ANALYSIS")
    df_uncertainty = analyzer.uncertainty_analysis(n_monte_carlo=500)
    
    # 5. Create comprehensive visualizations
    print("\n5️⃣ CREATING VISUALIZATIONS")
    analyzer.create_sensitivity_visualizations(df_local, df_global, sobol_indices)
    
    # Summary report
    print("\n" + "="*60)
    print("🎉 SENSITIVITY ANALYSIS COMPLETE!")
    print("="*60)
    print("📊 Generated Files:")
    print("   • sensitivity_analysis_local.csv")
    print("   • sensitivity_analysis_global.csv") 
    print("   • sobol_sensitivity_indices.csv")
    print("   • interaction_analysis.csv")
    print("   • uncertainty_analysis.csv")
    print("   • uncertainty_statistics.csv")
    print("\n📈 Generated Plots:")
    print("   • sensitivity_analysis_comprehensive.png")
    print("   • parameter_sweep_analysis.png")
    print("   • global_sensitivity_scatter.png")
    print("   • interaction_analysis.png")
    print("   • uncertainty_distributions.png")
    
    return {
        'local': df_local,
        'global': df_global,
        'sobol': sobol_indices,
        'interactions': df_interactions,
        'uncertainty': df_uncertainty
    }

if __name__ == "__main__":
    results = run_comprehensive_sensitivity_analysis()