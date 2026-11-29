#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spectral Attention Analysis Utilities

Provides tools to analyze and visualize spectral attention weights across different
encoder levels to understand which spectral bands contribute most to FVC discrimination.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import os


class SpectralAttentionAnalyzer:
    """Analyzes spectral attention weights to understand band importance for FVC classification."""
    
    def __init__(self, band_names: Optional[List[str]] = None):
        """
        Args:
            band_names: Names of spectral bands (e.g., ['Blue', 'Green', 'Red', 'NIR', 'SWIR'])
        """
        self.band_names = band_names or [f'Band_{i}' for i in range(5)]
        self.attention_history = []
        
    def store_attention_weights(self, weights_dict: Dict[str, torch.Tensor]):
        """
        Store attention weights from a forward pass.
        
        Args:
            weights_dict: Dictionary with keys like 'input', 'encoder_0', etc.
        """
        # Convert to CPU and numpy
        weights_cpu = {
            k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v 
            for k, v in weights_dict.items()
        }
        self.attention_history.append(weights_cpu)
    
    def get_average_attention_weights(self, level: str = 'input') -> np.ndarray:
        """
        Compute average attention weights across all stored samples.
        
        Args:
            level: Which level to analyze ('input', 'encoder_0', 'encoder_1', etc.)
        
        Returns:
            Average attention weights of shape (num_bands,)
        """
        if not self.attention_history:
            raise ValueError("No attention weights stored. Run model forward pass first.")
        
        weights_at_level = [
            sample[level] for sample in self.attention_history 
            if level in sample
        ]
        
        if not weights_at_level:
            raise ValueError(f"Level '{level}' not found in attention history.")
        
        # Average across samples and batch dimension
        all_weights = np.concatenate(weights_at_level, axis=0)  # (N_total, num_bands)
        return np.mean(all_weights, axis=0)
    
    def plot_band_importance(self, save_path: Optional[str] = None, figsize=(12, 6)):
        """
        Plot spectral band importance across different encoder levels.
        
        Args:
            save_path: Path to save the plot
            figsize: Figure size
        """
        if not self.attention_history:
            raise ValueError("No attention weights stored.")
        
        # Get all available levels
        levels = sorted(set(k for sample in self.attention_history for k in sample.keys()))
        
        fig, axes = plt.subplots(1, len(levels), figsize=figsize, sharey=True)
        if len(levels) == 1:
            axes = [axes]
        
        for ax, level in zip(axes, levels):
            avg_weights = self.get_average_attention_weights(level)
            
            # Plot bar chart
            bars = ax.bar(range(len(avg_weights)), avg_weights, color='steelblue', alpha=0.7)
            ax.set_xlabel('Spectral Band')
            ax.set_ylabel('Average Attention Weight' if ax == axes[0] else '')
            ax.set_title(f'{level.replace("_", " ").title()}')
            ax.set_xticks(range(len(avg_weights)))
            ax.set_xticklabels(self.band_names[:len(avg_weights)], rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)
            
            # Highlight most important bands
            max_idx = np.argmax(avg_weights)
            bars[max_idx].set_color('coral')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Spectral attention plot saved to {save_path}")
        
        plt.show()
    
    def plot_attention_heatmap(self, save_path: Optional[str] = None, figsize=(10, 6)):
        """
        Plot heatmap of attention weights across levels and bands.
        
        Args:
            save_path: Path to save the plot
            figsize: Figure size
        """
        if not self.attention_history:
            raise ValueError("No attention weights stored.")
        
        # Get all available levels
        levels = sorted(set(k for sample in self.attention_history for k in sample.keys()))
        
        # Build matrix of average weights: (num_levels, num_bands)
        weight_matrix = []
        for level in levels:
            avg_weights = self.get_average_attention_weights(level)
            weight_matrix.append(avg_weights)
        
        weight_matrix = np.array(weight_matrix)
        
        # Create heatmap
        plt.figure(figsize=figsize)
        sns.heatmap(
            weight_matrix,
            xticklabels=self.band_names[:weight_matrix.shape[1]],
            yticklabels=[l.replace('_', ' ').title() for l in levels],
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            cbar_kws={'label': 'Attention Weight'}
        )
        plt.xlabel('Spectral Band')
        plt.ylabel('Network Level')
        plt.title('Spectral Attention Weights Across Encoder Levels')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Attention heatmap saved to {save_path}")
        
        plt.show()
    
    def get_top_discriminative_bands(self, level: str = 'input', top_k: int = 3) -> List[tuple]:
        """
        Get the most discriminative spectral bands at a given level.
        
        Args:
            level: Network level to analyze
            top_k: Number of top bands to return
        
        Returns:
            List of (band_name, weight) tuples
        """
        avg_weights = self.get_average_attention_weights(level)
        top_indices = np.argsort(avg_weights)[-top_k:][::-1]
        
        return [(self.band_names[idx], avg_weights[idx]) for idx in top_indices]
    
    def print_band_importance_summary(self):
        """Print a summary of band importance across all levels."""
        if not self.attention_history:
            raise ValueError("No attention weights stored.")
        
        levels = sorted(set(k for sample in self.attention_history for k in sample.keys()))
        
        print("\n" + "="*70)
        print("SPECTRAL BAND IMPORTANCE SUMMARY")
        print("="*70)
        
        for level in levels:
            print(f"\n{level.replace('_', ' ').title()}:")
            print("-" * 50)
            top_bands = self.get_top_discriminative_bands(level, top_k=5)
            for i, (band, weight) in enumerate(top_bands, 1):
                print(f"  {i}. {band:12s}: {weight:.4f}")
        
        print("="*70 + "\n")
    
    def save_attention_weights(self, save_path: str):
        """Save attention weight history to file."""
        np.savez_compressed(save_path, **{
            f'sample_{i}': sample for i, sample in enumerate(self.attention_history)
        })
        print(f"💾 Attention weights saved to {save_path}")
    
    def load_attention_weights(self, load_path: str):
        """Load attention weight history from file."""
        data = np.load(load_path, allow_pickle=True)
        self.attention_history = [data[k].item() for k in sorted(data.keys())]
        print(f"📂 Loaded {len(self.attention_history)} attention weight samples from {load_path}")


def analyze_spectral_contribution_to_fvc(
    model, 
    dataloader, 
    band_names: Optional[List[str]] = None,
    num_samples: int = 100,
    save_dir: Optional[str] = None
):
    """
    Analyze which spectral bands contribute most to FVC class discrimination.
    
    Args:
        model: UNetModel with spectral attention
        dataloader: DataLoader for the dataset
        band_names: Names of spectral bands
        num_samples: Number of samples to analyze
        save_dir: Directory to save analysis results
    
    Returns:
        SpectralAttentionAnalyzer instance with results
    """
    model.eval()
    analyzer = SpectralAttentionAnalyzer(band_names=band_names)
    
    print(f"🔬 Analyzing spectral contributions from {num_samples} samples...")
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(dataloader):
            if i >= num_samples:
                break
            
            # Forward pass
            images = images.to(model.device if hasattr(model, 'device') else 'cuda')
            _ = model(images)
            
            # Extract attention weights
            if hasattr(model, 'spectral_attention_weights'):
                analyzer.store_attention_weights(model.spectral_attention_weights)
    
    print(f"✅ Analyzed {len(analyzer.attention_history)} samples")
    
    # Generate visualizations
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        analyzer.plot_band_importance(
            save_path=os.path.join(save_dir, 'spectral_band_importance.png')
        )
        analyzer.plot_attention_heatmap(
            save_path=os.path.join(save_dir, 'spectral_attention_heatmap.png')
        )
        analyzer.save_attention_weights(
            save_path=os.path.join(save_dir, 'attention_weights.npz')
        )
    else:
        analyzer.plot_band_importance()
        analyzer.plot_attention_heatmap()
    
    # Print summary
    analyzer.print_band_importance_summary()
    
    return analyzer


if __name__ == "__main__":
    print("Spectral Attention Analysis Utilities")
    print("Import this module to analyze spectral band importance in your FVC model.")
