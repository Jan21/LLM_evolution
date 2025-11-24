"""
Main script to generate, visualize, and save cascade graphs.
"""
import hydra
from omegaconf import DictConfig
import os
import sys
from pathlib import Path

# Add parent directory to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from generate.cascade_graph import CascadeGraphGenerator
from generate.visualize_cascade import visualize_cascade, print_cascade_info


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """
    Main function to generate cascade graphs.

    Args:
        cfg: Hydra configuration
    """
    # Extract cascade configuration (loaded directly into cfg.data from graph_cascade.yaml)
    cascade_cfg = cfg.data

    print("\n" + "="*70)
    print("GENERATING CASCADE GRAPHS")
    print("="*70)
    print(f"Configuration:")
    print(f"  Number of graphs: {cascade_cfg.num_graphs}")
    print(f"  Number of vertices per graph: {cascade_cfg.num_vertices}")
    print(f"  Conditioned edge ratio: {cascade_cfg.conditioned_edge_ratio}")
    print(f"  Random seed: {cascade_cfg.seed}")
    print("="*70 + "\n")

    # Create generator
    generator = CascadeGraphGenerator(
        num_graphs=cascade_cfg.num_graphs,
        num_vertices=cascade_cfg.num_vertices,
        conditioned_edge_ratio=cascade_cfg.conditioned_edge_ratio,
        seed=cascade_cfg.seed
    )

    # Generate cascade
    graphs = generator.generate_cascade()

    # Print cascade information
    print_cascade_info(graphs)

    # Create temp directory if it doesn't exist
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)

    # Save cascade to pickle file
    pickle_path = os.path.join(temp_dir, "cascade_graphs.pkl")
    generator.save_cascade(pickle_path)

    # Save visualization
    viz_path = os.path.join(temp_dir, "cascade_visualization.png")
    print(f"\nGenerating visualization...")
    visualize_cascade(graphs, save_path=viz_path)

    print(f"\n{'='*70}")
    print("GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"Cascade saved to: {pickle_path}")
    print(f"Visualization saved to: {viz_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
