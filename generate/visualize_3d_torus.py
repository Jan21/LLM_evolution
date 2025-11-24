"""
Script to create 3D torus visualization of product graph using matplotlib.
The visualization is interactive - you can rotate it with your mouse.
"""
import sys
from pathlib import Path
import os

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from generate.visualize_product_3d_matplotlib import (
    visualize_product_graph_3d_torus_matplotlib,
    visualize_product_graph_3d_comparison_matplotlib,
    create_interactive_3d_animation
)
import pickle
import matplotlib.pyplot as plt


def main():
    """Load product graph and create 3D torus visualizations."""
    # Paths
    small_cascade_path = "temp/cascade_graphs.pkl"
    small_product_path = "temp/product_graph.pkl"

    print("="*70)
    print("3D TORUS VISUALIZATION")
    print("="*70)

    # Load cascade and product graph
    print(f"\nLoading graphs...")
    with open(small_cascade_path, 'rb') as f:
        cascade_graphs = pickle.load(f)

    with open(small_product_path, 'rb') as f:
        product_graph = pickle.load(f)

    print(f"  Cascade: {len(cascade_graphs)} graphs ({cascade_graphs[0].number_of_nodes()} vertices each)")
    print(f"  Product graph: {product_graph.number_of_nodes()} nodes, "
          f"{product_graph.number_of_edges()} edges")

    # Create output directory
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)

    # Visualization 1: Basic 3D torus (with missing edges shown)
    print("\n" + "="*70)
    print("Creating 3D torus visualization (with missing edges)...")
    print("="*70)

    viz_path_1 = os.path.join(temp_dir, "product_graph_3d_torus.png")
    fig1, ax1 = visualize_product_graph_3d_torus_matplotlib(
        product_graph,
        cascade_graphs,
        save_path=viz_path_1,
        R=2.5,
        r=1.0,
        show_missing_edges=True,
        show_surface=False,
        elev=20,
        azim=45
    )


    print("\n" + "="*70)
    print("VISUALIZATIONS COMPLETE")
    print("="*70)
    print(f"\nCreated files:")
    print(f"  1. 3D torus:         {viz_path_1}")

    print(f"\nThe matplotlib windows are INTERACTIVE!")
    print(f"  - Left click + drag: Rotate view")
    print(f"  - Right click + drag: Zoom")
    print(f"  - Middle click + drag: Pan")
    print("="*70 + "\n")

    # Show plots (comment out for non-interactive)
    plt.show()
    print("\nNote: Interactive display disabled. Files have been saved.")
    print("To view interactively, uncomment plt.show() in the script.")


if __name__ == "__main__":
    main()
