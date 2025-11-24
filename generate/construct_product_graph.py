"""
Script to load cascade graphs and construct/visualize the product graph.
"""
import sys
from pathlib import Path
import os

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from generate.product_graph import CascadeProductGraph

from generate.visualize_product_3d_matplotlib import (
    visualize_product_graph_3d_torus_matplotlib,
    visualize_product_graph_3d_comparison_matplotlib
)
import pickle
import matplotlib.pyplot as plt


def main():
    """Load cascade, construct product graph, and visualize."""
    # Configuration
    cascade_path = "temp/cascade_graphs.pkl"

    if not os.path.exists(cascade_path):
        print(f"Error: Cascade file not found: {cascade_path}")
        print("Please run test_cascade.py first to generate the cascade.")
        return

    print("="*70)
    print("CONSTRUCTING PRODUCT GRAPH FROM CASCADE")
    print("="*70)
    print(f"\nLoading cascade from: {cascade_path}")

    # Load cascade graphs
    with open(cascade_path, 'rb') as f:
        cascade_graphs = pickle.load(f)

    print(f"Loaded {len(cascade_graphs)} cascade graphs")
    for i, G in enumerate(cascade_graphs):
        conditioned = sum(1 for u, v in G.edges() if G[u][v]['conditioned'])
        print(f"  Graph {i}: {G.number_of_nodes()} nodes, "
              f"{G.number_of_edges()} edges ({conditioned} conditioned)")

    # Construct product graph
    builder = CascadeProductGraph(cascade_graphs)
    product_graph = builder.construct_product_graph()

    # Save product graph
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)

    product_path = os.path.join(temp_dir, "product_graph.pkl")
    builder.save_product_graph(product_path)

    # Visualize
    print("\n" + "="*70)
    print("VISUALIZING PRODUCT GRAPH")
    print("="*70)

    # 2D Visualizations
    # Standard visualization
    viz_path = os.path.join(temp_dir, "product_graph_visualization.png")
    print("\nCreating standard 2D visualization...")



    # 3D Torus Visualizations (only for 2-graph cascades)
    if len(cascade_graphs) == 2:
        print("\n" + "="*70)
        print("CREATING 3D TORUS VISUALIZATIONS")
        print("="*70)

        # 3D torus with missing edges
        print("\nCreating 3D torus visualization (with missing edges)...")
        viz_path_3d = os.path.join(temp_dir, "product_graph_3d_torus.png")
        fig1, ax1 = visualize_product_graph_3d_torus_matplotlib(
            product_graph,
            cascade_graphs,
            save_path=viz_path_3d,
            R=2.5,
            r=1.0,
            show_missing_edges=True,
            show_surface=False,
            elev=20,
            azim=45
        )

    print("\n" + "="*70)
    print("COMPLETE")
    print("="*70)
    print(f"\nProduct graph saved to: {product_path}")
    print(f"\n2D Visualizations:")
    print(f"  - Standard: {viz_path}")
    if len(cascade_graphs) == 2:
        print(f"\n3D Visualizations:")
        print(f"  - 3D torus:         {viz_path_3d}")
    print("\n" + "="*70 + "\n")

    # Show interactive plots (comment out for non-interactive)
    plt.show()


if __name__ == "__main__":
    main()
