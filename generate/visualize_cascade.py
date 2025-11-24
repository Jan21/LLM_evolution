"""
Module for visualizing cascade graphs with conditional edges.
"""
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from typing import List, Tuple
import numpy as np


def visualize_cascade(graphs: List[nx.Graph], figsize: Tuple[int, int] = (20, 6), save_path: str = None):
    """
    Visualize a cascade of graphs with conditional edges highlighted.

    Args:
        graphs: List of NetworkX graphs in the cascade
        figsize: Figure size (width, height)
        save_path: Optional path to save the figure
    """
    num_graphs = len(graphs)

    # Create figure with subplots
    fig, axes = plt.subplots(1, num_graphs, figsize=figsize)

    # Handle single graph case
    if num_graphs == 1:
        axes = [axes]

    for idx, (G, ax) in enumerate(zip(graphs, axes)):
        # Use circular layout for cycle graphs
        pos = nx.circular_layout(G)

        # Separate edges into conditioned and unconditioned
        unconditioned_edges = []
        conditioned_edges = []
        edge_labels = {}

        for u, v in G.edges():
            if G[u][v]['conditioned']:
                conditioned_edges.append((u, v))

                # Create label for the condition
                condition = G[u][v]['condition']
                label = f"G{condition['graph_idx']}:v{condition['vertex']}"
                edge_labels[(u, v)] = label
            else:
                unconditioned_edges.append((u, v))

        # Draw unconditioned edges (normal, black)
        nx.draw_networkx_edges(
            G, pos,
            edgelist=unconditioned_edges,
            edge_color='black',
            width=1.5,
            alpha=0.5,
            ax=ax
        )

        # Draw conditioned edges (red, thicker)
        nx.draw_networkx_edges(
            G, pos,
            edgelist=conditioned_edges,
            edge_color='red',
            width=3.0,
            alpha=0.8,
            ax=ax,
            style='dashed'
        )

        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos,
            node_color='lightblue',
            node_size=500,
            ax=ax
        )

        # Draw node labels
        nx.draw_networkx_labels(
            G, pos,
            font_size=10,
            font_weight='bold',
            ax=ax
        )

        # Draw edge labels for conditioned edges
        if edge_labels:
            # Adjust label positions slightly away from edges
            label_pos = {}
            for edge in edge_labels:
                u, v = edge
                # Calculate midpoint
                x = (pos[u][0] + pos[v][0]) / 2
                y = (pos[u][1] + pos[v][1]) / 2

                # Offset slightly outward from center
                center_x, center_y = 0, 0
                offset = 0.15
                dx = x - center_x
                dy = y - center_y
                norm = np.sqrt(dx**2 + dy**2)
                if norm > 0:
                    x += (dx / norm) * offset
                    y += (dy / norm) * offset

                label_pos[edge] = (x, y)

            # Draw labels
            for edge, label in edge_labels.items():
                x, y = label_pos[edge]
                ax.text(
                    x, y, label,
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    ha='center',
                    va='center'
                )

        # Set title
        num_conditioned = len(conditioned_edges)
        num_total = G.number_of_edges()
        ax.set_title(
            f'Graph {idx} (Level {idx})\n'
            f'{num_conditioned}/{num_total} conditioned edges',
            fontsize=12,
            fontweight='bold'
        )

        ax.axis('off')

    # Add overall title
    fig.suptitle(
        'Cascade Graph Visualization\n'
        'Red dashed edges are conditioned, labels show condition (Graph:Vertex)',
        fontsize=14,
        fontweight='bold'
    )

    plt.tight_layout()

    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")

    plt.show()


def print_cascade_info(graphs: List[nx.Graph]):
    """
    Print detailed information about the cascade graphs.

    Args:
        graphs: List of NetworkX graphs in the cascade
    """
    print("\n" + "="*70)
    print("CASCADE GRAPH INFORMATION")
    print("="*70)

    for idx, G in enumerate(graphs):
        print(f"\nGraph {idx} (Level {idx}):")
        print(f"  Number of vertices: {G.number_of_nodes()}")
        print(f"  Number of edges: {G.number_of_edges()}")

        conditioned_edges = [(u, v) for u, v in G.edges() if G[u][v]['conditioned']]
        print(f"  Conditioned edges: {len(conditioned_edges)}")

        if conditioned_edges:
            print(f"  Conditioned edge details:")
            for u, v in conditioned_edges:
                condition = G[u][v]['condition']
                print(f"    Edge ({u}, {v}) -> Graph {condition['graph_idx']}, Vertex {condition['vertex']}")

    print("\n" + "="*70)
