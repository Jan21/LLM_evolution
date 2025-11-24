"""
Module for 3D visualization of product graphs as tori using matplotlib.
This provides interactive rotation capabilities.
"""
import networkx as nx
import numpy as np
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import matplotlib.animation as animation


def compute_torus_positions(n0: int, n1: int, R: float = 3.0, r: float = 1.0) -> dict:
    """
    Compute 3D positions for nodes arranged on a torus.

    Args:
        n0: Number of vertices in first circle (major circle)
        n1: Number of vertices in second circle (minor circle)
        R: Major radius (distance from center to tube center)
        r: Minor radius (tube radius)

    Returns:
        Dictionary mapping (i, j) to (x, y, z) coordinates
    """
    positions = {}

    for i in range(n0):
        # Angle around the major circle
        theta = 2 * np.pi * i / n0

        for j in range(n1):
            # Angle around the minor circle
            phi = 2 * np.pi * j / n1

            # Torus parametric equations
            x = (R + r * np.cos(phi)) * np.cos(theta)
            y = (R + r * np.cos(phi)) * np.sin(theta)
            z = r * np.sin(phi)

            positions[(i, j)] = (x, y, z)

    return positions


def visualize_product_graph_3d_torus_matplotlib(
    product_graph: nx.Graph,
    cascade_graphs: List[nx.Graph],
    save_path: Optional[str] = None,
    R: float = 3.0,
    r: float = 1.0,
    show_missing_edges: bool = True,
    show_surface: bool = False,
    figsize: Tuple[int, int] = (14, 10),
    elev: float = 20,
    azim: float = 45
):
    """
    Visualize product graph as a 3D torus using matplotlib.

    Args:
        product_graph: The product graph to visualize
        cascade_graphs: List of cascade graphs
        save_path: Optional path to save the figure
        R: Major radius of torus
        r: Minor radius of torus
        show_missing_edges: Whether to show potential edges that are missing
        show_surface: Whether to show the torus surface
        figsize: Figure size
        elev: Elevation angle for viewing
        azim: Azimuth angle for viewing
    """
    if len(cascade_graphs) != 2:
        print("3D torus visualization only supports 2-graph cascades")
        return None

    # Get dimensions
    n0 = cascade_graphs[0].number_of_nodes()
    n1 = cascade_graphs[1].number_of_nodes()

    print(f"\nCreating 3D torus visualization (matplotlib)...")
    print(f"  Torus dimensions: {n0} × {n1}")
    print(f"  Major radius R = {R}, Minor radius r = {r}")

    # Compute torus positions
    pos = compute_torus_positions(n0, n1, R, r)

    # Create figure
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # Separate edges by type
    normal_edges = []
    conditioned_edges = []
    horizontal_edges = []
    vertical_edges = []

    for u, v, data in product_graph.edges(data=True):
        if data.get('conditioned', False):
            conditioned_edges.append((u, v))
        else:
            normal_edges.append((u, v))

        # Classify by direction
        if u[0] != v[0]:  # Graph 0 transition
            horizontal_edges.append((u, v))
        else:  # Graph 1 transition
            vertical_edges.append((u, v))

    # Find missing edges
    missing_edges = []
    if show_missing_edges:
        for i in range(n0):
            for j in range(n1):
                node = (i, j)
                # Check horizontal (Graph 0)
                next_i = (i + 1) % n0
                neighbor = (next_i, j)
                if not product_graph.has_edge(node, neighbor):
                    missing_edges.append((node, neighbor))

                # Check vertical (Graph 1)
                next_j = (j + 1) % n1
                neighbor = (i, next_j)
                if not product_graph.has_edge(node, neighbor):
                    missing_edges.append((node, neighbor))

    print(f"  Present edges: {product_graph.number_of_edges()}")
    print(f"  Missing edges: {len(missing_edges)}")

    # Draw torus surface if requested
    if show_surface:
        theta = np.linspace(0, 2 * np.pi, 40)
        phi = np.linspace(0, 2 * np.pi, 40)
        theta, phi = np.meshgrid(theta, phi)

        x = (R + r * np.cos(phi)) * np.cos(theta)
        y = (R + r * np.cos(phi)) * np.sin(theta)
        z = r * np.sin(phi)

        ax.plot_surface(x, y, z, alpha=0.15, color='lightgray', edgecolor='none')

    # Helper function to draw edges
    def draw_edges(edges, color, linewidth, linestyle='-', label=None, alpha=1.0):
        for u, v in edges:
            x_vals = [pos[u][0], pos[v][0]]
            y_vals = [pos[u][1], pos[v][1]]
            z_vals = [pos[u][2], pos[v][2]]
            ax.plot(x_vals, y_vals, z_vals, color=color, linewidth=linewidth,
                   linestyle=linestyle, alpha=alpha, label=label if edges.index((u, v)) == 0 else "")

    # Draw edges by type
    h_normal = [e for e in horizontal_edges if e in normal_edges]
    h_cond = [e for e in horizontal_edges if e in conditioned_edges]
    v_normal = [e for e in vertical_edges if e in normal_edges]
    v_cond = [e for e in vertical_edges if e in conditioned_edges]

    if h_normal:
        draw_edges(h_normal, 'blue', 1.5, '-', 'Graph 0 (normal)', alpha=0.6)

    if h_cond:
        draw_edges(h_cond, 'red', 3.0, '--', 'Graph 0 (conditioned)', alpha=0.9)

    if v_normal:
        draw_edges(v_normal, 'green', 1.5, '-', 'Graph 1 (normal)', alpha=0.6)

    if v_cond:
        draw_edges(v_cond, 'orange', 3.0, '--', 'Graph 1 (conditioned)', alpha=0.9)

    if missing_edges:
        draw_edges(missing_edges, 'lightgray', 0.5, ':', 'Missing edges', alpha=0.3)

    # Draw nodes
    node_coords = np.array([pos[node] for node in product_graph.nodes()])
    ax.scatter(node_coords[:, 0], node_coords[:, 1], node_coords[:, 2],
              c='lightblue', s=50, edgecolors='darkblue', linewidths=1.5,
              alpha=0.9, label='Nodes')

    # Set labels and title
    ax.set_xlabel('X', fontsize=10)
    ax.set_ylabel('Y', fontsize=10)
    ax.set_zlabel('Z', fontsize=10)

    title = (f'Product Graph as 3D Torus ({n0}×{n1})\n'
            f'{product_graph.number_of_nodes()} nodes, {product_graph.number_of_edges()} edges\n'
            f'Blue: Graph 0 | Green: Graph 1 | Red/Orange: Conditioned | Gray: Missing')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=20)

    # Set viewing angle
    ax.view_init(elev=elev, azim=azim)

    # Remove background
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, alpha=0.3)

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    # Remove duplicate labels
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper left', fontsize=9)

    plt.tight_layout()

    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Visualization saved to {save_path}")

    return fig, ax


def visualize_product_graph_3d_comparison_matplotlib(
    product_graph: nx.Graph,
    cascade_graphs: List[nx.Graph],
    save_path: Optional[str] = None,
    R: float = 3.0,
    r: float = 1.0,
    figsize: Tuple[int, int] = (18, 8)
):
    """
    Create side-by-side comparison: actual product graph and full torus.

    Args:
        product_graph: The product graph to visualize
        cascade_graphs: List of cascade graphs
        save_path: Optional path to save the figure
        R: Major radius of torus
        r: Minor radius of torus
        figsize: Figure size
    """
    if len(cascade_graphs) != 2:
        print("3D torus visualization only supports 2-graph cascades")
        return None

    # Get dimensions
    n0 = cascade_graphs[0].number_of_nodes()
    n1 = cascade_graphs[1].number_of_nodes()

    print(f"\nCreating 3D comparison visualization (matplotlib)...")

    # Compute torus positions
    pos = compute_torus_positions(n0, n1, R, r)

    # Create figure with two subplots
    fig = plt.figure(figsize=figsize)

    # Left subplot: Actual product graph
    ax1 = fig.add_subplot(121, projection='3d')

    # Right subplot: Complete torus
    ax2 = fig.add_subplot(122, projection='3d')

    # Helper function
    def draw_graph_on_axis(ax, edges, title):
        h_edges = [e for e in edges if e[0][0] != e[1][0]]
        v_edges = [e for e in edges if e[0][0] == e[1][0]]

        # Draw edges
        for u, v in h_edges:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], [pos[u][2], pos[v][2]],
                   'b-', linewidth=1.5, alpha=0.6)

        for u, v in v_edges:
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], [pos[u][2], pos[v][2]],
                   'g-', linewidth=1.5, alpha=0.6)

        # Draw nodes
        node_coords = np.array([pos[node] for node in product_graph.nodes()])
        ax.scatter(node_coords[:, 0], node_coords[:, 1], node_coords[:, 2],
                  c='lightblue', s=40, edgecolors='darkblue', linewidths=1,
                  alpha=0.9)

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.grid(True, alpha=0.3)

    # Draw actual product graph on left
    draw_graph_on_axis(ax1, list(product_graph.edges()),
                      f'Actual Product Graph\n{product_graph.number_of_edges()} edges')

    # Generate complete torus edges
    all_edges = []
    for i in range(n0):
        for j in range(n1):
            all_edges.append(((i, j), ((i + 1) % n0, j)))
            all_edges.append(((i, j), (i, (j + 1) % n1)))

    # Draw complete torus on right
    draw_graph_on_axis(ax2, all_edges,
                      f'Complete Torus\n{len(all_edges)} edges')

    # Set same viewing angle for both
    for ax in [ax1, ax2]:
        ax.view_init(elev=20, azim=45)

    plt.suptitle(f'Product Graph vs Complete Torus ({n0}×{n1})',
                fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout()

    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Comparison visualization saved to {save_path}")

    return fig


def create_interactive_3d_animation(
    product_graph: nx.Graph,
    cascade_graphs: List[nx.Graph],
    save_path: Optional[str] = None,
    R: float = 3.0,
    r: float = 1.0,
    num_frames: int = 360,
    interval: int = 50
):
    """
    Create a rotating animation of the 3D torus.

    Args:
        product_graph: The product graph
        cascade_graphs: Cascade graphs
        save_path: Path to save GIF (requires imagemagick or pillow)
        R, r: Torus radii
        num_frames: Number of frames in rotation
        interval: Milliseconds between frames
    """
    if len(cascade_graphs) != 2:
        print("3D torus visualization only supports 2-graph cascades")
        return None

    print(f"\nCreating 3D rotating animation...")
    print(f"  Frames: {num_frames}, Interval: {interval}ms")

    # Create initial visualization
    fig, ax = visualize_product_graph_3d_torus_matplotlib(
        product_graph, cascade_graphs,
        R=R, r=r, show_surface=True
    )

    # Animation function
    def update(frame):
        ax.view_init(elev=20, azim=frame)
        return fig,

    # Create animation
    anim = animation.FuncAnimation(
        fig, update, frames=num_frames,
        interval=interval, blit=False
    )

    # # Save if path provided
    # if save_path:
    #     print(f"  Saving animation (this may take a while)...")
    #     anim.save(save_path, writer='pillow', fps=20)
    #     print(f"  Animation saved to {save_path}")

    return anim
