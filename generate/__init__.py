"""
Generate module for creating various types of graphs.

This module provides functionality for generating cascade graphs and other graph structures.
"""

from .cascade_graph import (
    CascadeGraphGenerator,
    generate_graph_cascade,
)


from .product_graph import (
    CascadeProductGraph,
    construct_product_from_cascade,
)

from .visualize_product_3d_matplotlib import (
    visualize_product_graph_3d_torus_matplotlib,
    visualize_product_graph_3d_comparison_matplotlib,
    compute_torus_positions,
)

__all__ = [
    'CascadeGraphGenerator',
    'generate_graph_cascade',
    'CascadeProductGraph',
    'construct_product_from_cascade',
    'visualize_product_graph_3d_torus_matplotlib',
    'visualize_product_graph_3d_comparison_matplotlib',
    'compute_torus_positions',
]
