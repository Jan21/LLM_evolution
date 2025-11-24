"""
Module for generating cascade graphs with conditional edges.
"""
import networkx as nx
import numpy as np
import random
from typing import List, Tuple, Dict, Any
import pickle
import os


class CascadeGraphGenerator:
    """
    Generator for cascade graphs where lower graphs can have edges conditioned
    on the state of higher graphs in the cascade.
    """

    def __init__(
        self,
        num_graphs: int,
        num_vertices: int,
        conditioned_edge_ratio: float,
        seed: int = 42
    ):
        """
        Initialize the cascade graph generator.

        Args:
            num_graphs: Number of graphs in the cascade
            num_vertices: Number of vertices in each cycle graph
            conditioned_edge_ratio: Proportion of edges that are conditioned (0.0 to 1.0)
            seed: Random seed for reproducibility
        """
        self.num_graphs = num_graphs
        self.num_vertices = num_vertices
        self.conditioned_edge_ratio = conditioned_edge_ratio
        self.seed = seed

        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)

        self.graphs: List[nx.Graph] = []

    def generate_cascade(self) -> List[nx.Graph]:
        """
        Generate the cascade of graphs with conditional edges.

        Returns:
            List of NetworkX graphs with conditional edges
        """
        # Step 1: Generate all cycle graphs
        self.graphs = self._generate_cycle_graphs()

        # Step 2: Add conditions to edges
        self._add_edge_conditions()

        return self.graphs

    def _generate_cycle_graphs(self) -> List[nx.Graph]:
        """
        Generate cycle graphs for the cascade.

        Returns:
            List of cycle graphs
        """
        graphs = []
        for i in range(self.num_graphs):
            # Create cycle graph
            G = nx.cycle_graph(self.num_vertices)

            # Add graph metadata
            G.graph['cascade_level'] = i
            G.graph['num_vertices'] = self.num_vertices

            # Initialize edge attributes
            for u, v in G.edges():
                G[u][v]['conditioned'] = False
                G[u][v]['condition'] = None

            graphs.append(G)

        return graphs

    def _add_edge_conditions(self):
        """
        Add conditions to edges in the cascade graphs.
        Edges in lower graphs can be conditioned on states of higher graphs.
        """
        # Start from graph 1 (index 1) since graph 0 has no higher graphs to depend on
        for graph_idx in range(1, self.num_graphs):
            G = self.graphs[graph_idx]
            edges = list(G.edges())

            # Calculate number of edges to condition
            num_conditioned = int(len(edges) * self.conditioned_edge_ratio)

            if num_conditioned == 0:
                continue

            # Randomly sample edges to condition
            conditioned_edges = random.sample(edges, num_conditioned)

            for edge in conditioned_edges:
                # Sample a random graph from higher levels (0 to graph_idx-1)
                condition_graph_idx = random.randint(0, graph_idx - 1)

                # Sample a random vertex from that graph
                condition_vertex = random.randint(0, self.num_vertices - 1)

                # Store the condition in the edge
                u, v = edge
                G[u][v]['conditioned'] = True
                G[u][v]['condition'] = {
                    'graph_idx': condition_graph_idx,
                    'vertex': condition_vertex
                }

    def get_cascade_info(self) -> Dict[str, Any]:
        """
        Get information about the generated cascade.

        Returns:
            Dictionary with cascade statistics
        """
        info = {
            'num_graphs': self.num_graphs,
            'num_vertices': self.num_vertices,
            'conditioned_edge_ratio': self.conditioned_edge_ratio,
            'graphs_info': []
        }

        for i, G in enumerate(self.graphs):
            conditioned_edges = sum(1 for u, v in G.edges() if G[u][v]['conditioned'])
            total_edges = G.number_of_edges()

            graph_info = {
                'cascade_level': i,
                'num_vertices': G.number_of_nodes(),
                'total_edges': total_edges,
                'conditioned_edges': conditioned_edges,
                'conditioned_ratio': conditioned_edges / total_edges if total_edges > 0 else 0
            }
            info['graphs_info'].append(graph_info)

        return info

    def save_cascade(self, filepath: str):
        """
        Save the cascade graphs to a pickle file.

        Args:
            filepath: Path to save the pickle file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'wb') as f:
            pickle.dump(self.graphs, f)

        print(f"Cascade saved to {filepath}")

    @staticmethod
    def load_cascade(filepath: str) -> List[nx.Graph]:
        """
        Load cascade graphs from a pickle file.

        Args:
            filepath: Path to the pickle file

        Returns:
            List of NetworkX graphs
        """
        with open(filepath, 'rb') as f:
            graphs = pickle.load(f)

        return graphs


def generate_graph_cascade(
    num_graphs: int = 2,
    num_vertices: int = 20,
    conditioned_edge_ratio: float = 0.2,
    seed: int = 42
) -> List[nx.Graph]:
    """
    Convenience function to generate a cascade of graphs.

    Args:
        num_graphs: Number of graphs in the cascade
        num_vertices: Number of vertices in each cycle graph
        conditioned_edge_ratio: Proportion of conditioned edges
        seed: Random seed

    Returns:
        List of NetworkX graphs
    """
    generator = CascadeGraphGenerator(
        num_graphs=num_graphs,
        num_vertices=num_vertices,
        conditioned_edge_ratio=conditioned_edge_ratio,
        seed=seed
    )

    return generator.generate_cascade()
