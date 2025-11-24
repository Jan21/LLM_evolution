"""
Module for constructing product graphs from cascade graphs.

The product graph represents the state space where nodes are tuples of states
from each graph in the cascade. Edges exist only when their conditions are satisfied.
"""
import networkx as nx
import numpy as np
from typing import List, Tuple, Dict, Any
import pickle
import itertools


class CascadeProductGraph:
    """
    Constructs a product graph from a cascade of graphs with conditional edges.
    """

    def __init__(self, cascade_graphs: List[nx.Graph]):
        """
        Initialize with cascade graphs.

        Args:
            cascade_graphs: List of NetworkX graphs from cascade
        """
        self.cascade_graphs = cascade_graphs
        self.num_graphs = len(cascade_graphs)
        self.product_graph = None

    def construct_product_graph(self) -> nx.Graph:
        """
        Construct the product graph from the cascade.

        In the product graph:
        - Each node is a tuple (v0, v1, ..., vn) representing states in each cascade graph
        - An edge exists from (v0, v1, ..., vi, ..., vn) to (v0', v1', ..., vi', ..., vn')
          if there's an edge from vi to vi' in cascade graph i, and:
          * If the edge is unconditioned, it always exists
          * If the edge is conditioned on graph j being at vertex vj, then v_j must equal vj

        Returns:
            NetworkX graph representing the product graph
        """
        print("\nConstructing product graph...")

        # Get number of vertices in each graph
        num_vertices = [G.number_of_nodes() for G in self.cascade_graphs]

        # Create all possible state tuples
        state_ranges = [range(n) for n in num_vertices]
        all_states = list(itertools.product(*state_ranges))

        print(f"  Number of graphs: {self.num_graphs}")
        print(f"  Vertices per graph: {num_vertices}")
        print(f"  Total states in product graph: {len(all_states)}")

        # Create product graph
        self.product_graph = nx.Graph()

        # Add all nodes (state tuples)
        for state in all_states:
            self.product_graph.add_node(state)

        # Add edges based on cascade graph edges and their conditions
        edge_count = 0
        conditioned_edge_count = 0

        for graph_idx, G in enumerate(self.cascade_graphs):
            print(f"\n  Processing graph {graph_idx}...")

            # For each edge in this cascade graph
            for u, v in G.edges():
                is_conditioned = G[u][v]['conditioned']
                condition = G[u][v]['condition']

                # For each state tuple, check if we can transition along this edge
                for state in all_states:
                    current_vertex = state[graph_idx]

                    # Check if this state allows the edge transition
                    if current_vertex == u:
                        # Check if condition is satisfied
                        can_transition = True

                        if is_conditioned:
                            # Check if the required graph is in the required state
                            required_graph_idx = condition['graph_idx']
                            required_vertex = condition['vertex']

                            if state[required_graph_idx] != required_vertex:
                                can_transition = False

                        if can_transition:
                            # Create target state by changing only the current graph's position
                            target_state = list(state)
                            target_state[graph_idx] = v
                            target_state = tuple(target_state)

                            # Add edge in product graph
                            self.product_graph.add_edge(state, target_state,
                                                       cascade_graph=graph_idx,
                                                       cascade_edge=(u, v),
                                                       conditioned=is_conditioned)
                            edge_count += 1
                            if is_conditioned:
                                conditioned_edge_count += 1

        print(f"\n  Total edges in product graph: {edge_count}")
        print(f"  Conditioned edges: {conditioned_edge_count}")
        print(f"  Unconditioned edges: {edge_count - conditioned_edge_count}")

        return self.product_graph

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the product graph.

        Returns:
            Dictionary with product graph statistics
        """
        if self.product_graph is None:
            return {"error": "Product graph not constructed yet"}

        stats = {
            'num_nodes': self.product_graph.number_of_nodes(),
            'num_edges': self.product_graph.number_of_edges(),
            'num_connected_components': nx.number_connected_components(self.product_graph),
            'is_connected': nx.is_connected(self.product_graph),
        }

        # Add degree statistics
        degrees = [d for n, d in self.product_graph.degree()]
        if degrees:
            stats['avg_degree'] = np.mean(degrees)
            stats['min_degree'] = min(degrees)
            stats['max_degree'] = max(degrees)

        return stats

    def save_product_graph(self, filepath: str):
        """
        Save the product graph to a pickle file.

        Args:
            filepath: Path to save the pickle file
        """
        if self.product_graph is None:
            raise ValueError("Product graph not constructed yet")

        with open(filepath, 'wb') as f:
            pickle.dump(self.product_graph, f)

        print(f"\nProduct graph saved to {filepath}")

    @staticmethod
    def load_product_graph(filepath: str) -> nx.Graph:
        """
        Load a product graph from a pickle file.

        Args:
            filepath: Path to the pickle file

        Returns:
            NetworkX graph
        """
        with open(filepath, 'rb') as f:
            graph = pickle.load(f)

        return graph


def construct_product_from_cascade(cascade_path: str) -> nx.Graph:
    """
    Convenience function to construct product graph from a saved cascade.

    Args:
        cascade_path: Path to cascade pickle file

    Returns:
        Product graph
    """
    # Load cascade
    with open(cascade_path, 'rb') as f:
        cascade_graphs = pickle.load(f)

    # Construct product graph
    builder = CascadeProductGraph(cascade_graphs)
    product_graph = builder.construct_product_graph()

    return product_graph
