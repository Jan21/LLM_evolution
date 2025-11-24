import json
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Any, Optional
import os
import numpy as np
import random
import gc
import networkx as nx


class QuasimetricEmbeddingsDataset(Dataset):
    """
    Dataset that contains all pairs of nodes in the graph which share an edge.
    """

    def __init__(self, graph: nx.Graph, **kwargs):
        self.graph = graph
        # INSERT_YOUR_CODE
        # Rename all nodes to integers from 0 to num_nodes-1
        # Build mapping from old IDs to new integer IDs
        old_nodes = list(self.graph.nodes())
        mapping = {old_id: new_id for new_id, old_id in enumerate(old_nodes)}
        self.graph = nx.relabel_nodes(self.graph, mapping, copy=True)
        self.edge_pairs = self._extract_edge_pairs()

    def _extract_edge_pairs(self) -> List[tuple]:
        """Extract all edge pairs from the graph."""
        edge_pairs = []
        for u, v in self.graph.edges():
            edge_pairs.append((torch.tensor(u), torch.tensor(v)))
        random.shuffle(edge_pairs)
        return edge_pairs

    def __len__(self) -> int:
        return len(self.edge_pairs)

    def __getitem__(self, idx: int) -> Dict[str, Optional[Any]]:
        x, y = self.edge_pairs[idx]
        return {
            'input_ids': torch.stack([x, y], dim=0)
        }


