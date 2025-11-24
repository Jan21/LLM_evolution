import pytorch_lightning as pl
from torch.utils.data import DataLoader
from typing import Optional
import os
import networkx as nx
from .dataset import PathDataset, collate_fn, SpreadPathDataset, QuasimetricEmbeddingsDataset


dataset_type_to_dataset = {
    "quasimetric_embeddings": QuasimetricEmbeddingsDataset
}

dataset_type_to_collate_fn = {
    "quasimetric_embeddings": lambda pad_token: None,
}

class PathDataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_file: str,
        test_file: str,
        batch_size: int = 32,
        num_workers: int = 4,
        max_path_length_train: int = 33,
        max_path_length_val: int = 33,
        vocab_size: int = 10000,
        dataset_type: str = "spread",
        graph_type: str = "sphere",
        data_dir: str = "temp",
        percentage_of_train_samples: float = 1.0,
        num_val_samples: int = None,
        graph: nx.Graph = None,
        use_array: bool = False,
    ):
        super().__init__()
        self.train_file = os.path.join(data_dir, f"train_{graph_type}.json")
        self.test_file = os.path.join(data_dir, f"test_{graph_type}.json")
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_path_length_train = max_path_length_train
        self.max_path_length_val = max_path_length_val
        self.vocab_size = vocab_size
        self.pad_token = vocab_size - 2
        self.tensor_length = max_path_length_val - 1
        self.dataset_type = dataset_type  # "path" or "spread"
        self.percentage_of_train_samples = percentage_of_train_samples
        self.num_val_samples = num_val_samples
        self.graph = graph

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.dataset_class = dataset_type_to_dataset[self.dataset_type]
        self.collate_fn = dataset_type_to_collate_fn[self.dataset_type](self.pad_token)
        self.use_array = use_array

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = self.dataset_class(
            graph=self.graph,
        )
        self.val_dataset = self.dataset_class(
            graph=self.graph,
        )
        self.test_dataset = self.dataset_class(
            graph=self.graph,
        )
       

    def train_dataloader(self):
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True,
                collate_fn=self.collate_fn
            )

    def val_dataloader(self):
            return DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                collate_fn=self.collate_fn
            )

    def test_dataloader(self):
            return DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                collate_fn=self.collate_fn
            )