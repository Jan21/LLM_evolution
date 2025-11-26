
To reproduce the results in this repository, set the parameters in `config/config.yaml` and follow these steps:


1. **Generate the graph**:
   ```
   python generate/generate_graph.py
   ```

2. **Sample training and validation data**:    
   ```
   python generate/generate_graph.py data=maze
   ```

3. **Train the model**: 
   ```
   python train.py
   ```




## 1. Graph Generation
There are multiple graphs with configurable parameters. The graph type can be set in `config/config.yaml` in the variable `data`. The parameters of the corresponding file can be set in `config/data/$GRAPH_TYPE$.yaml`.

### Available Graph Types

| Graph Type | Config string |
|------------|---------|
| 2D Grid | `grid` |
| Sphere Wire Mesh | `sphere` |
| n-Dimensional Torus | `nd_torus` |
| Klein Bottle | `klein_bottle` |
| Maze | `maze` |
| Erdős-Rényi Random | `erdos_renyi` |
| Barabási-Albert Scale-Free | `barabasi_albert` |
| Watts-Strogatz Small-World | `watts_strogatz` |
| Composite Graph (Cascade) | `cascade` |


## 2. Composite Graph Generation (Cascade Graphs)

Composite graphs are generated from cascade graphs, where multiple cyclic graphs are combined with conditional edges. The product graph forms a torus-like structure with missing edges based on the conditions.

### Generating Cascade Graphs

1. **Generate cascade graphs**:
   ```
   python generate/generate_cascade.py
   ```
   This creates two cyclic graphs where edges in the second graph are conditioned on states of the first graph. Configuration is in `config/data/graph_cascade.yaml`.

2. **Construct product graph**:
   ```
   python generate/construct_product_graph.py
   ```
   This builds the composite product graph from the cascade graphs. The product graph is saved to `temp/product_graph.pkl` and visualizations are saved to `temp/product_graph_3d_torus.png`.

The cascade configuration (`config/data/graph_cascade.yaml`) allows you to set:
- `num_graphs`: Number of graphs in the cascade (typically 2)
- `num_vertices`: Number of vertices in each cycle graph
- `conditioned_edge_ratio`: Proportion of edges that are conditioned (0.0 to 1.0)
- `seed`: Random seed for reproducibility

The product graph represents the state space where nodes are tuples of states from each cascade graph. Edges exist only when their conditions are satisfied, creating a torus structure with missing edges.

## 3. Data Generation
From the graph generated in step 1, we can generate training and testing data. The `config.yaml` file contains parameters to determine minimum and maximum path length and also its suboptimality. The suboptimal paths are generated from the optimal ones by subdividing them into multiple segments and then perturbing each segment. The resulting paths will be saved in JSON format in the `temp` directory.

For composite graphs, the dataset automatically extracts edge pairs from the product graph. No separate data generation step is needed.

## 4. Model Training
The model to train can be set in the `config/config.yaml` file. For composite graphs, set `graph_generation.type: "cascade"` in the config file. The training will automatically load the product graph from `temp/product_graph.pkl`. 
