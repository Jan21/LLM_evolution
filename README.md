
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


## 2. Data Generation
From the graph generated in step 1, we can generate training and testing data. The `config.yaml` file contains parameters to determine minimum and maximum path length and also its suboptimality. The suboptimal paths are generated from the optimal ones by subdividing them into multiple segments and then perturbing each segment. The resulting paths will be saved in JSON format in the `temp` directory.

## 3. Model Training
The model to train can be set in the `config/config.yaml` file. 
