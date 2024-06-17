# EEG Sensors Relational Analysis and Adjacency Matrix Generation

## 1. Introduction

Electroencephalography (EEG) is widely utilized in clinical settings for disease diagnosis due to its high temporal resolution, non-invasiveness, and inexpensive data-gathering costs. Research in psychological and cognitive sciences has shown that EEG signals may be used to reflect most psychological and cognitive functions. Prior research has utilized approaches such as dimensionality reduction or extraction of frequency band signals as features, followed by the application of machine learning algorithms as classifiers to carry out specific tasks. Nevertheless, the efficacy of these methods is highly dependent on the precision of the chosen features, and there is no connection between the classifier and the previously retrieved features.

Prior studies have aimed to utilize deep learning methods on EEG signals for purposes such as identifying emotions, visualizing motor actions, and diagnosing diseases. Several research have endeavored to extract efficient biomarkers from EEG data for the purpose of detecting depression. The utilized deep learning techniques can be roughly classified into two categories: CNN-based (Convolutional Neural Network) and GNN-based (Graph Neural Network). CNN-based algorithms see EEG signals as images and employ diverse convolutional kernels to extract characteristics from them. 

However, they do not fully take into account the interconnection between different channels. Conversely, GNN-based algorithms convert EEG signals into graph-structured data and utilize pre-computed graph adjacency matrices to represent the connections between different channels. These approaches consider the potential spatial structural linkages among different channels, making it easier to extract features that are connected across channels. 

When diagnosing depression using GNN, it is usually necessary to pre-calculate the adjacency matrix. However, this approach fails to include the differences in brain network connection between individuals with depression and those who are healthy. In order to address this problem, we suggest implementing an Adaptive network Topology Generation (AGTG) module. This module will create the connections between nodes in a network by using EEG signals in a flexible manner, namely by generating an adjacency matrix. The objective of our approach is to achieve an enhanced connection that is both adaptable and accurate by including geographic distance and correlations among various channels.

### 1.1 Challenges:
The current GNN-based algorithms continue to encounter the following obstacles:
- Firstly, there exist disparities in the brain networks among distinct individuals, and the neural systems of the human brain are exceedingly intricate.
- The existing methods are inadequate in precisely constructing comprehensive brain network topological structures, especially when it comes to mimicking the dynamic changes of the brain network.
- Furthermore, the current research has not incorporated the temporal dependency information of brain networks.

## 2. Requirement of the Graphical Data Conversion

When diagnosing depression using GNN, it is usually necessary to pre-calculate the adjacency matrix. However, this approach fails to include the differences in brain network connection between individuals with depression and those who are healthy. In order to address this problem, we suggest implementing an Adaptive network Topology Generation (AGTG) module. This module will create the connections between different elements of a network by using EEG signals. The connections will be generated in a way that adapts to the specific circumstances, namely through the generation of an adjacency matrix. The objective is to achieve enhanced connection that is both adaptable and accurate by including spatial distance and correlations across several channels. Combining Graph Neural Network (GNN) with Gated Recurrent Unit (GRU) to effectively capture the relationships between spatial and temporal elements in EEG signals. We apply the Graph Neural Network (GNN) to combine node properties in graph data in order to produce spatial correlations. Additionally, we employ the Gated Recurrent Unit (GRU) to capture the dynamic changes of brain networks and obtain time series correlations.

## 3. Adjacency Matrix

The adjacency matrix is the primary characteristic of graph-structured data. Prior studies on the topological connectivity of brain networks can be broadly categorized into two groups: adjacency matrices derived using pre-established criteria, and adjacency matrices derived from the formation of neural networks. The computation formula for adjacency matrices is constructed based on specified methodologies, taking into account past knowledge in fields such as biomedicine. Prior to training the deep learning model, the adjacency matrix is explicitly defined. The neural network development approach utilizes learnable modules within the model and dynamically constructs the adjacency matrix. The Adaptive Graph Topology Generation (AGTG) module constructs the topological connections of a graph by generating an adjacency matrix based on EEG signals. This process is done in an adaptive manner, with the goal of achieving more flexible and precise connectivity. The module achieves this by integrating both spatial distance and correlations between different channels.

## 4. Code Description

The `AGTG_Model` class represents convolution processes of the graph neural network as shown in Figure 1. It initializes parameters `P`, `Q`, `b`, and `d` for the model, where `P` and `Q` are matrices, `b` is a vector, and `d` is a scalar. The `D_Matrix` method calculates the inverse square root of the degree matrix `D` for a given adjacency matrix `A`. The `forward` method computes the normalized adjacency matrix `A_norm` using the ReLU activation function, the initialized parameters, the feature matrix `X`, and the input adjacency matrix. The normalization is done using the degree matrix `D` of `A+I` (where `I` is the identity matrix), resulting in a symmetrically normalized adjacency matrix. This model could be used in tasks like node classification or link prediction in graph-structured data.

![image](https://github.com/earthat/Depression-Detection-Project-Code-Moduless/assets/104206237/e1614d80-a452-4bd2-86e4-e58a65b015ec)
![Figure 1: Graph Neural Network](figure1.png)

The `GCN_Layer` class is a PyTorch module representing a Graph Convolutional Network (GCN) layer. It initializes a weight matrix `W` with dimensions `input_dim` by `output_dim` using Xavier uniform initialization, and sets a dropout probability. In the `forward` method, it first computes the product of the adjacency matrix, the input features `x`, and the weight matrix `W`. It then applies the ReLU activation function to this product to obtain the hidden representation. Finally, it applies dropout to the hidden representation with the specified dropout probability, and returns the result. This layer can be used to learn node representations in a graph. The code visualization is depicted through Figure 2.

![image](https://github.com/earthat/Depression-Detection-Project-Code-Moduless/assets/104206237/55a9eae8-556d-45b1-9630-3a2ceb89707f)

![Figure 2: Layers of Graph Neural Network](figure2.png)

A list of GCN layers are initialized as shown in Figure 3, each of which is created by the `_create_gcn_layer` method. The first layer takes the node features as input, and the subsequent layers take the output of the previous layer as input. In the `forward` method, it applies each GCN layer to the input features and the adaptive adjacency matrix, appends the output of each layer to a list, and then concatenates the outputs of all layers along the feature dimension. The concatenated output is returned. This model can be used for tasks like node classification or link prediction in graph-structured data.

![image](https://github.com/earthat/Depression-Detection-Project-Code-Moduless/assets/104206237/8150d364-a143-41a4-8ed6-74b6d0e03f75)


![Figure 3: GCN Model](figure3.png)

The `GRU_Cell` here represents a Gated Recurrent Unit (GRU) cell, as represented in Figure 4. It initializes weight matrices and bias vectors for the reset gate (`Wr_x`, `Wr_h`, `br`), update gate (`Wu_x`, `Wu_h`, `bu`), and candidate hidden state (`Wc_x`, `Wc_h`, `bc`). In the `forward` method, it computes the reset gate `r_t_0`, update gate `u_t_0`, and candidate hidden state `c_t_0` using the input features `GCN_x_t_0` and previous hidden state `h_t_1`. It then computes the current hidden state `h_t_0` as a combination of the previous hidden state and the candidate hidden state, controlled by the update gate. This GRU cell can be used in recurrent neural networks for tasks like node classification or sequence prediction in graph-structured data.

![image](https://github.com/earthat/Depression-Detection-Project-Code-Moduless/assets/104206237/2412c97d-9f27-43cd-8860-3e6e1a070b17)

![Figure 4: Gated Recurrent Module](figure4.png)

A model combining an Adaptive Graph-Topology Transformer (AGTG), a Graph Convolutional Network (GCN), and a Gated Recurrent Unit (GRU) initializes the AGTG layer, GCN model, GRU cell, and initial hidden state `H_0`. In the `forward` method, it iterates over the sequence length, at each step computing an adaptive adjacency matrix using the AGTG layer, applying the GCN model to the input features and the adaptive adjacency matrix to get a GCN output, and then feeding this output and the previous hidden state into the GRU cell to get the current hidden state. The final hidden state and adaptive adjacency matrix are returned. This model can be used for tasks like node classification or sequence prediction in graph-structured data. The pseudo-code is represented in Figure 5.

![image](https://github.com/earthat/Depression-Detection-Project-Code-Moduless/assets/104206237/eaec2a63-b911-4ed7-982d-08374fce4306)

![Figure 5: Adaptive Graph-Topology Transformer](figure5.png)

The `GraphTopologyMaxPooling_Model` represents a model combining a GRU model and a max pooling operation over graph nodes as shown in Figure 6. It initializes the GRU model and parameters `W`, `b`, and `W_logit`. In the `forward` method, it first applies the GRU model to the input sequence and adjacency matrix to get a hidden state `H` and an adaptive adjacency matrix `A`. It then computes a score for each node, selects the node with the highest score, and creates a mask for this node. It multiplies the mask with the hidden state to get a graph-level representation `V_graph`, and computes a logit by multiplying the sum of `V_graph` with `W_logit`. The logit is returned. This model can be used for graph classification tasks.

![image](https://github.com/earthat/Depression-Detection-Project-Code-Moduless/assets/104206237/9f541dcf-2bb3-4e8c-9647-8d7b633372b4)

![Figure 6: Graph Topology Max Pooling Model]

The `Main_Model` class is a PyTorch module that represents a batch-processing

 model for graph classification provided in Figure 7. It initializes a `GraphTopologyMaxPooling_Model` for each graph in the batch. In the `forward` method, it iterates over the batch, applies the max pooling model to each graph's input sequence and adjacency matrix to get a logit, and appends the logit to a list. It then stacks the logits into a tensor along the batch dimension to get a logit vector, which is returned. This model can be used for batch processing of graph classification tasks.

![image](https://github.com/earthat/Depression-Detection-Project-Code-Moduless/assets/104206237/4fd13e18-d9fa-45f8-a73d-afbe078b9e38)

![Figure 7: Batch Processing model](figure7.png)
