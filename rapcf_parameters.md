# RAPCF - Test Systems and Core Module Parameters

## 1. Basic System Configuration
| Shared Parameter                                               |   Value    |
| :------------------------------------------------------------- | :--------: |
| Dispatch interval                                              |  15(min)   |
| Decision steps                                                 |     96     |
| Minimum interval between operations of the same switch         |  20 (5h)   |

| System Parameter            |   IEEE33-BusSystem    |     Shaoxing System     |
| :-------------------------- | :-------------------: | :----------------------:|
| Graph nodes                 |          35           |          34,829         |
| Monitored main transformers |           1           |             5           |
| Main transformer (kV)       |         12.66         |         10.5/6.3        |
| Control voltage (p.u.)      |       0.90-1.10       |        0.95-1.05        |
| Tie switches                |           5           |            15           |
| Sectionalizing switches     |           5           |            48           |
| Photovoltaic units          |           3           |             2           |
| Energy storage units        |           2           |             3           |
| DR units                    |           3           |             4           |

| Shared Constraint                                       |   Value    |
| :------------------------------------------------------ | :--------: |
| Allowable SOC range                                     |  10%-90%   |
| Charging/Discharging efficiency                         |  95%/95%   |
| Allowable end-of-day SOC deviation from the initial SOC |   $\pm5$   |
| Minimum DR duration                                     |   4 (1h)   |
| PV curtailment ratio range                              |  0%-100%   |
| Maximum change in curtailment ratio per step            |     10     |

| Resource Parameter                                     | IEEE33-Bus System | Shaoxing System |
| :----------------------------------------------------- | :---------------: | :-------------: |
| Total storage power (MW)                               |       0.600       |      1.779      |
| Total storage capacity (MWh)                           |       0.900       |      3.563      |
| Total DR adjustment power (MW)                         |    $\pm0.900$     |   $\pm1.260$    |
| Total DR energy budget (MWh)                           |       1.350       |      1.260      |
| Combined rated absorption power of storage and DR (MW) |       1.500       |      3.039      |
| Initial state of charge (SOC) of storage               |        20%        |       50%       |


## 2. RPF Risk Prediction Module
### 2.1. Load Forecast
The forecast steps $h=1,2,3,4$ correspond to forecast horizons of $15$, $30$, $45$, and $60\mathrm{min}$, respectively. The error magnitude at each step is given by

$$
\sigma(h)=\min\left(\sigma_{1}h^{0.5},\,\sigma_{\max}\right)
$$

| Error Parameter                               |     IEEE33-Bus System     |      Shaoxing System      |
| :-------------------------------------------- | :-----------------------: | :-----------------------: |
| Training and validation sets                  |           0.04            | 0, 0.05, 0.10, 0.15, 0.20 |
| Baseline test set with seen topologies        |           0.04            | 0, 0.05, 0.10, 0.15, 0.20 |
| Test set with unseen topologies               |           0.04            | 0, 0.05, 0.10, 0.15, 0.20 |
| Test set with unseen error levels             | 0, 0.05, 0.10, 0.15, 0.20 |        0.02, 0.22         |
| First-order autoregressive coefficient $\phi$ |  PV (0.75), load (0.90)   |           0.90            |
| Spatial correlation coefficient $\rho$        |  PV (0.80), load (0.50)   |           0.50            |

### 2.2. Risk Prediction Network
The main model combines a heterogeneous message-passing graph neural network (HMPGNN) with an edge readout network (RGNN). 
The baseline models use CGNN, MLP, and LSTM encoders. T
he two ablation experiments remove heterogeneous modeling and edge feature encoding, respectively.

| Network Parameter                    |      Value      |
| :----------------------------------- | :-------------: |
| History window /prediction window    |       4/4       |
| Shared node encoder                  |  8 -> 64 -> 64  |
| Shared edge encoder                  |  4 -> 64 -> 64  |
| Extended edge feature encoder        |  1 -> 64 -> 64  |
| Message-passing layers               |        2        |
| Message network                      | 192 -> 64 -> 64 |
| Node update network                  | 192 -> 64 -> 64 |
| Edge readout network                 | 192 -> 64 -> 4  |
| Risk scaling factor $\chi$         |        5        |

### 2.3. Prediction Model Training
| Training Parameter                      |                       Value                       |
| :-------------------------------------- | :-----------------------------------------------: |
| Optimization method                     | Joint training of the encoder and readout network |
| Loss function                           |             Mean squared error (MSE)              |
| Optimizer                               |                       Adam                        |
| Initial learning rate                   |                       0.001                       |
| Learning rate schedule                  |                 Cosine annealing                  |
| Minimum learning rate                   |                      0.00001                      |
| Maximum gradient norm                   |                        1.0                        |
| Batch size                              |                        128                        |
| Maximum training epochs                 |                        60                         |
| Early stopping patience (epochs)        |                        15                         |

## 3. Reinforcement Learning Module
### 3.1. Training Hyperparameters
| MaskablePPO Parameter                                  |   Value    |
| :----------------------------------------------------- | :--------: |
| Learning rate                                          |   0.0003   |
| Discount factor                                        |    0.99    |
| Generalized advantage estimation coefficient           |    0.95    |
| Policy clipping coefficient                            |    0.20    |
| Minibatch size                                         |     64     |
| Optimization epochs per rollout                        |     10     |
| Value loss coefficient                                 |    0.50    |
| Entropy regularization coefficient                     |    0.10    |
| Maximum gradient norm                                  |    0.50    |

### 3.2. Reward Function
$$
R_t=r_{\mathrm{rev},t}
+\lambda_{\mathrm{safe}}r_{\mathrm{safe},t}
+\lambda_{\mathrm{eco}}r_{\mathrm{eco},t}
+\lambda_{\mathrm{pro}}r_{\mathrm{pro},t}
+r_{\mathrm{end},t}
$$

| Shared Reward Parameter                                           |          Value           |
| :---------------------------------------------------------------- | :----------------------: |
| Safety/economic/proactive weights                                 |       5.0/0.1/0.5        |
| Discount factor for proactive benefits                            |           0.9            |
| Normalization base for island and loop counts                     |            1             |
| Normalization base for storage, DR, and curtailed PV energy       |            1             |
| Normalization base for the number of switching operations         |            10            |
| Switching/storage/DR/PV curtailment cost coefficients             |    1.0/0.06/0.14/0.56    |
| Penalty coefficients for SOC/DR energy limit violations           |          10/10           |
| Compliance threshold for the end-of-day reward                    |           90%            |
| Reward for power flow nonconvergence                              |           -25            |
| Normalization base for loading ratio violations                   |           1.0            |
| Normalization base for voltage violations                         |           1.0            |


## 4. Other Experimental Settings
### 4.1. Risk Thresholds and Classification
$B_{\mathrm{trans}}$ denotes the permissible reverse power, $B_{\mathrm{res}}$ denotes the power limit accounting for the absorption capacity of local resources, and $B_{\mathrm{vol}}$ denotes the reverse power threshold associated with voltage risk. 
The voltage risk analysis uses $1.05\mathrm{p.u.}$ as the overvoltage threshold. 
In the IEEE33-bus system, the voltage risk threshold lies below the local absorption capacity limit, so the attainable risk levels are L1, L2, and L4. All four levels are attainable in the Shaoxing system.

| Risk Threshold (MW)          | IEEE33-Bus System | Shaoxing System |
| :--------------------------- | :---------------: | :-------------: |
| $B_{\mathrm{trans}}$         |      0.8000       |     0.9000      |
| $B_{\mathrm{res}}$           |      1.5000       |     3.0390      |
| $B_{\mathrm{vol}}$           |      1.0250       |     9.2200      |

| Risk Level         |                                 Classification Rule                                 |
| :----------------- | :---------------------------------------------------------------------------------: |
| L1                 |                 $P < B_{\mathrm{trans}}$ and $P < B_{\mathrm{vol}}$                 |
| L2                 | $P < B_{\mathrm{res}}$ and ($P \ge B_{\mathrm{trans}}$ or $P \ge B_{\mathrm{vol}}$) |
| L3                 |                 $P \ge B_{\mathrm{res}}$ and $P < B_{\mathrm{vol}}$                 |
| L4                 |                $P \ge B_{\mathrm{res}}$ and $P \ge B_{\mathrm{vol}}$                |

### 4.2. Random Seeds
| Statistics                             | IEEE33-Bus System | Shaoxing System |
| :------------------------------------- | :---------------: | :-------------: |
| Prediction model training seeds        |       11-20       |      11-15      |
| Reinforcement learning training seeds  |       11-20       |      11-15      |
| Repetitions for multi-seed comparisons |        10         |        5        |


