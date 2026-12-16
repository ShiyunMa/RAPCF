# RAPCF - Test Systems and Core Module Parameters

## 1. Basic System Configuration

| Shared Parameter                                       |  Value  |
| :----------------------------------------------------- | :-----: |
| Dispatch interval                                      | 15(min) |
| Decision steps                                         |    96   |
| Minimum interval between operations of the same switch | 20 (5h) |

| System Parameter             | IEEE33-BusSystem | Shaoxing System |
| :--------------------------- | :--------------: | :-------------: |
| GNN nodes                    |        35        |      3,629      |
| GNN directed edges           |        94        |      7,270      |
| Monitored main transformers  |        1         |        5        |
| Main transformer (kV)        |      12.66       |     10.5/6.3    |
| Control voltage (p.u.)       |    0.90-1.10     |    0.95-1.05    |
| Tie switches                 |        5         |        15       |
| Sectionalizing switches      |        5         |        48       |
| Switching pairs (open/close) |        90        |      3,906      |
| Photovoltaic units           |        3         |        2        |
| Energy storage units         |        2         |        3        |
| DR units                     |        3         |        4        |

| Shared Constraint                                       |    Value    |
| :------------------------------------------------------ | :---------: |
| Allowable SOC range                                     |   10%-90%   |
| Charging/Discharging efficiency                         |   95%/95%   |
| Allowable end-of-day SOC deviation from the initial SOC | $`\pm5`$ pp |
| Minimum DR duration                                     |    4 (1h)   |
| PV curtailment ratio range                              |   0%-100%   |
| Maximum change in curtailment ratio per step            |    10 pp    |

| Resource Parameter                                     | IEEE33-Bus System | Shaoxing System |
| :----------------------------------------------------- | :---------------: | :-------------: |
| Total storage power (MW)                               |       0.600       |      1.779      |
| Total storage capacity (MWh)                           |       0.900       |      3.563      |
| Total DR adjustment power (MW)                         |    $`\pm0.900`$   |   $`\pm1.260`$  |
| Total DR energy budget (MWh)                           |       1.350       |      1.260      |
| Combined rated absorption power of storage and DR (MW) |       1.500       |      3.039      |
| Initial state of charge (SOC) of storage               |        20%        |       50%       |

## 2. RPF Risk Prediction Module

### 2.1. Load Forecast

The forecast steps $`h=1,2,3,4`$ correspond to forecast horizons of $`15`$, $`30`$, $`45`$, and $`60\mathrm{min}`$, respectively. The error magnitude at each step is given by

```math
\sigma(h)=\min\left(\sigma_{1}h^{0.5},\,\sigma_{\max}\right)
```

| Error Parameter                                 |     IEEE33-Bus System     |      Shaoxing System      |
| :---------------------------------------------- | :-----------------------: | :-----------------------: |
| Training and validation sets                    |            0.04           | 0, 0.05, 0.10, 0.15, 0.20 |
| Baseline test set with seen topologies          |            0.04           | 0, 0.05, 0.10, 0.15, 0.20 |
| Test set with unseen topologies                 |            0.04           | 0, 0.05, 0.10, 0.15, 0.20 |
| Test set with unseen error levels               | 0, 0.05, 0.10, 0.15, 0.20 |         0.02, 0.22        |
| First-order autoregressive coefficient $`\phi`$ |   PV (0.75), load (0.90)  |            0.90           |
| Spatial correlation coefficient $`\rho`$        |   PV (0.80), load (0.50)  |            0.50           |

### 2.2. Risk Prediction Network

The main model combines a heterogeneous message-passing graph neural network (HMPGNN) with a readout graph neural network (RGNN).
The baseline models use CGNN, MLP, and LSTM encoders.
The two ablation experiments remove heterogeneous modeling and edge feature encoding, respectively.

| Network Parameter                 |      Value      |
| :-------------------------------- | :-------------: |
| History window /prediction window |       4/4       |
| Shared node encoder               |  8 -> 64 -> 64  |
| Shared edge encoder               |  4 -> 64 -> 64  |
| Extended edge feature encoder     |  1 -> 64 -> 64  |
| Message-passing layers            |        2        |
| Message network                   | 192 -> 64 -> 64 |
| Node update network               | 192 -> 64 -> 64 |
| Readout graph neural network      |  192 -> 64 -> 4 |
| Risk scaling factor $`\chi`$      |        5        |

### 2.3. Prediction Model Training

| Training Parameter               |                             Value                              |
| :------------------------------- | :------------------------------------------------------------: |
| Optimization method              | Joint training of the encoder and readout graph neural network |
| Loss function                    |                    Mean squared error (MSE)                    |
| Optimizer                        |                              Adam                              |
| Initial learning rate            |                             0.001                              |
| Learning rate schedule           |                        Cosine annealing                        |
| Minimum learning rate            |                            0.00001                             |
| Maximum gradient norm            |                              1.0                               |
| Batch size                       |                              128                               |
| Maximum training epochs          |                               60                               |
| Early stopping patience (epochs) |                               15                               |

## 3. Reinforcement Learning Module

### 3.1. Training Hyperparameters

| MaskablePPO Parameter                        | Value  |
| :------------------------------------------- | :----: |
| Learning rate                                | 0.0003 |
| Discount factor                              |  0.99  |
| Generalized advantage estimation coefficient |  0.95  |
| Policy clipping coefficient                  |  0.20  |
| Minibatch size                               |   64   |
| Optimization epochs per rollout              |   10   |
| Value loss coefficient                       |  0.50  |
| Entropy regularization coefficient           |  0.10  |
| Maximum gradient norm                        |  0.50  |

### 3.2. Reward Function

```math
R_t=r_{\mathrm{rev},t}
+\lambda_{\mathrm{safe}}r_{\mathrm{safe},t}
+\lambda_{\mathrm{eco}}r_{\mathrm{eco},t}
+\lambda_{\mathrm{pro}}r_{\mathrm{pro},t}
+r_{\mathrm{end},t}
```

| Shared Reward Parameter                                     |       Value        |
| :---------------------------------------------------------- | :----------------: |
| Safety/economic/proactive weights                           |    5.0/0.1/0.5     |
| Discount factor for proactive benefits                      |        0.9         |
| Normalization base for island and loop counts               |         1          |
| Normalization base for storage, DR, and curtailed PV energy |         1          |
| Normalization base for the number of switching operations   |         10         |
| Switching/storage/DR/PV curtailment cost coefficients       | 1.0/0.06/0.14/0.56 |
| Penalty coefficients for SOC/DR energy limit violations     |       10/10        |
| Compliance threshold for the end-of-day reward              |        90%         |
| Reward for power flow nonconvergence                        |        -25         |
| Normalization base for loading ratio violations             |        1.0         |
| Normalization base for voltage violations                   |        1.0         |

## 4. Other Experimental Settings

### 4.1. Risk Thresholds and Classification

$`B_{\mathrm{trans}}`$ denotes the permissible reverse power, $`B_{\mathrm{res}}`$ denotes the power limit accounting for the absorption capacity of local resources, and $`B_{\mathrm{vol}}`$ denotes the reverse power threshold associated with voltage risk.
The voltage risk analysis uses $`1.05\mathrm{p.u.}`$ as the overvoltage threshold.
In the IEEE33-bus system, the voltage risk threshold lies below the local absorption capacity limit, so the attainable risk levels are L1, L2, and L4. All four levels are attainable in the Shaoxing system.

| Risk Threshold (MW)    | IEEE33-Bus System | Shaoxing System |
| :--------------------- | :---------------: | :-------------: |
| $`B_{\mathrm{trans}}`$ |       0.8000      |      0.9000     |
| $`B_{\mathrm{res}}`$   |       1.5000      |      3.0390     |
| $`B_{\mathrm{vol}}`$   |       1.0250      |      9.2200     |

| Risk Level |                                  Classification Rule                                  |
| :--------- | :-----------------------------------------------------------------------------------: |
| L1         |                $`P < B_{\mathrm{trans}}`$ and $`P < B_{\mathrm{vol}}`$                |
| L2         | $`P < B_{\mathrm{res}}`$ and ($`P > B_{\mathrm{trans}}`$ or $`P > B_{\mathrm{vol}}`$) |
| L3         |                 $`P > B_{\mathrm{res}}`$ and $`P < B_{\mathrm{vol}}`$                 |
| L4         |                 $`P > B_{\mathrm{res}}`$ and $`P > B_{\mathrm{vol}}`$                 |

### 4.2. Random Seeds

| Statistics                             | IEEE33-Bus System | Shaoxing System |
| :------------------------------------- | :---------------: | :-------------: |
| Prediction model training seeds        |       11-20       |      11-15      |
| Reinforcement learning training seeds  |       11-20       |      11-15      |
| Repetitions for multi-seed comparisons |         10        |        5        |

### 4.3. Dataset Settings

Future and forecast profiles for the same date share the same partition.
The saved date partitions, rather than a new random split, are used for training, validation, and testing.
Topology membership follows the saved predictor partition.

| Item                                                                   |                   IEEE33-Bus System                   |           Shaoxing System           |
| :--------------------------------------------------------------------- | :---------------------------------------------------: | :---------------------------------: |
| Future source-load profiles                                            |                Public SimBench profiles               |     Historical measured profiles    |
| Forecast source-load profiles                                          | Generated from the implemented correlated-error model |  Historical Look-ahead predictions  |
| Target split proportions                                               |                    70% / 15% / 15%                    |           70% / 15% / 15%           |
| Baseline prediction test (seen topologies, seen error levels)          |                          0.04                         | Mixed $`\{0,0.05,0.10,0.15,0.20\}`$ |
| Unseen-error prediction test (seen topologies, unseen error levels)    |  $`\{0,0.05,0.10,0.15,0.20\}`$, evaluated separately  |       Mixed $`\{0.02,0.22\}`$       |
| Unseen-topology prediction test (unseen topologies, seen error levels) |                          0.04                         | Mixed $`\{0,0.05,0.10,0.15,0.20\}`$ |

### 4.4. Evaluation Metrics

RPF prevention is evaluated only for executed actions with converged power flows.

$`\mathcal{D}`$: set of evaluated test days, indexed by $`d`$.  
$`N_s`$: number of prediction samples, indexed by $`s`$.  
$`T=96`$: number of daily decisions, indexed by $`t=0,\ldots,T-1`$.  
$`H=4`$: number of forecast steps, indexed by $`h`$.  
$`\Delta t=0.25\mathrm{h}`$: duration of one decision step.  
$`\langle X_d\rangle_{\mathcal{D}}=\lvert\mathcal{D}\rvert^{-1}\sum_{d\in\mathcal{D}}X_d`$: average of a daily metric over the evaluated test days.  
$`R_{s,h}`$: true aggregate RPF at forecast step $`h`$ of sample $`s`$, in MW.  
$`\hat{R}_{s,h}`$: predicted aggregate RPF at forecast step $`h`$ of sample $`s`$, in MW.  
$`r_{s,h}=\tanh(\chi R_{s,h}/(2S))`$: true continuous risk, dimensionless.  
$`\hat r_{s,h}=\tanh(\chi\hat R_{s,h}/(2S))`$: predicted continuous risk, dimensionless.  
$`\chi=5`$: shared risk scaling factor.  
$`S`$: system-specific normalization base, numerically 6 for IEEE33 and 100 for Shaoxing when RPF is expressed in MW.  
$`R^{\mathrm{nc}}_{d,t}`$: aggregate RPF without control, in MW.  
$`R^{\mathrm{c}}_{d,t}`$: aggregate RPF after control, in MW.  
$`L_{s,h}`$: true risk level determined using the thresholds saved in the evaluation protocol.  
$`\hat{L}_{s,h}`$: predicted risk level determined using the same thresholds.  
$`B_{\mathrm{trans}}`$: permissible reverse-power threshold, in MW.  
$`\mathbb{I}(\cdot)`$: indicator equal to one when its condition is true and zero otherwise.  
$`P^{\mathrm{mppt}}_{j,d,t}`$: available PV power of unit $`j`$ before curtailment, in MW.  
$`P^{\mathrm{pv}}_{j,d,t}`$: actual PV power of unit $`j`$ after curtailment, in MW.  
$`P^{\mathrm{be}}_{j,d,t}`$: charging/discharging power of storage unit $`j`$, in MW.  
$`P^{\mathrm{dr}}_{j,d,t}`$: adjustment power of DR unit $`j`$, in MW.  
$`N^{\mathrm{sw}}_{d,t}`$: number of individual switch state changes at step $`t`$.  
$`E_{\mathrm{pv},d}`$: daily curtailed PV energy, in MWh.  
$`E_{\mathrm{be},d}`$: daily storage throughput, in MWh.  
$`E_{\mathrm{dr},d}`$: daily DR throughput, in MWh.  
$`N_{\mathrm{sw},d}`$: daily number of individual switch state changes.  
$`C_d`$: daily normalized control cost, given by the expression inside the test-day average in the Control cost definition.  
$`\mathcal{V}_{d,t}`$: set of nodes included in the voltage evaluation at step $`t`$.  
$`V_{i,d,t}`$: voltage magnitude at evaluated node $`i`$.  
$`V_{i,\min}`$: lower voltage limit from the corresponding run configuration or network model.  
$`V_{i,\max}`$: upper voltage limit from the corresponding run configuration or network model.  
$`\nu_{i,d,t}=\max(V_{i,d,t}-V_{i,\max},0)+\max(V_{i,\min}-V_{i,d,t},0)`$: voltage violation magnitude at evaluated node $`i`$, in p.u.

| Metric                                       |      Unit     | Definition                                                                                                                                                                                                                                   |
| :------------------------------------------- | :-----------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Risk MAE                                     | Dimensionless | $`\displaystyle\frac{1}{N_sH}\sum_s\sum_h\lvert\hat r_{s,h}-r_{s,h}\rvert`$                                                                                                                                                                  |
| Risk RMSE                                    | Dimensionless | $`\displaystyle\sqrt{\frac{1}{N_sH}\sum_s\sum_h(\hat r_{s,h}-r_{s,h})^2}`$                                                                                                                                                                   |
| Risk-level accuracy                          |       %       | $`\displaystyle\frac{100}{N_sH}\sum_s\sum_h\mathbb{I}(\hat{L}_{s,h}=L_{s,h})`$                                                                                                                                                               |
| RPF peak                                     |       MW      | $`\displaystyle\left\langle\max_t R^{\mathrm{c}}_{d,t}\right\rangle_{\mathcal{D}}`$                                                                                                                                                          |
| RPF prevention rate                          |       %       | $`\displaystyle100\left(1-\frac{\sum_d\sum_t\max(R^{\mathrm{c}}_{d,t}-B_{\mathrm{trans}},0)\Delta t}{\sum_d\sum_t\max(R^{\mathrm{nc}}_{d,t}-B_{\mathrm{trans}},0)\Delta t}\right)`$                                                          |
| Control cost                                 |               | $`\displaystyle\left\langle\frac{N_{\mathrm{sw},d}}{10}+0.06\frac{E_{\mathrm{be},d}}{1\mathrm{MWh}}+0.14\frac{E_{\mathrm{dr},d}}{1\mathrm{MWh}}+0.56\frac{E_{\mathrm{pv},d}}{1\mathrm{MWh}}\right\rangle_{\mathcal{D}}`$                     |
| PV curtailment energy                        |      MWh      | $`\displaystyle\langle E_{\mathrm{pv},d}\rangle_{\mathcal{D}},\quad E_{\mathrm{pv},d}=\sum_t\sum_j(P^{\mathrm{mppt}}_{j,d,t}-P^{\mathrm{pv}}_{j,d,t})\Delta t`$                                                                              |
| Storage throughput                           |      MWh      | $`\displaystyle\langle E_{\mathrm{be},d}\rangle_{\mathcal{D}},\quad E_{\mathrm{be},d}=\sum_t\sum_j\lvert P^{\mathrm{be}}_{j,d,t}\rvert\Delta t`$                                                                                             |
| DR adjustment energy                         |      MWh      | $`\displaystyle\langle E_{\mathrm{dr},d}\rangle_{\mathcal{D}},\quad E_{\mathrm{dr},d}=\sum_t\sum_j\lvert P^{\mathrm{dr}}_{j,d,t}\rvert\Delta t`$                                                                                             |
| Switching operations                         |   operations  | $`\displaystyle\langle N_{\mathrm{sw},d}\rangle_{\mathcal{D}},\quad N_{\mathrm{sw},d}=\sum_tN^{\mathrm{sw}}_{d,t}`$                                                                                                                          |
| Daily cumulative voltage violation magnitude |      p.u.     | $`\displaystyle\left\langle\sum_t\sum_{i\in\mathcal{V}_{d,t}}\nu_{i,d,t}\right\rangle_{\mathcal{D}}`$                                                                                                                                        |
| Total Reward                                 | Dimensionless | $`\displaystyle\sum_{t=0}^{T-1}R_t`$                                                                                                                                                                                                         |
| Decision Time                                |       s       | Average wall-clock time required to generate a control decision per dispatch step.                                                                                                                                                           |
| Decision-plan evaluation metric              |               | $`\displaystyle\bar J=\left\langle\sum_{t=0}^{T-1}\frac{\max(R^{\mathrm{c}}_{d,t}-B_{\mathrm{trans}},0)}{2.5\mathrm{MW}}+5\sum_{t=0}^{T-1}\sum_{i\in\mathcal{V}_{d,t}}\frac{\nu_{i,d,t}}{1\mathrm{p.u.}}+0.1C_d\right\rangle_{\mathcal{D}}`$ |
