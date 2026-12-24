# Rethinking Patch-Based Multivariate Time Series Forecasting with Semantic Structured Partitioning

## Overview

SCPaT is a semantic structured framework for multivariate time series forecasting. Unlike conventional patch-based methods that partition sequences according to fixed positions or predefined scales, SCPaT adaptively constructs semantically coherent temporal units and explicitly models their higher-order dependencies. It consists of a Semantic Vector Encoder for adaptive semantic unit generation, a Transfer Entropy Graph Constructor for directed dependency modeling, and an Importance-Aware Router for adaptive expert selection. Together, these components provide a unified way to model heterogeneous temporal patterns and their structural interactions.

![SCPaT architecture](./assets/model.png)

## Results

The paper evaluates SCPaT using MSE and MAE on eight long-term and four short-term forecasting benchmarks.

For long-term forecasting, SCPaT achieves the best or second-best performance in most settings. Averaged over the four ETT datasets, it reduces MSE by **4.6%**, **7.1%**, and **4.1%** compared with PatchTST, TimesNet, and HDMixer, respectively.

![Long-term forecasting results](./assets/long.png)

For short-term forecasting, SCPaT achieves an average MSE of **0.0886** and MAE of **0.1938** across the four PEMS datasets. Compared with DUET, the strongest baseline on average, the corresponding errors are reduced by **5.8%** and **2.6%**.

![Short-term forecasting results](./assets/short.png)

In the result tables, the best values are highlighted in **bold red**, and the second-best values are shown with a <u>blue underline</u>.

## Acknowledgements

This repository builds on the experimental infrastructure and ideas provided by the following projects:

- [PatchTST](https://github.com/yuqinie98/PatchTST)
- [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- [iTransformer](https://github.com/thuml/iTransformer)

We thank their authors for making their code and datasets publicly available.

## Contact

If you have any questions about SCPaT or need help with the code, feel free to email me at [asepochs@163.com](mailto:asepochs@163.com).
