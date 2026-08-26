# Deep Learning Systems Assignments

My solutions to the assignments from [Deep Learning Systems](https://dlsyscourse.org/) (CMU), a course on building a deep learning library (`needle`) from scratch: autodiff, optimizers, GPU-accelerated ops, and architectures like CNNs, RNNs, and transformers.

## Structure

Each `hwN/` folder holds that assignment's starter repo, merged in via `git subtree`, so the original course history is preserved and my solution sits on top as its own commit(s).

- [hw0](hw0/) — softmax regression, a simple neural network, and a C++ backend extension
- [hw1](hw1/) — reverse-mode automatic differentiation
- [hw2](hw2/) — neural network library: init, modules, optimizers, data loading, and an MLP ResNet
- [hw3](hw3/) — NDArray backend: CPU and CUDA kernels
- [hw4](hw4/) — convolutions, RNNs/LSTMs, and training ResNet9/language models
- [hw5](hw5/) — extra: transformers (built on top of hw4)
