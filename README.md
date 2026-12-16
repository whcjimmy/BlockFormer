# BlockFormer: An Efficient Private Batch Transformer Inference with Homomorphic Encryption via Block Packing

This repository contains the implementation of the paper **BlockFormer: An Efficient Private Batch Transformer Inference with Homomorphic Encryption via Block Packing**.
The paper was accepted at the IEEE Access, available [here](https://ieeexplore.ieee.org/document/11517379).

## Prerequisites
1. Git & Docker
2. [Git LFS](https://git-lfs.com), for the pre-trained models: run `git lfs install` once before cloning

## Project Structure
- examples: Core Implementation of BlockFormer
- bert: end-to-end BERT-base encrypted inference built from the BP algorithms
- python: plaintext inference of the HE-friendly model and weight/input preparation for HE inference
- model: pre-trained HE-friendly BERT-base models

## Installation

### Building the Docker Image
```
# Clone the project
git clone https://github.com/whcjimmy/BlockFormer
cd BlockFormer

# Build the image
docker build -t blockformer .

# Start the container and open a shell in it
docker run --rm -it -v ./:/app blockformer
```

### CPU Installation
The following commands should be executed inside the container:
```
# Build the core functions
cd /app/examples
mkdir -p build && cd build
cmake .. && make -j8

# Build the end-to-end BERT pipeline
cd /app/bert
mkdir -p build && cd build
cmake .. && make -j8
```

### GPU Installation
1. In `Dockerfile`, change the image name after `FROM` to a HEaaN image with GPU support, then build the image as above.
2. Add `--gpus all` to `docker run`.
3. Follow the CPU installation steps, but add the flag `-DUSE_GPU=ON` to `cmake`.

## Usage
All commands below are executed inside the container.

### Batch Size and Alpha
The batch size `B` is set through the Block Packing parameter `alpha`. A ciphertext has 32768 slots and each sample uses `input length * alpha` of them, so

`B = 32768 / (input length * alpha)`

For input length 128, this is `B = 256 / alpha`, i.e., `alpha = 256 / B`. For BERT-base, BlockFormer supports batch sizes of 4 to 256. As a consequence, `alpha` can be 1 to 64.

### Core functions
Run the following commands in `/app/examples/build`:

1. To evaluate PCBMM, run ```./bin/pcmm [row of matrix A] [col of matrix A] [col of matrix B] [alpha] [ct level]```
2. To evaluate SSBMM and SRBMM, run ```./bin/ccmm [input length] [alpha]```
3. To evaluate non-linear functions, run ```./bin/nonlinear [name of non-linear funciton] [input length] [alpha]```

### End-to-end BERT-base inference

#### Model & Data Preparation
Run the following commands in `/app/python`:

1. To evaluate the plaintext accuracy of the HE-friendly model on the validation set, run ```python3 eval_plain.py --model [model file] --task [task]```
   - For example, ```python3 eval_plain.py --model /app/model/rte_707.pt --task rte```
2. To export the weights and a batch of client inputs, run ```python3 export.py --model [model file] --task [task] --alpha [alpha] --offset [index of the first sample]```
   - For example, ```python3 export.py --model /app/model/rte_707.pt --task rte --alpha 64 --offset 0```

#### Encrypted Inference
Run the following command in `/app/bert/build`:

1. To run the encrypted inference, run ```./bin/bert_he --alpha [alpha]```

The same command is used for RTE and SST-2: `bert_he` runs the model and inputs exported in the previous step.

Arguments:
- `--alpha`: BP parameter; use the same value as in the export.
- `--debug` (optional): decrypts the output of every layer and compares it with the plaintext result.
- `--layers N` (optional): runs only the first N encoder layers.

## Citation
```
@article{BlockFormer,
  title={{BlockFormer: An Efficient Private Batch Transformer Inference with Homomorphic Encryption via Block Packing}},
  author={Wang, Huan-Chih and Wu, Ja-Ling},
  booktitle={IEEE Access},
  year={2026}
}
```
