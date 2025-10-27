#!/bin/bash

export NUPLAN_MAPS_ROOT=/data/DC/dataset/nuplan/dataset/maps
export NUPLAN_DATA_ROOT=/data/DC/dataset/nuplan/dataset
export NUPLAN_EXP_ROOT=/data/DC/dataset/nuplan/exp

export CUDA_HOME=/usr/local/cuda-11.6
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH


export PYTHONPATH=/data/DC/AsyncDriver:$PYTHONPATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
