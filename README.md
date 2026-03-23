# LLM_analytical_tools

## Getting started
This repo contains multiple different analytical tools, all of which are forks
of open source material.

To get only this repo without any submodules,
```bash
git clone git@github.com:PAakash/LLM_analytical_tools.git
cd LLM_analytical_tools
git submodule init 
git submodule update
```

To get this repository with all the tools,
```bash
git clone --recursive git@github.com:PAakash/LLM_analytical_tools.git
```

## Brief about each tool
### AMPeD
This tool was developed by CSA, Imec. It started as a spreadsheet and later
implemented in python as public repo. Original repo is available [here](https://github.com/CSA-infra/AMPeD.git).

This repo is a part of publication: [AMPeD: An Analytical Model for Performance in Distributed Training of Transformers](https://ieeexplore.ieee.org/document/10158196)

### DeepFlow
DeepFlow was developed by NCSU Nanocad. Original repo is available [here](https://github.com/nanocad-lab/DeepFlow)

This repo is a part of publication: [DeepFlow: A Cross-Stack Pathfinding Framework for Distributed AI Systems](https://arxiv.org/abs/2211.03309)


### Amped_Deepflow
This is an intermediate tool developed to use Amped as a front end for LLM model
and use DeepFlow for compute time.
This tool can also generate time domain traffic profiles for each GPUs for
network simulations.

### Calculon


### LLM_Compass
