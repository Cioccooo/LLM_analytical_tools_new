"""
Estimate time to train a transformer model on a distributed network of accelerators.

Edit the config.json file to set the parameters for your distributed training setup. See the README of amped for more
information about how the config file is structured.
"""

from typing import Literal, get_args

from amped.inputs import Inputs
from amped.performance_model import PerformanceModel
from amped.compute_graph import save_GEMM_breakdown


AcceleratorType = Literal["V100", "A100", "H100 SXM5", "H100 PCIe", "P100 PCIe", "P100 SXM"]


def estimateTrainingTime(accelerator_type: AcceleratorType, gemm=False):
    """Estimates the total time to train (in seconds) a transformer model with the given accelerator type.

    Edit config.json to set your desired parameters.
    :param accelerator_type: the type of accelerator that will train the model
    :param gemm: whether to create and save a gemm breakdown (saves as gemm-output.txt in working directory)
    :return: the time to train in seconds
    """

    if accelerator_type not in get_args(AcceleratorType):
        raise Exception(f"Argument accelerator_type must be one of {get_args(AcceleratorType)}!")

    model_inputs = Inputs({"accelerator_specifications": accelerator_type})

    perf_model = PerformanceModel(model_inputs)

    if gemm:
        save_GEMM_breakdown(model_inputs)

    return perf_model.total_time_to_train()
