from amped import save_GEMM_breakdown
from amped.common import save_as
from amped.performance_model import PerformanceModel
from amped.inputs import Inputs


if __name__ == '__main__':
    inputs = Inputs()
    perf_model = PerformanceModel(inputs)
    print(f"Total time to train: {perf_model.total_time_to_train()}")

    summary = "FULL CONFIGURATION\n\n" + inputs.parameters.to_string_structured()
    save_as("config_summary.txt", summary)

    if inputs.commandline_args.GEMM:
        save_GEMM_breakdown(inputs, inputs.commandline_args.compute_graph)

    save_as("training_time_breakdown.txt", perf_model.string_training_time_breakdown())
