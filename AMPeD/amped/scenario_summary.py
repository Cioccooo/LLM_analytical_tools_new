import plotly.express as px

from amped.inputs import Inputs
from amped.performance_model import PerformanceModel


class ScenarioSummary:
    """Used for displaying figures."""

    def __init__(self, inputs: Inputs):
        self.inputs = inputs
        self.p = inputs.parameters
        self.perf_model = PerformanceModel(inputs)

    def show_training_time_breakdown(self, permutation: tuple[int, ...] = None):
        saved_parameters = self.perf_model.p.copy()
        if permutation is not None:
            self.perf_model.p["batch_size"] = permutation[0]
            self.perf_model.p["intra_node_data_parallel_degree"] = permutation[1]
            self.perf_model.p["intra_node_tensor_parallel_degree"] = permutation[2]
            self.perf_model.p["intra_node_pipeline_parallel_degree"] = permutation[3]
            self.perf_model.p["inter_node_data_parallel_degree"] = permutation[4]
            self.perf_model.p["inter_node_tensor_parallel_degree"] = permutation[5]
            self.perf_model.p["inter_node_pipeline_parallel_degree"] = permutation[6]

        training_times = [
            self.perf_model.total_computation_time_forward_pass(),
            self.perf_model.total_computation_time_backward_pass(),
            self.perf_model.total_computation_time_weight_updates(),
            self.perf_model.total_communication_time_forward_pass(),
            self.perf_model.total_communication_time_backward_pass(),
            self.perf_model.total_all_reduce_gradients_for_DP()
        ]
        training_times_labels = [
            "Computation time forward pass",
            "Computation time backward pass",
            "Computation time weight updates",
            "Communication time forward pass",
            "Communication time backward pass",
            "Communication time: all reduce gradients for DP"
        ]

        font_size = 18

        fig = px.pie(values=training_times, names=training_times_labels, title="Training time breakdown")
        fig.add_annotation(text=f"Transformer: {self.inputs.transformer} | Accelerator: {self.inputs.accelerator}", x=0, y=1, showarrow=False, font={"size": font_size})
        fig.add_annotation(text=f"GPUs per node: {self.perf_model.p['accelerators_per_node_required']}", x=0, y=0.95, showarrow=False, font={"size": font_size})
        fig.add_annotation(text=f"GPUs required: {self.perf_model.p['number_of_accelerators_required']}", x=0, y=0.9, showarrow=False, font={"size": font_size})

        if permutation is not None:
            fig.add_annotation(text=f"Batch size: {permutation[0]}", x=0, y=0.37, showarrow=False, font={"size": font_size})
            fig.add_annotation(text=f"DP_intra: {permutation[1]}", x=0, y=0.30, showarrow=False, font={"size": font_size})
            fig.add_annotation(text=f"TP_intra: {permutation[2]}", x=0, y=0.25, showarrow=False, font={"size": font_size})
            fig.add_annotation(text=f"PP_intra: {permutation[3]}", x=0, y=0.20, showarrow=False, font={"size": font_size})
            fig.add_annotation(text=f"DP_inter: {permutation[4]}", x=0, y=0.15, showarrow=False, font={"size": font_size})
            fig.add_annotation(text=f"TP_inter: {permutation[5]}", x=0, y=0.10, showarrow=False, font={"size": font_size})
            fig.add_annotation(text=f"PP_inter: {permutation[6]}", x=0, y=0.05, showarrow=False, font={"size": font_size})

        fig.add_annotation(text=f"Efficiency: {self.perf_model.efficiency_given_ubatch_size() * 100:.2f}%", x=0, y=0, showarrow=False, font={"size": font_size})

        fig.update_layout(font={"size": font_size + 2}, legend={"bordercolor": "black", "borderwidth": 1, "x": 0.8})
        fig.show()

        self.perf_model.p = saved_parameters


if __name__ == '__main__':
    ScenarioSummary(Inputs()).show_training_time_breakdown((32768, 1, 16, 1, 192, 1, 1))
