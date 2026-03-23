import unittest

from amped.inputs import Inputs
from amped.performance_model import PerformanceModel


class PerformanceModelTests(unittest.TestCase):

    def test_GPT_2_small__V100(self):
        inputs = Inputs({"transformer_network_parameters": "GPT-2 small", "accelerator_specifications": "V100"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(385.2102288, model.total_time_to_train(), delta=1)
        self.assertEqual(12457827360000000000, model.total_MACs())
        self.assertEqual(0, model.total_MoE_overhead())

    def test_Megatron_1T__P100_PCIe(self):
        inputs = Inputs({"transformer_network_parameters": "Megatron 1T", "accelerator_specifications": "P100 PCIe"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(118044673.6, model.total_time_to_train(), delta=1)

    def test_GPT_3_175B__H100_SXM5(self):
        inputs = Inputs(
            {"transformer_network_parameters": "GPT-3 175B aka \"GPT-3\"", "accelerator_specifications": "H100 SXM5"}
        )
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(402332.1226, model.total_time_to_train(), delta=1)

    def test_QPM__H100_PCIe(self):
        inputs = Inputs({"transformer_network_parameters": "QPM", "accelerator_specifications": "H100 PCIe"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(23100321200, model.total_time_to_train(), delta=1)

    def test_DeepNet_M2M__P100_SXM(self):
        inputs = Inputs({"transformer_network_parameters": "DeepNet/M2M", "accelerator_specifications": "P100 SXM"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(38016.64491, model.total_time_to_train(), delta=1)
        self.assertEqual(0, model.total_MoE_overhead())

    def test_DeepNet_QPM_narrow__A100(self):
        inputs = Inputs({"transformer_network_parameters": "DeepNet/QPM narrow", "accelerator_specifications": "A100"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(41457101237, model.total_time_to_train(), delta=1)

    def test_MoE_64B_64__V100(self):
        inputs = Inputs({"transformer_network_parameters": "MoE-64B-64", "accelerator_specifications": "V100"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(1390165314, model.total_time_to_train(), delta=1)
        self.assertAlmostEqual(48921760.22, model.total_MoE_overhead(), delta=1)

    def test_MoE_QPM_Mixed__A100(self):
        inputs = Inputs({"transformer_network_parameters": "MoE-QPM-Mixed", "accelerator_specifications": "A100"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(27652040.11, model.total_time_to_train(), delta=1)
        self.assertAlmostEqual(541498.5183, model.total_MoE_overhead(), delta=1)

    def test_minGPT__A100(self):
        inputs = Inputs({"transformer_network_parameters": "minGPT", "accelerator_specifications": "A100"})
        model = PerformanceModel(inputs)

        self.assertAlmostEqual(128.8843014, model.total_time_to_train(), delta=1)
        self.assertEqual(10476069120000000000, model.total_MACs())


if __name__ == '__main__':
    unittest.main()
