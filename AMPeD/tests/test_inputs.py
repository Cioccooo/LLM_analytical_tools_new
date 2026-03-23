import unittest

from amped import Inputs
from amped.inputs import calculate_functions


class InputsTests(unittest.TestCase):

    def test_recalculation_single(self):
        inputs = Inputs({"transformer_network_parameters": "GPT-2 small", "accelerator_specifications": "V100"})
        p = inputs.parameters
        old_number_of_batches = p["number_of_batches"]

        p["tokens_to_train"] += 100000

        self.assertEqual(calculate_functions["samples"](p), p["samples"])
        self.assertNotEqual(old_number_of_batches, p["number_of_batches"])
        self.assertEqual(calculate_functions["number_of_batches"](p), p["number_of_batches"])

    def test_recalculation_multiple(self):
        inputs = Inputs({"transformer_network_parameters": "GPT-2 small", "accelerator_specifications": "V100"})
        p = inputs.parameters
        old_number_of_batches = p["number_of_batches"]
        old_number_of_parameters_per_expert = p["number_of_parameters_per_expert"]
        old_total_number_of_parameters_without_embedding = p["total_number_of_parameters_without_embedding"]
        old_required_memory_per_accelerator = p["required_memory_per_accelerator_weights"]

        p.set_multiple(("tokens_to_train", 24000000), ("key_query_value_length", 128))

        self.assertEqual(calculate_functions["samples"](p), p["samples"])
        self.assertNotEqual(old_number_of_batches, p["number_of_batches"])
        self.assertEqual(calculate_functions["number_of_batches"](p), p["number_of_batches"])

        self.assertEqual(calculate_functions["number_of_parameters_per_layer"](p), p["number_of_parameters_per_layer"])
        self.assertNotEqual(old_number_of_parameters_per_expert, p["number_of_parameters_per_expert"])
        self.assertEqual(calculate_functions["number_of_parameters_per_expert"](p), p["number_of_parameters_per_expert"])
        self.assertNotEqual(old_total_number_of_parameters_without_embedding, p["total_number_of_parameters_without_embedding"])
        self.assertEqual(
            calculate_functions["total_number_of_parameters_without_embedding"](p),
            p["total_number_of_parameters_without_embedding"]
        )
        self.assertNotEqual(old_required_memory_per_accelerator, p["required_memory_per_accelerator_weights"])
        self.assertEqual(calculate_functions["required_memory_per_accelerator_weights"](p), p["required_memory_per_accelerator_weights"])

    def test_required_memory(self):
        inputs = Inputs({"transformer_network_parameters": "GPT-3 2.7B", "accelerator_specifications": "A100"})
        self.assertAlmostEqual(0.046504125, inputs.parameters["required_memory_per_accelerator_weights"], places=5)
        self.assertAlmostEqual(0.35815424, inputs.parameters["required_memory_per_accelerator_activations"], places=5)
        self.assertAlmostEqual(0.36848849, inputs.parameters["min_required_memory_per_accelerator"], places=5)


if __name__ == '__main__':
    unittest.main()
