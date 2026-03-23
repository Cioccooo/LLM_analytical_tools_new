import bisect
import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from amped import PerformanceModel
from amped.inputs import Inputs

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.2f}'.format)
pd.set_option('display.max_colwidth', None)


class Permutation:
    """Represents a permutation of several parameters.

    Currently used parameters are batch size and the six parallelization degrees."""

    def __init__(self, time_to_train: float, values: tuple[int, ...]):
        """Creates a new permutation object.

        :param time_to_train: the time it took to train the model using the parameters in values
        :param values: a tuple of the following values:
            1. batch size
            2. intra node data parallel degree
            3. intra node tensor parallel degree
            4. intra node pipeline parallel degree
            5. inter node data parallel degree
            6. inter node tensor parallel degree
            7. inter node pipeline parallel degree
        """

        self.time_to_train = time_to_train
        self.values = values

    def __lt__(self, other):
        return self.time_to_train < other.time_to_train

    def __gt__(self, other):
        return self.time_to_train > other.time_to_train

    def __le__(self, other):
        return self.time_to_train <= other.time_to_train

    def __ge__(self, other):
        return self.time_to_train >= other.time_to_train

    def __eq__(self, other):
        return self.time_to_train == other.time_to_train

    def __ne__(self, other):
        return self.time_to_train != other.time_to_train

    def __repr__(self):
        return f"Parallelization[(Batch size: {self.values[0]}, DP_intra: {self.values[1]}, " \
               f"TP_intra: {self.values[2]}, PP_intra: {self.values[3]}, DP_inter: {self.values[4]}, " \
               f"TP_inter: {self.values[5]}, PP_inter: {self.values[6]}), time to train: {self.time_to_train}]"

    def __str__(self):
        return self.__repr__()

    def to_list(self):
        return list(self.values) + [self.time_to_train]


class PermutationPriorityQueue:
    """A simple priority queue which keeps permutations in order of increasing time to train."""

    def __init__(self, maxsize: int):
        """Creates a new permutations priority queue which keeps permutations in order of increasing time to train.

        :param maxsize: the maximum size of this queue
        """

        self.maxsize = maxsize
        self.queue: list[Permutation] = []

    def insert(self, p: Permutation):
        bisect.insort_left(self.queue, p)
        if len(self.queue) > self.maxsize:
            self.queue = self.queue[0:self.maxsize]

    def values(self) -> list[Permutation]:
        return self.queue


def best_permutations(perf_model: PerformanceModel, number_of_accelerators: int, top_n: int, GPUs_per_node: int) -> list[Permutation]:
    """Finds the top_n best permutations of certain parameters that minimize the total time to train
    given the required number of accelerators (R_acc_total).

    The parameters included in the permutations are batch size and the six parallelization degrees.
    This function resets the parameters of performance model after it finishes. It has no side effects.
    :param perf_model: the performance model
    :param GPUs_per_node: amount of GPUs per node, limiting the intra parallelization degrees
    :param number_of_accelerators: the number of accelerators required (R_acc_total)
    :param top_n: how many permutations to return (e.g. top 3, top 10)
    :return: a list of Permutation objects which contain the batch size, parallelization degrees and time to train
    """

    old_p = perf_model.p
    p = old_p.copy()
    perf_model.p = p

    pqueue = PermutationPriorityQueue(top_n)

    count_memory_exceeded = 0  # counting the amount of permutations which, if used, would result in the accelerators' memory being exceeded

    n = number_of_accelerators
    divisors = [k for k in range(1, n + 1) if n % k == 0]  # divisors of n

    for a in divisors:  # 1: DP_intra
        remaining1 = n // a
        for b in divisors:  # 2: TP_intra
            if a * b <= GPUs_per_node and remaining1 % b == 0:
                remaining2 = remaining1 // b
                for c in divisors:  # 3: PP_intra
                    if a * b * c == GPUs_per_node and remaining2 % c == 0:
                        remaining3 = remaining2 // c
                        for d in divisors:  # 4: DP_inter
                            if remaining3 % d == 0:
                                remaining4 = remaining3 // d
                                for e in divisors:  # 5: TP_inter
                                    if remaining4 % e == 0:
                                        f = remaining4 // e  # 6: PP_inter
                                        if 1 <= f <= n:
                                            batch_size = a * d * c * f  # 0: batch size
                                            last_efficiency = 0
                                            while batch_size < 2 ** 25:
                                                p.set_multiple(
                                                    ("batch_size", batch_size),
                                                    ("intra_node_data_parallel_degree", a),
                                                    ("intra_node_tensor_parallel_degree", b),
                                                    ("intra_node_pipeline_parallel_degree", c),
                                                    ("inter_node_data_parallel_degree", d),
                                                    ("inter_node_tensor_parallel_degree", e),
                                                    ("inter_node_pipeline_parallel_degree", f),
                                                )
                                                if (p["total_required_memory_per_accelerator"] * 1_000_000_000
                                                        > p["memory_capacity_per_accelerator"]):
                                                    count_memory_exceeded += 1
                                                    break
                                                current_efficiency = perf_model.efficiency_given_ubatch_size()
                                                if current_efficiency < 0.3:
                                                    batch_size *= 2
                                                    last_efficiency = current_efficiency
                                                elif current_efficiency < last_efficiency:
                                                    break
                                                else:
                                                    training_time = perf_model.total_time_to_train()
                                                    pqueue.insert(Permutation(
                                                        training_time,
                                                        (batch_size, a, b, c, d, e, f, current_efficiency)
                                                    ))
                                                    batch_size *= 2
                                                    last_efficiency = current_efficiency

    perf_model.p = old_p
    if count_memory_exceeded > 0:
        print(f"{count_memory_exceeded} permutations invalid because they result in the accelerators' memory being exceeded!")
    return pqueue.values()


def print_best_permutations(required_number_of_accelerators: int, top_n: int, GPUs_per_node: int, dump_config=False, visualize=False):
    """Finds and prints the top_n best permutations of certain parameters that minimize the total time to train
    given the required number of accelerators (R_acc_total).

    The parameters included in the permutations are batch size and the six parallelization degrees.
    This function resets the parameters of performance model after it finishes. It has no side effects.
    :param required_number_of_accelerators: the number of accelerators required (R_acc_total)
    :param top_n: how many permutations to return (e.g. top 3, top 10)
    :param GPUs_per_node: amount of GPUs per node, limiting the intra parallelization degrees
    :param dump_config: whether to also print the values of all the parameters
    :param visualize: whether to show plots
    :return: a list of Permutation objects which contain the batch size, parallelization degrees and time to train
    """

    inputs = Inputs()
    perf_model = PerformanceModel(inputs)
    current = perf_model.total_time_to_train()

    permutations = best_permutations(perf_model, required_number_of_accelerators, top_n, GPUs_per_node)
    if len(permutations) > 0:
        table = [p.to_list() for p in permutations]
        table = [row + [current - row[-1]] for row in table]  # improvement
        train_time_label = "time to train"
        columns = ["B", "DP_intra", "TP_intra", "PP_intra", "DP_inter", "TP_inter", "PP_inter", "efficiency", train_time_label, "improvement"]

        print(f"Transformer: {inputs.transformer} | Accelerator: {inputs.accelerator} | GPUs per node: {GPUs_per_node}")
        print(f"Current total time to train: {current:.2f}")
        print(f"Top {top_n} parallelizations for {required_number_of_accelerators} accelerators:")
        print(pd.DataFrame(table, columns=columns))
    else:
        print("No valid permutations found")
    if dump_config:
        print("\nPARAMETERS IN USE BEFORE OPTIMIZATION\n-----------------------------------")
        print(inputs.parameters.to_string_structured())

    if visualize:
        perms_np = np.array([p.to_list() for p in permutations])
        for batch_size in 2 ** np.arange(int(math.log2(np.min(perms_np[:, 0]))), 21):
            perms_np_bs = perms_np[perms_np[:, 0] == batch_size]

            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
            ax.scatter(perms_np_bs[:, 1] * perms_np_bs[:, 4], perms_np_bs[:, 2] * perms_np_bs[:, 5],
                       perms_np_bs[:, 3] * perms_np_bs[:, 6],
                       c=perms_np_bs[:, 8])
            ax.set_xlabel("Data parallelism")
            ax.set_ylabel("Tensor parallelism")
            ax.set_zlabel("Pipeline parallelism")
            ax.set_title(f"Parallelisms for batch size = {batch_size}")
            fig.colorbar(mappable=ax.collections[0], label="Time to train", orientation="vertical")
            plt.show()


if __name__ == '__main__':
    print_best_permutations(1024, 100, 16, True, True)
