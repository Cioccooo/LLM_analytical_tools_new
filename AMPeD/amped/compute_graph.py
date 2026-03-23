import re
from typing import TypedDict, NotRequired

from amped import Inputs
from amped.common import save_as


class MatrixProperties(TypedDict):
    dim: tuple[int, int]
    dep: list[str]
    t: NotRequired[bool]
    op: NotRequired[str]


MatricesType = dict[str, MatrixProperties]


class Output:
    def __init__(self):
        self.output_text = ""

    def log(self, text, newline=True):
        if newline:
            self.output_text += str(text) + "\n"
        else:
            self.output_text += str(text)


class HeadedAttention:

    def __init__(self, output: Output, D: int, S: int, hidden_dim: int, hid=0):
        """Initializes a MultiHeadedAttention Block.

        :param output: output object
        :param D: dimensionality
        :param S: sequence length
        :param hidden_dim: hidden layer dimension for the attention sublayer
        :param hid: head index
        """

        self.output = output
        self.D = D
        self.S = S
        self.hidden_dim = hidden_dim
        self.hid = hid
        self.batch_size = 1
        self.matrices: MatricesType = dict()

    @staticmethod
    def get_mmm_dim(mat1, mat2):
        return mat1[0], mat2[1]

    def mmm(self, m1: str, m2: str, mat_independent: list[bool, bool] | None = None) -> MatrixProperties:
        if mat_independent is None:
            m1 = self.mat_name(m1)
            m2 = self.mat_name(m2)
        else:
            if mat_independent[0] is False:
                m1 = self.mat_name(m1)
            if mat_independent[1] is False:
                m2 = self.mat_name(m2)

        m1_dim = self.matrices[m1]['dim']
        m2_dim = self.matrices[m2]['dim']

        if not re.match("^H[1-9]+", m2):  # don't log attention heads that aren't the first (H0)
            self.output.log(f"{m1} {m2} {str(m1_dim)} {str(m2_dim)}")
            self.output.log('-------')

        if m1_dim[1] == m2_dim[0]:
            return {'dim': (m1_dim[0], m2_dim[1]), 'dep': [m1, m2], 'op': 'mmm'}
        elif m1_dim[1] == m2_dim[1]:
            return {'dim': (m1_dim[0], m2_dim[0]), 'dep': [m1, m2], 't': True, 'op': 'mmm'}
        else:
            assert False, f"Invalid mat dimensions {m1}[{m1_dim}] x {m2}[{m2_dim}]"

    def softmax(self, m1: str) -> MatrixProperties:
        m1 = self.mat_name(m1)
        m1_dim = self.matrices[m1]['dim']
        return {'dim': m1_dim, 'dep': [m1], 'op': 'softmax'}

    def mat_name(self, mat: str) -> str:
        return f'H{self.hid}_{mat}'

    def KQV(self):
        self.matrices['X'] = {'dim': (self.S, self.D), 'dep': []}
        for i, mat in enumerate(['K', 'Q', 'V']):
            self.matrices[self.mat_name(f'W_{mat}')] = {'dim': (self.D, self.hidden_dim), 'dep': []}
            self.matrices[self.mat_name(mat)] = self.mmm('X', f'W_{mat}', [True, False])

    def selfAttention(self):
        self.matrices[self.mat_name('temp0')] = self.mmm('Q', 'K')
        self.matrices[self.mat_name('temp1')] = self.softmax('temp0')
        self.matrices[self.mat_name('Z')] = self.mmm('temp1', 'V')


class MultiHeadedAttention:

    def __init__(self, output: Output, D: int, S: int, hidden_dim: int, numHeads: int, linear_hidden0: int, linear_hidden1: int):
        """Creates a MultiHeadedAttention object.

        :param output: output object
        :param D: dimensionality
        :param S: sequence length
        :param hidden_dim: hidden layer dimension for the attention sublayer
        :param numHeads: number of attention heads
        :param linear_hidden0: hidden layer dimension for the 1st MLP sublayer
        :param linear_hidden1: hidden layer dimension for the 2nd MLP sublayer
        """

        self.output = output
        self.heads = []
        self.D = D
        self.S = S
        self.hidden_dim = hidden_dim
        self.linear_hidden0 = linear_hidden0
        self.linear_hidden1 = linear_hidden1
        self.numHeads = numHeads
        assert (self.D == self.hidden_dim * self.numHeads)
        self.matrices: MatricesType = dict()
        for n in range(numHeads):
            head = HeadedAttention(self.output, D, S, hidden_dim, n)
            head.KQV()
            head.selfAttention()
            self.heads.append(head)
            self.matrices = self.matrices | head.matrices  # merges self.matrices and head.matrices into self.matrices

    def concatenate(self, matrices: list[MatrixProperties]):
        self.output.log(f"Concatenating {len(matrices)} matrices:")
        dim1 = matrices[0]['dim'][0]
        dim2 = 0
        for mat in matrices:
            dim2 += mat['dim'][1]

        self.output.log(matrices[0])
        self.output.log("⋮")
        self.output.log(matrices[-1])
        self.output.log("")

        return {'dim': (dim1, dim2), 'op': 'Concatenate'}

    def relu(self, m: str) -> MatrixProperties:
        """ m : name of matrix"""

        m_dim = self.matrices[m]['dim']
        return {'dim': m_dim, 'op': 'relu', 'dep': [m]}

    def outputZ(self):
        self.matrices['W0'] = {'dim': (self.D, self.D), 'dep': []}
        z_matrices = [h.matrices[h.mat_name('Z')] for h in self.heads]
        self.matrices['Z'] = self.concatenate(z_matrices) | {'dep': [h.mat_name('Z') for h in self.heads]}

        # abusing the mmm defined in a head
        self.heads[0].matrices['Z'] = self.matrices['Z']
        self.heads[0].matrices['W0'] = self.matrices['W0']
        self.matrices['output'] = self.heads[0].mmm('Z', 'W0', [True, True])

    def linear(self):
        self.matrices['linear0_W'] = {'dim': (self.D, self.linear_hidden0), 'dep': []}
        self.matrices['linear1_W'] = {'dim': (self.D, self.linear_hidden1), 'dep': []}

        # abusing the mmm defined in a head
        self.heads[0].matrices['output'] = self.matrices['output']
        self.heads[0].matrices['linear0_W'] = self.matrices['linear0_W']
        self.matrices['linear0_out'] = self.heads[0].mmm('output', 'linear0_W', [True, True])
        self.matrices['relu_out'] = self.relu('linear0_out')

        # abusing the mmm defined in a head
        self.heads[0].matrices['relu_out'] = self.matrices['relu_out']
        self.heads[0].matrices['linear1_W'] = self.matrices['linear1_W']
        self.matrices['linear1_out'] = self.heads[0].mmm('relu_out', 'linear1_W', [True, True])

    def __str__(self):
        s = ''
        skipped_amount = 0
        for mat, params in self.matrices.items():
            if re.match("^H[1-9]+", mat):
                skipped_amount += 1
            else:
                if skipped_amount > 0:
                    s += f"... (skipped {skipped_amount} lines for other attention heads) ...\n"
                    skipped_amount = 0
                s += f'{mat}: {params}\n'
        return s

    def get_visual_graph(self) -> str:
        visual_graph = 'digraph ComputeGraph {'
        for mat, params in self.matrices.items():
            visual_graph += f'{mat} ['
            dim = params['dim']
            label = f'label="{mat}{dim[0]}x{dim[1]}'
            node_params = ''
            if 'op' in params.keys():
                op = params["op"].lower()
                label += f' {op}'
                if op == 'mmm':
                    node_params += 'color = red, shape=box,'
                elif op == 'softmax':
                    node_params += 'color = blue, style=bold,'
            if len(params['dep']) == 0:
                # this is an input or a weight
                node_params += 'fillcolor=grey, style=filled,'

            visual_graph = visual_graph + f'{node_params} {label}"];\n'

            for dep in params['dep']:
                visual_graph += f'{dep}->{mat};\n'
        visual_graph += '}'
        return visual_graph


def save_GEMM_breakdown(inputs: Inputs, visual_graph=False):
    """Saves the GEMM breakdown of given configuration.

    :param inputs: the Inputs object
    :param visual_graph: whether to save the visual graph in text format (in visual_graph.txt)
    """

    output = Output()
    output.log(f"Transformer: {inputs.transformer} | Accelerator: {inputs.accelerator}\n")

    parameters = inputs.parameters
    output.log(f"There are {parameters['attention_heads']} attention heads. Only showing dimensions for first head:")

    mha = MultiHeadedAttention(
        output,
        parameters["dimensionality"],
        parameters["context"],
        parameters["hidden_layer_dimension_for_attention_sublayers"],
        parameters["attention_heads"],
        parameters["hidden_layer_dimension_MLP_1"],
        parameters["hidden_layer_dimension_MLP_2"]
    )

    mha.outputZ()
    mha.linear()
    output.log(str(mha))
    save_as("gemm_breakdown.txt", output.output_text, encoding="utf8")

    if visual_graph:
        save_as("compute_graph.txt", mha.get_visual_graph())
