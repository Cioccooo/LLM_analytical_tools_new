PROMPT_LEN = 2048
GENERATION_LEN = 0
DEBUG_PRINT = True
NR_BATCHS_TO_PROCESS = 12


DEEPFLOW_CONFIG_PATH = (
    "/imec/scratch/dtpatha/patel23/amped_deepflow/amped_deepflow/deepflow_configs"
)
RESULT_DIR = "DP_2_1_TP_2_1_PP_1_1"
OUTPUT_PATH = f"/imec/scratch/dtpatha/patel23/amped_deepflow/amped_deepflow/output_files/{RESULT_DIR}"


class mat_dims_ampedToDF:
    def __init__(self, amped, training=True) -> None:
        self.dims = {}
        self.debug = DEBUG_PRINT
        self.training = training
        if self.debug:
            print("Starting mat dims amped to DF script...")
        self.amped = amped
        self.main(self.amped.inputs)
        self.SUB_VOCAB = 1024

    def mmm_breakup(self, B, D, S, h, nheads, h_MLP1, h_MLP2, N_DP, N_PP):
        mmm = {}
        dims = {}
        # deepflow_outputs = {}
        if not self.training:
            numlevels = 6 * (GENERATION_LEN + 1)
        else:
            numlevels = 6

        levels = ["X.W=KQV", "Q.K=R", "R.V=Z", "Z.W=Y", "Y.WL1=O1", "O1.WL2=O2"]
        # print("matrix dimensions accounting for all heads & batched dimension")
        if not self.training:
            S = PROMPT_LEN
        else:
            # Do nothing since S is already context
            pass

        # Summarization/Training
        dims[0] = [
            int(3 * B * S / N_DP / N_PP),
            D,
            h * nheads,
            "CR",
            levels[0],
        ]  # factor 3 due to K+Q+V  Columnwise Q = [Q1, Q2] etc
        dims[1] = [
            int(B * S / N_DP / N_PP),
            h * nheads,
            S,
            "CR",
            levels[1],
        ]  # This seem off !!!
        dims[2] = [int(B * S / N_DP / N_PP), S, h * nheads, "CR", levels[2]]
        dims[3] = [int(B * S / N_DP / N_PP), D, D, "CR", levels[3]]
        dims[4] = [
            int(B * S / N_DP / N_PP),
            D,
            h_MLP1,
            "RC",
            levels[4],
        ]  # Row wise split, WL1 = [WL1 ; WL2]
        dims[5] = [int(B * S / N_DP / N_PP), h_MLP1, h_MLP2, "RC", levels[5]]

        if not self.training:
            # Generation
            S = 1
            for i in range(1, GENERATION_LEN):
                dims[0 + (6 * i)] = [
                    int(3 * B * S / N_DP / N_PP),
                    D,
                    h * nheads,
                    "CR",
                    levels[0],
                ]  # factor 3 due to K+Q+V
                dims[1 + (6 * i)] = [
                    S,
                    int(B * S * (i + PROMPT_LEN) / N_DP / N_PP),
                    h * nheads,
                    "CR",
                    levels[1],
                ]
                dims[2 + (6 * i)] = [
                    S,
                    h * nheads,
                    int(B * S * (i + PROMPT_LEN) / N_DP / N_PP),
                    "CR",
                    levels[2],
                ]
                dims[3 + (6 * i)] = [int(B * S / N_DP / N_PP), D, D, "CR", levels[3]]
                dims[4 + (6 * i)] = [
                    int(B * S / N_DP / N_PP),
                    D,
                    h_MLP1,
                    "RC",
                    levels[4],
                ]
                dims[5 + (6 * i)] = [
                    int(B * S / N_DP / N_PP),
                    h_MLP1,
                    h_MLP2,
                    "RC",
                    levels[5],
                ]

        if self.debug:
            print("levels:", levels)
            print("writting the matrix dimensions ...")

        file = open(f"{OUTPUT_PATH}/{self.amped.timeStamp}mat_dims_amped.txt", "w")
        # file.write('#'+str(levels)+'\n')
        for i in range(len(dims)):
            mmm[i] = []
            if self.debug:
                print(f"Gathered {dims[i]}")
            mmm[i].append(dims[i])
            # deepflow_outputs[i] = []
            # print(mmm[i])
            tmp = str(mmm[i]).replace("[", "").replace("]", "").replace(",", " ")
            # print(tmp)
            file.write(tmp + "\n")

        self.dims = dims

    def main(self, inputs):
        print("**** Creating GEMMs from AMPeD ****")

        B = int(inputs.parameters["batch_size"])
        D = int(inputs.parameters["dimensionality"])
        S = int(inputs.parameters["context"])
        sum_len = int(inputs.parameters["summarization_len"])
        h = int(inputs.parameters["hidden_layer_dimension_for_attention_sublayers"])
        nheads = int(inputs.parameters["attention_heads"])
        h_MLP1 = int(inputs.parameters["hidden_layer_dimension_MLP_1"])
        h_MLP2 = int(inputs.parameters["hidden_layer_dimension_MLP_2"])
        N_DP = int(inputs.parameters["data_parallel_degree"])
        N_PP = int(inputs.parameters["pipeline_parallel_degree"])
        return self.mmm_breakup(B, D, S, h, nheads, h_MLP1, h_MLP2, N_DP, N_PP)
