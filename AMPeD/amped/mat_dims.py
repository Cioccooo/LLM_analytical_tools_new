from amped import Inputs
from amped.common import save_as


def mmm_breakup(B, D, S, h, nheads, h_MLP1, h_MLP2):
    mmm = {}
    dims = {}
    numlevels = 6
    levels = ["X.W=KQV", "Q.K=R", "R.V=Z", "Z.W=O", "O.WL1=O1", "O1.WL2=O2"]
    print("matrix dimensions accounting for all heads & batched dimension")
    dims[str(levels[0])] = [B * S, D, h * nheads]
    dims[str(levels[1])] = [B * S, h, S * nheads]
    dims[str(levels[2])] = [B * S, S, h * nheads]
    dims[str(levels[3])] = [B * S, D, D]
    dims[str(levels[4])] = [B * S, D, h_MLP1]
    dims[str(levels[5])] = [B * S, h_MLP1, h_MLP2]

    print("levels:", levels)
    print("writing the matrix dimensions ...")
    out = ""
    for i in range(numlevels):
        mmm[str(levels[i])] = []
        mmm[str(levels[i])].append(dims[str(levels[i])])
        tmp = str(mmm[str(levels[i])]).replace("[", "").replace("]", "").replace(",", " ")
        print(tmp)
        out += tmp + '\n'
    save_as("mat_dims.txt", out)


def main():
    inputs = Inputs()
    parameters = inputs.parameters

    B = parameters["batch_size"]
    D = parameters["dimensionality"]
    S = parameters["context"]
    h = parameters["hidden_layer_dimension_for_attention_sublayers"]
    nheads = parameters["attention_heads"]
    h_MLP1 = parameters["hidden_layer_dimension_MLP_1"]
    h_MLP2 = parameters["hidden_layer_dimension_MLP_1"]

    print(B, D, S, h, nheads, h_MLP1, h_MLP2)
    assert (D == nheads * h)  # "dimensionality is not equal to nheads x hidden dim"

    mmm_breakup(B, D, S, h, nheads, h_MLP1, h_MLP2)


if __name__ == '__main__':
    main()
