import math
from math import ceil

from amped.common import value, USER, CALC
from amped.inputs import Inputs


class PerformanceModel:
    """The performance model can be used to calculate values relating to the performance/speed of the training.

    If you want to override a parameter with a custom value, surround it with the 'value' function.
    E.g. if you want to override `self.p["x"]`, replace it with `value(USER, self.p["x"], <your value>)`.
    To switch back to using the calculated value (in this case `self.p["x"]`), replace `USER` with `CALC`."""

    # ====================== NEW: helpers ======================
    def _param(self, k, default=None):
        """安全取参：缺键或值为 None 都返回默认值"""
        try:
            v = self.p[k]
        except Exception:
            return default
        return default if v is None else v

    def _bw_elec(self):
        """电/固定光分支：有效带宽 = 计算带宽 / oversub 折减"""
        bw = float(self.p["inter_node_bandwidth"])
        over = float(self._param("electrical_oversub_factor", 2.0))
        return bw / max(1.0, over)

    def _bw_ocs(self):
        """OCS 分支：直达无拥塞 + (并行匹配 K × WDM 波长数 W)"""
        bw = float(self.p["inter_node_bandwidth"])
        K  = int(self._param("ocs_parallel_circuits_per_node", 1))
        W  = int(self._param("ocs_wdm_lanes", 1))
        return bw * max(1, K) * max(1, W)

    def _alpha_ring(self, steps: float):
        """ring 的 α：步数 × 电/固定光 α"""
        return steps * float(self.p["inter_node_latency"])

    def _alpha_ocs(self, steps: float):
        """OCS 的 α：步数 × (OCS 一跳 α + 重构摊销)"""
        t_rc = float(self._param("ocs_reconf_per_round", 0.0))
        slot = int(self._param("ocs_slot_microbatches", 1))
        base = float(self._param("inter_node_latency_OCS", self.p["inter_node_latency"]))
        return steps * (base + t_rc / max(1, slot))
    # ====================== END helpers ======================

    def __init__(self, inputs: Inputs):
        self.p = inputs.parameters

        self.W_FU_MAC = value(USER, 32)  # MAC bit width # 8 --> 32
        self.W_FU_NONLIN = value(USER, 32)  # non-linear function unit width # 8 --> 32
        self.M_f_DP = value(USER, 0.25)  # overhead communication time for zero DP parallelism for weights

    def total_time_to_train(self):
        """MAIN OUTPUT (s)"""

        return max(self.time_spent_in_multi_GPU(), value(USER, 0)) + value(USER, 0)

    def time_spent_in_multi_GPU(self):
        """C_multi_accel (s)"""

        return (
            self.p["number_of_batches"] * self.p["layers"]
            * ((self.compute_time_forward_pass() + self.compute_time_backward_pass() + self.weight_update_time())
               / (self.p["data_parallel_degree"] * self.p["tensor_parallel_degree"] * self.p["pipeline_parallel_degree"])
               + self.communication_time_forward_pass() + self.communication_time_backwards_DP_all_reduce()
               + self.communication_time_backward_pass() + self.waiting_time_due_to_pipeline_bubbles())
        )

    def compute_time_forward_pass(self):
        """U_f (s)"""

        return (
                value(CALC, 0.000000000000001, self.reciprocal_of_OPS())
                * (value(CALC, 528000000000000, self.p["total_attention_sublayer_MAC_operations"])
                   + value(CALC, 880000000000000, self.p["total_MLP_sublayer_MAC_operations"])
                   + self.p["gating_MAC_operations"] / 2 + self.p["decoder_NMACs"])
                * ceil(max(self.p["weight_precision"], self.p["weight_precision"]) / self.W_FU_MAC)
                + self.C_NONLIN() * (self.p["non_linear_operations_for_attention_sublayer"]
                                     + self.p["non_linear_operations_for_MLP_sublayer"])
                * ceil(self.p["activation_precision"] / self.W_FU_NONLIN)
        )

    def reciprocal_of_OPS(self):
        """C_MAC (s/OP)"""

        #efficiency = value(CALC, 0.1, self.efficiency_given_ubatch_size())  # aka occupancy of GPUs
        efficiency = value(USER, 0.51)
        return 1 / (
                self.p["frequency"] * self.p["number_of_cores"] * self.p["functional_units_per_core"]
                * efficiency * self.p["functional_unit_hardware_8bit_MAC_per_cycle"]
        )

    def efficiency_given_ubatch_size(self):
        """eff(ub)"""

        ubatch_size = value(CALC, 2048, self.p["minibatch_size"] if self.p["pipeline_parallel_degree"] == 1 else self.p["microbatch_size"])
        efficiency_fitted_formula = 0.980445 / (1 + (34.445 / ubatch_size))
        if efficiency_fitted_formula > 0.25:
            if ubatch_size < 2048:
                return efficiency_fitted_formula
            else:
                return 0.91
        else:
            return 0.25

    def C_NONLIN(self):
        """(s/nonlin)"""

        return (
            1 / (self.p["frequency"] * self.p["non_linear_functional_units_per_core"]
                 * self.p["non_linear_functional_unit_hardware_8bit_NLIN_per_cycle"])
        )

    def compute_time_backward_pass(self):
        """U_b (s)"""

        return (
            self.reciprocal_of_OPS()
            * (self.p["total_attention_sublayer_MAC_operations"] + self.p["total_MLP_sublayer_MAC_operations"]
               + self.p["gating_MAC_operations"] / 2)
            * ceil(max(self.p["weight_precision"], self.p["gradient_precision"]) / self.W_FU_MAC)
            + self.C_NONLIN()
            * (self.p["non_linear_operations_for_attention_sublayer"] + self.p["non_linear_operations_for_MLP_sublayer"])
            * ceil(self.p["weight_precision"] / self.W_FU_NONLIN)
        )

    def weight_update_time(self):
        """U_w (s)"""

        return (
            self.reciprocal_of_OPS() * (self.p["total_attention_sublayer_MAC_operations"]
                                        + self.p["total_MLP_sublayer_MAC_operations"] + self.p["gating_MAC_operations"])
        )

    def communication_time_forward_pass(self):
        """M_f (s)"""

        return (
            (1 + self.M_f_DP)
            * (self.forward_tensor_model_intra() + self.forward_tensor_parallel_inter() + 2 * self.MoE_overhead_per_layer_fw_pass()
               + max(self.forward_pipeline_parallel_intra(), self.forward_pipeline_parallel_inter()))
        )

    def forward_tensor_model_intra(self):
        """M_f_TP_intra (s)"""

        n_topo_intra = 2 * (self.p["intra_node_tensor_parallel_degree"] - 1) / self.p["intra_node_tensor_parallel_degree"]

        n_act_intra = (
            2 * self.p["activations_volume_per_layer_batch"] / self.p["number_of_nodes_required"]
            if self.p["intra_node_tensor_parallel_degree"] > 1 else 0
        )

        return (
                self.p["inter_accelerator_latency"] * n_topo_intra * self.p["intra_node_tensor_parallel_degree"]
                + n_act_intra * self.p["activation_precision"]
                * n_topo_intra / self.p["inter_accelerator_bandwidth"]
        )

    # ====================== 新增函数NEW ======================
    def forward_tensor_parallel_inter(self):
        p = int(self.p["inter_node_tensor_parallel_degree"])
        if p <= 1:
            return 0.0

        n_topo = 2.0 * (p - 1) / p
        n_act  = 2.0 * float(self.p["activations_volume_per_layer_batch"])
        algo   = int(self._param("tp_inter_algo", 0))  # 0=ring, 1=rabenseifner(+OCS)

        if algo == 1:  # OCS / Rabenseifner
            beta  = (n_act * float(self.p["activation_precision"]) * n_topo) / self._bw_ocs()   # 不再 /2
            alpha = self._alpha_ocs(steps=2.0 * math.ceil(math.log2(p)))
        else:          # 电/固定光（ring）
            beta  = (n_act * float(self.p["activation_precision"]) * n_topo) / self._bw_elec()
            alpha = self._alpha_ring(steps=2.0 * (p - 1))

        return alpha + beta
    # ====================== 新增函数end ======================

    # def forward_tensor_parallel_inter(self):
    #     """M_f_TP_inter (s)"""

    #     n_topo = 2 * (self.p["inter_node_tensor_parallel_degree"] - 1) / self.p["inter_node_tensor_parallel_degree"]

    #     n_act_inter = (
    #         2 * self.p["activations_volume_per_layer_batch"] / self.p["accelerators_per_node_required"]
    #         if self.p["inter_node_tensor_parallel_degree"] > 1 else 0
    #     )

    #     bw_inter = self.p["inter_node_bandwidth"] / self.p["accelerators_per_node_required"]

    #     return (
    #         self.p["inter_node_latency"] * n_topo * self.p["inter_node_tensor_parallel_degree"] + n_act_inter
    #         * self.p["activation_precision"] * n_topo / bw_inter
    #     )

    def MoE_overhead_per_layer_fw_pass(self):
        """M_f_MoE (s)"""

        e = min(self.p["number_of_experts"], self.p["number_of_accelerators_required"])

        n_topo = (e - self.p["accelerators_per_node_required"]) / e

        n_act_intra = self.p["activations_volume_per_layer_batch"] * self.p["accelerators_per_node_required"] / e

        n_act_inter = self.p["activations_volume_per_layer_batch"] * (e - self.p["accelerators_per_node_required"]) / e

        return (
            self.p["expert_flag"]
            * (self.p["inter_node_latency"] * n_topo * e / self.p["accelerators_per_node_required"]
               + self.p["activation_precision"] * n_topo * (n_act_intra / self.p["inter_accelerator_bandwidth"]
                                                            + n_act_inter / (self.p["inter_node_bandwidth"] / 2)))
        )

    def forward_pipeline_parallel_intra(self):
        """M_f_PP_intra (s)"""

        if self.p["intra_node_pipeline_parallel_degree"] == 1:
            return 0
        else:
            return (
                    (self.p["inter_accelerator_latency"]
                     + self.p["activations_volume_per_layer_batch"]
                     * self.p["activation_precision"] / self.p["inter_accelerator_bandwidth"])
                    / self.p["layers"]
            )
        
    # ====================== 新增函数NEW ======================

    def forward_pipeline_parallel_inter(self):
    
        # 没有跨节点 PP 时，直接为 0（与老函数一致）
        if int(self.p["inter_node_pipeline_parallel_degree"]) == 1:
            return 0.0
        
        n_bits = float(self.p["activations_volume_per_layer_batch"]) * float(self.p["activation_precision"])
        use_ocs = int(self._param("pp_inter_use_ocs", 0))
        if use_ocs:
            beta  = n_bits / self._bw_ocs()
            alpha = self._alpha_ocs(steps=1.0)
        else:
            beta  = n_bits / self._bw_elec()
            alpha = self._alpha_ring(steps=1.0)
        return (alpha + beta) / self.p["layers"]
    
    # ====================== 新增函数end ======================

    # def forward_pipeline_parallel_inter(self):
    #     """M_f_PP_inter (s)"""

    #     if self.p["inter_node_pipeline_parallel_degree"] == 1:
    #         return 0
    #     else:
    #         bw_inter = self.p["inter_node_bandwidth"] / self.p["accelerators_per_node_required"]

    #         return (
    #                 (self.p["inter_node_latency"]
    #                  + self.p["activations_volume_per_layer_batch"]
    #                  * self.p["activation_precision"] / bw_inter)
    #                 / self.p["layers"]
    #         )

    def communication_time_backwards_DP_all_reduce(self):
        """M_b_DP (s)"""

        r_non_overlapping = value(USER, 1)

        return (
            r_non_overlapping * (self.communication_time_backwards_DP_all_reduce_intra()
                                 + self.communication_time_backwards_DP_all_reduce_inter())
        )

    def communication_time_backwards_DP_all_reduce_intra(self):
        """M_b_DP_intra (s)"""

        n_topo_intra = 2 * (self.p["intra_node_data_parallel_degree"] - 1) / self.p["intra_node_data_parallel_degree"]

        # n_gradients_intra = (
        #     self.p["number_of_parameters_per_layer"] / self.p["number_of_nodes_required"]
        #     if self.p["intra_node_data_parallel_degree"] > 1 else 0
        # )
        tp_total = int(self.p["intra_node_tensor_parallel_degree"]) * int(self.p["inter_node_tensor_parallel_degree"])
        tp_total = max(1, tp_total)
        n_gradients_intra = (
            float(self.p["number_of_parameters_per_layer"]) / float(tp_total)
            if int(self.p["intra_node_data_parallel_degree"]) > 1 else 0.0
        )

        return (
            self.p["inter_accelerator_latency"] * n_topo_intra * self.p["intra_node_data_parallel_degree"]
            + n_gradients_intra * self.p["gradient_precision"] * n_topo_intra / self.p["inter_accelerator_bandwidth"]
        )

    # ====================== 新增函数NEW ======================
    def communication_time_backwards_DP_all_reduce_inter(self):
        P = int(self.p["inter_node_data_parallel_degree"])
        if P <= 1:
            return 0.0

        # === 新增：一次性自检，把 tβ/tα/t 总分别算出并打印（ELEC vs OCS）===
        do_check = False
        if not getattr(self, "_did_check_dp_inter", False):
            self._did_check_dp_inter = True
            do_check = True

        if do_check:
            print("[DBG][DP-INTER]",
                "P=", int(self.p["inter_node_data_parallel_degree"]),
                " n_params/layer=", float(self.p["number_of_parameters_per_layer"]),
                " accel_per_node=", int(self.p["accelerators_per_node_required"]),
                " grad_precision(bit)=", float(self.p["gradient_precision"]),
                " inter_node_bw(bit/s)=", float(self.p["inter_node_bandwidth"]),
                " elec_over=", self._param("electrical_oversub_factor", 2.0),
                " dp_inter_algo=", int(self._param("dp_inter_algo", 0)))
            print("[DBG] dp_k_nomial =", self._param("dp_k_nomial", None))  # ← 加这一行
        # === 自检打印到此结束 ===

        n_topo = 2.0 * (P - 1) / P
        # vol = (self.p["number_of_parameters_per_layer"] / self.p["accelerators_per_node_required"])
        tp_total = int(self.p["intra_node_tensor_parallel_degree"]) * int(self.p["inter_node_tensor_parallel_degree"])
        tp_total = max(1, tp_total)
        vol = float(self.p["number_of_parameters_per_layer"]) / float(tp_total)
        algo   = int(self._param("dp_inter_algo", 0))  # 0=ring, 1=rabenseifner(+OCS)

        # 计算 tβ
        payload_bits = float(vol) * float(self.p["gradient_precision"]) * float(n_topo)
        bw_elec_eff  = float(self._bw_elec())
        bw_ocs_eff   = float(self._bw_ocs())
        t_beta_elec  = payload_bits / bw_elec_eff if bw_elec_eff > 0 else float("inf")
        t_beta_ocs   = payload_bits / bw_ocs_eff  if bw_ocs_eff  > 0 else float("inf")

        # α 用整数步数
        steps_ring = int(2 * (P - 1))
        # ========== NEW V2 =========
        k = int(self._param("dp_k_nomial", 2))
        k = max(2, k)
        steps_rab = int(2 * math.ceil(math.log(P) / math.log(k))) # 2*ceil(log_k(P))
        # ======== NEW V2 END =======
        # steps_rab  = int(2 * math.ceil(math.log2(P)))
        t_alpha_elec = float(self._alpha_ring(steps=steps_ring))
        t_alpha_ocs  = float(self._alpha_ocs(steps=steps_rab))

        # 首次调用才自检打印
        if do_check:
            print(f"[CHECK][DP-INTER] payload_bits={payload_bits:.3e} bits, n_topo={n_topo:.4f}")
            print(f"[CHECK][DP-INTER] ELEC: bw_eff={bw_elec_eff:.3e} bps | "
                f"tβ={t_beta_elec:.6f}s tα={t_alpha_elec:.6f}s t={t_alpha_elec + t_beta_elec:.6f}s")
            print(f"[CHECK][DP-INTER] OCS : bw_eff={bw_ocs_eff:.3e} bps | "
                f"tβ={t_beta_ocs:.6f}s tα={t_alpha_ocs:.6f}s t={t_alpha_ocs + t_beta_ocs:.6f}s")

        # 返回值（保持你的原逻辑）
        if algo == 1:  # OCS / Rabenseifner
            beta  = (vol * float(self.p["gradient_precision"]) * n_topo) / self._bw_ocs()
            alpha = self._alpha_ocs(steps=steps_rab)
        else:          # 电/固定光（ring）
            beta  = (vol * float(self.p["gradient_precision"]) * n_topo) / self._bw_elec()
            alpha = self._alpha_ring(steps=steps_ring)

        return alpha + beta
    # ==================== 新增函数结束 ====================

    # def communication_time_backwards_DP_all_reduce_inter(self):  # 跨节点（inter-node）DP 反向 all-reduce 的通信时间（单位：秒）
    #     """M_b_DP_inter (s)"""
        
    #     n_topo_inter = 2 * (self.p["inter_node_data_parallel_degree"] - 1) / self.p["inter_node_data_parallel_degree"] 
    #     # n_topo_inter：拓扑相关的“步数系数/负载系数”。
    #     # 对 ring all-reduce 而言：2*(P-1)/P，其中 P = inter_node_data_parallel_degree（跨节点的 DP 组大小）。
    #     # 解释：ring 的 reduce-scatter 和 all-gather 各有 (P-1) 步，总共 2*(P-1) 步；
    #     #      但每步每 GPU 只传自己消息的 1/P，所以写成 2*(P-1)/P 这个“按 P 归一化”的系数，后面再配合别的项还原总步数。

    #     n_gradients_inter = (
    #         self.p["number_of_parameters_per_layer"] / self.p["accelerators_per_node_required"]
    #         if self.p["inter_node_data_parallel_degree"] > 1 else 0
    #     )
    #     # n_gradients_inter：每张 GPU 需要参与“跨节点规约”的梯度元素数（不含 bit，仅元素个数）。
    #     # 取法：每层参数总元素数 / 节点内参与训练的 GPU 数（accelerators_per_node_required）。
    #     # 含义：DP 下每张 GPU 只持有本节点内的一份 shard（比如 8 卡就分成 1/8），所以每 GPU 要规约的梯度元素量也按节点内卡数切分。
    #     # 若 P=1（无跨节点 DP），直接返回 0。

    #     return (
    #         self.p["inter_node_latency"] * n_topo_inter * self.p["inter_node_data_parallel_degree"]
    #         + n_gradients_inter * self.p["gradient_precision"] * n_topo_inter / (self.p["inter_node_bandwidth"] / 2)
    #     )
    #     # 这里套用了经典 α–β 模型，结果 = α项 + β项：
    #     # α项：self.p["inter_node_latency"] * n_topo_inter * P
    #     #   - inter_node_latency：一次“跨节点消息”的固定启动时延 α（秒），与包小/往返/协议栈/队头阻塞相关。
    #     #   - n_topo_inter * P = 2*(P-1)/P * P = 2*(P-1) —— 恢复出 ring 的总步数（RS + AG 共 2*(P-1) 步）。
    #     #   ⇒ α项等价于 “步数 × 每步固定时延”。
    #     #
    #     # β项： (n_gradients_inter * gradient_precision * n_topo_inter) / (inter_node_bandwidth / 2)
    #     #   - n_gradients_inter * gradient_precision：把“元素数”转换成“比特数”（gradient_precision 是 bit/元素，例如 16）。
    #     #   - 乘 n_topo_inter = 2*(P-1)/P：表示 RS+AG 期间每 GPU 需要搬运的总“分片量”（按 1/P 分片后，累计 2*(P-1) 步）。
    #     #   - 除以 (inter_node_bandwidth / 2)：把有效带宽按“/2”折减，等效把 ring 的“双向/两阶段并行”折进带宽里
    #     #     （另一种写法是：不除以 2，但把 payload 或轮数的系数放到时间上；两种近似写法本质等价）。
    #     #   ⇒ β项等价于 “总搬运比特 / 有效带宽”，得到纯传输时间。

    def communication_time_backward_pass(self):
        """M_b (s)"""

        return (
            (1 + self.M_f_DP)
            * ((self.backward_tensor_model_intra() + self.backward_tensor_parallel_inter()
                + 2 * self.MoE_overhead_per_layer_bw_pass())
                + max(self.backward_pipeline_parallel_intra(), self.backward_pipeline_parallel_inter()))
        )

    def backward_tensor_model_intra(self):
        """M_b_TP_intra (s)"""

        n_topo_intra = 2 * (self.p["intra_node_tensor_parallel_degree"] - 1) / self.p["intra_node_tensor_parallel_degree"]

        n_err_intra = (
            2 * self.p["error_volume_per_layer_batch"] / self.p["number_of_nodes_required"]
            if self.p["intra_node_tensor_parallel_degree"] > 1 else 0
        )

        return (
            self.p["inter_accelerator_latency"] * n_topo_intra * self.p["intra_node_tensor_parallel_degree"]
            + n_err_intra * self.p["gradient_precision"] * n_topo_intra / self.p["inter_accelerator_bandwidth"]
        )

    # ====================== 新增函数NEW ======================
    def backward_tensor_parallel_inter(self):
        p = int(self.p["inter_node_tensor_parallel_degree"])
        if p <= 1:
            return 0.0

        n_topo = 2.0 * (p - 1) / p
        n_err  = 2.0 * float(self.p["error_volume_per_layer_batch"])
        algo   = int(self._param("tp_inter_algo", 0))  # 0=ring, 1=rabenseifner(+OCS)

        if algo == 1:  # OCS / Rabenseifner
            beta  = (n_err * float(self.p["gradient_precision"]) * n_topo) / self._bw_ocs()
            alpha = self._alpha_ocs(steps=2.0 * math.ceil(math.log2(p)))
        else:          # 电/固定光（ring）
            beta  = (n_err * float(self.p["gradient_precision"]) * n_topo) / self._bw_elec()
            alpha = self._alpha_ring(steps=2.0 * (p - 1))

        return alpha + beta
    # ====================== 新增函数end ======================

    # def backward_tensor_parallel_inter(self):
    #     """M_b_TP_inter (s)"""

    #     n_topo_inter = 2 * (self.p["inter_node_tensor_parallel_degree"] - 1) / self.p["inter_node_tensor_parallel_degree"]

    #     n_err_inter = (
    #         2 * self.p["error_volume_per_layer_batch"] / self.p["accelerators_per_node_required"]
    #         if self.p["inter_node_tensor_parallel_degree"] > 1 else 0
    #     )

    #     bw_inter = self.p["inter_node_bandwidth"] / self.p["accelerators_per_node_required"]

    #     return (
    #         self.p["inter_node_latency"] * n_topo_inter * self.p["inter_node_tensor_parallel_degree"] + n_err_inter
    #         * self.p["gradient_precision"] * n_topo_inter / bw_inter
    #     )

    def MoE_overhead_per_layer_bw_pass(self):
        """M_b_MoE (s)"""

        e = min(self.p["number_of_experts"], self.p["number_of_accelerators_required"])

        n_topo = (e - self.p["accelerators_per_node_required"]) / e

        n_act_intra = self.p["activations_volume_per_layer_batch"] * self.p["accelerators_per_node_required"] / e

        n_act_inter = self.p["activations_volume_per_layer_batch"] * (e - self.p["accelerators_per_node_required"]) / e

        return (
            self.p["expert_flag"]
            * (self.p["inter_node_latency"] * n_topo * e / self.p["accelerators_per_node_required"]
               + self.p["gradient_precision"] * n_topo * (n_act_intra / self.p["inter_accelerator_bandwidth"]
                                                          + n_act_inter / (self.p["inter_node_bandwidth"] / 2)))
        )

    def backward_pipeline_parallel_intra(self):
        """M_b_PP_intra (s)"""

        if self.p["intra_node_pipeline_parallel_degree"] == 1:
            return 0
        else:
            return (
                (self.p["inter_accelerator_latency"]
                 + self.p["error_volume_per_layer_batch"]
                 * self.p["gradient_precision"] / self.p["inter_accelerator_bandwidth"])
                / self.p["layers"]
            )
        
    # ====================== 新增函数NEW ======================
    def backward_pipeline_parallel_inter(self):
        if int(self.p["inter_node_pipeline_parallel_degree"]) == 1:
            return 0.0
        
        n_bits = float(self.p["error_volume_per_layer_batch"]) * float(self.p["gradient_precision"])
        use_ocs = int(self._param("pp_inter_use_ocs", 0))
        if use_ocs:
            beta  = n_bits / self._bw_ocs()
            alpha = self._alpha_ocs(steps=1.0)
        else:
            beta  = n_bits / self._bw_elec()
            alpha = self._alpha_ring(steps=1.0)
        return (alpha + beta) / self.p["layers"]
    # ====================== 新增函数end ======================

    # def backward_pipeline_parallel_inter(self):
    #     """M_b_PP_inter (s)"""

    #     if self.p["inter_node_pipeline_parallel_degree"] == 1:
    #         return 0
    #     else:
    #         bw_inter = self.p["inter_node_bandwidth"] / self.p["accelerators_per_node_required"]

    #         return (
    #             (self.p["inter_node_latency"]
    #              + self.p["error_volume_per_layer_batch"]
    #              * self.p["gradient_precision"] / bw_inter)
    #             / self.p["layers"]
    #         )

    def waiting_time_due_to_pipeline_bubbles(self):
        """T_wait (s)"""

        r_non_overlapping = value(USER, 1)

        return (
            r_non_overlapping * (self.p["pipeline_parallel_degree"] - 1)
            * ((self.compute_time_forward_pass() + self.compute_time_backward_pass())
               / (self.p["data_parallel_degree"] * self.p["tensor_parallel_degree"] * self.p["pipeline_parallel_degree"]
                  * self.p["layers"])
               + self.communication_time_forward_pass() + self.communication_time_backward_pass())
            / self.p["number_of_microbatches_per_minibatch"]
        )

    def time_spent_for_K_Q_V(self):
        """Time spent for K, Q and V computation"""

        effective_perf_for_K_Q_V = (
            min((self.p["frequency"] * self.p["number_of_cores"] * self.p["functional_units_per_core"]
                 * self.p["functional_unit_hardware_8bit_MAC_per_cycle"] * self.p["effective_perf_perc_K_Q_V"]),
                (self.p["compute_intensity_K_Q_V"] * self.p["main_mem_bw_A100"] * 1000000000))
        )

        return (
            3 * self.p["query_MAC_operations"] * self.p["attention_heads"]
            * ceil(self.p["fw_pass_precision"] / self.W_FU_MAC) / effective_perf_for_K_Q_V
        )

    def time_spent_for_self_attention(self):
        effective_perf_for_self_attention = (
            min((self.p["frequency"] * self.p["number_of_cores"] * self.p["functional_units_per_core"]
                 * self.p["functional_unit_hardware_8bit_MAC_per_cycle"] * self.p["effective_perf_perc_attention"]),
                (self.p["compute_intensity_self_attention"] * self.p["main_mem_bw_A100"] * 1000000000))
        )

        return (
                self.p["self_attention_MAC_operations"] * self.p["attention_heads"]
                * ceil(self.p["fw_pass_precision"] / self.W_FU_MAC) / effective_perf_for_self_attention
        )

    def time_spent_for_attention_output(self):
        effective_perf_for_output = (
            min((self.p["frequency"] * self.p["number_of_cores"] * self.p["functional_units_per_core"]
                 * self.p["functional_unit_hardware_8bit_MAC_per_cycle"] * self.p["effective_perf_perc_output"]),
                (self.p["compute_intensity_attention_output"] * self.p["main_mem_bw_A100"] * 1000000000))
        )

        return (
                self.p["attention_sublayer_output_MAC_operations"] * ceil(self.p["fw_pass_precision"] / self.W_FU_MAC)
                / effective_perf_for_output
        )

    def effective_perf_for_MLP(self):
        return (
            min((self.p["frequency"] * self.p["number_of_cores"] * self.p["functional_units_per_core"]
                 * self.p["functional_unit_hardware_8bit_MAC_per_cycle"] * self.p["effective_perf_perc_output"]),
                (self.p["compute_intensity_MLP"] * self.p["main_mem_bw_A100"] * 1000000000))
        )

    def time_spent_in_MLP(self):
        return (
            self.p["total_MLP_sublayer_MAC_operations"] * ceil(self.p["fw_pass_precision"] / self.W_FU_MAC)
            / self.effective_perf_for_MLP()
        )

    def time_spent_in_decoder_and_gating(self):
        """Only for MoE"""

        return (
            (self.p["gating_MAC_operations"] / 2 + self.p["decoder_NMACs"])
            * ceil(self.p["weight_precision"] / self.W_FU_MAC) / self.effective_perf_for_MLP()
        )

    def time_spent_computing_non_linear_functions(self):
        effective_perf_for_NonLin_ops = (
            min((self.p["frequency"] * self.p["number_of_cores"] * self.p["functional_units_per_core"]
                 * self.p["functional_unit_hardware_8bit_MAC_per_cycle"]),
                (self.p["compute_intensity_NonLin_ops"] * self.p["main_mem_bw_A100"] * 1000000000))
        )

        return (
            (self.p["non_linear_operations_for_attention_sublayer"] + self.p["non_linear_operations_for_MLP_sublayer"])
            * ceil(self.p["activation_precision"] / self.W_FU_NONLIN) / effective_perf_for_NonLin_ops
        )

    def total_comp_time_batch_layer_fw(self):
        """Total compute time per batch per layer in FW pass"""

        return (
            self.time_spent_for_K_Q_V() + self.time_spent_for_self_attention() + self.time_spent_for_attention_output()
            + self.time_spent_in_MLP() + self.time_spent_in_decoder_and_gating() + self.time_spent_computing_non_linear_functions()
        )

    def grad_act_comp_time_batch_layer_bw(self):
        """grad_act compute time per batch per layer in BW pass"""

        act_bw_fw_comp_factor = (
                ceil(max(self.p["weight_precision"], self.p["act_gradient_precision"]) / self.W_FU_MAC)
                / ceil(self.p["weight_precision"] / self.W_FU_MAC)
        )

        return (
                (
                            self.time_spent_for_K_Q_V() + self.time_spent_for_self_attention() + self.time_spent_for_attention_output()
                            + self.time_spent_in_MLP() + self.time_spent_in_decoder_and_gating()) * act_bw_fw_comp_factor
                + self.time_spent_computing_non_linear_functions()
        )

    def grad_wt_comp_time_batch_layer_bw(self):
        """grad_wt compute time per batch per layer in BW pass"""

        wt_bw_fw_comp_factor = (
                ceil(max(self.p["weight_precision"], self.p["gradient_precision"]) / self.W_FU_MAC)
                / ceil(self.p["weight_precision"] / self.W_FU_MAC)
        )

        return (
            (self.time_spent_for_K_Q_V() + self.time_spent_for_self_attention() + self.time_spent_for_attention_output()
             + self.time_spent_in_MLP() + self.time_spent_in_decoder_and_gating())
            * wt_bw_fw_comp_factor
        )

    # Additional outputs below:

    def total_time_to_train_days(self):
        return self.total_time_to_train() / 60 / 60 / 24

    def total_time_to_train_years(self):
        return self.total_time_to_train_days() / 365

    def total_computation_time_forward_pass(self):
        return (
            self.compute_time_forward_pass() * self.p["layers"] * self.p["number_of_batches"]
            / (self.p["data_parallel_degree"] * self.p["tensor_parallel_degree"] * self.p["pipeline_parallel_degree"])
        )

    def total_computation_time_backward_pass(self):
        """(s)"""

        return (
            self.compute_time_backward_pass() * self.p["layers"] * self.p["number_of_batches"]
            / (self.p["data_parallel_degree"] * self.p["tensor_parallel_degree"] * self.p["pipeline_parallel_degree"])
        )

    def total_computation_time_weight_updates(self):
        """(s)"""

        return (
            self.weight_update_time() * self.p["layers"] * self.p["number_of_batches"]
            / (self.p["data_parallel_degree"] * self.p["tensor_parallel_degree"] * self.p["pipeline_parallel_degree"])
        )

    def total_computation_time(self):
        """(s)"""

        return (
            self.total_computation_time_forward_pass() + self.total_computation_time_backward_pass()
            + self.total_computation_time_weight_updates()
        )

    def total_forward_tensor_model_intra(self):
        """Communication time forward pass: (Total) tensor parallelism intra node (s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.forward_tensor_model_intra()

    def total_forward_tensor_parallel_inter(self):
        """Communication time forward pass: (Total) tensor parallelism inter node (s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.forward_tensor_parallel_inter()

    def total_forward_pipeline_parallelism(self):
        """Communication time forward pass: (Total) pipeline parallelism (s)"""

        return (
            self.p["layers"] * self.p["number_of_batches"]
            * max(self.forward_pipeline_parallel_intra(), self.forward_pipeline_parallel_inter())
        )

    def total_forward_zero_DP(self):
        """Communication time forward pass: (Total) Zero-DP (ad-hoc model gathering) (s)"""

        return (
                self.M_f_DP * (self.forward_tensor_model_intra() + self.forward_tensor_parallel_inter()
                               + 2 * self.MoE_overhead_per_layer_fw_pass()
                               + max(self.forward_pipeline_parallel_intra(), self.forward_pipeline_parallel_inter()))
                * self.p["layers"] * self.p["number_of_batches"]
        )

    def total_MoE_overhead_fw_pass(self):
        """(s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.MoE_overhead_per_layer_fw_pass()

    def total_communication_time_forward_pass(self):
        """(s)"""

        return (
                self.total_forward_tensor_model_intra() + self.total_forward_tensor_parallel_inter()
                + self.total_forward_pipeline_parallelism() + self.total_forward_zero_DP() + self.total_MoE_overhead_fw_pass()
        )

    def total_backward_tensor_model_intra(self):
        """Communication time backward pass: (Total) tensor parallelism intra node (s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.backward_tensor_model_intra()

    def total_backward_tensor_parallel_inter(self):
        """Communication time backward pass: (Total) tensor parallelism inter node (s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.backward_tensor_parallel_inter()

    def total_backward_pipeline_parallelism(self):
        """Communication time backward pass: (Total) pipeline parallelism (s)"""

        return (
            self.p["layers"] * self.p["number_of_batches"]
            * max(self.backward_pipeline_parallel_intra(), self.backward_pipeline_parallel_inter())
        )

    def total_backward_zero_DP(self):
        """Communication time backward pass: (Total) Zero-DP (ad-hoc model gathering) (s)"""

        return (
                self.M_f_DP * (self.backward_tensor_model_intra() + self.backward_tensor_parallel_inter()
                               + 2 * self.MoE_overhead_per_layer_bw_pass()
                               + max(self.backward_pipeline_parallel_intra(), self.backward_pipeline_parallel_inter()))
                * self.p["layers"] * self.p["number_of_batches"]
        )

    def total_MoE_overhead_bw_pass(self):
        """(s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.MoE_overhead_per_layer_bw_pass()

    def total_communication_time_backward_pass(self):
        """(s)"""

        return (
                self.total_backward_tensor_model_intra() + self.total_backward_tensor_parallel_inter()
                + self.total_backward_pipeline_parallelism() + self.total_backward_zero_DP() + self.total_MoE_overhead_bw_pass()
        )

    def total_all_reduce_gradients_for_DP_intra(self):
        """Communication time: (Total) all-reduce gradients for DP intra node (s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.communication_time_backwards_DP_all_reduce_intra()

    def total_all_reduce_gradients_for_inter(self):
        """Communication time: (Total) all-reduce gradients for DP inter node (s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.communication_time_backwards_DP_all_reduce_inter()

    def total_all_reduce_gradients_for_DP(self):
        """Communication time: all-reduce gradients for DP total (s)"""

        return self.total_all_reduce_gradients_for_DP_intra() + self.total_all_reduce_gradients_for_inter()

    def total_communication_time(self):
        """(s)"""

        return (
            self.total_communication_time_forward_pass() + self.total_communication_time_backward_pass()
            + self.total_all_reduce_gradients_for_DP()
        )

    def total_waiting_time_due_to_pipeline_bubbles(self):
        """(s)"""

        return self.p["layers"] * self.p["number_of_batches"] * self.waiting_time_due_to_pipeline_bubbles()

    def total_MACs(self):
        return (
            (3 * (self.p["total_attention_sublayer_MAC_operations"] + self.p["total_MLP_sublayer_MAC_operations"])
             + 2 * (self.p["non_linear_operations_for_attention_sublayer"] + self.p["non_linear_operations_for_MLP_sublayer"])
             + self.p["gating_MAC_operations"])
            * self.p["layers"] * self.p["number_of_batches"]
            + self.p["gating_MAC_operations"] * self.p["layers"] * self.p["number_of_batches"] / 2
        )

    def total_TFLOPS(self):
        return self.total_MACs() / (10 ** 12) * 2

    def total_TFLOPS_per_second(self):
        return self.total_TFLOPS() / self.time_spent_in_multi_GPU()

    def total_TFLOPS_per_second_per_gpu(self):
        return self.total_TFLOPS_per_second() / self.p["number_of_accelerators_required"]

    def total_TFLOPS_per_second_per_gpu_peak(self):
        return self.p["peak_compute_8bit_OPS"] * 8 / self.p["weight_precision"] / 1000000000000

    def total_MoE_gating_network_compute_overhead(self):
        """MoE Gating network: compute overhead time (s)"""

        return (
            self.p["layers"] * self.reciprocal_of_OPS() * (self.p["gating_MAC_operations"] / 2)
            * ceil(self.p["weight_precision"] / self.W_FU_MAC)
        )

    def total_MoE_overhead(self):
        """Total MoE communication overhead time (s)"""

        return self.total_MoE_overhead_fw_pass() + self.total_MoE_overhead_bw_pass()

    def string_training_time_breakdown(self):
        pairs = {
            "Total time to train (s)": self.total_time_to_train(),
            "Total time to train (days)": self.total_time_to_train_days(),
            "Total time to train (years)": self.total_time_to_train_years(),
            "Computation time forward pass (s)": self.total_computation_time_forward_pass(),
            "Computation time backward pass (s)": self.total_computation_time_backward_pass(),
            "Computation time weight updates (s)": self.total_computation_time_weight_updates(),
            "Total computation time (s)": self.total_computation_time(),
            "Communication time forward pass: tensor parallelism intra node (s)": self.total_forward_tensor_model_intra(),
            "Communication time forward pass: tensor parallelism inter node (s)": self.total_forward_tensor_parallel_inter(),
            "Communication time forward pass: pipeline parallelism (s)": self.total_forward_pipeline_parallelism(),
            "Communication time forward pass: Zero-DP (ad-hoc model gathering) (s)": self.total_forward_zero_DP(),
            "Total communication time forward pass (s)": self.total_communication_time_forward_pass(),
            "Communication time backward pass: tensor parallelism intra node (s)": self.total_backward_tensor_model_intra(),
            "Communication time backward pass: tensor parallelism inter node (s)": self.total_backward_tensor_parallel_inter(),
            "Communication time backward pass: pipeline parallelism (s)": self.total_backward_pipeline_parallelism(),
            "Communication time backward pass: Zero-DP (ad-hoc model gathering) (s)": self.total_backward_zero_DP(),
            "Total communication time backward pass (s)": self.total_communication_time_backward_pass(),
            "Communication time: all-reduce gradients for DP intra node (s)": self.total_all_reduce_gradients_for_DP_intra(),
            "Communication time: all-reduce gradients for DP inter node (s)": self.total_all_reduce_gradients_for_inter(),
            "Communication time: all-reduce gradients for DP total (s)": self.total_all_reduce_gradients_for_DP(),
            "Total communication time (s)": self.total_communication_time(),
            "Waiting Time due to pipeline bubbles (s)": self.total_waiting_time_due_to_pipeline_bubbles(),
            "total MACs": self.total_MACs(),
            "TFLOPS": self.total_TFLOPS(),
            "total TFLOPS/sec": self.total_TFLOPS_per_second(),
            "TFLOP/sec/GPU": self.total_TFLOPS_per_second_per_gpu(),
            "TFLOP/sec/GPU (peak)": self.total_TFLOPS_per_second_per_gpu_peak(),
            "MoE FW pass communication overhead time (s)": self.total_MoE_overhead_fw_pass(),
            "MoE BW pass communication overhead time (s)": self.total_MoE_overhead_bw_pass(),
            "MoE Gating network: compute overhead time (s)": self.total_MoE_gating_network_compute_overhead(),
            "Total MoE communication overhead time": self.total_MoE_overhead()
        }

        longest_label_length = len(max(pairs.keys(), key=len))

        breakdown = "TRAINING TIME BREAKDOWN\n\n"
        return breakdown + "\n".join([f"{label :-<{longest_label_length}} {val}" for label, val in pairs.items()])
