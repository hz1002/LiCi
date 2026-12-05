from gurobipy import *  # type: ignore

import math
import os
import sys


class Logger(object):
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


class LiCiClustering:
    SBOX = [0x3, 0xF, 0xE, 0x1, 0x0, 0xA, 0x5, 0x8, 0xC, 0x4, 0xB, 0x2, 0x9, 0x7, 0x6, 0xD]
    VALID_TRANSITIONS = []

    @classmethod
    def initialize_ddt(cls):
        if cls.VALID_TRANSITIONS:
            return
        ddt = [[0] * 16 for _ in range(16)]
        for dx in range(16):
            for x in range(16):
                dy = cls.SBOX[x] ^ cls.SBOX[x ^ dx]
                ddt[dx][dy] += 1
        for dx in range(1, 16):
            for dy in range(1, 16):
                if ddt[dx][dy] > 0:
                    prob = ddt[dx][dy] / 16.0
                    weight = -math.log2(prob)
                    cls.VALID_TRANSITIONS.append((dx, dy, weight))

    @staticmethod
    def rol_index(i, n, width):
        return (i + n) % width

    @staticmethod
    def ror_index(i, n, width):
        return (i - n) % width


def add_xor2_constraints(model, x, y, z, helper_name):
    helper = model.addVar(vtype=GRB.BINARY, name=helper_name)
    model.addConstr(x + y - z - 2 * helper == 0, name=f"C_{helper_name}")


def fix_half_state(model, state_vars, round_idx, prefix, value):
    for i in range(32):
        bit = (value >> i) & 1
        model.addConstr(state_vars[(prefix, round_idx, i)] == bit, name=f"FIX_{prefix}_{round_idx}_{i}")


def half_state_to_hex(model, state_vars, round_idx, prefix, use_pool=False):
    value = 0
    for i in range(32):
        var = state_vars[(prefix, round_idx, i)]
        bit = var.Xn if use_pool else var.X
        if bit > 0.5:
            value |= (1 << i)
    return f"{value:08X}"


def evaluate_clustering(
    rounds,
    input_l,
    input_r,
    output_l,
    output_r,
    use_pool_gap_abs=True,
    max_gap_abs=4.0,
    max_solutions=2000,
    max_runtime=1200,
):
    LiCiClustering.initialize_ddt()

    model = Model("LiCi_Clustering")
    model.setParam("OutputFlag", 1)

    # 启用解池功能
    model.setParam("PoolSearchMode", 2)
    model.setParam("PoolSolutions", max_solutions)
    if use_pool_gap_abs:
        model.setParam("PoolGapAbs", max_gap_abs)
    if max_runtime > 0:
        model.setParam("TimeLimit", max_runtime)

    state_vars = {}
    sbox_out_vars = {}
    sbox_active_vars = {}
    trans_vars_all = []

    for r in range(rounds + 1):
        for prefix in ["L", "R"]:
            for i in range(32):
                state_vars[(prefix, r, i)] = model.addVar(vtype=GRB.BINARY, name=f"{prefix}_{r}_{i}")

        if r < rounds:
            for i in range(32):
                sbox_out_vars[(r, i)] = model.addVar(vtype=GRB.BINARY, name=f"S_{r}_{i}")
            for j in range(8):
                sbox_active_vars[(r, j)] = model.addVar(vtype=GRB.BINARY, name=f"A_{r}_{j}")

    for r in range(rounds):
        for j in range(8):
            for dx, dy, w in LiCiClustering.VALID_TRANSITIONS:
                var = model.addVar(vtype=GRB.BINARY, name=f"T_{r}_{j}_{dx}_{dy}")
                trans_vars_all.append((var, w, r, j, dx, dy))

    model.update()

    for r in range(rounds):
        l_next = [state_vars[("L", r + 1, i)] for i in range(32)]
        r_next = [state_vars[("R", r + 1, i)] for i in range(32)]

        for j in range(8):
            in_v = [state_vars[("L", r, j * 4 + k)] for k in range(4)]
            out_v = [sbox_out_vars[(r, j * 4 + k)] for k in range(4)]
            a_v = sbox_active_vars[(r, j)]

            trans_vars_for_this_sbox = [t for t in trans_vars_all if t[2] == r and t[3] == j]
            t_names = [t[0] for t in trans_vars_for_this_sbox]
            model.addConstr(quicksum(t_names) - a_v == 0, name=f"ACT_{r}_{j}")

            for k in range(4):
                terms = [t[0] for t in trans_vars_for_this_sbox if (t[4] >> k) & 1]
                if terms:
                    model.addConstr(quicksum(terms) - in_v[k] == 0, name=f"SIN_{r}_{j}_{k}")
                else:
                    model.addConstr(in_v[k] == 0, name=f"SINZERO_{r}_{j}_{k}")

            for k in range(4):
                terms = [t[0] for t in trans_vars_for_this_sbox if (t[5] >> k) & 1]
                if terms:
                    model.addConstr(quicksum(terms) - out_v[k] == 0, name=f"SOUT_{r}_{j}_{k}")
                else:
                    model.addConstr(out_v[k] == 0, name=f"SOUTZERO_{r}_{j}_{k}")

        for i in range(32):
            x1 = model.addVar(vtype=GRB.BINARY, name=f"X1_{r}_{i}")
            add_xor2_constraints(
                model,
                state_vars[("R", r, i)],
                sbox_out_vars[(r, i)],
                x1,
                f"PX1_{r}_{i}",
            )
            dest = LiCiClustering.rol_index(i, 3, 32)
            model.addConstr(l_next[dest] == x1, name=f"ROL_{r}_{i}")

        for i in range(32):
            x2 = model.addVar(vtype=GRB.BINARY, name=f"X2_{r}_{i}")
            add_xor2_constraints(
                model,
                sbox_out_vars[(r, i)],
                l_next[i],
                x2,
                f"PX2_{r}_{i}",
            )
            dest = LiCiClustering.ror_index(i, 7, 32)
            model.addConstr(r_next[dest] == x2, name=f"ROR_{r}_{i}")

    # 固定输入输出差分
    fix_half_state(model, state_vars, 0, "L", input_l)
    fix_half_state(model, state_vars, 0, "R", input_r)
    fix_half_state(model, state_vars, rounds, "L", output_l)
    fix_half_state(model, state_vars, rounds, "R", output_r)

    # 避免退化为全零路径
    obj = LinExpr()
    for var, w, _, _, _, _ in trans_vars_all:
        obj += w * var
    model.addConstr(obj >= 1.0, name="NONTRIVIAL")
    model.setObjective(obj, GRB.MINIMIZE)

    model.optimize()

    if model.Status not in [GRB.OPTIMAL, GRB.TIME_LIMIT] and model.SolCount == 0:
        print("未找到解。请检查输入输出差分是否连通。")
        return

    n_solutions = model.SolCount
    print("=" * 60)
    print(f"LiCi 聚类搜索完成。共找到 {n_solutions} 条有效路径。")
    print(f"输入差分: L={input_l:08X}, R={input_r:08X}")
    print(f"输出差分: L={output_l:08X}, R={output_r:08X}")
    if use_pool_gap_abs:
        print(f"解池窗口: 最优单路径 + {max_gap_abs:.2f}")
    else:
        print("解池窗口: 未启用 PoolGapAbs，尽量收集更多路径")

    total_prob = 0.0
    best_prob_weight = None
    grouped_counts = {}

    for e in range(n_solutions):
        model.setParam(GRB.Param.SolutionNumber, e)
        obj_val = model.PoolObjVal
        if e == 0:
            best_prob_weight = obj_val
        path_prob = 2 ** (-obj_val)
        total_prob += path_prob
        key = round(obj_val, 2)
        grouped_counts[key] = grouped_counts.get(key, 0) + 1

    print("按路径权重分组统计：")
    for k in sorted(grouped_counts.keys()):
        print(f"路径权重为 2^-{k:.2f} 的解有 {grouped_counts[k]} 个")

    real_prob_weight = -math.log2(total_prob)
    print("=" * 60)
    print(f"最优单路径特征概率: 2^-{best_prob_weight:.2f}")
    print(f"聚类后真实差分概率: 2^-{real_prob_weight:.2f}")
    print(f"概率提升幅度: 2^{best_prob_weight - real_prob_weight:.2f} 倍")
    print("=" * 60)

    print("\n最优单路径特征可视化:")
    model.setParam(GRB.Param.SolutionNumber, 0)

    for r in range(rounds):
        l_hex = half_state_to_hex(model, state_vars, r, "L", use_pool=True)
        r_hex = half_state_to_hex(model, state_vars, r, "R", use_pool=True)
        print(f"Round {r:2d} 输入状态: L={l_hex}  R={r_hex}")

        active_sboxes = []
        round_prob = 0.0
        for j in range(8):
            for var, w, row_r, col_j, dx, dy in trans_vars_all:
                if row_r == r and col_j == j and var.Xn > 0.5:
                    active_sboxes.append((j, dx, dy, w))
                    round_prob += w
                    break

        for idx, dx, dy, w in active_sboxes:
            print(f"  S{idx}: {dx:X} -> {dy:X} (p=2^-{w:.2f})")
        print(f"  本轮概率损耗: 2^-{round_prob:.2f}")
        print("-" * 40)

    last_l_hex = half_state_to_hex(model, state_vars, rounds, "L", use_pool=True)
    last_r_hex = half_state_to_hex(model, state_vars, rounds, "R", use_pool=True)
    print(f"最终输出状态 (Round {rounds}): L={last_l_hex}  R={last_r_hex}")
    print("=" * 60)
 

if __name__ == "__main__":
    # ==========================================
    # LiCi 区分器聚类分析（Differential Effect）
    # ==========================================
    DistRound = 9

    # 这里填入 LiCi 单路径搜索得到的区分器输入/输出差分
    DIST_IN_L = 0x0000C000
    DIST_IN_R = 0x0000E000  
    DIST_OUT_L = 0x05670B28  
    DIST_OUT_R = 0x4E00CE00  

    # 解池中最多保留的路径数量
    MAX_SOLUTIONS = 5000
    # 聚类搜索最大运行时间，单位为秒
    MAX_RUNTIME = 3 * 3600
    # 是否启用 PoolGapAbs 作为解池窗口限制
    # USE_POOL_GAP_ABS = True
    USE_POOL_GAP_ABS = False
    # 只保留目标值不超过最优单路径 + MAX_GAP_ABS 的解
    MAX_GAP_ABS = 10.0

    output_dir = f"results_lici_clustering_{DistRound}round"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    log_file = os.path.join(output_dir, "clustering_result.txt")
    sys.stdout = Logger(log_file)

    print(f"开始搜索 LiCi {DistRound} 轮区分器的聚类概率...")
    evaluate_clustering(
        DistRound,
        DIST_IN_L,
        DIST_IN_R,
        DIST_OUT_L,
        DIST_OUT_R,
        use_pool_gap_abs=USE_POOL_GAP_ABS,
        max_gap_abs=MAX_GAP_ABS,
        max_solutions=MAX_SOLUTIONS,
        max_runtime=MAX_RUNTIME,
    )
