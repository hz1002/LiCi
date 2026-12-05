from gurobipy import *  # type: ignore

import math
import os


# ==========================================
# LiCi 差分中间相遇攻击自动搜索（MILP）
# 规格来源：
#   LiCi: A new ultra-lightweight block cipher (ICEI 2017)
# 算法摘要：
#   - 平衡 Feistel 结构，64-bit 分组，128-bit 密钥，31 轮
#   - 单轮结构：
#       A = S(L)
#       B = rol3(R xor A xor RK1)
#       C = ror7(A xor B xor RK2)
#       (L', R') = (B, C)
#   - 密钥调度：
#       取 K[0..31] 作为 RK1，取 K[32..63] 作为 RK2
#       然后对 K 执行 rol13、对 K[0..7] 施加两个 4-bit S 盒，
#       再对 K[59..63] 异或轮常数
# 说明：
#   - 在差分传播中，轮密钥异或不会改变差分值。
#   - pre/post 阶段仅对 S 盒使用并集掩码松弛建模。
# ==========================================


# 搜索参数
TOTAL_CIPHER_ROUNDS = 31
# 默认模型保持较小规模，以适配受限版 Gurobi 许可证。
# 如果切换到完整许可证或更强的计算环境，可继续调大这些轮数。
PreRound = 2
DistRound = 8
PostRound = 2
BlockSize = 64
HalfSize = 32
KeySize = 128
MAX_RUNTIME = 2*3600  # 单位：秒，0 表示不限时

if PreRound < 0 or DistRound <= 0 or PostRound < 0:
    raise ValueError("Invalid round partition.")
if PreRound + DistRound + PostRound > TOTAL_CIPHER_ROUNDS:
    raise ValueError("Round partition exceeds LiCi total rounds.")


output_dir = f"results_lici_mitm_{PreRound}+{DistRound}+{PostRound}"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

filename_model = os.path.join(
    output_dir, f"LiCi_MITM_{PreRound}_{DistRound}_{PostRound}.lp"
)
filename_solution = os.path.join(output_dir, "lici_mitm_solution.sol")


class LiCi:
    # 取自 LiCi 论文 Table I
    SBOX = [0x3, 0xF, 0xE, 0x1, 0x0, 0xA, 0x5, 0x8, 0xC, 0x4, 0xB, 0x2, 0x9, 0x7, 0x6, 0xD]

    @staticmethod
    def rol_index(i, n, width):
        return (i + n) % width

    @staticmethod
    def ror_index(i, n, width):
        return (i - n) % width

    @staticmethod
    def get_valid_transitions():
        transitions = []
        ddt = [[0] * 16 for _ in range(16)]
        for x in range(16):
            for dx in range(16):
                dy = LiCi.SBOX[x] ^ LiCi.SBOX[x ^ dx]
                ddt[dx][dy] += 1

        for dx in range(1, 16):
            for dy in range(1, 16):
                count = ddt[dx][dy]
                if count > 0:
                    weight = -math.log2(count / 16.0)
                    transitions.append((dx, dy, weight))
        return transitions

    @staticmethod
    def get_ddt_union_mask(dx):
        if dx == 0:
            return 0
        mask = 0
        for in_dx, out_dy, _ in LiCi.get_valid_transitions():
            if in_dx == dx:
                mask |= out_dy
        return mask

    @staticmethod
    def get_ddt_inverse_union_mask(dy):
        if dy == 0:
            return 0
        mask = 0
        for in_dx, out_dy, _ in LiCi.get_valid_transitions():
            if out_dy == dy:
                mask |= in_dx
        return mask


class Modeling:
    VALID_TRANSITIONS = LiCi.get_valid_transitions()

    @staticmethod
    def gen_sbox_constraints(r, sbox_idx, in_vars, out_vars, active_var, prob_vars, mode="dist"):
        eqn = []

        if mode == "pre":
            u_vars = [f"U_PRE_{r}_{sbox_idx}_{dy}" for dy in range(16)]
            eqn.append(f"{' + '.join(u_vars)} = 1")

            # out_vars 为精确输出差分
            for k in range(4):
                terms = [u_vars[dy] for dy in range(16) if ((dy >> k) & 1) == 1]
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {out_vars[k]} = 0")
                else:
                    eqn.append(f"{out_vars[k]} = 0")

            eqn.append(f"{' + '.join(u_vars[1:])} - {active_var} = 0")

            # in_vars 由精确 dy 推导得到逆向并集掩码
            for k in range(4):
                terms = []
                for dy in range(16):
                    mask = LiCi.get_ddt_inverse_union_mask(dy)
                    if ((mask >> k) & 1) == 1:
                        terms.append(u_vars[dy])
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {in_vars[k]} = 0")
                else:
                    eqn.append(f"{in_vars[k]} = 0")
            return eqn

        if mode == "post":
            u_vars = [f"U_POST_{r}_{sbox_idx}_{dx}" for dx in range(16)]
            eqn.append(f"{' + '.join(u_vars)} = 1")

            # in_vars 为精确输入差分
            for k in range(4):
                terms = [u_vars[dx] for dx in range(16) if ((dx >> k) & 1) == 1]
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {in_vars[k]} = 0")
                else:
                    eqn.append(f"{in_vars[k]} = 0")

            eqn.append(f"{' + '.join(u_vars[1:])} - {active_var} = 0")

            # out_vars 由精确 dx 推导得到正向并集掩码
            for k in range(4):
                terms = []
                for dx in range(16):
                    mask = LiCi.get_ddt_union_mask(dx)
                    if ((mask >> k) & 1) == 1:
                        terms.append(u_vars[dx])
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {out_vars[k]} = 0")
                else:
                    eqn.append(f"{out_vars[k]} = 0")
            return eqn

        trans_vars = []
        for dx, dy, w in Modeling.VALID_TRANSITIONS:
            t_var = f"T_{r}_{sbox_idx}_{dx}_{dy}"
            trans_vars.append((t_var, dx, dy, w))

        t_names = [t[0] for t in trans_vars]
        eqn.append(f"{' + '.join(t_names)} - {active_var} = 0")

        for k in range(4):
            terms = [t[0] for t in trans_vars if ((t[1] >> k) & 1) == 1]
            if terms:
                eqn.append(f"{' + '.join(terms)} - {in_vars[k]} = 0")
            else:
                eqn.append(f"{in_vars[k]} = 0")

        for k in range(4):
            terms = [t[0] for t in trans_vars if ((t[2] >> k) & 1) == 1]
            if terms:
                eqn.append(f"{' + '.join(terms)} - {out_vars[k]} = 0")
            else:
                eqn.append(f"{out_vars[k]} = 0")

        for t_var, _, _, w in trans_vars:
            prob_vars.append((t_var, w))

        return eqn

    @staticmethod
    def add_xor2_constraints(eqn, x, y, z, helper):
        # z = x xor y  等价于  x + y - z - 2*helper = 0
        eqn.append(f"{x} + {y} - {z} - 2 {helper} = 0")

    @staticmethod
    def gen_round_constraints(r, eqn, prob_vars, mode="dist"):
        l_in = [f"L_{r}_{i}" for i in range(HalfSize)]
        r_in = [f"R_{r}_{i}" for i in range(HalfSize)]
        s_out = [f"S_{r}_{i}" for i in range(HalfSize)]
        l_next = [f"L_{r+1}_{i}" for i in range(HalfSize)]
        r_next = [f"R_{r+1}_{i}" for i in range(HalfSize)]
        x1 = [f"X1_{r}_{i}" for i in range(HalfSize)]  # 表示 R xor S(L)
        x2 = [f"X2_{r}_{i}" for i in range(HalfSize)]  # 表示 S(L) xor B
        active_vars = [f"SACT_{r}_{j}" for j in range(8)]

        # 左半分组上并行作用 8 个 4-bit S 盒
        for j in range(8):
            s_in = l_in[4 * j : 4 * j + 4]
            s_o = s_out[4 * j : 4 * j + 4]
            eqn += Modeling.gen_sbox_constraints(r, j, s_in, s_o, active_vars[j], prob_vars, mode)

        # B = rol3(R xor S(L))
        for i in range(HalfSize):
            helper = f"PX1_{r}_{i}"
            Modeling.add_xor2_constraints(eqn, r_in[i], s_out[i], x1[i], helper)
            dest = LiCi.rol_index(i, 3, HalfSize)
            eqn.append(f"{l_next[dest]} - {x1[i]} = 0")

        # C = ror7(S(L) xor B)
        for i in range(HalfSize):
            helper = f"PX2_{r}_{i}"
            Modeling.add_xor2_constraints(eqn, s_out[i], l_next[i], x2[i], helper)
            dest = LiCi.ror_index(i, 7, HalfSize)
            eqn.append(f"{r_next[dest]} - {x2[i]} = 0")

        return eqn


class KeySchedule:
    @staticmethod
    def get_involved_mk_indices(round_idx):
        # state[i] 表示会影响当前 Ki 的主密钥下标集合
        state = [{i} for i in range(KeySize)]

        for _ in range(round_idx):
            # K <<< 13
            new_state = [set() for _ in range(KeySize)]
            for i in range(KeySize):
                new_state[(i + 13) % KeySize] = state[i]
            state = new_state

            # [K3..K0] <- S[K3..K0]
            nib0 = state[0] | state[1] | state[2] | state[3]
            for i in range(4):
                state[i] = set(nib0)

            # [K7..K4] <- S[K7..K4]
            nib1 = state[4] | state[5] | state[6] | state[7]
            for i in range(4, 8):
                state[i] = set(nib1)

            # K[59..63] 上的 RC 异或不会改变依赖关系。

        # 当前轮使用 K[0..31] 作为 RK1，K[32..63] 作为 RK2。
        return [state[i] for i in range(64)]


def collect_all_vars(eqn, obj_terms):
    all_vars = set()
    all_text = list(eqn) + [" + ".join(obj_terms)]
    for c in all_text:
        s = (
            c.replace("+", " ")
            .replace("-", " ")
            .replace("=", " ")
            .replace(">=", " ")
            .replace("<=", " ")
            .replace(">", " ")
            .replace("<", " ")
        )
        for x in s.split():
            if x[0].isdigit() or x.startswith("."):
                continue
            if x in ["Subject", "to", "Minimize", "Binary", "End", "Bounds", "General", "Generals"]:
                continue
            all_vars.add(x)
    return all_vars


def build_model():
    eqn = []
    prob_vars = []

    total_rounds = PreRound + DistRound + PostRound
    for r in range(total_rounds):
        if r < PreRound:
            mode = "pre"
        elif r < PreRound + DistRound:
            mode = "dist"
        else:
            mode = "post"
        eqn = Modeling.gen_round_constraints(r, eqn, prob_vars, mode=mode)

    # 区分器输入差分不能全为 0
    start_vars = [f"L_{PreRound}_{i}" for i in range(HalfSize)] + [f"R_{PreRound}_{i}" for i in range(HalfSize)]
    eqn.append(f"{' + '.join(start_vars)} >= 1")

    # 不再对单条差分路径的权重设置上界。
    # 后续可通过聚类方法，从多条路径中构造总概率落在可接受范围内的区分器。

    dist_prob_expr = []
    for v, w in prob_vars:
        parts = v.split("_")
        if len(parts) >= 2 and parts[0] == "T":
            r = int(parts[1])
            if PreRound <= r < PreRound + DistRound:
                dist_prob_expr.append(f"{w:.2f} {v}")
    if dist_prob_expr:
        eqn.append(f"{' + '.join(dist_prob_expr)} >= 1.0")

    # 在前后向外层轮上，对活跃异或位置施加密钥恢复约束
    mk_in_vars = set()
    mk_out_vars = set()

    for r in range(PreRound):
        rk = KeySchedule.get_involved_mk_indices(r)
        for b in range(32):
            active_var = f"X1_{r}_{b}"
            for bit_idx in rk[b]:
                mk_var = f"KIN_{bit_idx}"
                mk_in_vars.add(mk_var)
                eqn.append(f"{mk_var} - {active_var} >= 0")
        for b in range(32):
            active_var = f"X2_{r}_{b}"
            for bit_idx in rk[32 + b]:
                mk_var = f"KIN_{bit_idx}"
                mk_in_vars.add(mk_var)
                eqn.append(f"{mk_var} - {active_var} >= 0")

    total_rounds = PreRound + DistRound + PostRound
    for r in range(PreRound + DistRound, total_rounds):
        rk = KeySchedule.get_involved_mk_indices(r)
        for b in range(32):
            active_var = f"X1_{r}_{b}"
            for bit_idx in rk[b]:
                mk_var = f"KOUT_{bit_idx}"
                mk_out_vars.add(mk_var)
                eqn.append(f"{mk_var} - {active_var} >= 0")
        for b in range(32):
            active_var = f"X2_{r}_{b}"
            for bit_idx in rk[32 + b]:
                mk_var = f"KOUT_{bit_idx}"
                mk_out_vars.add(mk_var)
                eqn.append(f"{mk_var} - {active_var} >= 0")

    obj_terms = [f"{w:.2f} {v}" for v, w in prob_vars]
    kin_sum = " + ".join(sorted(mk_in_vars))
    kout_sum = " + ".join(sorted(mk_out_vars))
    if kin_sum:
        eqn.append(f"{kin_sum} - KMAX <= 0")
    if kout_sum:
        eqn.append(f"{kout_sum} - KMAX <= 0")
    obj_terms.append("1 KMAX")

    with open(filename_model, "w", encoding="utf-8") as f:
        f.write("Minimize\n")
        f.write(" + ".join(obj_terms) + "\n")
        f.write("Subject to\n")
        for c in eqn:
            f.write(c + "\n")
        f.write("Binary\n")
        all_vars = collect_all_vars(eqn, obj_terms)
        for v in sorted(all_vars):
            if v != "KMAX":
                f.write(v + "\n")
        f.write("Generals\n")
        f.write("KMAX\n")
        f.write("End")

    print(f"Model written to {filename_model}")


def nibble_mask(vars_val, prefix, r, base_index):
    value = 0
    for k in range(4):
        name = f"{prefix}_{r}_{base_index + k}"
        if vars_val.get(name, 0.0) > 0.5:
            value |= (1 << k)
    return value


def get_state_masks(vars_val, prefix, r):
    return [nibble_mask(vars_val, prefix, r, 4 * j) for j in range(8)]


def visualize_solution(sol_file):
    try:
        with open(sol_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except FileNotFoundError:
        print("Solution file not found.")
        return

    vars_val = {}
    for line in lines:
        if not line.startswith("#"):
            parts = line.split()
            if len(parts) >= 2:
                vars_val[parts[0]] = float(parts[1])

    total_rounds = PreRound + DistRound + PostRound
    print("=" * 72)
    print("LiCi differential MITM path")
    print(f"Partition: Pre={PreRound}, Dist={DistRound}, Post={PostRound}")
    print("=" * 72)

    total_prob = 0.0
    round_key_info = {}
    pre_guessed = set()
    post_guessed = set()

    for r in range(total_rounds):
        if r < PreRound:
            phase = "[pre-backward]"
            is_dist = False
        elif r < PreRound + DistRound:
            phase = "[distinguisher]"
            is_dist = True
        else:
            phase = "[post-forward]"
            is_dist = False

        l_state = get_state_masks(vars_val, "L", r)
        r_state = get_state_masks(vars_val, "R", r)
        s_state = get_state_masks(vars_val, "S", r)
        round_prob = 0.0

        print(f"\nRound {r} {phase}")
        print("  L_in :", " ".join(f"{x:X}" for x in reversed(l_state)))
        print("  R_in :", " ".join(f"{x:X}" for x in reversed(r_state)))

        active_sboxes = [j for j in range(8) if vars_val.get(f"SACT_{r}_{j}", 0.0) > 0.5]
        if active_sboxes:
            print(f"  active S-boxes: {active_sboxes}")

        for j in active_sboxes:
            s_in = nibble_mask(vars_val, "L", r, 4 * j)
            s_out = nibble_mask(vars_val, "S", r, 4 * j)
            if is_dist:
                for dx, dy, w in Modeling.VALID_TRANSITIONS:
                    t_var = f"T_{r}_{j}_{dx}_{dy}"
                    if vars_val.get(t_var, 0.0) > 0.5:
                        round_prob += w
                        print(f"    S{j}: {dx:X}->{dy:X} (p=2^-{w:.2f})")
                        break
            elif r < PreRound:
                print(f"    S{j}: {s_in:X}<-{s_out:X} (inverse union)")
            else:
                print(f"    S{j}: {s_in:X}->{s_out:X} (forward union)")

        x1_active = set()
        x2_active = set()
        for b in range(32):
            if vars_val.get(f"X1_{r}_{b}", 0.0) > 0.5:
                x1_active.add(b)
            if vars_val.get(f"X2_{r}_{b}", 0.0) > 0.5:
                x2_active.add(32 + b)

        if x1_active or x2_active:
            round_key_info[r] = sorted(x1_active | x2_active)

        if r < PreRound:
            rk = KeySchedule.get_involved_mk_indices(r)
            for b in range(32):
                if vars_val.get(f"X1_{r}_{b}", 0.0) > 0.5:
                    pre_guessed.update(rk[b])
                if vars_val.get(f"X2_{r}_{b}", 0.0) > 0.5:
                    pre_guessed.update(rk[32 + b])
        elif r >= PreRound + DistRound:
            rk = KeySchedule.get_involved_mk_indices(r)
            for b in range(32):
                if vars_val.get(f"X1_{r}_{b}", 0.0) > 0.5:
                    post_guessed.update(rk[b])
                if vars_val.get(f"X2_{r}_{b}", 0.0) > 0.5:
                    post_guessed.update(rk[32 + b])

        if is_dist:
            total_prob += round_prob
            print(f"  round weight: 2^-{round_prob:.2f}")

    guessed_keys = pre_guessed.union(post_guessed)
    k_pre_exp = len(pre_guessed)
    k_post_exp = len(post_guessed)
    total_data_needed_exp = total_prob

    t_pre_exp = total_data_needed_exp + k_pre_exp
    t_post_exp = total_data_needed_exp + k_post_exp
    max_t = max(t_pre_exp, t_post_exp)
    diff_t = abs(t_pre_exp - t_post_exp)
    time_complexity_log2 = max_t + math.log2(1 + pow(2, -diff_t))

    print("\n" + "=" * 72)
    print("Key recovery summary:")
    for r in sorted(round_key_info.keys()):
        print(f"  Round {r} active round-key bit positions: {round_key_info[r]}")
    print(f"  |K_pre|  = {len(pre_guessed)}")
    print(f"  |K_post| = {len(post_guessed)}")
    print(f"  |K_union|= {len(guessed_keys)}")
    print(f"  |K_pre n K_post| = {len(pre_guessed.intersection(post_guessed))}")
    print("=" * 72)
    print("Attack summary:")
    print(f"  distinguisher weight: 2^-{total_prob:.2f}")
    print(f"  data complexity:      2^{total_data_needed_exp:.2f}")
    print(f"  pre computation:      2^{t_pre_exp:.2f}")
    print(f"  online computation:   2^{t_post_exp:.2f}")
    print(f"  total time:           2^{time_complexity_log2:.2f}")
    print("=" * 72)


def main():
    build_model()

    try:
        m = read(filename_model)
        m.setParam("MIPFocus", 1)
        if MAX_RUNTIME > 0:
            m.setParam("TimeLimit", MAX_RUNTIME)
        m.optimize()

        if m.SolCount > 0:
            m.write(filename_solution)
            visualize_solution(filename_solution)
        else:
            print("No solution found.")
    except Exception as e:
        print(f"Solver error: {e}")


if __name__ == "__main__":
    main()
