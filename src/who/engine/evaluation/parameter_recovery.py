"""Synthetic parameter-recovery checks for the heuristic simulator."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class ParameterRecoveryMixin:
    """Synthetic parameter recovery (Fisher information, LRT and permutation checks)."""

    @staticmethod
    def _invert_square_matrix(m: List[List[float]]) -> List[List[float]]:
        """Gauss-Jordan matrix inversion with partial pivoting and ridge stabilization for arbitrary d x d FIM."""
        n = len(m)
        if n == 0:
            return []
        aug = [
            [float(m[i][j]) + (1e-6 if i == j else 0.0) for j in range(n)]
            + [1.0 if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]
        for col in range(n):
            piv_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
            if abs(aug[piv_row][col]) < 1e-12:
                return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
            if piv_row != col:
                aug[col], aug[piv_row] = aug[piv_row], aug[col]
            piv = aug[col][col]
            for j in range(2 * n):
                aug[col][j] /= piv
            for r in range(n):
                if r != col and abs(aug[r][col]) > 1e-15:
                    fac = aug[r][col]
                    for j in range(2 * n):
                        aug[r][j] -= fac * aug[col][j]
        return [row[n:] for row in aug]

    @staticmethod
    def _invert_3x3_matrix(m: List[List[float]]) -> List[List[float]]:
        """Exact 3x3 matrix inversion with ridge stabilization for Fisher Information covariance."""
        a = [[float(m[i][j]) + (1e-6 if i == j else 0.0) for j in range(3)] for i in range(3)]
        c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1]
        c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0])
        c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0]
        c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1])
        c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0]
        c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0])
        c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1]
        c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0])
        c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0]
        det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02
        if abs(det) < 1e-12:
            return [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        inv_det = 1.0 / det
        return [
            [c00 * inv_det, c10 * inv_det, c20 * inv_det],
            [c01 * inv_det, c11 * inv_det, c21 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ]

    @staticmethod
    def run_synthetic_parameter_recovery(
        n_samples: int = 240,
        random_seed: int = 42,
        n_coverage_trials: int = 20,
        n_null_reps: int = 100,
        n_permutations: int = 99,
    ) -> Dict[str, Any]:
        """
        Execute Synthetic Parameter Recovery, Fisher Information Sloppiness Diagnostic,
        95% Fisher CI Coverage Verification (theta only, excluding boundary kappa), Misspecified Generator Test,
        Scalar Temperature Baseline M_T comparison, Joint (theta, kappa) 4x4 FIM correlations,
        Self & Liang (1987) Null Size Check under H0: kappa*=0, and Norm-Preserving w-Permutation p_perm:
        1. Fixes inverse temperature beta = 1.0 and anchors DEADLOCK_WALKAWAY as reference utility U_ref = 0.
        2. Generates N synthetic scenarios with known true parameter vector:
           theta_true = [theta_loss=1.60, theta_mach=0.55, theta_closure=0.70].
        3. Reports Relative RMSE (||theta_hat - theta*||_2 / ||theta*||_2 < 0.25), per-parameter Bias,
           and empirical 95% Fisher CI coverage for theta across Monte Carlo trials.
        4. Compares the heuristic concept-graph coupling kappa > 0 (legacy name: joint Gibbs kappa) against BOTH H0: kappa=0 (Self & Liang mixture) AND the global
           scalar temperature baseline M_T: softmax(U^0 / tau), plus T_b sensitivity grid.
        """
        import random
        theta_true = [1.60, 0.55, 0.70]
        theta_norm = math.sqrt(sum(t * t for t in theta_true) / 3.0)

        def _branch_features(lev: float, asym: float, rep: float) -> List[List[float]]:
            c_lev = 2.0 * (lev - 0.50)
            c_asym = 2.0 * (asym - 0.45)
            c_rep = 2.0 * (rep - 0.50)
            f_accept = [-(1.35 * asym + 0.65 * c_rep), 0.55 * (1.0 - lev) - 0.45 * c_lev, -0.80 * c_asym]
            f_counter = [-0.45 * c_asym, 1.45 * (1.0 - lev) + 0.50 * c_rep, 0.55 * (1.0 - rep)]
            f_concess = [-0.85 * c_rep, 0.85 * c_lev, 1.45 * (1.0 - asym) - 0.40 * c_rep]
            f_deadlock = [0.0, 0.0, 0.0]
            return [f_accept, f_counter, f_concess, f_deadlock]

        def _probs_from_utils(utils: List[float]) -> List[float]:
            m_u = max(utils)
            exps = [math.exp(max(-700.0, u - m_u)) for u in utils]
            z = sum(exps) or 1.0
            return [e / z for e in exps]

        def _probs(feats: List[List[float]], th: List[float], shifts: Optional[List[float]] = None) -> List[float]:
            utils = [
                sum(f[d] * th[d] for d in range(3)) + (shifts[b] if shifts else 0.0)
                for b, f in enumerate(feats)
            ]
            return _probs_from_utils(utils)

        def _fit_mle(data_rows: List[Tuple[List[List[float]], int]]) -> Tuple[List[float], List[List[float]]]:
            X = np.asarray([r[0] for r in data_rows], dtype=float)
            y_arr = np.asarray([r[1] for r in data_rows], dtype=int)
            X_y = X[np.arange(len(data_rows)), y_arr]
            th = np.array([1.0, 0.3, 0.3], dtype=float)
            fim = np.zeros((3, 3), dtype=float)
            for step in range(55):
                utils = X @ th
                utils = utils - np.max(utils, axis=1, keepdims=True)
                exps = np.exp(np.maximum(-700.0, utils))
                pr = exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-12)
                mean_f = np.einsum("nb,nbd->nd", pr, X)
                grad = np.sum(X_y - mean_f, axis=0)
                diff = X - mean_f[:, None, :]
                fim = np.einsum("nb,nbi,nbj->ij", pr, diff, diff)
                inv_fim = ParameterRecoveryMixin._invert_3x3_matrix(fim.tolist())
                lr = 0.75 if step < 30 else 0.40
                for d in range(3):
                    step_d = sum(inv_fim[d][k] * float(grad[k]) for k in range(3))
                    th[d] += lr * max(-0.5, min(0.5, step_d))
            return th.tolist(), fim.tolist()

        def _simulate_dataset(seed_val: int, misspecified: bool = False) -> List[Tuple[List[List[float]], int]]:
            local_rng = random.Random(seed_val)
            rows: List[Tuple[List[List[float]], int]] = []
            for _ in range(max(60, n_samples)):
                lev = local_rng.uniform(0.10, 0.90)
                asym = local_rng.uniform(0.05, 0.85)
                rep = local_rng.uniform(0.10, 0.90)
                feats = _branch_features(lev, asym, rep)
                if misspecified:
                    nonlin_shift = [0.15 * (lev * asym), -0.10 * (rep ** 2), 0.12 * (lev * rep), 0.0]
                    probs = _probs(feats, theta_true, shifts=nonlin_shift)
                else:
                    probs = _probs(feats, theta_true)
                u_draw = local_rng.random()
                cum = 0.0
                chosen = 3
                for idx_b, pr in enumerate(probs):
                    cum += pr
                    if u_draw <= cum:
                        chosen = idx_b
                        break
                rows.append((feats, chosen))
            return rows

        primary_dataset = _simulate_dataset(random_seed, misspecified=False)
        theta_est, fim = _fit_mle(primary_dataset)
        inv_fim_primary = ParameterRecoveryMixin._invert_3x3_matrix(fim)
        se_vec = [math.sqrt(max(1e-8, inv_fim_primary[d][d])) for d in range(3)]

        rmse = math.sqrt(sum((theta_est[d] - theta_true[d]) ** 2 for d in range(3)) / 3.0)
        relative_rmse = rmse / max(theta_norm, 1e-6)
        bias_vec = [round(theta_est[d] - theta_true[d], 4) for d in range(3)]
        per_param_rel_error = {
            "loss_aversion": round(abs(theta_est[0] - theta_true[0]) / theta_true[0], 4),
            "machiavellianism": round(abs(theta_est[1] - theta_true[1]) / theta_true[1], 4),
            "need_for_closure": round(abs(theta_est[2] - theta_true[2]) / theta_true[2], 4),
        }

        # Monte Carlo 95% Fisher CI Empirical Coverage for theta only (excludes boundary parameter kappa >= 0)
        covered_hits = 0
        total_param_checks = 0
        trials = max(5, min(30, int(n_coverage_trials)))
        for t_idx in range(trials):
            ds_t = _simulate_dataset(random_seed + t_idx * 17, misspecified=False)
            th_t, fim_t = _fit_mle(ds_t)
            inv_t = ParameterRecoveryMixin._invert_3x3_matrix(fim_t)
            for d in range(3):
                se_d = math.sqrt(max(1e-8, inv_t[d][d]))
                if abs(th_t[d] - theta_true[d]) <= 1.96 * se_d:
                    covered_hits += 1
                total_param_checks += 1
        empirical_ci_coverage = round(covered_hits / max(1, total_param_checks), 4)

        # Misspecified generator stress test
        misspec_ds = _simulate_dataset(random_seed + 999, misspecified=True)
        th_misspec, _ = _fit_mle(misspec_ds)
        misspec_rmse = math.sqrt(sum((th_misspec[d] - theta_true[d]) ** 2 for d in range(3)) / 3.0)
        misspec_rel_rmse = round(misspec_rmse / max(theta_norm, 1e-6), 4)

        # Concept-graph coupling kappa identifiability (legacy name: joint Gibbs kappa), M_T Baseline, Joint (theta, kappa) FIM,
        # Self & Liang (1987) Null Size Check (kappa*=0), and Random w-Permutation p_perm
        g_vec_true = [1.15, -1.05, 0.75, 0.0]  # reference branch 3 (DEADLOCK) ≡ 0
        kappa_true = 1.10
        rng_k = random.Random(random_seed + 7)
        gibbs_data: List[Tuple[List[List[float]], float, int]] = []
        u0_gibbs: List[List[float]] = []

        def _marginal_gibbs_probs(
            feats: List[List[float]],
            th: List[float],
            kap: float,
            g_v: List[float],
            frust_act: float = 1.0,
        ) -> List[float]:
            eff_k = kap * frust_act
            p_plus = _probs(feats, th, shifts=[eff_k * g for g in g_v])
            p_minus = _probs(feats, th, shifts=[-eff_k * g for g in g_v])
            return [0.5 * (p_plus[b] + p_minus[b]) for b in range(4)]

        def _marginal_gibbs_probs_u0(
            u0_row: List[float],
            kap: float,
            g_v: List[float],
            frust_act: float,
        ) -> List[float]:
            eff_k = kap * frust_act
            p_plus = _probs_from_utils([u0_row[b] + eff_k * g_v[b] for b in range(4)])
            p_minus = _probs_from_utils([u0_row[b] - eff_k * g_v[b] for b in range(4)])
            return [0.5 * (p_plus[b] + p_minus[b]) for b in range(4)]

        for idx_g in range(max(120, n_samples)):
            lev = rng_k.uniform(0.10, 0.90)
            asym = rng_k.uniform(0.05, 0.85)
            rep = rng_k.uniform(0.10, 0.90)
            frust_act = 1.75 if (idx_g % 2 == 0) else 0.15
            feats = _branch_features(lev, asym, rep)
            u0_row = [sum(f[d] * theta_true[d] for d in range(3)) for f in feats]
            pr_g = _marginal_gibbs_probs_u0(u0_row, kappa_true, g_vec_true, frust_act)
            u_draw = rng_k.random()
            cum = 0.0
            chosen = 3
            for idx_b, pr in enumerate(pr_g):
                cum += pr
                if u_draw <= cum:
                    chosen = idx_b
                    break
            gibbs_data.append((feats, frust_act, chosen))
            u0_gibbs.append(u0_row)

        def _log_lik_gibbs_u0(kap: float, g_v: List[float]) -> float:
            ll_tot = 0.0
            for idx_r, (_, frust_act, y) in enumerate(gibbs_data):
                pr = _marginal_gibbs_probs_u0(u0_gibbs[idx_r], kap, g_v, frust_act)
                ll_tot += math.log(max(pr[y], 1e-12))
            return ll_tot

        ll_m0 = _log_lik_gibbs_u0(0.0, g_vec_true)
        best_kap = 0.0
        ll_m1 = ll_m0
        for k_grid in [0.05 * j for j in range(1, 35)]:
            ll_cand = _log_lik_gibbs_u0(k_grid, g_vec_true)
            if ll_cand > ll_m1:
                ll_m1 = ll_cand
                best_kap = k_grid

        lrt_lambda = max(0.0, 2.0 * (ll_m1 - ll_m0))
        p_self_liang = 1.0 if lrt_lambda <= 1e-9 else 0.5 * math.erfc(math.sqrt(lrt_lambda / 2.0))

        # Scalar Temperature Baseline M_T: softmax(U^0 / tau)
        best_tau = 1.0
        ll_mt = ll_m0
        for tau_cand in [0.35 + 0.05 * j for j in range(44)]:
            ll_t = 0.0
            for idx_r, (_, _, y) in enumerate(gibbs_data):
                pr_t = _probs_from_utils([u / tau_cand for u in u0_gibbs[idx_r]])
                ll_t += math.log(max(pr_t[y], 1e-12))
            if ll_t > ll_mt:
                ll_mt = ll_t
                best_tau = tau_cand

        lrt_vs_mt = round(2.0 * (ll_m1 - ll_mt), 4)
        beats_mt = bool(ll_m1 > ll_mt + 1e-6)

        # Joint 4x4 Empirical FIM for (theta_0, theta_1, theta_2, kappa) at kappa > 0
        kap_eval = max(0.25, best_kap)
        params_eval = [theta_true[0], theta_true[1], theta_true[2], kap_eval]
        eps_fd = 1e-4
        fim_joint = [[0.0] * 4 for _ in range(4)]
        for feats, frust_act, y in gibbs_data:
            score_i = [0.0] * 4
            for p_idx in range(4):
                p_plus = list(params_eval)
                p_minus = list(params_eval)
                p_plus[p_idx] += eps_fd
                p_minus[p_idx] -= eps_fd
                lp_plus = math.log(max(_marginal_gibbs_probs(feats, p_plus[:3], p_plus[3], g_vec_true, frust_act)[y], 1e-12))
                lp_minus = math.log(max(_marginal_gibbs_probs(feats, p_minus[:3], p_minus[3], g_vec_true, frust_act)[y], 1e-12))
                score_i[p_idx] = (lp_plus - lp_minus) / (2.0 * eps_fd)
            for a_idx in range(4):
                for b_idx in range(4):
                    fim_joint[a_idx][b_idx] += score_i[a_idx] * score_i[b_idx]
        cov_joint = ParameterRecoveryMixin._invert_square_matrix(fim_joint)
        sd_joint = [math.sqrt(max(1e-12, cov_joint[k][k])) for k in range(4)]
        theta_kappa_corr = {
            "loss_aversion_vs_kappa": round(cov_joint[0][3] / max(1e-12, sd_joint[0] * sd_joint[3]), 4),
            "machiavellianism_vs_kappa": round(cov_joint[1][3] / max(1e-12, sd_joint[1] * sd_joint[3]), 4),
            "need_for_closure_vs_kappa": round(cov_joint[2][3] / max(1e-12, sd_joint[2] * sd_joint[3]), 4),
        }

        # Self & Liang (1987) Null Size Check under H0: kappa* = 0
        eff_null_reps = max(20, int(n_null_reps))
        null_kap_grid = [0.0] + [0.1 * j for j in range(1, 16)]
        log_prob_null_table: List[List[List[float]]] = []
        base_probs_null = [_probs_from_utils(u0_row) for u0_row in u0_gibbs]
        for k_val in null_kap_grid:
            rows_k = []
            for idx_r, (_, frust_act, _) in enumerate(gibbs_data):
                pr_r = _marginal_gibbs_probs_u0(u0_gibbs[idx_r], k_val, g_vec_true, frust_act)
                rows_k.append([math.log(max(pr_r[b], 1e-12)) for b in range(4)])
            log_prob_null_table.append(rows_k)

        rng_null = random.Random(random_seed + 509)
        null_lambdas: List[float] = []
        zero_lambda_hits = 0
        type1_reject_005 = 0
        n_rows_g = len(gibbs_data)
        for _ in range(eff_null_reps):
            y_null: List[int] = []
            for idx_r in range(n_rows_g):
                u_draw = rng_null.random()
                cum = 0.0
                ch = 3
                for idx_b, pr in enumerate(base_probs_null[idx_r]):
                    cum += pr
                    if u_draw <= cum:
                        ch = idx_b
                        break
                y_null.append(ch)
            ll0_b = sum(log_prob_null_table[0][idx_r][y_null[idx_r]] for idx_r in range(n_rows_g))
            ll_best_b = ll0_b
            for k_idx in range(1, len(null_kap_grid)):
                ll_k = sum(log_prob_null_table[k_idx][idx_r][y_null[idx_r]] for idx_r in range(n_rows_g))
                if ll_k > ll_best_b:
                    ll_best_b = ll_k
            lam_b = max(0.0, 2.0 * (ll_best_b - ll0_b))
            null_lambdas.append(lam_b)
            if lam_b <= 1e-7:
                zero_lambda_hits += 1
            p_b = 1.0 if lam_b <= 1e-9 else 0.5 * math.erfc(math.sqrt(lam_b / 2.0))
            if p_b < 0.05:
                type1_reject_005 += 1

        lam_sorted = sorted(null_lambdas)
        b_null = len(lam_sorted)
        # Exact Kolmogorov-Smirnov supremum sup_x |F_n(x) - F_0(x)| respecting the point mass at x = 0
        # At x = 0: F_0(0-) = F_n(0-) = 0, F_0(0) = 0.50, F_n(0) = #{lambda == 0} / B
        ks_stat = abs((zero_lambda_hits / b_null) - 0.5)
        for idx_l, lx in enumerate(lam_sorted):
            if lx <= 1e-7:
                continue
            f0_x = 0.5 + 0.5 * math.erf(math.sqrt(lx / 2.0))
            ks_stat = max(ks_stat, abs(((idx_l + 1) / b_null) - f0_x), abs((idx_l / b_null) - f0_x))

        null_size_summary = {
            "n_null_replications": eff_null_reps,
            "kappa_null": 0.0,
            "zero_lambda_fraction": round(zero_lambda_hits / eff_null_reps, 4),
            "empirical_type1_error_at_005": round(type1_reject_005 / eff_null_reps, 4),
            "ks_statistic_vs_self_liang": round(ks_stat, 4),
            "theoretical_self_liang_zero_fraction": 0.50,
            "theoretical_alpha": 0.05,
        }

        # Unbiased Full-Sphere Random w-Permutation Null Distribution (NO cosine truncation bias)
        eff_perms = max(20, int(n_permutations))
        rng_perm = random.Random(random_seed + 881)
        g_true_3 = g_vec_true[:3]
        g_norm_3 = math.sqrt(sum(v * v for v in g_true_3))
        perm_vectors: List[List[float]] = []
        cos_abs_list: List[float] = []
        while len(perm_vectors) < eff_perms:
            raw_v = [rng_perm.gauss(0.0, 1.0) for _ in range(3)]
            r_norm = math.sqrt(sum(v * v for v in raw_v))
            if r_norm < 1e-9:
                continue
            scaled = [v * (g_norm_3 / r_norm) for v in raw_v]
            cos_sim = abs(sum(scaled[j] * g_true_3[j] for j in range(3)) / max(g_norm_3 * g_norm_3, 1e-9))
            cos_abs_list.append(cos_sim)
            perm_vectors.append([scaled[0], scaled[1], scaled[2], 0.0])

        perm_lambdas: List[float] = []
        for g_perm in perm_vectors:
            ll_p1 = max(_log_lik_gibbs_u0(0.05 * j, g_perm) for j in range(0, 30))
            perm_lambdas.append(max(0.0, 2.0 * (ll_p1 - ll_m0)))
        mean_perm_lambda = sum(perm_lambdas) / max(1, len(perm_lambdas))
        w_perm_p_value = (1 + sum(1 for lp in perm_lambdas if lp >= lrt_lambda - 1e-9)) / (len(perm_lambdas) + 1)

        # Dose-response Pearson correlation between |cos(w_perm, w_true)| and Lambda_perm
        mean_c = sum(cos_abs_list) / len(cos_abs_list)
        mean_lp = mean_perm_lambda
        cov_cl = sum((c - mean_c) * (lp - mean_lp) for c, lp in zip(cos_abs_list, perm_lambdas))
        sd_c = math.sqrt(sum((c - mean_c) ** 2 for c in cos_abs_list))
        sd_lp = math.sqrt(sum((lp - mean_lp) ** 2 for lp in perm_lambdas))
        cos_lambda_corr = round(cov_cl / max(1e-12, sd_c * sd_lp), 4) if (sd_c > 1e-9 and sd_lp > 1e-9) else 0.0

        # 3x3 Model Recovery Confusion Matrix across generators {M0, M_T, E2} via BIC
        tau_fit_grid = [0.45 + 0.10 * j for j in range(18)]
        kap_fit_grid = [0.05 * j for j in range(1, 32)]
        log_tab_m0 = [[math.log(max(p, 1e-12)) for p in _probs_from_utils(u0_row)] for u0_row in u0_gibbs]
        log_tab_mt = [
            [
                [math.log(max(p, 1e-12)) for p in _probs_from_utils([u / tau_v for u in u0_row])]
                for u0_row in u0_gibbs
            ]
            for tau_v in tau_fit_grid
        ]
        log_tab_e2 = [
            [
                [math.log(max(p, 1e-12)) for p in _marginal_gibbs_probs_u0(u0_gibbs[idx_r], kv, g_vec_true, gibbs_data[idx_r][1])]
                for idx_r in range(n_rows_g)
            ]
            for kv in kap_fit_grid
        ]
        gen_probs = {
            "M0": [_probs_from_utils(u0_row) for u0_row in u0_gibbs],
            "M_T": [_probs_from_utils([u / 1.65 for u in u0_row]) for u0_row in u0_gibbs],
            "E2": [_marginal_gibbs_probs_u0(u0_gibbs[idx_r], 1.10, g_vec_true, gibbs_data[idx_r][1]) for idx_r in range(n_rows_g)],
        }
        confusion_counts: Dict[str, Dict[str, int]] = {
            gm: {"M0": 0, "M_T": 0, "E2": 0} for gm in ["M0", "M_T", "E2"]
        }
        rng_cm = random.Random(random_seed + 1237)
        bic_pen = math.log(max(2, n_rows_g))
        cm_trials_per_gen = 15
        for gen_name in ["M0", "M_T", "E2"]:
            p_rows_gen = gen_probs[gen_name]
            for _ in range(cm_trials_per_gen):
                y_cm: List[int] = []
                for idx_r in range(n_rows_g):
                    u_draw = rng_cm.random()
                    cum = 0.0
                    ch = 3
                    for idx_b, pr in enumerate(p_rows_gen[idx_r]):
                        cum += pr
                        if u_draw <= cum:
                            ch = idx_b
                            break
                    y_cm.append(ch)
                ll0_c = sum(log_tab_m0[idx_r][y_cm[idx_r]] for idx_r in range(n_rows_g))
                llmt_c = max(sum(tab[idx_r][y_cm[idx_r]] for idx_r in range(n_rows_g)) for tab in log_tab_mt)
                lle2_c = max(sum(tab[idx_r][y_cm[idx_r]] for idx_r in range(n_rows_g)) for tab in log_tab_e2)
                bics = {
                    "M0": -2.0 * ll0_c,
                    "M_T": -2.0 * llmt_c + bic_pen,
                    "E2": -2.0 * lle2_c + bic_pen,
                }
                winner = min(bics, key=bics.get)
                confusion_counts[gen_name][winner] += 1

        correct_cm = sum(confusion_counts[gm][gm] for gm in ["M0", "M_T", "E2"])
        total_cm = 3 * cm_trials_per_gen
        e2_false_win_on_mt = round(confusion_counts["M_T"]["E2"] / cm_trials_per_gen, 4)

        # Frustrated vs. Harary-Balanced Counterfactual Comparison (E2_BAL) on canonical concept graph
        from who.engine.simulator import Simulator
        from who.vault.graph_analytics import GraphAnalytics
        sim_tmp = Simulator.__new__(Simulator)
        field_ex = sim_tmp._evaluate_scenario_external_fields_and_commitments(
            "Negotiation proposal with governance parity.", {}, {}
        )
        c_nodes = field_ex["canonical_nodes"]
        c_edges = field_ex["couplings_J"]
        m_ex = len(c_nodes)
        nidx_ex = {n: idx for idx, n in enumerate(c_nodes)}
        l_frust = [[0.0] * m_ex for _ in range(m_ex)]
        for u, v, jv in c_edges:
            i_u, i_v = nidx_ex[u], nidx_ex[v]
            l_frust[i_u][i_u] += abs(jv)
            l_frust[i_v][i_v] += abs(jv)
            l_frust[i_u][i_v] -= jv
            l_frust[i_v][i_u] -= jv
        frust_lams = GraphAnalytics._symmetric_eigenvalues(l_frust)
        bal_ex = GraphAnalytics.construct_harary_balanced_counterfactual(c_nodes, c_edges)
        ex_u = {"REJECT_AND_COUNTER": 0.4, "STRATEGIC_CONCESSION": 0.1, "SUBGAME_EQUILIBRIUM_ACCEPT": 0.45, "DEADLOCK_WALKAWAY": 0.25}
        gibbs_frust_ex = sim_tmp._compute_centered_joint_gibbs_coupling(ex_u, 3.0, 0.60, field_ex, 0.65, use_balanced_counterfactual=False)
        gibbs_bal_ex = sim_tmp._compute_centered_joint_gibbs_coupling(ex_u, 3.0, 0.60, field_ex, 0.65, use_balanced_counterfactual=True)

        # Belief temperature T_b sensitivity diagnostic (fixed prior T_b=0.65, not peak-picked)
        tb_sensitivity_grid = []
        for tb_val in [0.35, 0.65, 1.0, 1.5]:
            tanh_resp = math.tanh(0.80 / tb_val)
            sigma_proxy = 1.0 / (math.cosh(0.45 / tb_val) ** 2)
            tb_sensitivity_grid.append({
                "belief_temperature_Tb": tb_val,
                "spin_susceptibility_sech2_proxy": round(sigma_proxy, 4),
                "mean_field_tanh_response": round(tanh_resp, 4),
                "is_default_frozen_prior": abs(tb_val - 0.65) < 1e-6,
            })

        fim_eigs = GraphAnalytics._symmetric_eigenvalues(fim)
        lam_min = max(1e-6, fim_eigs[0]) if fim_eigs else 1.0
        lam_max = max(1e-6, fim_eigs[-1]) if fim_eigs else 1.0
        condition_number = round(lam_max / lam_min, 2)

        return {
            "identifiability_constraint": "beta=1.0 fixed, U_deadlock=0.0 reference-anchored, g_hat_centered",
            "n_samples": len(primary_dataset),
            "n_coverage_trials": trials,
            "total_ci_intervals_checked": total_param_checks,
            "fisher_ci_95_scope": "theta_only_excludes_boundary_kappa",
            "theta_true": {"loss_aversion": theta_true[0], "machiavellianism": theta_true[1], "need_for_closure": theta_true[2]},
            "theta_mle_recovered": {
                "loss_aversion": round(theta_est[0], 3),
                "machiavellianism": round(theta_est[1], 3),
                "need_for_closure": round(theta_est[2], 3),
            },
            "parameter_standard_errors": {
                "loss_aversion": round(se_vec[0], 4),
                "machiavellianism": round(se_vec[1], 4),
                "need_for_closure": round(se_vec[2], 4),
            },
            "parameter_bias": {
                "loss_aversion": bias_vec[0],
                "machiavellianism": bias_vec[1],
                "need_for_closure": bias_vec[2],
            },
            "per_parameter_relative_error": per_param_rel_error,
            "recovery_rmse": round(rmse, 4),
            "relative_rmse": round(relative_rmse, 4),
            "fisher_ci_95_empirical_coverage_rate": empirical_ci_coverage,
            "fisher_information_eigenvalues": [round(x, 3) for x in fim_eigs],
            "sloppiness_condition_number_kappa": condition_number,
            "misspecified_generator_test": {
                "misspecified_rmse": round(misspec_rmse, 4),
                "misspecified_relative_rmse": misspec_rel_rmse,
                "graceful_degradation_verified": bool(misspec_rel_rmse < 0.45),
            },
            "joint_gibbs_kappa_lrt": {
                "kappa_true": kappa_true,
                "kappa_mle_recovered": round(best_kap, 3),
                "lrt_statistic_lambda": round(lrt_lambda, 4),
                "asymptotic_null_distribution": "0.5 * chi2_0 + 0.5 * chi2_1 (Self & Liang, 1987)",
                "self_liang_p_value": round(p_self_liang, 6),
                "scalar_temperature_MT_tau": round(best_tau, 3),
                "scalar_temperature_MT_log_likelihood": round(ll_mt, 4),
                "joint_gibbs_M1_log_likelihood": round(ll_m1, 4),
                "lrt_vs_temperature_MT": lrt_vs_mt,
                "non_nested_log_lik_diff_vs_MT": round(ll_m1 - ll_mt, 4),
                "non_nested_warning": "M_T and E2 are non-nested extensions of M0 (evaluated with fixed theta_true); chi2 asymptotics do not apply.",
                "beats_temperature_only_baseline_MT": beats_mt,
                "theta_kappa_fim_correlations": theta_kappa_corr,
                "self_liang_null_size_check": null_size_summary,
                "w_permutation_count": len(perm_lambdas),
                "w_permutation_is_unbiased_full_sphere": True,
                "w_permutation_null_mean_lambda": round(mean_perm_lambda, 4),
                "w_permutation_p_value": round(w_perm_p_value, 4),
                "w_permutation_p_floor": round(1.0 / (len(perm_lambdas) + 1), 4),
                "cos_vs_lambda_dose_response_corr": cos_lambda_corr,
                "beats_w_permutation_null": bool(w_perm_p_value < 0.05),
                "model_recovery_confusion_matrix": {
                    "trials_per_generator": cm_trials_per_gen,
                    "matrix": confusion_counts,
                    "E2_false_win_rate_on_MT_data": e2_false_win_on_mt,
                    "overall_recovery_accuracy": round(correct_cm / total_cm, 4),
                },
                "frustrated_vs_balanced_counterfactual": {
                    "frustrated_signed_lambda_min": round(max(0.0, float(frust_lams[0])), 6) if frust_lams else 0.0,
                    "balanced_signed_lambda_min": bal_ex["balanced_signed_lambda_min"],
                    "flipped_bonds_count": bal_ex["flipped_bonds_count"],
                    "frustrated_tr_Sigma": gibbs_frust_ex["frustration_covariance_trace_trSigma"],
                    "balanced_tr_Sigma": gibbs_bal_ex["frustration_covariance_trace_trSigma"],
                    "dimensionless_temperature_Tb_over_meanJ": gibbs_frust_ex["dimensionless_temperature_Tb_over_meanJ"],
                },
                "t_b_sensitivity_grid": tb_sensitivity_grid,
            },
            "is_identifiable": bool(
                relative_rmse < 0.25
                and condition_number < 100.0
                and empirical_ci_coverage >= 0.80
            ),
        }
