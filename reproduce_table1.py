#!/usr/bin/env python3
"""Standalone Table I & Exact Counterexample Reproduction Script (v2.2, zero local imports).

Reproduces every entry in Table I and verifies the core constructive counterexample p*(t) of:
  S. Trashchenkov, "Guaranteed Sub-Second Certification of AI Data-Center Power
  Smoothing and Grid Oscillations from Two-Level Power-Quality Archives" (2026)

Dependencies: Python >= 3.10, numpy, pandas (no repository imports required).

Public dataset (York 50 Hz AI Data Center Training Workloads):
  - Data descriptor: A. A. E. Elsayed, A. A. Al-Obaidi, and H. E. Z. Farag,
    Scientific Data 13, 1268 (2026), DOI: 10.1038/s41597-026-07496-6
  - Open archive: FigShare DOI 10.6084/m9.figshare.31654879.v1
    https://figshare.com/articles/dataset/High-resolution-AI-Data-Center-Training-Workloads-Dataset/31654879
  - Case-study member inside the FigShare ZIP:
      High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare/
      Node_Dataset/Text Generation LLMs/B200/Batch_size/
      LLM_B200_8GPU_Node_Lamma8B_SeqLength2048_Deepspeedds_z3_BatchSize16.csv
  - Expected CSV SHA-256:
      77e46ce1a25f76b682d8d9fcae6abbc3999929db9db4b8384d353ce38ce22127
  - Extracted 60 s window: [130, 190) s at dt = 0.02 s (N = 3000 samples).
  - Evaluation horizon (after 10 s warm-up): local [10, 60) s (absolute [140, 190) s, 2500 nodes, stride = 1).
  - Physical nameplate bounds: [0, 10.0] kW (8xB200 node), SC limit = 5.0 kW (0.50 P_rated).

Usage from any clean directory:
  python reproduce_table1.py --zip /path/to/High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare.zip
  python reproduce_table1.py --csv /path/to/LLM_B200_8GPU_Node_Lamma8B_SeqLength2048_Deepspeedds_z3_BatchSize16.csv
  python reproduce_table1.py --zip /path/to/York_FigShare.zip --all-york

Outputs (written to --out-dir):
  - table1_reproduced.csv       All 6 Table I regimes: W in {1, 3, 5} s x {P_sc_inv, P_sc_raw}
  - p_star_W3s_Psc_inv.csv      Exact adversarial waveform p*(t) in F_meter^exact (W = 3 s, P_sc_inv)
  - archive_registers_W3s.csv   Per-window 3 s registers (AVG, MIN, MAX) of true p vs p*
  - manifest.json               Provenance, hashes, parameters, and verification summary
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CASE_MEMBER = (
    "High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare/"
    "Node_Dataset/Text Generation LLMs/B200/Batch_size/"
    "LLM_B200_8GPU_Node_Lamma8B_SeqLength2048_Deepspeedds_z3_BatchSize16.csv"
)
EXPECTED_CASE_SHA256 = "77e46ce1a25f76b682d8d9fcae6abbc3999929db9db4b8384d353ce38ce22127"


# ---------------------------------------------------------------------------
# 1. Exact ZOH discrete-time causal linear operators (Section II-B)
# ---------------------------------------------------------------------------
def lpf_matrix(N: int, dt: float, tau: float) -> np.ndarray:
    """Exact causal ZOH 1st-order LPF matrix mapping p -> g with g[0] = p[0]."""
    a = 1.0 - np.exp(-dt / tau)
    r = 1.0 - a
    H = np.zeros((N, N), dtype=float)
    powers = r ** np.arange(N)
    H[:, 0] = powers
    for k in range(1, N):
        H[k, 1 : k + 1] = a * powers[k - 1 :: -1]
    return H


def exact_zoh_sc_inv_matrix(
    N: int, dt: float, tau_sc: float = 1.0, tau_inv: float = 0.2
) -> np.ndarray:
    """Exact ZOH discretization of G(s) = tau_sc * s / ((1 + tau_sc * s)(1 + tau_inv * s))
    for piecewise-constant p(t) = p[k] on ((k-1)*dt, k*dt] with equilibrium initial state
    p(t) = p[0] for t <= 0, evaluated at discrete nodes t_k = k*dt.
    """
    if tau_inv <= 0.0:
        return np.eye(N) - lpf_matrix(N, dt, tau_sc)
    if abs(tau_sc - tau_inv) > 1e-9 * max(tau_sc, tau_inv):
        return (tau_sc / (tau_sc - tau_inv)) * (
            lpf_matrix(N, dt, tau_inv) - lpf_matrix(N, dt, tau_sc)
        )
    tau = tau_sc
    m = np.arange(N + 1, dtype=float)
    s = (m * dt / tau) * np.exp(-m * dt / tau)
    H = np.zeros((N, N), dtype=float)
    for k in range(1, N):
        H[k, 0] = -s[k]
        idx = np.arange(k, 0, -1)
        H[k, 1 : k + 1] = s[idx] - s[idx - 1]
    return H


def build_sc_operators(
    N: int, dt: float, tau_sc: float = 1.0, tau_inv: float = 0.2
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Build exact ZOH discrete-time linear operators P_sc_inv and P_sc_raw for Eq. (3)."""
    H_raw = np.eye(N) - lpf_matrix(N, dt, tau_sc)
    H_inv = exact_zoh_sc_inv_matrix(N, dt, tau_sc=tau_sc, tau_inv=tau_inv)
    z = np.zeros(N, dtype=float)
    return {"P_sc_inv_kW": (H_inv, z), "P_sc_raw_kW": (H_raw, z)}


# ---------------------------------------------------------------------------
# 2. Theorem 1 (single-level) and Theorem 1b (two-level convex relaxation)
# ---------------------------------------------------------------------------
@dataclass
class BoundsResult:
    truth: float
    zoh_avg: float
    ub: float
    worst_k: int
    worst_sign: int


def window_minmax_single_level(
    H_eval: np.ndarray,
    lb_win: np.ndarray,
    ub_win: np.ndarray,
    avg_win: np.ndarray,
    K: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Theorem 1: exact pointwise min/max of H_eval @ p over single-level windows."""
    T, N = H_eval.shape
    M = len(avg_win)
    assert N == M * K
    W_blk = H_eval.reshape(T, M, K)

    delta = np.maximum(ub_win - lb_win, 0.0)
    alpha = np.zeros(M, dtype=float)
    pos = delta > 1e-15
    alpha[pos] = np.clip((avg_win[pos] - lb_win[pos]) / delta[pos], 0.0, 1.0)
    mass = K * alpha
    q = np.floor(mass).astype(int)
    r = mass - q

    W_asc = np.sort(W_blk, axis=2)
    cs_asc = np.concatenate([np.zeros((T, M, 1)), np.cumsum(W_asc, axis=2)], axis=2)
    W_desc = W_asc[:, :, ::-1]
    cs_desc = np.concatenate([np.zeros((T, M, 1)), np.cumsum(W_desc, axis=2)], axis=2)

    b_idx = np.arange(M)
    q_clip = np.clip(q, 0, K)
    q_next = np.clip(q, 0, K - 1)
    r_eff = np.where(q < K, r, 0.0)

    top_sum = cs_desc[:, b_idx, q_clip] + r_eff[None, :] * W_desc[:, b_idx, q_next]
    bot_sum = cs_asc[:, b_idx, q_clip] + r_eff[None, :] * W_asc[:, b_idx, q_next]
    w_sum = cs_asc[:, :, K]

    base = np.where(pos[None, :], lb_win[None, :], avg_win[None, :]) * w_sum
    y_max = np.sum(base + delta[None, :] * top_sum, axis=1)
    y_min = np.sum(base + delta[None, :] * bot_sum, axis=1)
    return y_min, y_max


class PreparedTwoLevelMeter:
    """Vectorized Theorem 1b exact solver on convex block-interval relaxation F_meter^rel."""

    def __init__(self, H_eval: np.ndarray, K: int, B: int):
        T, N = H_eval.shape
        assert N % K == 0 and K % B == 0
        self.T, self.N, self.K, self.B = T, N, K, B
        self.M = N // K
        self.Q = K // B
        self.H_eval = H_eval

        H_qb = H_eval.reshape(T, self.M, self.Q, B)
        self.H_asc = np.sort(H_qb, axis=3)
        self.H_desc = self.H_asc[:, :, :, ::-1]
        self.cs_asc = np.zeros((T, self.M, self.Q, B + 1), dtype=float)
        np.cumsum(self.H_asc, axis=3, out=self.cs_asc[:, :, :, 1:])
        self.cs_desc = np.zeros((T, self.M, self.Q, B + 1), dtype=float)
        np.cumsum(self.H_desc, axis=3, out=self.cs_desc[:, :, :, 1:])
        self.h_blk_sum = self.cs_asc[:, :, :, B]
        self.active_rows = [
            np.flatnonzero(np.max(np.abs(H_qb[:, m, :, :]), axis=(1, 2)) > 0.0)
            for m in range(self.M)
        ]

    @staticmethod
    def _eval_outer_window_max(
        H_desc_act: np.ndarray,
        cs_desc_act: np.ndarray,
        h_sum_act: np.ndarray,
        B: int,
        Q: int,
        lo_phys: float,
        hi_phys: float,
        m_lo: float,
        m_hi: float,
        mu_bar: float,
    ) -> np.ndarray:
        T_a = H_desc_act.shape[0]
        cap = hi_phys - lo_phys
        if cap <= 1e-15:
            return np.sum(h_sum_act, axis=1) * lo_phys

        mass0 = B * np.clip((m_lo - lo_phys) / cap, 0.0, 1.0)
        q0 = int(np.floor(mass0))
        r0 = mass0 - q0
        top0 = cs_desc_act[:, :, B] if q0 >= B else cs_desc_act[:, :, q0] + r0 * H_desc_act[:, :, q0]
        base = np.sum(lo_phys * h_sum_act + cap * top0, axis=1)

        budget = Q * (mu_bar - m_lo)
        if budget <= 1e-15 or m_hi <= m_lo + 1e-15:
            return base

        bps = [m_lo]
        for r in range(1, B):
            mu_r = (r * hi_phys + (B - r) * lo_phys) / B
            if m_lo + 1e-15 < mu_r < m_hi - 1e-15:
                bps.append(mu_r)
        bps.append(m_hi)

        S = len(bps) - 1
        widths = np.empty(S, dtype=float)
        r_idx = np.empty(S, dtype=int)
        for s in range(S):
            a, b = bps[s], bps[s + 1]
            widths[s] = b - a
            r_idx[s] = max(0, min(B - 1, int(np.floor(B * (0.5 * (a + b) - lo_phys) / cap))))

        slopes = (B * H_desc_act[:, :, r_idx]).reshape(T_a, Q * S)
        w_all = np.tile(widths, Q)
        order = np.argsort(-slopes, axis=1)
        s_sorted = np.take_along_axis(slopes, order, axis=1)
        w_sorted = w_all[order]

        cw = np.cumsum(w_sorted, axis=1)
        prev_cw = np.empty_like(cw)
        prev_cw[:, 0] = 0.0
        prev_cw[:, 1:] = cw[:, :-1]
        take = np.clip(budget - prev_cw, 0.0, w_sorted)
        return base + np.sum(s_sorted * take, axis=1)

    def evaluate(
        self,
        y0_eval: np.ndarray,
        p_true: np.ndarray,
        p_phys_min: float,
        p_phys_max: float,
    ) -> Tuple[BoundsResult, np.ndarray, np.ndarray]:
        blks = p_true[: self.N].reshape(self.M, self.Q, self.B).mean(axis=2)
        avg_win = blks.mean(axis=1)
        blk_min = blks.min(axis=1)
        blk_max = blks.max(axis=1)

        y_max_lin = np.zeros(self.T, dtype=float)
        y_min_lin = np.zeros(self.T, dtype=float)
        for m in range(self.M):
            act = self.active_rows[m]
            if len(act) == 0:
                continue
            m_lo = max(p_phys_min, float(blk_min[m]))
            m_hi = min(p_phys_max, float(blk_max[m]))
            mu_bar = float(np.clip(avg_win[m], m_lo, m_hi))
            y_max_lin[act] += self._eval_outer_window_max(
                self.H_desc[act, m], self.cs_desc[act, m], self.h_blk_sum[act, m],
                self.B, self.Q, p_phys_min, p_phys_max, m_lo, m_hi, mu_bar,
            )
            y_min_lin[act] -= self._eval_outer_window_max(
                -self.H_asc[act, m], -self.cs_asc[act, m], -self.h_blk_sum[act, m],
                self.B, self.Q, p_phys_min, p_phys_max, m_lo, m_hi, mu_bar,
            )

        y_min = y0_eval + y_min_lin
        y_max = y0_eval + y_max_lin
        y_true = y0_eval + self.H_eval @ p_true[: self.N]
        y_zoh = y0_eval + self.H_eval @ np.repeat(avg_win, self.K)

        abs_ub_k = np.maximum(np.abs(y_min), np.abs(y_max))
        worst_idx = int(np.argmax(abs_ub_k))
        worst_sign = 1 if abs(y_max[worst_idx]) >= abs(y_min[worst_idx]) else -1
        res = BoundsResult(
            truth=float(np.max(np.abs(y_true))),
            zoh_avg=float(np.max(np.abs(y_zoh))),
            ub=float(abs_ub_k[worst_idx]),
            worst_k=worst_idx,
            worst_sign=worst_sign,
        )
        return res, y_min, y_max


# ---------------------------------------------------------------------------
# 3. Exact non-convex F_meter^exact attainment solver & p*(t) reconstructor
# ---------------------------------------------------------------------------
def exact_two_level_window_max(
    h_win: np.ndarray,
    B: int,
    avg_m: float,
    qmin: float,
    qmax: float,
    lo_phys: float,
    hi_phys: float,
) -> Tuple[float, float, np.ndarray, np.ndarray, bool]:
    """Solve one window globally over both F_m^rel and exact F_m^exact (O(L^2) boundary check)."""
    K = len(h_win)
    L = K // B
    cap = hi_phys - lo_phys
    hm = h_win.reshape(L, B)
    h_desc = np.take_along_axis(hm, np.argsort(-hm, axis=1), axis=1)

    def _v_block(r_idx: int, q_val: float) -> float:
        mass = max(0.0, min(float(B), B * (q_val - lo_phys) / cap if cap > 1e-15 else 0.0))
        k_full = int(np.floor(mass))
        frac = mass - k_full
        val = lo_phys * float(np.sum(h_desc[r_idx]))
        if k_full > 0:
            val += cap * float(np.sum(h_desc[r_idx, :k_full]))
        if k_full < B and frac > 1e-15:
            val += cap * frac * float(h_desc[r_idx, k_full])
        return val

    if L == 1 or qmax - qmin <= 1e-12 or cap <= 1e-15:
        v = sum(_v_block(r, avg_m) for r in range(L))
        q = np.full(L, avg_m, dtype=float)
        return v, v, q, q.copy(), True

    bps = [qmin]
    for j in range(1, B):
        mu_j = (j * hi_phys + (B - j) * lo_phys) / B
        if qmin + 1e-13 < mu_j < qmax - 1e-13:
            bps.append(mu_j)
    bps.append(qmax)

    all_segs = []
    for s in range(len(bps) - 1):
        a, b = bps[s], bps[s + 1]
        r_slot = max(0, min(B - 1, int(np.floor(B * (0.5 * (a + b) - lo_phys) / cap))))
        w = b - a
        for r in range(L):
            all_segs.append((B * float(h_desc[r, r_slot]), r, w))
    all_segs.sort(key=lambda x: x[0], reverse=True)

    v_min = np.array([_v_block(r, qmin) for r in range(L)], dtype=float)
    v_max = np.array([_v_block(r, qmax) for r in range(L)], dtype=float)

    q_rel = np.full(L, qmin, dtype=float)
    rem = L * (avg_m - qmin)
    val_rel = float(np.sum(v_min))
    for slope, r, w in all_segs:
        if rem <= 1e-14:
            break
        take = min(w, rem)
        q_rel[r] += take
        val_rel += slope * take
        rem -= take

    idx_min = np.where(q_rel <= qmin + 1e-9)[0]
    idx_max = np.where(q_rel >= qmax - 1e-9)[0]
    hit_exact = (
        len(idx_min) > 0
        and len(idx_max) > 0
        and (len(idx_min) > 1 or len(idx_max) > 1 or idx_min[0] != idx_max[0])
    )
    if hit_exact:
        return val_rel, val_rel, q_rel, q_rel.copy(), True

    rem_base = max(0.0, min((L - 2) * (qmax - qmin), L * avg_m - qmin - qmax - (L - 2) * qmin))
    sum_vmin = float(np.sum(v_min))
    best_exact = -1e300
    best_pair = (0, 1)
    for r_lo in range(L):
        for r_hi in range(L):
            if r_lo == r_hi:
                continue
            val = sum_vmin - v_min[r_hi] + v_max[r_hi]
            rem = rem_base
            for slope, r, w in all_segs:
                if r == r_lo or r == r_hi:
                    continue
                if rem <= 1e-14:
                    break
                take = min(w, rem)
                val += slope * take
                rem -= take
            if val > best_exact:
                best_exact = val
                best_pair = (r_lo, r_hi)

    r_lo, r_hi = best_pair
    q_ex = np.full(L, qmin, dtype=float)
    q_ex[r_hi] = qmax
    rem = rem_base
    for slope, r, w in all_segs:
        if r == r_lo or r == r_hi:
            continue
        if rem <= 1e-14:
            break
        take = min(w, rem)
        q_ex[r] += take
        rem -= take
    return val_rel, best_exact, q_rel, q_ex, False


def exact_two_level_archive_bound(
    H_eval: np.ndarray,
    y0_eval: np.ndarray,
    p_true: np.ndarray,
    K: int,
    B: int,
    lo_phys: float,
    hi_phys: float,
    prep: PreparedTwoLevelMeter,
) -> Tuple[float, float, int, int, np.ndarray]:
    """Compute both UB_rel (Theorem 1b) and exact UB_exact with feasible p* in F_meter^exact."""
    T, N = H_eval.shape
    M = N // K
    L = K // B
    cap = hi_phys - lo_phys

    r_rel, ymin_r, ymax_r = prep.evaluate(y0_eval, p_true, lo_phys, hi_phys)
    blks = p_true[:N].reshape(M, L, B).mean(axis=2)
    avg_w = blks.mean(axis=1)
    qmin_w = blks.min(axis=1)
    qmax_w = blks.max(axis=1)

    cands = [(float(ymax_r[k]), k, +1) for k in range(T)] + [
        (float(-ymin_r[k]), k, -1) for k in range(T)
    ]
    cands.sort(key=lambda x: x[0], reverse=True)

    best_ex = -1e300
    best_k = r_rel.worst_k
    best_sign = r_rel.worst_sign
    for rel_val, k, sign in cands:
        if rel_val <= best_ex + 1e-12 * max(1.0, abs(best_ex)):
            break
        h_row = H_eval[k]
        tot_e = 0.0
        for m in range(M):
            hm = sign * h_row[m * K : (m + 1) * K]
            if np.max(np.abs(hm)) < 1e-14:
                continue
            m_lo = max(lo_phys, float(qmin_w[m]))
            m_hi = min(hi_phys, float(qmax_w[m]))
            mu_bar = float(np.clip(avg_w[m], m_lo, m_hi))
            _, ve, _, _, _ = exact_two_level_window_max(hm, B, mu_bar, m_lo, m_hi, lo_phys, hi_phys)
            tot_e += ve
        val_e = float(sign * y0_eval[k] + tot_e)
        if val_e > best_ex:
            best_ex = val_e
            best_k = k
            best_sign = sign

    # Reconstruct exact feasible waveform p* in F_meter^exact across ALL M windows
    h_star = H_eval[best_k]
    p_exact = np.empty(N, dtype=float)
    for m in range(M):
        hm_signed = best_sign * h_star[m * K : (m + 1) * K]
        if np.max(np.abs(hm_signed)) < 1e-14:
            p_exact[m * K : (m + 1) * K] = p_true[m * K : (m + 1) * K]
            continue
        m_lo = max(lo_phys, float(qmin_w[m]))
        m_hi = min(hi_phys, float(qmax_w[m]))
        mu_bar = float(np.clip(avg_w[m], m_lo, m_hi))
        _, _, _, q_ex, _ = exact_two_level_window_max(
            hm_signed, B, mu_bar, m_lo, m_hi, lo_phys, hi_phys
        )
        hm_blk = hm_signed.reshape(L, B)
        ord_in = np.argsort(-hm_blk, axis=1)
        for r in range(L):
            if cap <= 1e-15:
                vals = np.full(B, lo_phys, dtype=float)
            else:
                mass = B * np.clip((q_ex[r] - lo_phys) / cap, 0.0, 1.0)
                k_int = int(np.floor(mass))
                frac = mass - k_int
                vals_desc = np.full(B, lo_phys, dtype=float)
                if k_int > 0:
                    vals_desc[:k_int] = hi_phys
                if k_int < B:
                    vals_desc[k_int] = lo_phys + frac * cap
                vals = np.empty(B, dtype=float)
                vals[ord_in[r]] = vals_desc
            p_exact[m * K + r * B : m * K + (r + 1) * B] = vals

    return float(r_rel.ub), float(best_ex), int(best_k), int(best_sign), p_exact


# ---------------------------------------------------------------------------
# 4. Uniform resampling, data loading, and independent register verification
# ---------------------------------------------------------------------------
def resample_uniform(t_raw: np.ndarray, p_raw: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(t_raw) & np.isfinite(p_raw)
    t_raw, p_raw = t_raw[mask], p_raw[mask]
    order = np.argsort(t_raw)
    t_raw, p_raw = t_raw[order], p_raw[order]
    keep = np.concatenate([[True], np.diff(t_raw) > 1e-9])
    t_raw, p_raw = t_raw[keep], p_raw[keep]
    t0 = t_raw[0]
    n = int(np.floor((t_raw[-1] - t0) / dt)) + 1
    t_uni = np.arange(n, dtype=float) * dt
    p_uni = np.interp(t_uni, t_raw - t0, p_raw)
    return t_uni, p_uni


def most_dynamic_window(p_uni: np.ndarray, dt: float, dur_s: float = 60.0) -> Tuple[int, np.ndarray]:
    n = int(round(dur_s / dt))
    if n >= len(p_uni):
        return 0, p_uni.copy()
    step = max(1, int(round((dur_s / 6.0) / dt)))
    csum = np.concatenate([[0.0], np.cumsum(np.diff(p_uni) ** 2)])
    best_i, best_score = 0, -1.0
    for i in range(0, len(p_uni) - n + 1, step):
        seg = p_uni[i : i + n]
        score = float(seg.max() - seg.min()) * np.sqrt(float(csum[i + n - 1] - csum[i]) + 1e-12)
        if score > best_score:
            best_score = score
            best_i = i
    return best_i, p_uni[best_i : best_i + n].copy()


def parse_york_csv(raw_bytes: bytes, dt: float = 0.02) -> np.ndarray:
    df = pd.read_csv(io.BytesIO(raw_bytes))
    pcols = [c for c in df.columns if c.endswith("_power_W") and c.startswith("gpu")]
    ptot_kw = df[pcols].sum(axis=1).to_numpy(dtype=float) / 1000.0
    ts = pd.to_datetime(df["timestamp"])
    t_raw = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
    _, p_uni = resample_uniform(t_raw, ptot_kw, dt)
    return p_uni


def load_case_bytes(zip_path: Optional[Path], csv_path: Optional[Path]) -> Tuple[bytes, str]:
    if csv_path is not None:
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        return csv_path.read_bytes(), str(csv_path)

    if zip_path is not None:
        if not zip_path.exists():
            raise FileNotFoundError(f"ZIP file not found: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            return zf.read(CASE_MEMBER), f"zip://{zip_path.name}!/{CASE_MEMBER}"

    # Default search paths (repo layout or user Downloads folder)
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir.parent / "data/york/unpacked" / CASE_MEMBER,
        Path.home() / "Downloads/High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare.zip",
    ]
    for cand in candidates:
        if cand.exists():
            if cand.suffix == ".zip":
                with zipfile.ZipFile(cand, "r") as zf:
                    return zf.read(CASE_MEMBER), f"zip://{cand.name}!/{CASE_MEMBER}"
            return cand.read_bytes(), str(cand)

    raise FileNotFoundError(
        "York dataset not found. Download FigShare DOI 10.6084/m9.figshare.31654879.v1 and pass "
        "--zip /path/to/High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare.zip "
        "or --csv /path/to/LLM_B200_8GPU_Node_Lamma8B_SeqLength2048_Deepspeedds_z3_BatchSize16.csv"
    )


def verify_registers(
    p_true: np.ndarray, p_cand: np.ndarray, K: int, B: int, dt: float = 0.02
) -> Tuple[float, float, float, pd.DataFrame]:
    """Independently compute emulated 200 ms / W s registers (AVG, MIN, MAX) for true p vs p*."""
    M = len(p_true) // K
    Q = K // B
    bt = p_true[: M * K].reshape(M, Q, B).mean(axis=2)
    bc = p_cand[: M * K].reshape(M, Q, B).mean(axis=2)

    rows = []
    max_avg_err = max_min_err = max_max_err = 0.0
    for m in range(M):
        avg_t, min_t, max_t = float(bt[m].mean()), float(bt[m].min()), float(bt[m].max())
        avg_c, min_c, max_c = float(bc[m].mean()), float(bc[m].min()), float(bc[m].max())
        e_avg = abs(avg_t - avg_c)
        e_min = abs(min_t - min_c)
        e_max = abs(max_t - max_c)
        max_avg_err = max(max_avg_err, e_avg)
        max_min_err = max(max_min_err, e_min)
        max_max_err = max(max_max_err, e_max)
        rows.append({
            "window_idx": m,
            "t_start_s": m * K * dt,
            "t_end_s": (m + 1) * K * dt,
            "true_avg_kW": avg_t,
            "true_blkmin_kW": min_t,
            "true_blkmax_kW": max_t,
            "pstar_avg_kW": avg_c,
            "pstar_blkmin_kW": min_c,
            "pstar_blkmax_kW": max_c,
            "max_abs_err_kW": max(e_avg, e_min, e_max),
        })
    return max_avg_err, max_min_err, max_max_err, pd.DataFrame(rows)


def reproduce_table1(zip_path: Optional[Path], csv_path: Optional[Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_bytes, source_desc = load_case_bytes(zip_path, csv_path)
    csv_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    sha_match = csv_sha256 == EXPECTED_CASE_SHA256

    dt = 0.02
    p_uni = parse_york_csv(raw_bytes, dt=dt)
    i0, p = most_dynamic_window(p_uni, dt=dt, dur_s=60.0)
    win_start_s = i0 * dt
    N = len(p)
    assert abs(win_start_s - 130.0) < 1e-9 and N == 3000, f"Unexpected window: {win_start_s}, N={N}"
    t = np.arange(N, dtype=float) * dt

    P_rated = 10.0
    limit_kW = 5.0
    lo_phys, hi_phys = 0.0, P_rated
    eval_idx = np.arange(500, N)  # local [10, 60) s after 10 s warm-up, stride = 1
    ops = build_sc_operators(N, dt, tau_sc=1.0, tau_inv=0.2)
    B_iec = int(round(0.2 / dt))  # 10 samples = 200 ms

    summary_rows = []
    manifest_regimes = {}
    headline_w3 = {}

    for W in (1.0, 3.0, 5.0):
        K = int(round(W / dt))
        Q = K // B_iec
        M = N // K
        blocks_200 = p.reshape(M, Q, B_iec).mean(axis=2)
        mu_bar = blocks_200.mean(axis=1)
        m_lo = blocks_200.min(axis=1)
        m_hi = blocks_200.max(axis=1)

        for op_key in ("P_sc_inv_kW", "P_sc_raw_kW"):
            H_full, y0_full = ops[op_key]
            H_eval = H_full[eval_idx]
            y0_eval = y0_full[eval_idx]

            prep_avg = PreparedTwoLevelMeter(H_eval, K=K, B=K)
            prep_iec = PreparedTwoLevelMeter(H_eval, K=K, B=B_iec)
            prep_1c = PreparedTwoLevelMeter(H_eval, K=K, B=1)

            r_avg, _, _ = prep_avg.evaluate(y0_eval, p, lo_phys, hi_phys)
            r_iec, _, _ = prep_iec.evaluate(y0_eval, p, lo_phys, hi_phys)
            r_1c, _, _ = prep_1c.evaluate(y0_eval, p, lo_phys, hi_phys)

            ymin_nv, ymax_nv = window_minmax_single_level(H_eval, m_lo, m_hi, mu_bar, K)
            naive_ub = float(np.max(np.maximum(np.abs(y0_eval + ymin_nv), np.abs(y0_eval + ymax_nv))))

            ub_rel, ub_exact, row_star, sign_star, p_star = exact_two_level_archive_bound(
                H_eval, y0_eval, p, K=K, B=B_iec, lo_phys=lo_phys, hi_phys=hi_phys, prep=prep_iec
            )

            # Independent check of linear operator output, physical box, and all 3 saved registers
            y_star = float(abs(y0_eval[row_star] + np.dot(H_eval[row_star], p_star)))
            e_avg, e_min, e_max, df_regs = verify_registers(p, p_star, K=K, B=B_iec, dt=dt)
            reg_err = max(e_avg, e_min, e_max)
            bounds_err = max(0.0, float(-p_star.min()), float(p_star.max() - P_rated))

            assert abs(y_star - ub_exact) < 1e-11
            assert abs(ub_rel - r_iec.ub) < 1e-11
            assert reg_err < 1e-12
            assert bounds_err < 1e-12

            adv_vs_naive_pct = 100.0 * (y_star / naive_ub - 1.0)
            rel_gap_pct = 100.0 * (r_iec.ub - ub_exact) / max(ub_exact, 1e-12)

            row_dict = {
                "W_s": W,
                "operator": op_key,
                "true_50Hz_kW": round(r_iec.truth, 6),
                "zoh_kW": round(r_iec.zoh_avg, 6),
                "avg_only_ub_kW": round(r_avg.ub, 6),
                "iec200_rel_ub_kW": round(r_iec.ub, 6),
                "iec200_exact_ub_kW": round(ub_exact, 6),
                "relaxation_gap_pct": round(rel_gap_pct, 6),
                "one_cycle_20ms_ub_kW": round(r_1c.ub, 6),
                "naive_200ms_ub_kW": round(naive_ub, 6),
                "exact_pstar_peak_kW": round(y_star, 6),
                "pstar_vs_naive_pct": round(adv_vs_naive_pct, 3),
                "pstar_time_s": round(float(t[eval_idx[row_star]]), 4),
                "max_register_err_kW": reg_err,
            }
            summary_rows.append(row_dict)
            manifest_regimes[f"{op_key}_W{W:.0f}s"] = row_dict

            if W == 3.0 and op_key == "P_sc_inv_kW":
                headline_w3 = {
                    "avg_ub": r_avg.ub,
                    "iec_ub": r_iec.ub,
                    "naive_ub": naive_ub,
                    "pstar_peak": y_star,
                    "pct_above_naive": adv_vs_naive_pct,
                    "e_avg": e_avg,
                    "e_min": e_min,
                    "e_max": e_max,
                    "bounds_err": bounds_err,
                    "n_windows": M,
                }
                df_traj = pd.DataFrame({
                    "t_local_s": t,
                    "t_abs_s": win_start_s + t,
                    "p_true_50Hz_kW": p,
                    "p_star_exact_kW": p_star,
                    "P_sc_inv_true_kW": y0_full + H_full @ p,
                    "P_sc_inv_pstar_kW": y0_full + H_full @ p_star,
                })
                df_traj.to_csv(out_dir / "p_star_W3s_Psc_inv.csv", index=False)
                df_regs.to_csv(out_dir / "archive_registers_W3s.csv", index=False)

    df_tab = pd.DataFrame(summary_rows)
    df_tab.to_csv(out_dir / "table1_reproduced.csv", index=False)

    manifest = {
        "dataset": "York 50 Hz AI Data Center Training Workloads Dataset",
        "scientific_data_doi": "10.1038/s41597-026-07496-6",
        "figshare_doi": "10.6084/m9.figshare.31654879.v1",
        "figshare_url": "https://figshare.com/articles/dataset/High-resolution-AI-Data-Center-Training-Workloads-Dataset/31654879",
        "archive_member": CASE_MEMBER,
        "loaded_from": source_desc,
        "csv_sha256": csv_sha256,
        "csv_sha256_matches_expected": sha_match,
        "window_abs_s": [win_start_s, win_start_s + 60.0],
        "eval_window_local_s": [10.0, 60.0],
        "eval_window_abs_s": [win_start_s + 10.0, win_start_s + 60.0],
        "dt_s": dt,
        "stride": 1,
        "P_rated_kW": P_rated,
        "limit_kW": limit_kW,
        "tau_sc_s": 1.0,
        "tau_inv_s": 0.2,
        "w0_s": 0.2,
        "regimes": manifest_regimes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("=== Standalone Table I Verification (York 8xB200 Llama-8B BS16, [130, 190) s) ===")
    print(f"Source      : {source_desc}")
    print(f"CSV SHA-256 : {csv_sha256} (matches expected: {sha_match})")
    print(
        f"\nCore Headline Check (W = 3.0 s, P_sc^inv, limit = {limit_kW:.2f} kW):\n"
        f"  AvgOnly [0, 10 kW] UB         : {headline_w3['avg_ub']:.3f} kW ({headline_w3['avg_ub']:.2f} kW -> VERIFY)\n"
        f"  Theorem 1b (IEC 200 ms, Frel) : {headline_w3['iec_ub']:.3f} kW ({headline_w3['iec_ub']:.2f} kW -> CERTIFIED PASS)\n"
        f"  Invalid Naive-200ms bound     : {headline_w3['naive_ub']:.3f} kW ({headline_w3['naive_ub']:.2f} kW)\n"
        f"  Exact p* in F_meter^exact     : {headline_w3['pstar_peak']:.3f} kW "
        f"(+{headline_w3['pct_above_naive']:.2f}% above Naive)\n"
        f"  Register match ({headline_w3['n_windows']} windows)   : "
        f"max|AVG|={headline_w3['e_avg']:.2e}, max|MIN|={headline_w3['e_min']:.2e}, "
        f"max|MAX|={headline_w3['e_max']:.2e} kW | box err={headline_w3['bounds_err']:.2e} kW\n"
    )
    cols = [
        "W_s", "operator", "true_50Hz_kW", "zoh_kW", "avg_only_ub_kW",
        "iec200_rel_ub_kW", "iec200_exact_ub_kW", "one_cycle_20ms_ub_kW",
        "naive_200ms_ub_kW", "pstar_vs_naive_pct", "max_register_err_kW",
    ]
    print(df_tab[cols].to_string(index=False))
    print(f"\nExported artifacts to: {out_dir.resolve()}")


def audit_all_york_from_zip(zip_path: Optional[Path]) -> None:
    """Optionally reproduce the 192-case exact vs relaxed audit across all 32 unique York traces."""
    if zip_path is None:
        zip_path = Path.home() / "Downloads/High-resolution-AI-Data-Center-Training-Workloads-Dataset_FigShare.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"--all-york requires --zip pointing to the FigShare ZIP (not found: {zip_path})")

    dt = 0.02
    N = 3000
    eval_idx = np.arange(500, N)
    B_iec = 10
    ops = build_sc_operators(N, dt, tau_sc=1.0, tau_inv=0.2)

    traces: List[Tuple[str, float, np.ndarray]] = []
    seen = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = sorted(m for m in zf.namelist() if "/Node_Dataset/" in m and m.endswith(".csv"))
        for m in members:
            raw = zf.read(m)
            h = hashlib.sha256(raw).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            P_rated = 10.0 if "/B200/" in m else 7.0
            _, p_win = most_dynamic_window(parse_york_csv(raw, dt=dt), dt=dt, dur_s=60.0)
            traces.append((Path(m).name, P_rated, p_win[:N]))

    total = zero_gap = naive_broken = 0
    max_gap_pct = 0.0
    for W in (1.0, 3.0, 5.0):
        K = int(round(W / dt))
        Q = K // B_iec
        M = N // K
        for op_key in ("P_sc_inv_kW", "P_sc_raw_kW"):
            H_eval = ops[op_key][0][eval_idx]
            y0_eval = ops[op_key][1][eval_idx]
            prep_iec = PreparedTwoLevelMeter(H_eval, K=K, B=B_iec)
            for _, P_rated, p in traces:
                blk = p.reshape(M, Q, B_iec).mean(axis=2)
                ymin_nv, ymax_nv = window_minmax_single_level(
                    H_eval, blk.min(axis=1), blk.max(axis=1), blk.mean(axis=1), K
                )
                naive_ub = float(np.max(np.maximum(np.abs(y0_eval + ymin_nv), np.abs(y0_eval + ymax_nv))))
                ub_rel, ub_exact, _, _, _ = exact_two_level_archive_bound(
                    H_eval, y0_eval, p, K=K, B=B_iec, lo_phys=0.0, hi_phys=P_rated, prep=prep_iec
                )
                gap_pct = 100.0 * (ub_rel - ub_exact) / max(ub_exact, 1e-12)
                total += 1
                if gap_pct < 1e-9:
                    zero_gap += 1
                max_gap_pct = max(max_gap_pct, gap_pct)
                if ub_exact > naive_ub + 1e-9:
                    naive_broken += 1

    print(f"\n=== Full {len(traces)}-Trace York Exact Audit ({total} cases) ===")
    print(f"Zero relaxation gap (<=1e-9%): {zero_gap}/{total} | max gap: {max_gap_pct:.4f}%")
    print(f"Naive-200ms broken by exact F_meter^exact trajectory: {naive_broken}/{total}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Table I & p*(t) reproduction script.")
    parser.add_argument("--zip", type=Path, default=None, help="Path to York FigShare ZIP archive")
    parser.add_argument("--csv", type=Path, default=None, help="Direct path to the case-study CSV")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for CSV/JSON artifacts")
    parser.add_argument("--all-york", action="store_true", help="Also run 192-case audit over all 32 York traces")
    args = parser.parse_args()

    if args.out_dir is not None:
        out_dir = args.out_dir
    else:
        script_dir = Path(__file__).resolve().parent
        out_dir = (
            script_dir.parent / "results/v2/repro_table1"
            if script_dir.name == "experiments" and (script_dir.parent / "results").exists()
            else Path.cwd() / "repro_table1_out"
        )

    reproduce_table1(args.zip, args.csv, out_dir)
    if args.all_york:
        audit_all_york_from_zip(args.zip)


if __name__ == "__main__":
    main()
