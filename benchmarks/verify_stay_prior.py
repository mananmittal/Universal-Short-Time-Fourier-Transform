"""Verification of the stay prior (two-mode dyadic trellis) on the dyadic window bank (windows 2^j H, j = 0..J).

The kernel is written here a second time, directly from the text of paper.tex (Section IV-C), in the natural
variables of the STFT: frame m = 1, 2, ..., window of scale j = 2^j hops, root = longest window 2^J H.
Nothing in this file is shared with the package, which is the object under test.

    J_m      = #{0 <= j < J : 2^j <= m}                      finite scales that fit in the m hops observed so far
    tick     : scale j ticks after frame m iff 2^(j+1) | m
    rates    : the transition from frame m to frame m + 1 uses eta_m and rho_m
    root     : analyzes frame m with the longest window that fits, 2^min(J, floor(log2 m)) hops

Checks
 (i)   the recursion printed in the manuscript = package code (TwoModeDyadicTrellis on the length lattice, as
       universal_short_time_fourier_transform(prior_model="stay", lattice="length") builds it)
       = brute-force sum over ALL state paths; also the full transform against the printed recursion;
 (ii)  Lemma 1 (reachable states are active, growth by one scale) and Proposition 1 (schedule code length)
       for EVERY labelled path of every length up to M;
 (iii) Lemma 3: the reset-and-grow schedule (grow at every tick) never needs to wait, its window contains only
       hops observed after the reset, and its window exceeds a quarter of the elapsed frames;
 (iv)  Theorem 2 (clean form) and its intermediate form against EXACT path probabilities: exhaustive over all
       reset sets for small M, random reset sets for large M;
 (v)   Corollary 1 (longest window, fixed window) against exact path probabilities.

Usage, from the repository root (about two minutes):

    python -m benchmarks.verify_stay_prior OUT_DIR      (writes OUT_DIR/verify_stay_prior.json and .log)

Without OUT_DIR the report is printed only.
"""
import itertools
import json
import math
import os
import random
import sys
import time

import numpy as np
from universal_stft._trellis import TwoModeDyadicTrellis
from universal_stft import universal_short_time_fourier_transform as ustft

OUT = sys.argv[1] if len(sys.argv) > 1 else None
if OUT:
    os.makedirs(OUT, exist_ok=True)
ROOT = ("r",)
report, log_lines = {}, []
ok_all = True
T0 = time.time()


def say(text):
    print(text, flush=True)
    log_lines.append(text)


def check(name, passed, detail=""):
    global ok_all
    ok_all &= bool(passed)
    report[name] = {"pass": bool(passed), "detail": detail}
    say(("PASS  " if passed else "FAIL  ") + name + ("   [" + detail + "]" if detail else ""))


# ------------------------------------------------------------------ the kernel as printed in the manuscript
def eta(m): return 1.0 / (2.0 * m * math.log(m + math.e) ** 2)
def rho(m): return 1.0 / (2.0 * m)
def zeta(j): return 1.0 / (j + 2.0) ** 2
def lam(i, j): return (j + 1.0) / (j * (i + 1.0) * (i + 2.0))          # 0 <= i < j


def J_of(m, J):
    """Number of finite scales whose window 2^j H lies within the m hops observed so far."""
    return sum(1 for j in range(J) if 2 ** j <= m)


def tick(j, m):
    return m % 2 ** (j + 1) == 0


def branches(m, u, J):
    """All branches (next state, probability, kind) of the kernel applied after frame m to state u."""
    out = []
    if u == ROOT:
        Jm = J_of(m, J)
        for i in range(Jm):
            out.append((("E", i), eta(m) * lam(i, Jm), "reset"))
        out.append((ROOT, 1.0 - eta(m) if Jm >= 1 else 1.0, "maintain"))
        return out
    mode, j = u
    if j == 0:
        out.append((("E", 0), rho(m), "reset"))
    else:
        for i in range(j):
            out.append((("E", i), rho(m) * lam(i, j), "reset"))
    keep = 1.0 - rho(m)
    if mode == "S":
        out.append((u, keep, "maintain"))
    elif tick(j, m):
        out.append(((ROOT if j + 1 == J else ("E", j + 1)), keep * (1.0 - zeta(j)), "grow"))
        out.append((("S", j), keep * zeta(j) / 2.0, "settle"))
        out.append((u, keep * zeta(j) / 2.0, "wait"))
    else:
        out.append((u, keep, "maintain"))
    return out


def merged(m, u, J):
    d = {}
    for v, p, _ in branches(m, u, J):
        d[v] = d.get(v, 0.0) + p
    return d


def root_window(m, J):
    """Scale of the longest window that lies within the m hops of frame m."""
    return min(J, int(math.floor(math.log2(m))))


def window_of(u, m, J):
    return root_window(m, J) if u == ROOT else u[1]


def scale_index(u, J):
    return J if u == ROOT else u[1]


# c_eta: partial sum to 4e6 plus the tail bound of Lemma 2
def c_eta_bound():
    m = np.arange(1, 4_000_001, dtype=np.float64)
    partial = float(np.sum(-np.log1p(-1.0 / (2.0 * m * np.log(m + math.e) ** 2))))
    tail = 0.51 / math.log(4e6)
    return partial, partial + tail


C_PARTIAL, C_ETA = c_eta_bound()
check("c_eta < 0.84", C_ETA < 0.84, f"partial sum to 4e6 = {C_PARTIAL:.6f}, with tail bound <= {C_ETA:.6f}")


# ------------------------------------------------------------------ (0) kernel rows, J_m, Hessenberg
ok = True
for J in range(1, 9):
    for m in list(range(1, 300)) + [1000, 4096, 65536, 123457]:
        ok &= J_of(m, J) == min(J, 1 + int(math.floor(math.log2(m))))
        ok &= J_of(m, J) >= 1
        states = [ROOT] + [(md, j) for md in "SE" for j in range(J)]
        for u in states:
            d = merged(m, u, J)
            ok &= abs(sum(d.values()) - 1.0) < 1e-12
            ok &= all(scale_index(v, J) <= scale_index(u, J) + 1 for v in d)
check("rows of the kernel sum to one, J_m = min(J, 1 + floor(log2 m)) >= 1, lower Hessenberg in the scale index", ok)


# ------------------------------------------------------------------ (i) printed recursion = package = brute force
def printed_recursion(lik, J):
    """Forward recursion exactly as printed in Section V-A. lik[m-1, w] = exp(-beta d_{m,w}), w = 0..J.
    Returns evidences, window posteriors mu_m(window), and the state posteriors."""
    M = lik.shape[0]
    pi_r, pi_S, pi_E = 1.0, np.zeros(J), np.zeros(J)
    evid, post, states = np.zeros(M), np.zeros((M, J + 1)), []
    for m in range(1, M + 1):
        top = root_window(m, J)
        act = [w for w in range(J + 1) if 2 ** w <= m]                   # active windows at frame m
        l = np.array([lik[m - 1, w] if w in act else 0.0 for w in range(J + 1)])
        mu_r = pi_r * l[top]
        mu_S = pi_S * l[:J]
        mu_E = pi_E * l[:J]
        Z = mu_r + mu_S.sum() + mu_E.sum()
        mu_r, mu_S, mu_E = mu_r / Z, mu_S / Z, mu_E / Z
        evid[m - 1] = Z
        post[m - 1, :J] = mu_S + mu_E
        post[m - 1, top] += mu_r
        states.append((mu_r, mu_S.copy(), mu_E.copy()))
        # transition after frame m
        Jm = J_of(m, J)
        mubar = mu_S + mu_E
        B = np.zeros(J)
        for i in range(Jm):
            s = eta(m) * (Jm + 1.0) / Jm * mu_r
            s += rho(m) * sum((j + 1.0) / j * mubar[j] for j in range(i + 1, J))
            B[i] = s / ((i + 1.0) * (i + 2.0))
        B[0] += rho(m) * mubar[0]
        chi = np.array([1.0 if tick(j, m) else 0.0 for j in range(J)])
        z = np.array([zeta(j) for j in range(J)])
        new_r = (1.0 - eta(m)) * mu_r + (1.0 - rho(m)) * chi[J - 1] * (1.0 - z[J - 1]) * mu_E[J - 1]
        new_S = (1.0 - rho(m)) * (mu_S + chi * z / 2.0 * mu_E)
        new_E = B + (1.0 - rho(m)) * (1.0 - chi * (1.0 - z / 2.0)) * mu_E
        for j in range(1, J):
            new_E[j] += (1.0 - rho(m)) * chi[j - 1] * (1.0 - z[j - 1]) * mu_E[j - 1]
        # states that are not active yet carry no mass
        for j in range(Jm, J):
            assert new_S[j] == 0.0 and new_E[j] == 0.0
        pi_r, pi_S, pi_E = new_r, new_S, new_E
    return evid, post, states


def package_recursion(lik, J):
    """The package object exactly as the transform builds it on the length lattice."""
    M = lik.shape[0]
    hops = np.array([2 ** j for j in range(J + 1)], dtype=np.int64)          # lengths // hop_size
    tr = TwoModeDyadicTrellis(hops)
    evid, post, states = np.zeros(M), np.zeros((M, J + 1)), []
    for m0 in range(M):
        available = hops <= (m0 + 1)                                          # lengths <= (m + 1) * hop_size
        pre = (tr.root, tr.steady.copy(), tr.expanding.copy())
        p, e = tr.update(lik[m0], available)
        # state posterior of this frame = prior * likelihood / evidence
        top = int(np.flatnonzero(available)[-1])
        l = np.where(available, lik[m0], 0.0)
        states.append((pre[0] * l[top] / e, pre[1] * l[:J] / e, pre[2] * l[:J] / e))
        evid[m0], post[m0] = e, p
    return evid, post, states


def brute_force(lik, J):
    """Sum over all state paths: total mixture and per-frame window posteriors (unnormalized joint)."""
    M = lik.shape[0]
    total = np.zeros(M)                     # total[n-1] = sum over paths of length n
    joint = np.zeros((M, J + 1))            # joint[n-1, w] = sum over paths of length n ending with window w
    count = 0
    stack = [(ROOT, 1, lik[0, root_window(1, J)])]
    # depth-first enumeration with explicit stack: (state at frame m, m, weight including frame m)
    while stack:
        u, m, w = stack.pop()
        total[m - 1] += w
        joint[m - 1, window_of(u, m, J)] += w
        if m == M:
            count += 1
            continue
        for v, p in merged(m, u, J).items():
            wv = window_of(v, m + 1, J)
            assert 2 ** wv <= m + 1
            stack.append((v, m + 1, w * p * lik[m, wv]))
    return total, joint, count


rng = np.random.default_rng(7)
worst_a = worst_b = worst_c = 0.0
npaths = 0
cases = [(1, 13), (2, 12), (3, 11), (4, 11), (5, 10)]
for J, M in cases:
    for trial in range(3):
        lik = np.exp(-rng.uniform(0.0, 4.0, size=(M, J + 1)))
        e1, p1, s1 = printed_recursion(lik, J)
        e2, p2, s2 = package_recursion(lik, J)
        tot, joint, cnt = brute_force(lik, J)
        npaths += cnt
        worst_a = max(worst_a, float(np.max(np.abs(np.log(e1) - np.log(e2)))), float(np.max(np.abs(p1 - p2))))
        for (a, b, c), (a2, b2, c2) in zip(s1, s2):
            worst_a = max(worst_a, abs(a - a2), float(np.max(np.abs(b - b2))), float(np.max(np.abs(c - c2))))
        cum = np.cumprod(e2)
        worst_b = max(worst_b, float(np.max(np.abs(cum / tot - 1.0))))
        worst_c = max(worst_c, float(np.max(np.abs(joint / tot[:, None] - p2))))
check("(i) printed recursion = package recursion (evidence, window posterior, every state posterior)",
      worst_a < 1e-12, f"largest difference {worst_a:.2e}")
check("(i) package recursion = brute-force sum over all state paths (mixture at every prefix)",
      worst_b < 1e-11, f"{npaths} paths, J = 1..5, M = 10..13, largest relative difference {worst_b:.2e}")
check("(i) package window posterior = brute-force posterior at every frame", worst_c < 1e-11, f"largest difference {worst_c:.2e}")

# the full transform on the released bank against the printed recursion
x = rng.standard_normal(32 * 300) + np.sin(2 * np.pi * 0.05 * np.arange(32 * 300))
x[32 * 150] += 30.0
worst_t = 0.0
for n_fft, hop, beta in ((1024, 32, 1.5), (512, 32, 0.7), (256, 32, 2.0)):
    diag = {}
    res = ustft(x, n_fft=n_fft, hop_size=hop, beta=beta, prior_model="stay", lattice="length", diagnostics=diag)
    lengths = np.asarray(res.blend_info[0][0])
    J = len(lengths) - 1
    assert np.array_equal(lengths, hop * 2 ** np.arange(J + 1))
    M = len(res.pmf_history)
    lik = np.zeros((M, J + 1))
    for m0 in range(M):
        av = lengths <= (m0 + 1) * hop
        c = res.candidate_entropies[m0, av]
        spread = np.std(c) if len(c) > 1 else 0.0
        lik[m0, av] = np.exp(-beta / (spread + 1e-6) * (c - c.min()))
    e1, p1, _ = printed_recursion(lik, J)
    worst_t = max(worst_t, float(np.max(np.abs(p1 - res.pmf_history))),
                  float(np.max(np.abs(-np.log(e1) / beta - diag["mix_loss"]))))
check("(i) transform(prior_model='stay', lattice='length') = printed recursion (posterior and mix loss)",
      worst_t < 1e-10, f"3 configurations, 300 frames, largest difference {worst_t:.2e}")


# ------------------------------------------------------------------ (ii) Lemma 1 and Proposition 1 on every labelled path
def enumerate_labelled(J, M):
    """Depth-first over labelled paths. At every node (every labelled path of every length n <= M) check
    reachability and the code-length bound. Returns (#nodes, #leaves, largest cost - bound, reach_ok)."""
    worst = worst_uniform = -1e9
    nodes = leaves = 0
    reach_ok = True
    # stack entries: state, frame m of that state, cost so far, bound terms so far, first reset frame, #resets, #settle+wait
    stack = [(ROOT, 1, 0.0, 0.0, 0, 0, 0)]
    while stack:
        u, m, cost, terms, m1, kk, ww = stack.pop()
        nodes += 1
        b = C_ETA + terms + (0.5 * math.log(m / m1) if m1 else 0.0)
        worst = max(worst, cost - b)
        # bound printed after Proposition 1 for an arbitrary schedule with k resets and |W| settle or wait transitions
        uniform = (C_ETA + kk * (math.log(4.0 * m) + 2.0 * math.log(math.log(m + math.e)) + math.log(J * (J + 1.0)))
                   + ww * (math.log(2.0) + 2.0 * math.log(J + 1.0)))
        worst_uniform = max(worst_uniform, cost - uniform)
        if u != ROOT:
            reach_ok &= 2 ** u[1] <= m - 1            # scale j at frame m: 2^j <= m - 1, hence active at frame m
        if m == M:
            leaves += 1
            continue
        su = scale_index(u, J)
        for v, p, kind in branches(m, u, J):
            reach_ok &= scale_index(v, J) <= su + 1
            if kind == "grow":
                reach_ok &= scale_index(v, J) == su + 1
            t, f, k2, w2 = terms, m1, kk, ww
            if kind == "reset":
                k2 += 1
                r = eta(m) if u == ROOT else rho(m)
                i = v[1]
                t += math.log(1.0 / r) + math.log((i + 1.0) * (i + 2.0)) + math.log(2.0)
                if not f:
                    f = m
            elif kind in ("settle", "wait"):
                t += math.log(2.0) + 2.0 * math.log(u[1] + 2.0)
                w2 += 1
            stack.append((v, m + 1, cost - math.log(p), t, f, k2, w2))
    return nodes, leaves, worst, reach_ok, worst_uniform


tot_nodes = tot_leaves = 0
worst_ii = worst_uni = -1e9
reach = True
for J, M in ((1, 15), (2, 13), (3, 12), (4, 12), (5, 11)):
    n, l, w, r, wu = enumerate_labelled(J, M)
    tot_nodes += n
    tot_leaves += l
    worst_ii = max(worst_ii, w)
    worst_uni = max(worst_uni, wu)
    reach &= r
    say(f"      J = {J}, M = {M}: {l} labelled paths of length M, {n} labelled paths of all lengths, max(cost - bound) = {w:.4f}")
check("(ii) every reachable state is active and growth is by exactly one scale (all labelled paths)", reach,
      f"{tot_nodes} labelled paths")
check("(ii) Proposition 1 holds for every labelled path of every length", worst_ii <= 1e-12,
      f"{tot_nodes} labelled paths (J = 1..5), largest value of cost minus bound = {worst_ii:.4f} nats")
check("(ii) bound for an arbitrary schedule (k resets, |W| settle or wait transitions) holds for every labelled path",
      worst_uni <= 1e-12, f"largest value of cost minus bound = {worst_uni:.4f} nats")


# ------------------------------------------------------------------ (iii) reset and grow
def reset_and_grow(M, resets, J):
    """Reset-and-grow schedule: root up to the first reset, (0,E) after each reset, growth at EVERY tick.
    Returns the state path xi_1..xi_M and, per frame, the index of the last reset frame (0 before the first)."""
    rs = set(resets)
    path, last = [ROOT], [0]
    cur_last = 0
    for m in range(1, M):
        u = path[-1]
        if m in rs:
            v = ("E", 0)
            cur_last = m
        elif u == ROOT:
            v = ROOT
        else:
            j = u[1]
            v = (ROOT if j + 1 == J else ("E", j + 1)) if tick(j, m) else u
        path.append(v)
        last.append(cur_last)
    return path, last


def exact_code(path, J):
    c = 0.0
    for m in range(1, len(path)):
        c -= math.log(merged(m, path[m - 1], J)[path[m]])
    return c


ok_window = ok_quarter = ok_gamma = True
min_ratio = 1e9
for J in range(1, 9):
    for q in range(1, 700):
        M = q + 2 ** (J + 2) + 4
        path, last = reset_and_grow(M, [q], J)
        gam = {}
        for m in range(q + 1, M + 1):
            u = path[m - 1]
            W = 2 ** window_of(u, m, J)
            ok_window &= W <= m - q                                   # window within the hops after the reset
            if u != ROOT:
                ok_quarter &= W > (m - q) / 4.0
                min_ratio = min(min_ratio, W / (m - q))
            j = scale_index(u, J)
            if j >= 1 and j not in gam:
                gam[j] = m - 1                                        # growth into scale j happened after frame m - 1
        for j, g in gam.items():
            ok_gamma &= (q + 2 ** j - 1 <= g <= q + 2 ** (j + 1) - 2) and g % 2 ** j == 0
check("(iii) reset-and-grow, growth at every tick: the window never reaches back across the reset (no wait is needed)",
      ok_window, "J = 1..8, reset frames 1..699")
check("(iii) growth frames satisfy m_a + 2^j - 1 <= gamma_j <= m_a + 2^(j+1) - 2", ok_gamma)
check("(iii) window in hops > (m - m_a)/4 at every frame in a finite scale", ok_quarter, f"smallest ratio {min_ratio:.4f}")


# ------------------------------------------------------------------ (iv) Theorem 2 against exact path probabilities
def thm_clean(M, k):
    return k * (math.log(M) + 2.0 * math.log(math.log(M + math.e)) + math.log(8.0)) + C_ETA


def thm_intermediate(M, resets, path):
    b = C_ETA + (0.5 * math.log(M / resets[0]) if resets else 0.0)
    for q in resets:
        b += math.log(8.0 * q) + (2.0 * math.log(math.log(q + math.e)) if path[q - 1] == ROOT else 0.0)
    return b


min_slack_clean, min_slack_inter = 1e9, 1e9
arg_clean = None
n_exh = 0
for J in (1, 2, 3, 4):
    for M in (2, 3, 5, 8, 13, 15):
        frames = list(range(1, M))
        for k in range(0, len(frames) + 1):
            for resets in itertools.combinations(frames, k):
                path, _ = reset_and_grow(M, resets, J)
                c = exact_code(path, J)
                s1 = thm_intermediate(M, list(resets), path) - c
                s2 = thm_clean(M, k) - c
                n_exh += 1
                if s2 < min_slack_clean:
                    min_slack_clean, arg_clean = s2, (J, M, resets)
                min_slack_inter = min(min_slack_inter, s1)
say(f"      exhaustive: {n_exh} reset-and-grow schedules (J = 1..4, M <= 15, all reset sets), "
    f"min slack clean = {min_slack_clean:.4f} at {arg_clean}, intermediate = {min_slack_inter:.4f}")
random.seed(3)
n_rand = 0
for trial in range(6000):
    J = random.choice([1, 2, 3, 4, 5, 6, 8])
    M = random.choice([20, 64, 200, 512, 938, 1875, 5000, 20000])
    k = random.choice([0, 1, 1, 2, 3, 5, 8, 20, 60])
    k = min(k, M - 1)
    style = random.random()
    if style < 0.3:
        resets = sorted(random.sample(range(1, M), k))
    elif style < 0.6:                                        # early resets
        hi = max(k + 1, min(M, 40))
        resets = sorted(random.sample(range(1, hi), min(k, hi - 1)))
    elif style < 0.8:                                        # late resets
        lo = max(1, M - max(k + 1, 40))
        resets = sorted(random.sample(range(lo, M), min(k, M - lo)))
    else:                                                    # consecutive block
        a = random.randrange(1, M - k + 1) if k else 1
        resets = list(range(a, a + k))
    path, _ = reset_and_grow(M, resets, J)
    c = exact_code(path, J)
    s1 = thm_intermediate(M, resets, path) - c
    s2 = thm_clean(M, len(resets)) - c
    n_rand += 1
    if s2 < min_slack_clean:
        min_slack_clean, arg_clean = s2, (J, M, tuple(resets[:6]))
    min_slack_inter = min(min_slack_inter, s1)
# single reset, every position, several M: where is the clean bound tightest?
for J in (1, 2, 4, 8):
    for M in (100, 938, 1875):
        for q in range(1, M):
            path, _ = reset_and_grow(M, [q], J)
            c = exact_code(path, J)
            s2 = thm_clean(M, 1) - c
            n_rand += 1
            if s2 < min_slack_clean:
                min_slack_clean, arg_clean = s2, (J, M, (q,))
            min_slack_inter = min(min_slack_inter, thm_intermediate(M, [q], path) - c)
check("(iv) Theorem 2, clean form: -ln P(tau) <= k [ln M + 2 ln ln(M+e) + ln 8] + c_eta for every reset-and-grow schedule",
      min_slack_clean >= 0.0, f"{n_exh} exhaustive + {n_rand} further schedules, smallest slack {min_slack_clean:.4f} nats at (J, M, resets) = {arg_clean}")
check("(iv) intermediate form: c_eta + (1/2) ln(M/m_1) + sum [ln(8 m_a) + 2 1_a ln ln(m_a + e)]",
      min_slack_inter >= 0.0, f"smallest slack {min_slack_inter:.4f} nats")


# ------------------------------------------------------------------ (v) Corollary 1 against exact path probabilities
def fixed_window_path(M, j, J):
    """Root for frames m <= 2^j, reset to (j,E) after frame 2^j, settle at the first tick, then (j,S)."""
    m1 = 2 ** j
    path = [ROOT]
    for m in range(1, M):
        u = path[-1]
        if m < m1:
            v = ROOT
        elif m == m1:
            v = ("E", j)
        elif u == ("E", j):
            v = ("S", j) if tick(j, m) else u
        else:
            v = u
        path.append(v)
    return path


def cor_fixed(M, j):
    """ln M / 2 + C_j with the window-only constant C_j printed in Corollary 1."""
    Cj = (C_ETA + (j / 2.0 + 2.0) * math.log(2.0) + 2.0 * math.log(math.log(2 ** j + math.e))
          + math.log((j + 1.0) * (j + 2.0)) + 2.0 * math.log(j + 2.0))
    return 0.5 * math.log(M) + Cj, Cj


min_fixed, min_root = 1e9, 1e9
ok_uses = True
consts = {}
for J in range(1, 9):
    for M in (2, 3, 5, 17, 100, 938, 1875, 20000):
        root_path = [ROOT] * M
        min_root = min(min_root, C_ETA - exact_code(root_path, J))
        for j in range(J):
            if 2 ** j >= M:
                continue
            path = fixed_window_path(M, j, J)
            b, Cj = cor_fixed(M, j)
            consts[j] = Cj
            min_fixed = min(min_fixed, b - exact_code(path, J))
            for m in range(1, M + 1):
                want = j if 2 ** j <= m else root_window(m, J)
                ok_uses &= window_of(path[m - 1], m, J) == want
check("(v) Corollary 1(a): the root schedule has -ln P <= c_eta", min_root >= 0.0, f"smallest slack {min_root:.4f}")
check("(v) Corollary 1(b): fixed window, -ln P <= (1/2) ln M + C_j", min_fixed >= 0.0,
      f"smallest slack {min_fixed:.4f}; C_j = " + ", ".join(f"{consts[j]:.3f}" for j in sorted(consts)))
check("(v) the fixed-window schedule uses window 2^j H whenever it is active and the longest active window before", ok_uses)

report["_summary"] = {"all_pass": bool(ok_all), "c_eta_upper": C_ETA, "c_eta_partial_4e6": C_PARTIAL,
                      "fixed_window_constants_C_j": {str(j): consts[j] for j in sorted(consts)},
                      "fixed_window_constants_C_j_with_c_eta_0.84": {str(j): consts[j] - C_ETA + 0.84 for j in sorted(consts)},
                      "seconds": round(time.time() - T0, 1)}
say(("ALL PASS" if ok_all else "SOME CHECKS FAILED") + f"   ({time.time() - T0:.0f} s)")
if OUT:
    with open(os.path.join(OUT, "verify_stay_prior.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(OUT, "verify_stay_prior.log"), "w") as f:
        f.write("\n".join(log_lines) + "\n")
sys.exit(0 if ok_all else 1)
