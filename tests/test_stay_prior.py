"""Tests for the stay prior: the two-mode dyadic trellis (prior_model="stay", the default)."""

import math

import numpy as np
import pytest

from universal_stft._shared import candidate_lengths, memory_lattice, memory_lattice_lengths
from universal_stft._trellis import (
    MemoryLengthTrellis, TwoModeDyadicTrellis, dyadic_length_lattice, dyadic_memory_lattice)
from universal_stft.numpy import stft as N

ROOT = ("r",)


def _moves(m, u, lattice):
    """Kernel K_m written state by state from its definition (independent of the package recursion)."""
    J = len(lattice) - 1
    eta = 1.0 / (2.0 * m * math.log(m + math.e) ** 2)
    rho = 1.0 / (2.0 * m)
    lam = lambda i, j: (j + 1.0) / (j * (i + 1.0) * (i + 2.0))
    zeta = lambda j: 1.0 / (j + 2.0) ** 2
    if u == ROOT:
        J_m = sum(1 for j in range(J) if lattice[j] <= m)
        return [(("E", i), eta * lam(i, J_m)) for i in range(J_m)] + [(ROOT, 1.0 - eta)]
    mode, j = u
    out = [(("E", 0), rho)] if j == 0 else [(("E", i), rho * lam(i, j)) for i in range(j)]
    keep = 1.0 - rho
    if mode == "S" or m % lattice[j + 1] != 0:
        out.append((u, keep))
    else:
        out.append(((ROOT if j + 1 == J else ("E", j + 1)), keep * (1.0 - zeta(j))))
        out.append((("S", j), keep * zeta(j) / 2.0))
        out.append((u, keep * zeta(j) / 2.0))
    return out


def _brute_force(d, lattice, beta):
    """Sum over all paths of prior times exp(-beta * loss), and the window posterior of every frame."""
    M, W = d.shape
    top = [max(j for j in range(W) if lattice[j] <= m) for m in range(M)]     # frame m + 1 has m earlier hops
    acc = np.zeros((M, W))

    def walk(m, u, weight):
        w = top[m] if u == ROOT else u[1]
        weight *= math.exp(-beta * d[m, w])
        acc[m, w] += weight
        if m + 1 < M:
            for v, p in _moves(m + 1, u, lattice):
                walk(m + 1, v, weight * p)

    walk(0, ROOT, 1.0)
    total = acc.sum(axis=1)
    return total, acc / total[:, None]


@pytest.mark.parametrize("num_scales, num_frames", [(1, 9), (2, 9), (3, 9), (4, 9)])
def test_recursion_equals_the_sum_over_all_paths(num_scales, num_frames):
    lattice = dyadic_memory_lattice(num_scales)
    rng = np.random.default_rng(num_scales)
    d = rng.exponential(1.0, size=(num_frames, num_scales + 1))
    beta = 1.5
    total, posterior = _brute_force(d, [int(s) for s in lattice], beta)
    trellis = MemoryLengthTrellis(lattice)
    log_mixture = 0.0
    for m in range(num_frames):
        available = lattice <= m
        prior = trellis.window_prior(available)
        assert np.isclose(prior.sum(), 1.0, atol=1e-12)
        assert np.all(prior[~available] == 0.0)
        post, evidence = trellis.update(np.exp(-beta * d[m]), available)
        log_mixture += math.log(evidence)
        assert np.isclose(log_mixture, math.log(total[m]), atol=1e-11)
        assert np.allclose(post, posterior[m], atol=1e-11)


def test_kernel_rows_sum_to_one_and_are_lower_hessenberg():
    lattice = [int(s) for s in dyadic_memory_lattice(5)]
    J = len(lattice) - 1
    index = lambda u: J if u == ROOT else u[1]
    for m in list(range(1, 80)) + [1000, 4096]:
        for u in [ROOT] + [(mode, j) for mode in "SE" for j in range(J)]:
            row = _moves(m, u, lattice)
            assert np.isclose(sum(p for _, p in row), 1.0, atol=1e-12)
            assert all(index(v) <= index(u) + 1 for v, _ in row)


def test_memory_lattice_and_bank():
    assert np.array_equal(memory_lattice(1024, 32), [0, 1, 2, 4, 8, 16])
    assert np.array_equal(memory_lattice_lengths(1024, 32), [32, 64, 96, 160, 288, 544])
    assert np.array_equal(memory_lattice(256, 32), [0, 1, 2, 4])
    assert np.array_equal(memory_lattice(128, 80), [0])
    assert np.array_equal(dyadic_memory_lattice(3), [0, 1, 2, 4])
    # the bank of version 1.0.0 is untouched
    assert np.array_equal(candidate_lengths(1024, 32), [32, 64, 128, 256, 512])


@pytest.mark.parametrize("n_fft, hop, beta", [(256, 32, 1.5), (128, 16, 0.5)])
@pytest.mark.parametrize("lattice", ["length", "memory"])
def test_stay_prior_transform_contract_and_reconstruction(signal_1d, n_fft, hop, beta, lattice):
    diagnostics = {}
    out = N.universal_short_time_fourier_transform(
        signal_1d, n_fft=n_fft, hop_size=hop, beta=beta, mode="filtering",
        prior_model="stay", lattice=lattice, diagnostics=diagnostics)
    assert isinstance(out, N.USTFTResult) and len(out) == 12
    lengths = out.blend_info[0][0]
    expected = candidate_lengths(n_fft, hop) if lattice == "length" else memory_lattice_lengths(n_fft, hop)
    assert np.array_equal(lengths, expected)
    assert np.allclose(out.pmf_history.sum(axis=1), 1.0, atol=1e-9)
    assert np.allclose(diagnostics["prior_history"].sum(axis=1), 1.0, atol=1e-9)
    assert diagnostics["mix_loss"].shape == (out.pmf_history.shape[0],)
    assert out.pmf_history[0, 0] == 1.0                      # only the shortest window fits in frame 1
    rec = N.inverse_universal_spectrogram(
        out.filtering_spectrogram, len(signal_1d), hop_size=hop, n_fft=n_fft, lattice=lattice)
    assert np.mean((signal_1d - rec) ** 2) < 1e-24
    analysis, filtering = N.blend_guided_stft(signal_1d, out.blend_info, n_fft=n_fft, hop_size=hop)
    assert np.allclose(analysis, out.analysis_spectrogram, atol=1e-12)
    assert np.array_equal(filtering, out.filtering_spectrogram)


def test_trellis_uses_the_released_bank_by_default(signal_1d):
    """Without a lattice argument both priors score the bank H, 2H, 4H, ... of version 1.0.0."""
    default = N.universal_short_time_fourier_transform(signal_1d)
    explicit = N.universal_short_time_fourier_transform(signal_1d, prior_model="stay", lattice="length")
    run_length = N.universal_short_time_fourier_transform(signal_1d, prior_model="run_length")
    assert np.array_equal(default.blend_info[0][0], candidate_lengths(256, 32))
    assert np.array_equal(default.pmf_history, explicit.pmf_history)
    # identical candidate spectra and scores; only the prior differs
    assert np.array_equal(default.all_candidate_spectrograms, run_length.all_candidate_spectrograms)
    assert np.array_equal(default.candidate_entropies, run_length.candidate_entropies)


# ---------------------------------------------------------------------------
# Released bank: scale j has the window 2**j * H and the clock 2**j
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_scales, num_frames", [(1, 10), (2, 10), (3, 10), (4, 10)])
def test_released_bank_recursion_equals_the_sum_over_all_paths(num_scales, num_frames):
    clock = dyadic_length_lattice(num_scales)                # 1, 2, 4, ...: window lengths in hops
    rng = np.random.default_rng(10 + num_scales)
    d = rng.exponential(1.0, size=(num_frames, num_scales + 1))
    beta = 1.5
    acc = np.zeros((num_frames, num_scales + 1))

    def walk(m, u, weight):                                  # m is the 0-based frame
        top = max(j for j in range(num_scales + 1) if clock[j] <= m + 1)
        w = top if u == ROOT else u[1]
        assert clock[w] <= m + 1                             # every reachable state is active
        weight *= math.exp(-beta * d[m, w])
        acc[m, w] += weight
        if m + 1 < num_frames:
            for v, p in _moves(m + 1, u, [int(c) for c in clock]):
                walk(m + 1, v, weight * p)

    walk(0, ROOT, 1.0)
    total = acc.sum(axis=1)
    trellis = MemoryLengthTrellis(clock)
    log_mixture = 0.0
    for m in range(num_frames):
        available = clock <= m + 1                            # lengths <= (m + 1) * hop_size in the transform
        post, evidence = trellis.update(np.exp(-beta * d[m]), available)
        log_mixture += math.log(evidence)
        assert np.isclose(log_mixture, math.log(total[m]), atol=1e-11)
        assert np.allclose(post, acc[m] / total[m], atol=1e-11)


def test_dense_kernel_is_the_kernel_of_the_recursion():
    num_scales = 4
    clock = dyadic_length_lattice(num_scales)
    trellis = MemoryLengthTrellis(clock)
    states = [ROOT] + [("S", j) for j in range(num_scales)] + [("E", j) for j in range(num_scales)]
    for m in list(range(1, 40)) + [64, 1000, 4096]:
        dense = trellis.transition_matrix(m)
        assert np.allclose(dense.sum(axis=1), 1.0, atol=1e-12)
        reference = np.zeros_like(dense)
        for a, u in enumerate(states):
            for v, p in _moves(m, u, [int(c) for c in clock]):
                reference[a, states.index(v)] += p
        assert np.allclose(dense, reference, atol=1e-15)
    assert trellis.root == 1.0 and trellis.m == 0             # the audit matrix leaves the object untouched
    assert np.array_equal(trellis.state_window(3), [2, 0, 1, 2, 3, 0, 1, 2, 3])


def _reset_and_grow(num_frames, resets, num_scales):
    """Root until the first reset, (0, E) after every reset, growth at every tick."""
    path = [ROOT]
    for m in range(1, num_frames):
        u = path[-1]
        if m in resets:
            v = ("E", 0)
        elif u == ROOT:
            v = ROOT
        else:
            j = u[1]
            v = (ROOT if j + 1 == num_scales else ("E", j + 1)) if m % 2 ** (j + 1) == 0 else u
        path.append(v)
    return path


def test_reset_and_grow_schedule_and_its_regret_bound():
    """On the released bank the reset-and-grow schedule never has to wait, and its code length is at most
    k [ln M + 2 ln ln(M + e) + ln 8] + c_eta with c_eta < 0.84."""
    rng = np.random.default_rng(5)
    for num_scales in (1, 2, 4, 6):
        clock = [2 ** j for j in range(num_scales + 1)]
        for trial in range(40):
            M = int(rng.choice([5, 17, 64, 300, 1875]))
            k = int(min(M - 1, rng.choice([0, 1, 2, 5, 12])))
            resets = sorted(int(q) for q in rng.choice(np.arange(1, M), size=k, replace=False))
            path = _reset_and_grow(M, set(resets), num_scales)
            code, last = 0.0, 0
            for m in range(1, M):
                moves = {}
                for v, p in _moves(m, path[m - 1], clock):
                    moves[v] = moves.get(v, 0.0) + p
                code -= math.log(moves[path[m]])
                if m in resets:
                    last = m
                if last and path[m] != ROOT:
                    window = 2 ** path[m][1]                  # window, in hops, of frame m + 1
                    assert window <= m + 1 - last             # only hops observed after the reset
                    assert window > (m + 1 - last) / 4.0      # and more than a quarter of them
            bound = k * (math.log(M) + 2.0 * math.log(math.log(M + math.e)) + math.log(8.0)) + 0.84
            assert code <= bound


def test_paper_pipeline_prior_switch(signal_1d, monkeypatch):
    """benchmarks.run_paper replays either prior exactly; its default is the stay prior."""
    from benchmarks import run_paper as paper

    monkeypatch.delenv("USTFT_PRIOR", raising=False)
    assert paper._prior_from_environment() == "stay"
    monkeypatch.setenv("USTFT_PRIOR", "memory_length")       # earlier name of the stay prior
    assert paper._prior_from_environment() == "stay"
    monkeypatch.setenv("USTFT_PRIOR", "ternary")
    with pytest.raises(ValueError):
        paper._prior_from_environment()

    lengths = candidate_lengths(256, 32)
    monkeypatch.setattr(paper, "PRIOR_MODEL", "run_length")
    released = paper._schedule_prior(lengths, 32)
    assert released.homogeneous and np.array_equal(released.matrix, paper._dense_transition_matrix(lengths, 32))
    case = paper._case_outputs(signal_1d, 256, 32, 1.5, "geometric")
    assert case["prior_model"] == "run_length"
    assert np.max(np.abs(case["hmm_audit"]["posterior_curve"] - case["pmf"])) < 1e-6   # float32 table

    monkeypatch.setattr(paper, "PRIOR_MODEL", "stay")
    case = paper._case_outputs(signal_1d, 256, 32, 1.5, "geometric")
    assert case["prior_model"] == "stay"
    audit = case["hmm_audit"]
    assert np.max(np.abs(audit["posterior_curve"] - case["pmf"])) < 1e-10
    # the comparator is a schedule of positive prior probability whose code certifies the mix loss
    assert np.all(np.isfinite(audit["path_code_bound_curve"]))
    assert np.all(audit["mix_curve"] <= audit["certificate_curve"] + 1e-9)
    # regret against the longest window is below c_eta (in nats, that is, beta times the loss units)
    emission = audit["emission_loss"]
    top = np.array([np.flatnonzero(np.isfinite(row))[-1] for row in emission])
    longest = np.cumsum(emission[np.arange(len(top)), top])
    assert np.max(audit["mix_curve"] - longest) <= 0.84
    with pytest.raises(ValueError):
        paper.set_prior_model("ternary")


def test_paper_grid_ablation_runs_the_selected_prior(signal_1d, monkeypatch):
    """The hop-linear grid ablation of benchmarks.run_paper uses the prior of the suite, as the dyadic bank does."""
    from benchmarks import run_paper as paper

    monkeypatch.setattr(paper, "PRIOR_MODEL", "stay")
    case = paper._case_outputs(signal_1d, 256, 32, 1.5, "linear")
    assert np.array_equal(case["lengths"], 32 * np.arange(1, 5))          # H, 2H, 3H, 4H
    assert case["prior_model"] == "stay" and not case["schedule_prior"].homogeneous
    audit = case["hmm_audit"]
    # the replay with the kernel of the trellis reproduces the posterior of the ablation transform
    assert np.max(np.abs(audit["posterior_curve"] - case["pmf"])) < 1e-10
    assert np.all(audit["mix_curve"] <= audit["certificate_curve"] + 1e-9)
    # holding the root costs less than c_eta on any bank
    emission = audit["emission_loss"]
    top = np.array([np.flatnonzero(np.isfinite(row))[-1] for row in emission])
    longest = np.cumsum(emission[np.arange(len(top)), top])
    assert np.max(audit["mix_curve"] - longest) <= 0.84

    monkeypatch.setattr(paper, "PRIOR_MODEL", "run_length")
    case = paper._case_outputs(signal_1d, 256, 32, 1.5, "linear")
    assert case["prior_model"] == "run_length" and case["schedule_prior"].homogeneous
    assert np.max(np.abs(case["hmm_audit"]["posterior_curve"] - case["pmf"])) < 1e-6


def test_longest_window_regret_is_bounded(signal_1d):
    """Mix loss minus the loss of the longest window stays below c_eta / beta < 0.84 / beta at every frame."""
    beta, n_fft, hop = 1.5, 256, 32
    diagnostics = {}
    out = N.universal_short_time_fourier_transform(
        signal_1d, n_fft=n_fft, hop_size=hop, beta=beta, prior_model="stay", diagnostics=diagnostics)
    lengths = out.blend_info[0][0]
    longest = 0.0
    worst = -np.inf
    mix = 0.0
    for m in range(out.pmf_history.shape[0]):
        available = lengths <= (m + 1) * hop
        costs = out.candidate_entropies[m, available]
        spread = np.std(costs) if len(costs) > 1 else 0.0
        longest += (costs[-1] - costs.min()) / (spread + 1e-6)
        mix += diagnostics["mix_loss"][m]
        worst = max(worst, mix - longest)
    assert worst <= 0.84 / beta


def test_default_arguments_select_the_stay_prior(signal_1d):
    default = N.universal_short_time_fourier_transform(signal_1d)
    explicit = N.universal_short_time_fourier_transform(signal_1d, prior_model="stay", lattice="length")
    alias = N.universal_short_time_fourier_transform(signal_1d, prior_model="memory_length")
    for name in default._fields:
        if name == "blend_info":
            continue
        assert np.array_equal(getattr(default, name), getattr(explicit, name)), name
        assert np.array_equal(getattr(default, name), getattr(alias, name)), name
    assert N.PRIOR_MODELS == ("stay", "run_length")
    assert MemoryLengthTrellis is TwoModeDyadicTrellis        # earlier name of the class
    with pytest.raises(ValueError, match="prior_model"):
        N.universal_short_time_fourier_transform(signal_1d, prior_model="ternary")
    with pytest.raises(ValueError, match="lattice"):
        N.universal_short_time_fourier_transform(signal_1d, lattice="octave")


# ---------------------------------------------------------------------------
# Structure of the kernel that the package runs (dense form of the recursion)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_scales", [1, 2, 3, 4, 6])
def test_package_kernel_is_block_lower_hessenberg(num_scales):
    """Rows sum to one; no move raises the scale by more than one; the root (scale J) is
    entered only by the growth of the last finite scale; resets land in Expanding states."""
    J = num_scales
    trellis = TwoModeDyadicTrellis(dyadic_length_lattice(J))
    # order of transition_matrix: [root, (0,S)..(J-1,S), (0,E)..(J-1,E)]
    scale = np.array([J] + list(range(J)) + list(range(J)))
    steady = np.array([False] + [True] * J + [False] * J)
    for m in list(range(1, 70)) + [128, 1000, 4096, 100000]:
        K = trellis.transition_matrix(m)
        assert np.all(K >= 0.0)
        assert np.allclose(K.sum(axis=1), 1.0, atol=1e-13)
        moves = K > 0.0
        for u in range(2 * J + 1):
            targets = np.flatnonzero(moves[u])
            assert np.all(scale[targets] <= scale[u] + 1)                  # block lower Hessenberg
            for v in targets:
                if scale[v] == scale[u] + 1:                               # growth
                    assert u > J and not steady[v]                         # from Expanding only
                    assert m % 2 ** (scale[u] + 1) == 0                    # only at a tick
                if scale[v] < scale[u]:                                    # reset
                    assert v > J                                           # into an Expanding state
                    if u == 0 or 2 ** scale[u] <= m:                       # from a reachable state:
                        assert 2 ** scale[v] <= m                          # into an active window
        into_root = np.flatnonzero(moves[:, 0])
        assert set(into_root) <= {0, 2 * J}                                # the root itself and (J-1, E)
        # as a block matrix in the scale index (two modes = one block): zero above the first superdiagonal
        block = np.zeros((J + 1, J + 1))
        for u in range(2 * J + 1):
            for v in range(2 * J + 1):
                block[scale[u], scale[v]] += K[u, v]
        assert np.all(np.triu(block, k=2) == 0.0)


def _schedule_code(path, clock):
    """-ln of the prior probability of a labelled schedule (exact, from the kernel definition)."""
    code = 0.0
    for m in range(1, len(path)):
        moves = {}
        for v, p in _moves(m, path[m - 1], clock):
            moves[v] = moves.get(v, 0.0) + p
        code -= math.log(moves[path[m]])
    return code


def _theorem_bound(k, M):
    """Right-hand side of Theorem 2 in nats (beta = 1): k [ln M + 2 ln ln(M + e) + ln 8] + c_eta."""
    return k * (math.log(M) + 2.0 * math.log(math.log(M + math.e)) + math.log(8.0)) + 0.84


def _corollary_constant(j):
    """Window-only constant C_j of Corollary 1 (with c_eta < 0.84)."""
    return (0.84 + (j / 2.0 + 2.0) * math.log(2.0) + 2.0 * math.log(math.log(2 ** j + math.e))
            + math.log((j + 1) * (j + 2)) + 2.0 * math.log(j + 2))


@pytest.mark.parametrize("num_scales", [1, 2, 3, 4])
def test_theorem_2_for_every_reset_set_of_short_horizons(num_scales):
    """Every reset-and-grow schedule with k resets has code length at most the bound of Theorem 2."""
    import itertools

    clock = [2 ** j for j in range(num_scales + 1)]
    for M in range(1, 12):
        for k in range(0, M):
            for resets in itertools.combinations(range(1, M), k):
                path = _reset_and_grow(M, set(resets), num_scales)
                assert _schedule_code(path, clock) <= _theorem_bound(k, M)


def _fixed_window_path(M, j):
    """Schedule tau_j of Corollary 1: the root for the frames m <= 2**j, a reset to (j, E)
    after frame 2**j, a settle at the first tick of scale j, and (j, S) from then on."""
    path = [ROOT]
    for m in range(1, M):                                     # transition after frame m
        u = path[-1]
        if u == ROOT:
            v = ("E", j) if m == 2 ** j else ROOT
        elif u == ("E", j):
            v = ("S", j) if m % 2 ** (j + 1) == 0 else u
        else:
            v = u
        path.append(v)
    return path


@pytest.mark.parametrize("num_scales", [2, 4, 6])
def test_corollary_1_fixed_window_code(num_scales):
    """The schedule that holds a finite window 2**j H costs at most (1/2) ln M + C_j nats and
    analyzes every frame with that window, or with the longest active one while it does not fit."""
    clock = [2 ** j for j in range(num_scales + 1)]
    for j in range(num_scales):
        for M in sorted({2 ** j + 1, 2 ** (j + 1), 2 ** (j + 1) + 1, 40, 257, 1875, 6000}):
            if M <= 2 ** j:
                continue
            path = _fixed_window_path(M, j)
            for frame, u in enumerate(path, start=1):
                window = int(math.log2(frame)) if u == ROOT else u[1]
                assert window == min(j, int(math.log2(frame)))
            assert _schedule_code(path, clock) <= 0.5 * math.log(M) + _corollary_constant(j)
    # the values quoted in the manuscript: C_j < 4.86, 7.45, 9.47, 11.21 for H, 2H, 4H, 8H
    assert [math.ceil(100 * _corollary_constant(j)) / 100 for j in range(4)] == [4.86, 7.45, 9.47, 11.21]


def test_root_schedule_costs_less_than_c_eta():
    """k = 0 of Theorem 2: staying in the root costs sum -ln(1 - eta_m) < 0.84 nats for every M."""
    code = 0.0
    for m in range(1, 200000):
        code -= math.log(1.0 - 1.0 / (2.0 * m * math.log(m + math.e) ** 2))
    assert 0.79 < code < 0.80                                 # the full sum is below 0.84 (Lemma 2)
