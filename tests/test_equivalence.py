"""The NumPy and PyTorch backends must agree (to float32 precision), with either prior."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from universal_stft.numpy import stft as N
from universal_stft.torch import stft as T
from universal_stft._trellis import TwoModeDyadicTrellis, dyadic_length_lattice, dyadic_memory_lattice
from conftest import CONFIGS


def _rel(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12)


def test_dyadic_transition_matrices_match():
    lengths = np.array([32, 64, 128, 256])
    numpy_transitions = N._run_length_transition_matrix(lengths, hop_size=32)
    torch_transitions = T._run_length_transition_matrix(
        lengths, hop_size=32, dtype=torch.float64, device=torch.device("cpu")
    ).numpy()
    assert np.allclose(torch_transitions, numpy_transitions, atol=1e-7)
    assert np.allclose(torch_transitions.sum(axis=1), 1.0, atol=1e-12)


def test_one_sided_renyi_costs_and_bound_match():
    n_fft, L = 128, 64
    rng = np.random.default_rng(7)
    buffers = np.zeros((3, n_fft), dtype=np.float32)
    buffers[0, -L:] = rng.standard_normal(L)
    buffers[1, -1] = 1.0
    buffers[2, -L:] = np.cos(2 * np.pi * 7 * np.arange(L) / L)

    torch_buffers = torch.tensor(buffers)
    torch_fft = torch.fft.rfft(torch_buffers, dim=-1)
    torch_cost = T.calculate_physics_loss_renyi(
        torch_buffers, torch_fft, torch.full((3,), float(L))
    )[0].numpy()
    numpy_cost = np.array([
        N.calculate_physics_loss_renyi(row, np.fft.rfft(row), L)[0]
        for row in buffers
    ])

    assert np.allclose(torch_cost, numpy_cost, atol=2e-6)
    assert T.normalized_renyi3_lower_bound(n_fft) == N.normalized_renyi3_lower_bound(n_fft)
    assert np.all(torch_cost >= N.normalized_renyi3_lower_bound(n_fft) - 2e-6)


@pytest.mark.parametrize("n_fft, hop, beta", CONFIGS)
def test_backends_match(signal_1d, n_fft, hop, beta, prior):
    no = N.universal_short_time_fourier_transform(
        signal_1d, n_fft=n_fft, hop_size=hop, beta=beta, mode="filtering", prior_model=prior)
    to = T.universal_short_time_fourier_transform(
        torch.tensor(signal_1d, dtype=torch.float32), n_fft=n_fft, hop_size=hop, beta=beta,
        mode="filtering", prior_model=prior,
    )

    A_n, F_n = no[0], no[1]
    A_t, F_t = to[0].numpy(), to[1].numpy()

    # The discrete window-length trajectory must be exactly identical.
    assert np.array_equal(no[2], to[2].numpy())

    # The complex spectrograms agree to float32 precision.
    assert _rel(A_n, A_t) < 1e-4
    assert _rel(F_n, F_t) < 1e-4


def test_reconstruction_matches(signal_1d, prior):
    no = N.universal_short_time_fourier_transform(
        signal_1d, n_fft=256, hop_size=32, beta=1.5, mode="filtering", prior_model=prior)
    to = T.universal_short_time_fourier_transform(
        torch.tensor(signal_1d, dtype=torch.float32), n_fft=256, hop_size=32, beta=1.5,
        mode="filtering", prior_model=prior,
    )
    mL = int(np.max([np.max(i[0]) for i in no[4]]))
    xr_n = N.inverse_universal_spectrogram(no[1], len(signal_1d), 32, 256, max_L=mL)
    xr_t = T.inverse_universal_spectrogram(
        to[1], num_original_samples=len(signal_1d), hop_size=32, n_fft=256, max_L=mL
    ).numpy()
    assert _rel(xr_n, xr_t) < 1e-4


def test_float64_backend_preserves_precision_and_matches_numpy(signal_1d, prior):
    x = np.asarray(signal_1d, dtype=np.float64)
    no = N.universal_short_time_fourier_transform(
        x, n_fft=256, hop_size=32, beta=1.5, mode="filtering", prior_model=prior
    )
    to = T.universal_short_time_fourier_transform(
        torch.from_numpy(x), n_fft=256, hop_size=32, beta=1.5, mode="filtering", prior_model=prior
    )

    assert to[0].dtype == torch.complex128
    assert to[1].dtype == torch.complex128
    assert to[-1].dtype == torch.complex128
    assert to[3].dtype == torch.float64
    assert np.array_equal(no[2], to[2].numpy())
    assert _rel(no[0], to[0].numpy()) < 1e-7
    assert _rel(no[1], to[1].numpy()) < 1e-7
    assert np.allclose(no[3], to[3].numpy(), atol=1e-7)

    max_L = int(to[4][0][0][-1])
    reconstructed = T.inverse_universal_spectrogram(
        to[1], len(x), n_fft=256, hop_size=32, max_L=max_L
    )
    assert reconstructed.dtype == torch.float64
    assert torch.mean((torch.from_numpy(x) - reconstructed) ** 2).item() < 1e-24


def test_backends_return_the_same_fields(prior):
    x = np.random.default_rng(3).standard_normal(700)
    no = N.universal_short_time_fourier_transform(x, n_fft=128, hop_size=16, prior_model=prior)
    to = T.universal_short_time_fourier_transform(
        torch.from_numpy(x), n_fft=128, hop_size=16, prior_model=prior)
    assert type(no) is type(to)
    for name in no._fields:
        a, b = getattr(no, name), getattr(to, name)
        if name == "blend_info":
            assert all(np.allclose(wa, wb) for (_, wa), (_, wb) in zip(a, b))
        elif a is None:
            assert b is None
        else:
            assert np.allclose(a, b.numpy(), atol=1e-12), name


# ---------------------------------------------------------------------------
# The stay prior (two-mode dyadic trellis) in both backends
# ---------------------------------------------------------------------------
def test_backends_have_the_same_signature_and_default_prior():
    import inspect

    for name in ("universal_short_time_fourier_transform", "multichannel_stft",
                 "inverse_universal_spectrogram"):
        numpy_parameters = inspect.signature(getattr(N, name)).parameters
        torch_parameters = inspect.signature(getattr(T, name)).parameters
        assert list(numpy_parameters) == list(torch_parameters), name
        for key in numpy_parameters:
            assert numpy_parameters[key].default == torch_parameters[key].default, (name, key)
    default = inspect.signature(T.universal_short_time_fourier_transform).parameters["prior_model"].default
    assert default == "stay" and T.PRIOR_MODELS == N.PRIOR_MODELS == ("stay", "run_length")
    with pytest.raises(ValueError, match="prior_model"):
        T.universal_short_time_fourier_transform(torch.zeros(64), prior_model="ternary")
    with pytest.raises(ValueError, match="lattice"):
        T.universal_short_time_fourier_transform(torch.zeros(64), lattice="octave")


@pytest.mark.parametrize("clock", [dyadic_length_lattice(4), dyadic_memory_lattice(4),
                                   dyadic_length_lattice(1), dyadic_length_lattice(0)],
                         ids=["length", "memory", "one-scale", "single-window"])
def test_batched_trellis_is_the_numpy_trellis(clock):
    """The torch recursion equals the NumPy recursion frame by frame, for every row of a batch."""
    rng = np.random.default_rng(len(clock))
    num_frames, batch, J = 70, 3, len(clock) - 1
    likelihood = np.exp(-1.5 * rng.exponential(1.0, size=(batch, num_frames, J + 1)))
    batched = T._BatchedTrellis(clock, batch, torch.float64, torch.device("cpu"))
    singles = [TwoModeDyadicTrellis(clock) for _ in range(batch)]
    for m in range(num_frames):
        available = clock <= (m + 1 if clock[0] == 1 else m)       # window fits in the hops seen so far
        n_available = int(np.count_nonzero(available))
        frame = np.where(available, likelihood[:, m], 0.0)
        prior = batched.window_prior(n_available).numpy()
        posterior, evidence = batched.update(torch.from_numpy(frame), n_available)
        for row, single in enumerate(singles):
            assert np.allclose(prior[row], single.window_prior(available), atol=1e-14)
            expected_posterior, expected_evidence = single.update(likelihood[row, m], available)
            assert np.allclose(posterior[row].numpy(), expected_posterior, atol=1e-13)
            assert np.isclose(evidence[row].item(), expected_evidence, rtol=1e-12)
            assert np.isclose(batched.root[row].item(), single.root, atol=1e-14)
            assert np.allclose(batched.steady[row].numpy(), single.steady, atol=1e-14)
            assert np.allclose(batched.expanding[row].numpy(), single.expanding, atol=1e-14)


@pytest.mark.parametrize("n_fft, hop, beta", CONFIGS + [(1024, 32, 1.5)])
@pytest.mark.parametrize("lattice", ["length", "memory"])
def test_stay_prior_backends_match_in_float64(signal_1d, n_fft, hop, beta, lattice):
    numpy_diagnostics, torch_diagnostics = {}, {}
    no = N.universal_short_time_fourier_transform(
        signal_1d, n_fft=n_fft, hop_size=hop, beta=beta, mode="filtering",
        prior_model="stay", lattice=lattice, diagnostics=numpy_diagnostics)
    to = T.universal_short_time_fourier_transform(
        torch.from_numpy(signal_1d), n_fft=n_fft, hop_size=hop, beta=beta, mode="filtering",
        prior_model="stay", lattice=lattice, diagnostics=torch_diagnostics)
    assert np.array_equal(no.blend_info[0][0], to.blend_info[0][0])
    assert np.array_equal(no.dominant_lengths, to.dominant_lengths.numpy())
    assert np.allclose(no.pmf_history, to.pmf_history.numpy(), atol=1e-10)
    assert _rel(no.analysis_spectrogram, to.analysis_spectrogram.numpy()) < 1e-10
    assert _rel(no.filtering_spectrogram, to.filtering_spectrogram.numpy()) < 1e-10
    for key in ("mix_loss", "prior_history"):
        assert numpy_diagnostics[key].shape == tuple(torch_diagnostics[key].shape)
        assert np.allclose(numpy_diagnostics[key], torch_diagnostics[key].numpy(), atol=1e-10), key
    # the path starts in the root: the longest window that fits, here the only one
    assert to.pmf_history[0, 0].item() == 1.0
    rebuilt = T.inverse_universal_spectrogram(
        to.filtering_spectrogram, len(signal_1d), hop_size=hop, n_fft=n_fft, lattice=lattice)
    assert torch.mean((torch.from_numpy(signal_1d) - rebuilt) ** 2).item() < 1e-24
    analysis, filtering = T.blend_guided_stft(
        torch.from_numpy(signal_1d), to.blend_info, n_fft=n_fft, hop_size=hop)
    assert torch.allclose(analysis, to.analysis_spectrogram, atol=1e-12)
    assert torch.allclose(filtering, to.filtering_spectrogram, atol=1e-12)


def test_stay_prior_diagnostics_follow_the_batch_convention(signal_1d, prior):
    x = torch.tensor(np.stack([signal_1d, np.roll(signal_1d, 40)]))
    batched, first = {}, {}
    T.universal_short_time_fourier_transform(x, prior_model=prior, diagnostics=batched)
    out = T.universal_short_time_fourier_transform(x[0], prior_model=prior, diagnostics=first)
    frames, states = out.pmf_history.shape
    assert batched["mix_loss"].shape == (2, frames) and first["mix_loss"].shape == (frames,)
    assert batched["prior_history"].shape == (2, frames, states)
    assert torch.allclose(batched["mix_loss"][0], first["mix_loss"], atol=1e-12)
    assert torch.allclose(batched["prior_history"][0], first["prior_history"], atol=1e-12)
    assert torch.allclose(first["prior_history"].sum(dim=-1), torch.ones(frames, dtype=x.dtype))
    numpy_diagnostics = {}
    N.universal_short_time_fourier_transform(signal_1d, prior_model=prior, diagnostics=numpy_diagnostics)
    tolerance = 1e-10 if prior == "stay" else 1e-6            # the run-length table is float32 in NumPy
    assert np.allclose(numpy_diagnostics["mix_loss"], first["mix_loss"].numpy(), atol=tolerance)


def test_torch_longest_window_regret_is_bounded(signal_1d):
    """Theorem 2 with k = 0 on the torch backend: mix loss minus the loss of the longest
    available window stays below c_eta / beta < 0.84 / beta at every frame."""
    beta, n_fft, hop = 1.5, 256, 32
    diagnostics = {}
    out = T.universal_short_time_fourier_transform(
        torch.from_numpy(signal_1d), n_fft=n_fft, hop_size=hop, beta=beta, diagnostics=diagnostics)
    lengths = out.blend_info[0][0]
    costs_all = out.candidate_entropies.numpy()
    longest = mix = 0.0
    worst = -np.inf
    for m in range(costs_all.shape[0]):
        costs = costs_all[m, lengths <= (m + 1) * hop]
        spread = np.std(costs) if len(costs) > 1 else 0.0
        longest += (costs[-1] - costs.min()) / (spread + 1e-6)
        mix += diagnostics["mix_loss"][m].item()
        worst = max(worst, mix - longest)
    assert worst <= 0.84 / beta
