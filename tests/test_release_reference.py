"""The run-length prior must return what release 1.0.0 returned.

``tests/data/release_1_0_0_reference.json`` was written by the code of release
1.0.0 itself (see ``tests/data/make_release_reference.py``). In the environment
that wrote it (same machine type, operating system, NumPy and SciPy) the
comparison is bit for bit. Elsewhere the last bit of ``exp`` and ``log`` may
differ between builds, so the comparison allows rounding error only.

The second test needs no stored file: it replays the recursion of release
1.0.0 from the scores and must agree bit for bit on every platform.
"""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pytest
import scipy

from universal_stft._shared import transition_probabilities
from universal_stft.numpy import stft as N
from conftest import CONFIGS

REFERENCE = json.loads(
    (Path(__file__).parent / "data" / "release_1_0_0_reference.json").read_text())


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _same_environment():
    recorded = REFERENCE["environment"]
    return recorded == {
        "machine": platform.machine(), "system": platform.system(),
        "numpy": np.__version__, "scipy": scipy.__version__,
    }


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda c: f"nfft{c['n_fft']}")
def test_run_length_prior_reproduces_release_1_0_0(signal_1d, case):
    out = N.universal_short_time_fourier_transform(
        signal_1d, n_fft=case["n_fft"], hop_size=case["hop_size"], beta=case["beta"],
        mode="filtering", prior_model="run_length")
    pmf = np.asarray(case["pmf_history"])
    digests = {name: _digest(getattr(out, name)) for name in case["sha256"]}
    bit_for_bit = (
        _digest(signal_1d) == REFERENCE["signal_sha256"] and digests == case["sha256"]
        and np.array_equal(out.pmf_history, pmf)
        and np.array_equal(out.blended_entropies, case["blended_entropies"])
    )
    if _same_environment():
        assert bit_for_bit
    # On any platform: the same window trajectory and the same posterior up to rounding.
    assert np.array_equal(out.dominant_lengths, case["dominant_lengths"])
    assert np.allclose(out.pmf_history, pmf, rtol=0.0, atol=1e-9)
    assert np.allclose(out.blended_entropies, case["blended_entropies"], rtol=0.0, atol=1e-9)


def _release_recursion(costs, lengths, hop, beta):
    """Posterior recursion of release 1.0.0, written out from the scores."""
    table = transition_probabilities(lengths, hop).astype(np.float32)
    num_frames, num_states = costs.shape
    prior = np.zeros(num_states)
    prior[0] = 1.0
    pmf = np.zeros((num_frames, num_states))
    for m in range(num_frames):
        available = lengths <= (m + 1) * hop
        frame_costs = costs[m, available]
        spread = np.std(frame_costs) if len(frame_costs) > 1 else 0.0
        likelihood = np.zeros(num_states)
        likelihood[available] = np.exp(-beta / (spread + 1e-6) * (frame_costs - np.min(frame_costs)))
        posterior = prior * likelihood
        evidence = np.sum(posterior)
        if evidence < 1e-30:
            posterior = np.zeros(num_states)
            posterior[0] = 1.0
        else:
            posterior = posterior / evidence
        pmf[m] = posterior
        reset = np.sum(posterior * table[:, 0])
        prior = posterior * table[:, 1] + np.concatenate(([reset], (posterior * table[:, 2])[:-1]))
        prior = prior / np.sum(prior)
    return pmf


@pytest.mark.parametrize("n_fft, hop, beta", CONFIGS + [(1024, 32, 1.5)])
def test_run_length_prior_is_the_release_recursion_bit_for_bit(signal_1d, n_fft, hop, beta):
    out = N.universal_short_time_fourier_transform(
        signal_1d, n_fft=n_fft, hop_size=hop, beta=beta, prior_model="run_length")
    lengths = out.blend_info[0][0]
    pmf = _release_recursion(out.candidate_entropies, lengths, hop, beta)
    assert np.array_equal(out.pmf_history, pmf)
    assert out.pmf_history[0, 0] == 1.0                      # release 1.0.0 starts on the shortest window
    # the output is the posterior mixture of the candidate spectra, as in release 1.0.0
    for m in (0, len(pmf) // 2, len(pmf) - 1):
        assert np.array_equal(out.analysis_spectrogram[m], pmf[m] @ out.all_candidate_spectrograms[:, m])


def test_the_two_priors_share_scores_and_differ_in_the_posterior(signal_1d):
    stay = N.universal_short_time_fourier_transform(signal_1d)
    run_length = N.universal_short_time_fourier_transform(signal_1d, prior_model="run_length")
    assert np.array_equal(stay.candidate_entropies, run_length.candidate_entropies)
    assert np.array_equal(stay.all_candidate_spectrograms, run_length.all_candidate_spectrograms)
    assert not np.allclose(stay.pmf_history, run_length.pmf_history)


def test_torch_run_length_prior_matches_release_reference(signal_1d):
    torch = pytest.importorskip("torch")
    from universal_stft.torch import stft as T

    for case in REFERENCE["cases"]:
        out = T.universal_short_time_fourier_transform(
            torch.from_numpy(signal_1d), n_fft=case["n_fft"], hop_size=case["hop_size"],
            beta=case["beta"], prior_model="run_length")
        assert np.array_equal(out.dominant_lengths.numpy(), case["dominant_lengths"])
        assert np.allclose(out.pmf_history.numpy(), case["pmf_history"], rtol=0.0, atol=1e-7)
