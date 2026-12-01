"""Write ``release_1_0_0_reference.json`` from the code of release 1.0.0.

The file holds what version 1.0.0 returns for the test signal of
``tests/conftest.py``. ``tests/test_release_reference.py`` compares the
run-length prior of the current package with it.

Usage, from the repository root::

    mkdir /tmp/v100 && git archive v1.0.0 universal_stft | tar -x -C /tmp/v100
    mv /tmp/v100/universal_stft /tmp/v100/ustft_v100
    python tests/data/make_release_reference.py /tmp/v100

The package of release 1.0.0 is imported under the name ``ustft_v100`` so it
cannot be confused with the installed one.
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import chirp

CONFIGS = [(256, 32, 1.5), (128, 16, 0.5)]


def test_signal():
    """The ``signal_1d`` fixture of ``tests/conftest.py``."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1.0, 2000, endpoint=False)
    x = chirp(t, f0=800, t1=1.0, f1=60, method="hyperbolic")
    return (x + 0.2 * rng.standard_normal(x.shape)).astype(np.float64)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main(release_dir):
    sys.path.insert(0, str(release_dir))
    import ustft_v100.numpy.stft as release

    x = test_signal()
    cases = []
    for n_fft, hop, beta in CONFIGS:
        out = release.universal_short_time_fourier_transform(
            x, n_fft=n_fft, hop_size=hop, beta=beta, mode="filtering")
        cases.append({
            "n_fft": n_fft, "hop_size": hop, "beta": beta,
            "dominant_lengths": out.dominant_lengths.tolist(),
            "pmf_history": out.pmf_history.tolist(),
            "blended_entropies": out.blended_entropies.tolist(),
            "sha256": {
                "pmf_history": digest(out.pmf_history),
                "analysis_spectrogram": digest(out.analysis_spectrogram),
                "filtering_spectrogram": digest(out.filtering_spectrogram),
            },
        })
    record = {
        "release": "1.0.0",
        "signal_sha256": digest(x),
        "environment": {
            "machine": platform.machine(), "system": platform.system(),
            "numpy": np.__version__, "scipy": scipy.__version__,
        },
        "cases": cases,
    }
    target = Path(__file__).with_name("release_1_0_0_reference.json")
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {target}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
