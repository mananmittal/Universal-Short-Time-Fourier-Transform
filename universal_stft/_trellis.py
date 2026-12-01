"""Two-mode dyadic trellis with block lower Hessenberg transitions (the stay prior).

This is the prior over window schedules of the U-STFT manuscript (kernel in
Section IV-C, recursion in Section V-A) and the default of the transform,
``prior_model="stay"``. Frames are counted from 1.

Bank and clock
    The manuscript and every experiment use the dyadic bank: scale ``j`` has
    the window ``2**j * H``, ``j = 0..J`` (memory ``2**j - 1`` past hops).
    Scales ``0..J-1`` are the finite scales and the root is the longest window
    ``2**J * H``; while that window does not fit yet, the root uses the longest
    window that does. On this bank the transform passes the *clock*
    ``c_j = 2**j`` (the window length in hops, ``dyadic_length_lattice(J)``):

    * scale ``j`` is a reset target of the root after frame ``m`` when
      ``c_j <= m``, that is, when its window lies within the ``m`` hops
      observed so far;
    * scale ``j`` ticks after frame ``m`` when ``c_{j+1} = 2**(j+1)`` divides
      ``m``, so the window can double once every ``2**(j+1)`` frames;
    * the transition from frame ``m`` to frame ``m + 1`` uses the rates
      ``eta_m`` and ``rho_m``.

    ``lattice="memory"`` of the transform is kept as an option that the
    manuscript does not use: memory states ``s_0 = 0``, ``s_j = 2**(j-1)``
    (windows ``(s_j + 1) * H``) with the clock ``c_j = s_j``
    (``dyadic_memory_lattice(J)``).

States
    The root ``r`` and, for every finite scale ``j``, a Steady state ``(j, S)``
    and an Expanding state ``(j, E)``. Both use window ``j``.

Kernel ``K_m``, applied after frame ``m >= 1``. The path starts in the root.
    eta_m  = 1 / (2 m ln^2(m + e))      reset rate of the root
    rho_m  = 1 / (2 m)                  reset rate of every other state
    zeta_j = 1 / (j + 2)^2              stop probability
    lambda(i | j) = (j + 1) / (j (i + 1)(i + 2)),  0 <= i < j   reset target
    J_m    = #{j < J : c_j <= m}        finite scales that the root may enter

    (K1) The root resets to ``(i, E)`` with probability
         ``eta_m * lambda(i | J_m)``, ``i < J_m``, and is maintained with
         probability ``1 - eta_m``.
    (K2) ``(j, S)`` and ``(j, E)`` reset with probability ``rho_m``: to
         ``(i, E)`` with probability ``lambda(i | j)``, ``i < j``, when
         ``j >= 1``, and to ``(0, E)`` when ``j = 0``.
    (K3) With the remaining probability ``1 - rho_m``, ``(j, S)`` is maintained.
    (K4) With the remaining probability ``1 - rho_m``, ``(j, E)`` is maintained
         unless ``c_{j+1}`` divides ``m`` (a tick of scale ``j``). At a tick it
         grows to ``(j + 1, E)`` (to the root when ``j + 1 = J``) with
         probability ``1 - zeta_j``, settles in ``(j, S)`` with probability
         ``zeta_j / 2`` and waits in ``(j, E)`` with probability ``zeta_j / 2``.

No transition raises the scale by more than one, nothing but the growth of the
last finite scale enters the root, and a reset only moves to a lower scale (or
restarts scale 0). With the two modes of a scale taken as one block, the
transition matrix is therefore block lower Hessenberg in the scale index at
every frame, and one frame costs ``O(J)`` operations.

The class below is the NumPy recursion. The PyTorch backend runs the same
kernel on a batch (``universal_stft.torch.stft._BatchedTrellis``) and takes
its constants and per-frame coefficients from this class, so the two backends
cannot drift apart.
"""
import math

import numpy as np


def dyadic_memory_lattice(num_scales):
    """``[0, 1, 2, 4, ..., 2**(J-1)]`` with ``J = num_scales`` finite scales."""
    if num_scales < 0:
        raise ValueError("num_scales must be nonnegative")
    return np.asarray([0] + [2 ** (j - 1) for j in range(1, num_scales + 1)], dtype=np.int64)


def dyadic_length_lattice(num_scales):
    """Clock ``[1, 2, 4, ..., 2**J]`` of the released bank ``H, 2H, 4H, ...``
    (the window lengths in hops), with ``J = num_scales`` finite scales."""
    if num_scales < 0:
        raise ValueError("num_scales must be nonnegative")
    return np.asarray([2 ** j for j in range(num_scales + 1)], dtype=np.int64)


class TwoModeDyadicTrellis:
    """Forward recursion of the two-mode dyadic trellis (the stay prior).

    ``lattice[j]`` is the clock ``c_j`` of scale ``j`` for ``j = 0..J``; the
    last entry belongs to the root. The manuscript uses the released bank,
    ``dyadic_length_lattice(J)`` (window lengths in hops). Any increasing
    integer lattice with ``lattice[1] >= 1`` gives a valid kernel (scale ``j``
    then ticks at the multiples of ``lattice[j + 1]``), but the reset-and-grow
    statements of the manuscript are proved for the released bank only.

    Between frames the object holds the prior of the next frame:
    ``root`` (scalar), ``steady`` and ``expanding`` (one entry per finite scale).
    """

    def __init__(self, lattice):
        lattice = np.asarray(lattice, dtype=np.int64)
        if lattice.ndim != 1 or len(lattice) == 0:
            raise ValueError("lattice must be a non-empty one-dimensional array")
        if lattice[0] < 0 or np.any(np.diff(lattice) <= 0):
            raise ValueError("lattice must be nonnegative and strictly increasing")
        self.lattice = lattice
        self.J = len(lattice) - 1
        J = self.J
        j = np.arange(J, dtype=float)
        self._zeta = 1.0 / (j + 2.0) ** 2                       # zeta_j
        self._target = 1.0 / ((j + 1.0) * (j + 2.0))            # 1 / ((i + 1)(i + 2))
        self._ratio = np.zeros(J)                               # (j + 1) / j, j >= 1
        self._ratio[1:] = (j[1:] + 1.0) / j[1:]
        self._tick_period = lattice[1:]                         # scale j ticks when s_{j+1} | m
        self.root = 1.0                                         # pi_0 is a point mass on the root
        self.steady = np.zeros(J)
        self.expanding = np.zeros(J)
        self.m = 0                                              # frames observed so far

    # ------------------------------------------------------------------ interface used by the transform
    def window_prior(self, available):
        """Prior weight of every window for the next frame (the root counts for the longest available window)."""
        top = int(np.flatnonzero(available)[-1])
        weights = np.zeros(self.J + 1)
        weights[:self.J] = self.steady + self.expanding
        weights[top] += self.root
        return weights

    def update(self, likelihood, available):
        """Bayes step with the likelihood of every window in the new frame, then the transition ``K_m``.

        Returns the posterior weight of every window and the evidence
        (the prior-weighted likelihood of the frame).
        """
        J = self.J
        top = int(np.flatnonzero(available)[-1])
        likelihood = np.where(available, likelihood, 0.0)
        root = self.root * likelihood[top]
        steady = self.steady * likelihood[:J]
        expanding = self.expanding * likelihood[:J]
        evidence = float(root + steady.sum() + expanding.sum())
        self.root = root / evidence
        self.steady = steady / evidence
        self.expanding = expanding / evidence
        posterior = np.zeros(J + 1)
        posterior[:J] = self.steady + self.expanding
        posterior[top] += self.root
        self.m += 1
        self._advance()
        return posterior, evidence

    # ------------------------------------------------------------------ kernel K_m
    def frame_coefficients(self, m):
        """Coefficients of ``K_m``: ``(eta_m, rho_m, J_m, tick)``.

        ``tick[j]`` is 1.0 when scale ``j`` ticks after frame ``m`` and 0.0
        otherwise. Both backends read the kernel from here.
        """
        eta = 0.5 / (m * math.log(m + math.e) ** 2)
        rho = 0.5 / m
        J_m = int(np.count_nonzero(self.lattice[:self.J] <= m))
        tick = (m % self._tick_period == 0).astype(float)      # chi_m(j)
        return eta, rho, J_m, tick

    def _advance(self):
        """Replace the posterior ``mu_m`` held in the object by the prior ``pi_m`` of frame ``m + 1``."""
        m = self.m
        J = self.J
        if J == 0:
            return                                              # a single window: the root only
        eta, rho, J_m, tick = self.frame_coefficients(m)
        mu_root, mu_S, mu_E = self.root, self.steady, self.expanding
        mu_bar = mu_S + mu_E

        # B_m(i): mass that resets into (i, E). The sum over j > i is a suffix sum.
        weighted = self._ratio * mu_bar                         # (j + 1) / j * mu_bar(j), zero at j = 0
        suffix = np.cumsum(weighted[::-1])[::-1]                # sum over j >= i
        above = np.append(suffix[1:], 0.0)                      # sum over j > i
        B = self._target * rho * above
        if J_m >= 1:
            B[:J_m] += self._target[:J_m] * eta * (J_m + 1.0) / J_m * mu_root
            new_root = (1.0 - eta) * mu_root
        else:
            new_root = mu_root
        B[0] += rho * mu_bar[0]

        keep = 1.0 - rho
        zeta = self._zeta
        grow = keep * tick * (1.0 - zeta) * mu_E                # leaves (j, E) for scale j + 1
        new_root += grow[J - 1]
        new_S = keep * (mu_S + tick * 0.5 * zeta * mu_E)
        new_E = B + keep * (1.0 - tick * (1.0 - 0.5 * zeta)) * mu_E
        new_E[1:] += grow[:J - 1]
        self.root, self.steady, self.expanding = float(new_root), new_S, new_E

    # ------------------------------------------------------------------ dense form of the same kernel
    @property
    def num_states(self):
        """Number of trellis states, ``2 J + 1``."""
        return 2 * self.J + 1

    def transition_matrix(self, m):
        """Dense ``(2J+1, 2J+1)`` matrix of ``K_m``, the kernel applied after frame ``m >= 1``.

        States are ordered ``[root, (0,S), ..., (J-1,S), (0,E), ..., (J-1,E)]``
        and entry ``[u, v]`` is the probability of moving from ``u`` to ``v``.
        The rows are obtained by pushing unit masses through ``_advance``, so
        this is the kernel that the recursion runs, not a second definition.
        It is meant for audits; the transform itself never builds it.
        """
        if m < 1:
            raise ValueError("m must be at least 1")
        J = self.J
        saved = (self.root, self.steady, self.expanding, self.m)
        matrix = np.zeros((2 * J + 1, 2 * J + 1))
        try:
            for u in range(2 * J + 1):
                unit = np.zeros(2 * J + 1)
                unit[u] = 1.0
                self.root, self.steady, self.expanding = float(unit[0]), unit[1:J + 1].copy(), unit[J + 1:].copy()
                self.m = int(m)
                self._advance()
                matrix[u, 0] = self.root
                matrix[u, 1:J + 1] = self.steady
                matrix[u, J + 1:] = self.expanding
        finally:
            self.root, self.steady, self.expanding, self.m = saved
        return matrix

    def state_window(self, num_available):
        """Window index of every trellis state, in the order of ``transition_matrix``,
        at a frame in which the first ``num_available`` windows fit: scale ``j``
        for ``(j, S)`` and ``(j, E)``, the longest window that fits for the root."""
        J = self.J
        index = np.empty(2 * J + 1, dtype=np.int64)
        index[0] = int(num_available) - 1
        index[1:J + 1] = np.arange(J)
        index[J + 1:] = np.arange(J)
        return index


# Name used by the first version of this module and by the audit scripts that
# accompany the manuscript.
MemoryLengthTrellis = TwoModeDyadicTrellis
