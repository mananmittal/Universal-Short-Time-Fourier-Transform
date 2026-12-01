"""Numbers of Section VI and the check of the regret theorem on every run.

Input: the case archive that benchmarks.run_paper writes with --case-archive and the summary.json of that pipeline
run. Output (in OUT_DIR):
    rerun_numbers.json    every number that the text of Section VI quotes, per case
    theorem_check.json    mix loss minus the loss of the longest window, of each fixed window and of the best
                          reset-and-grow schedule with k resets, at every prefix, against Theorem 2 and Corollary 1
    analyze_reruns.log    the same in readable form

Loss units: the archive stores the emission beta * d_{m,s} and the cumulative mix loss in nats; this script divides
by beta, so that L^mix and D are in the units of the manuscript (standardized loss d_{m,s}).

Usage, from the repository root:

    python -m benchmarks.analyze_reruns STAY_ARCHIVE STAY_SUMMARY OUT_DIR

The manuscript reports the stay prior (the two-mode dyadic trellis, the default of the package) only, and this is
all the script needs. A sweep with the prior of release 1.0.0 (``run_paper --prior run_length``) can be analysed
next to it with the two options below; its entries are then listed under "run_length", and the theorem makes no
claim for them.

    python -m benchmarks.analyze_reruns STAY_ARCHIVE STAY_SUMMARY OUT_DIR \
        --run-length-archive RUN_LENGTH_ARCHIVE --run-length-summary RUN_LENGTH_SUMMARY
"""
import argparse
import json
import math
import os

import numpy as np

OUT = "."
C_ETA = 0.832906            # upper bound on c_eta (benchmarks.verify_stay_prior); the manuscript quotes c_eta < 0.84
LOG = []


def say(text=""):
    print(text, flush=True)
    LOG.append(text)


def load(directory, name):
    meta = json.load(open(os.path.join(directory, name + ".json")))
    with np.load(os.path.join(directory, name + ".npz")) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def fixed_constant(j, c_eta=C_ETA):
    return (c_eta + (j / 2.0 + 2.0) * math.log(2.0) + 2.0 * math.log(math.log(2 ** j + math.e))
            + math.log((j + 1.0) * (j + 2.0)) + 2.0 * math.log(j + 2.0))


def theorem_bound(M, k, beta, c_eta=C_ETA):
    M = np.asarray(M, dtype=float)
    return (k * (np.log(M) + 2.0 * np.log(np.log(M + math.e)) + math.log(8.0)) + c_eta) / beta


def reset_and_grow_costs(d, J):
    """C[q, t] = loss of frames q+1..t (1-based) of the schedule that resets after frame q and then grows at
    every tick, with no further reset. Row 0 is unused. Window after the reset: scale 0 at frame q+1; scale j
    moves to j+1 after a frame m with 2^(j+1) | m; scale J is the root (the longest window)."""
    M = d.shape[0]
    C = np.zeros((M + 1, M + 1))
    frames = np.arange(1, M + 1)
    for q in range(1, M):
        w = np.zeros(M - q, dtype=int)              # window index at frames q+1..M
        j, m = 0, q + 1                             # scale at frame m
        pos = 0
        while pos < M - q:
            if j == J:
                w[pos:] = J
                break
            nxt = (m // 2 ** (j + 1)) * 2 ** (j + 1)
            if nxt < m:
                nxt += 2 ** (j + 1)                 # first tick of scale j at a frame >= m
            end = min(nxt, M)                       # scale j through frame `end`
            w[pos:pos + (end - m + 1)] = j
            pos += end - m + 1
            m = end + 1
            j += 1
        seg = d[np.arange(q, M), w]
        C[q, q + 1:] = np.cumsum(seg)
    return C


def analyse(meta, a, prior):
    beta = meta["beta"]
    E = a["emission_loss"]
    d = E / beta
    M, W = d.shape
    J = W - 1
    count = np.sum(np.isfinite(d), axis=1)
    top = count - 1
    rows = np.arange(M)
    frames = np.arange(1, M + 1)
    mix = a["mix_curve"] / beta
    pmf = a["pmf"]
    lengths = np.asarray(meta["lengths"])
    hop = meta["hop_size"]
    fixed = np.stack([np.cumsum(d[rows, np.minimum(j, top)]) for j in range(W)])      # (W, M)
    best_fixed = int(np.argmin(fixed[:, -1]))
    dom = np.argmax(pmf, axis=1)
    change_frames = (np.flatnonzero(np.diff(dom) != 0) + 2).tolist()                   # 1-based frame of the new window
    fw = a["framewise_indices"]
    out = {
        "prior_model": meta["prior_model"], "frames": int(M), "beta": beta, "fs": meta["fs"], "n_fft": meta["n_fft"],
        "hop": hop, "windows_in_hops": (lengths // hop).tolist(),
        "mix_loss": float(mix[-1]),
        "mix_loss_nats": float(a["mix_curve"][-1]),
        "loss_longest_window": float(fixed[J, -1]),
        "loss_fixed_windows": {f"{int(lengths[j] // hop)}H": float(fixed[j, -1]) for j in range(W)},
        "best_fixed_window": f"{int(lengths[best_fixed] // hop)}H",
        "loss_best_fixed_window": float(fixed[best_fixed, -1]),
        "mix_minus_longest": float(mix[-1] - fixed[J, -1]),
        "mix_minus_best_fixed": float(mix[-1] - fixed[best_fixed, -1]),
        "hindsight_schedule_loss": float(a["comparator_emission_curve"][-1] / beta),
        "hindsight_schedule_code_nats": float(a["path_code_curve"][-1]),
        "regret_to_hindsight_nats_per_frame": float((a["mix_curve"][-1] - a["comparator_emission_curve"][-1]) / M),
        "code_of_hindsight_nats_per_frame": float(a["path_code_curve"][-1] / M),
        "dominant_window_changes": int(np.count_nonzero(np.diff(dom))),
        "dominant_change_frames_first20": change_frames[:20],
        "share_frames_longest_dominant": float(np.mean(dom == J)),
        "share_frames_dominant_by_window": {f"{int(lengths[j] // hop)}H": float(np.mean(dom == j)) for j in range(W)},
        "framewise_changes": int(np.count_nonzero(np.diff(fw))),
        "share_frames_longest_is_framewise_minimum": float(np.mean(fw == J)),
        "joint_h3_bits": meta["joint_h3_bits"],
        "fixed_window_h3_bits": {f"{int(lengths[j] // hop)}H": float(a["fixed_window_h3_bits"][j]) for j in range(W)},
        "reconstruction_relative_l2": meta["reconstruction_relative_l2"],
        "transform_seconds": meta["transform_seconds"],
    }
    # ---------------- regret against the longest window and the fixed windows, every prefix
    reg_long = mix - fixed[J]
    check = {"longest": {"max_regret": float(reg_long.max()), "at_frame": int(np.argmax(reg_long)) + 1,
                         "final_regret": float(reg_long[-1]),
                         "bound_c_eta_over_beta": C_ETA / beta, "bound_084_over_beta": 0.84 / beta,
                         "holds": bool(reg_long.max() <= C_ETA / beta + 1e-9)}}
    check["fixed"] = {}
    for j in range(J):
        valid = frames > 2 ** j
        reg = (mix - fixed[j])[valid]
        bnd = (0.5 * np.log(frames[valid]) + fixed_constant(j)) / beta
        margin = bnd - reg
        i = int(np.argmin(margin))
        check["fixed"][f"{2 ** j}H"] = {
            "C_j": fixed_constant(j), "final_regret": float(reg[-1]), "final_bound": float(bnd[-1]),
            "max_regret": float(reg.max()), "smallest_margin": float(margin[i]), "at_frame": int(frames[valid][i]),
            "holds": bool(margin.min() >= -1e-9)}
    # ---------------- regret against the best reset-and-grow schedule with k resets, every prefix
    C = reset_and_grow_costs(d, J)
    K = min(40, M - 1)
    F = np.full((K + 1, M + 1), np.inf)              # F[k, t]: least loss of frames 1..t with k resets before t
    F[0, 1:] = fixed[J]
    rg = {}
    worst_margin, worst_at = np.inf, None
    for k in range(0, K + 1):
        if k >= 1:
            prev = F[k - 1].copy()
            prev[:k] = np.inf                        # the k-th reset follows frame q >= k
            cand = prev[:, None] + C                 # (q, t)
            mask = np.arange(M + 1)[:, None] >= np.arange(M + 1)[None, :]
            cand[mask] = np.inf                      # reset frame q < t
            F[k] = cand.min(axis=0)
        t = np.arange(k + 1, M + 1)
        reg = mix[t - 1] - F[k, t]
        bnd = theorem_bound(t, k, beta)
        margin = bnd - reg
        i = int(np.argmin(margin))
        if margin[i] < worst_margin:
            worst_margin, worst_at = float(margin[i]), (k, int(t[i]))
        if k <= 12 or k % 5 == 0:
            rg[str(k)] = {"least_loss_reset_and_grow": float(F[k, M]), "regret": float(reg[-1]), "bound": float(bnd[-1]),
                          "max_regret_over_prefixes": float(reg.max()), "smallest_margin_over_prefixes": float(margin[i]),
                          "at_frame": int(t[i])}
    kbest = int(np.argmin(F[:, M]))
    check["reset_and_grow"] = {
        "k_max": K, "by_k": rg, "smallest_margin_all_k_all_prefixes": worst_margin, "at_k_frame": list(worst_at),
        "k_of_least_loss": kbest, "least_loss_over_k": float(F[kbest, M]),
        "holds": bool(worst_margin >= -1e-9)}
    check["general_certificate_margin_nats"] = float(
        a["comparator_emission_curve"][-1] + a["path_code_curve"][-1] - a["mix_curve"][-1])
    check["all_hold"] = bool(check["longest"]["holds"] and all(v["holds"] for v in check["fixed"].values())
                             and check["reset_and_grow"]["holds"])
    return out, check, {"d": d, "pmf": pmf, "dom": dom, "fw": fw, "J": J, "mix": mix, "fixed": fixed}


def runs_of(values):
    """Run-length encoding of an integer sequence as (first frame, last frame, value), frames from 1."""
    values = np.asarray(values)
    cuts = np.flatnonzero(np.diff(values) != 0) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(values)]
    return [(int(s) + 1, int(e), int(values[s])) for s, e in zip(starts, ends)]


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Numbers of Section VI and the check of the regret bounds.")
    parser.add_argument("stay_archive", help="case archive of a run with the stay prior")
    parser.add_argument("stay_summary", help="data/audit/summary.json of that run")
    parser.add_argument("out_dir")
    parser.add_argument("--run-length-archive", default=None,
                        help="optional: case archive of a run with --prior run_length")
    parser.add_argument("--run-length-summary", default=None, help="optional: summary.json of that run")
    arguments = parser.parse_args()
    if bool(arguments.run_length_archive) != bool(arguments.run_length_summary):
        parser.error("--run-length-archive and --run-length-summary go together")
    OUT = arguments.out_dir
    os.makedirs(OUT, exist_ok=True)
    dirs, summaries = {}, {}
    if arguments.run_length_archive:
        dirs["run_length"] = arguments.run_length_archive
        summaries["run_length"] = json.load(open(arguments.run_length_summary))
    dirs["stay"] = arguments.stay_archive
    summaries["stay"] = json.load(open(arguments.stay_summary))
    both = "run_length" in dirs
    names = sorted(f[:-5] for f in os.listdir(dirs["stay"]) if f.endswith(".json"))
    numbers, checks = {}, {}
    extra = {}
    for name in names:
        numbers[name], checks[name] = {}, {}
        for prior, directory in dirs.items():
            meta, a = load(directory, name)
            assert meta["prior_model"] == prior, (name, prior, meta["prior_model"])
            out, check, raw = analyse(meta, a, prior)
            if "method_rows" in meta:
                out["method_rows"] = {r["method"]: {k: r[k] for k in (
                    "tone_separation_db", "transient_width_ms", "switches_per_s", "impulse_reset_latency_ms",
                    "long_acquisition_latency_ms", "normalized_renyi3")} for r in meta["method_rows"]}
                out["snr_db"] = meta["snr_db"]
                out["seed"] = meta["seed"]
                # the two impulses: frames whose longest window contains the impulse sample
                J = raw["J"]
                lengths = np.asarray(meta["lengths"])
                span = int(lengths[-1] // meta["hop_size"])
                imp = {}
                for t in meta["click_times"]:
                    f0 = int(round(t * meta["fs"])) // meta["hop_size"] + 1          # 1-based frame of the impulse
                    sl = slice(f0 - 1, f0 - 1 + span)
                    w_long = raw["pmf"][sl, J]
                    fw = raw["fw"][sl]
                    dd = raw["d"][sl]
                    gain = dd[:, J] - np.min(dd, axis=1)
                    imp[f"{t:g}s"] = {
                        "impulse_frame": f0,
                        "min_posterior_weight_longest": float(w_long.min()),
                        "frames_with_longest_weight_below_half": int(np.sum(w_long < 0.5)),
                        "frames_where_a_shorter_window_has_smaller_loss": int(np.sum(fw != J)),
                        "largest_loss_gain_of_a_shorter_window": float(gain.max()),
                        "sum_loss_gain_of_shorter_windows": float(gain.sum()),
                        "dominant_windows_in_hops": sorted(set(int(lengths[i] // meta["hop_size"]) for i in raw["dom"][sl])),
                    }
                    imp[f"{t:g}s"]["cost_of_reset_out_of_root_nats"] = float(
                        math.log(2.0 * f0 * math.log(f0 + math.e) ** 2))
                out["impulses"] = imp
            if name in ("hyperbolic_chirp", "controlled_clean"):
                # runs (first frame, last frame, window) of the framewise minimum and of the dominant window
                hop_len = np.asarray(meta["lengths"]) // meta["hop_size"]
                out["framewise_minimum_runs"] = [(s, e, f"{int(hop_len[v])}H") for s, e, v in runs_of(raw["fw"])][:40]
                out["dominant_window_runs"] = [(s, e, f"{int(hop_len[v])}H") for s, e, v in runs_of(raw["dom"])][:40]
            if name == "controlled_clean":
                out["first_frame_of_the_two_tones"] = int(round(1.0 * meta["fs"])) // meta["hop_size"] + 1
            numbers[name][prior] = out
            checks[name][prior] = check
        if both:
            r, t = numbers[name]["run_length"], numbers[name]["stay"]
            assert r["loss_fixed_windows"] == t["loss_fixed_windows"], "both priors must score identical candidates"
            numbers[name]["stay_minus_run_length_mix_loss"] = t["mix_loss"] - r["mix_loss"]
            numbers[name]["stay_over_run_length_mix_loss"] = t["mix_loss"] / r["mix_loss"]

    # ---------------- controlled sweep: medians over the six seeds per SNR
    sweep = {}
    for snr in ("-10", "0", "10", "20"):
        group = [n for n in names if n.startswith(f"controlled_snr{snr}dB_seed")]
        if not group:
            continue
        entry = {"seeds": len(group)}
        for prior in dirs:
            g = [numbers[n][prior] for n in group]
            med = lambda f: float(np.median([f(x) for x in g]))
            rng = lambda f: [float(min(f(x) for x in g)), float(max(f(x) for x in g))]
            entry[prior] = {
                "mix_loss_median": med(lambda x: x["mix_loss"]), "mix_loss_range": rng(lambda x: x["mix_loss"]),
                "loss_longest_window_median": med(lambda x: x["loss_longest_window"]),
                "loss_best_fixed_window_median": med(lambda x: x["loss_best_fixed_window"]),
                "mix_minus_best_fixed_range": rng(lambda x: x["mix_minus_best_fixed"]),
                "share_frames_shortest_dominant_median": med(lambda x: x["share_frames_dominant_by_window"]["1H"]),
                "tone_separation_db_median": med(lambda x: x["method_rows"]["trellis"]["tone_separation_db"]),
                "transient_width_ms_median": med(lambda x: x["method_rows"]["trellis"]["transient_width_ms"]),
                "dominant_window_changes_median": med(lambda x: x["dominant_window_changes"]),
                "share_frames_longest_dominant_median": med(lambda x: x["share_frames_longest_dominant"]),
                "h3_bits_median": med(lambda x: x["joint_h3_bits"]["posterior_blend"]),
                "min_posterior_weight_longest_at_impulses": rng(
                    lambda x: min(v["min_posterior_weight_longest"] for v in x["impulses"].values())),
                "realizations_with_weight_below_half_at_an_impulse": int(sum(
                    any(v["frames_with_longest_weight_below_half"] > 0 for v in x["impulses"].values()) for x in g)),
                "greedy_tone_separation_db_median": med(lambda x: x["method_rows"]["greedy"]["tone_separation_db"]),
                "greedy_transient_width_ms_median": med(lambda x: x["method_rows"]["greedy"]["transient_width_ms"]),
                "best_fixed_tone_separation_db_median": med(lambda x: x["method_rows"]["best_fixed"]["tone_separation_db"]),
                "best_fixed_transient_width_ms_median": med(lambda x: x["method_rows"]["best_fixed"]["transient_width_ms"]),
                "best_fixed_windows": sorted(set(x["best_fixed_window"] for x in g)),
                "framewise_changes_median": med(lambda x: x["framewise_changes"]),
                "h3_bits_framewise_median": med(lambda x: x["joint_h3_bits"]["framewise_selection"]),
                "h3_bits_best_fixed_median": med(lambda x: x["joint_h3_bits"]["best_fixed_support"]),
            }
        if both:
            entry["stay_lower_mix_loss_in"] = int(sum(
                numbers[n]["stay"]["mix_loss"] < numbers[n]["run_length"]["mix_loss"] for n in group))
            entry["median_mix_loss_ratio_stay_over_run_length"] = (
                entry["stay"]["mix_loss_median"] / entry["run_length"]["mix_loss_median"])
        sweep[snr + " dB"] = entry
    numbers["_controlled_sweep"] = sweep
    numbers["_pipeline_summary"] = {
        prior: {"regret_suite": s["regret_suite"], "configuration": s["configuration"],
                "median_metrics_dyadic": {k: v for k, v in s["median_metrics"].items() if k.startswith("geometric")}}
        for prior, s in summaries.items()}
    # ---------------- constants of the prior that the text quotes
    numbers["_priors"] = {}
    if both:
        from universal_stft._shared import transition_probabilities
        table = transition_probabilities(np.array([1, 2, 4, 8, 16]) * 32, 32)
        numbers["_priors"].update({
            "run_length_transitions_reset_stay_grow": {f"{w}H": [float(v) for v in row] for w, row in zip((1, 2, 4, 8, 16), table)},
            "run_length_largest_maintain_probability": float(table[:, 1].max()),
            "run_length_reset_cost_from_longest_window_nats": float(-math.log(table[-1, 0])),
            "run_length_maintain_cost_longest_window_nats_per_frame": float(-math.log(table[-1, 1])),
            "run_length_maintain_cost_longest_window_nats": {str(m): float(-m * math.log(table[-1, 1])) for m in (512, 938, 1875)},
        })
    numbers["_priors"].update({
        "stay_reset_cost_nats": {str(m): {"finite_scale_ln_2m": math.log(2.0 * m),
                                            "root_ln_2m_plus_2lnln": math.log(2.0 * m) + 2.0 * math.log(math.log(m + math.e))}
                                    for m in (100, 257, 385, 500, 1000, 1875)},
        "stay_longest_window_bound_loss_units": {"c_eta_over_beta": C_ETA / 1.5, "0.84_over_beta": 0.84 / 1.5},
    })
    all_hold = all(checks[n]["stay"]["all_hold"] for n in names)
    checks["_summary"] = {
        "cases": len(names), "stay_bounds_hold_in_all_cases": bool(all_hold),
        "largest_regret_to_longest_window_stay": max(checks[n]["stay"]["longest"]["max_regret"] for n in names),
        "bound_longest": C_ETA / 1.5,
        "smallest_margin_fixed_windows_stay": min(
            v["smallest_margin"] for n in names for v in checks[n]["stay"]["fixed"].values()),
        "smallest_margin_reset_and_grow_stay": min(
            checks[n]["stay"]["reset_and_grow"]["smallest_margin_all_k_all_prefixes"] for n in names),
        "c_eta_upper": C_ETA, "fixed_window_constants_with_c_eta_0.84": {
            f"{2 ** j}H": fixed_constant(j, 0.84) for j in range(4)},
    }
    if both:
        checks["_summary"]["note"] = "run_length entries are listed next to the stay prior; the theorem makes no claim for that prior"
    json.dump(numbers, open(os.path.join(OUT, "rerun_numbers.json"), "w"), indent=1)
    json.dump(checks, open(os.path.join(OUT, "theorem_check.json"), "w"), indent=1)

    # ---------------- readable log
    main_cases = ["controlled_clean", "controlled_snr0dB_seed0", "hyperbolic_chirp", "humpback_whale_song", "snapping_shrimp"]
    say("Cumulative mix loss on the dyadic bank (beta = 1.5), loss units of the manuscript")
    say(f"{'case':28s} {'M':>5s} " + (f"{'run-length':>11s} " if both else "") + f"{'stay':>9s} {'longest':>9s} {'best fixed':>16s}")
    for n in main_cases:
        if n not in numbers:
            continue
        t = numbers[n]["stay"]
        say(f"{n:28s} {t['frames']:5d} " + (f"{numbers[n]['run_length']['mix_loss']:11.2f} " if both else "")
            + f"{t['mix_loss']:9.2f} {t['loss_longest_window']:9.2f} "
            f"{t['loss_best_fixed_window']:9.2f} ({t['best_fixed_window']})")
    say()
    say("Theorem check, stay prior (regret = mix loss minus comparator loss, loss units)")
    for n in names:
        c = checks[n]["stay"]
        rgk = c["reset_and_grow"]
        say(f"{n:28s} longest: max {c['longest']['max_regret']:7.3f} <= {c['longest']['bound_c_eta_over_beta']:.3f} | "
            f"fixed: min margin {min(v['smallest_margin'] for v in c['fixed'].values()):7.2f} | "
            f"reset-and-grow k<=%d: min margin {rgk['smallest_margin_all_k_all_prefixes']:7.2f} at (k, M) = {tuple(rgk['at_k_frame'])} | "
            % rgk["k_max"] + ("HOLDS" if c["all_hold"] else "VIOLATED"))
    say()
    say("ALL BOUNDS HOLD" if all_hold else "A BOUND IS VIOLATED")
    open(os.path.join(OUT, "analyze_reruns.log"), "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
