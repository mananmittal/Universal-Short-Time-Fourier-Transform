"""Numbers that Section VI of the manuscript quotes, formatted as they are printed.

Input: ``rerun_numbers.json`` and ``theorem_check.json`` written by
``benchmarks.analyze_reruns``, the figure edition of ``benchmarks.run_paper``
(stay prior) and the chirp table ``joint_entropy_regret.csv`` of
``benchmarks.joint_entropy_collection``. Output: ``figure_numbers.json`` (end
values of the plotted chirp curves) and ``section6_values.json`` (one formatted
string per number of the text). Every assertion below is a qualitative statement
of the text; the script stops if the data no longer support one of them.

The manuscript reports the stay prior (the two-mode dyadic trellis) only, and
so does this script. The speech experiment is not part of the sweep (its
recording is not bundled); its numbers come from the same analysis of its own
case archive.

Usage, from the repository root:

    python -m benchmarks.section6_values ANALYSIS_DIR STAY_EDITION CHIRP_JOINT_CSV
"""
import csv
import json
import math
import os
import sys

import numpy as np

from benchmarks.figure_export import load_evidence

L = "stay"


def figure_numbers(edition, joint_csv):
    """End values of the curves of the chirp diagnostics figure."""
    spec = load_evidence(os.path.join(edition, "data", "hyperbolic-chirp", "hyperbolic-chirp_diagnostics"))
    entry = {}
    for panel in spec["panels"]:
        for line in panel["lines"]:
            if line["label"] in ("U-STFT regret", "Path-code bound") and "regret" in panel["title"].lower():
                x, y = np.asarray(line["x"]), np.asarray(line["y"])
                entry[line["label"]] = {
                    "final_nats_per_frame": float(y[-1]), "max_after_2s": float(y[x >= 2.0].max()),
                    "at_5s": float(y[np.searchsorted(x, 5.0)]), "common_region_start_s": float(x[0])}
    rows = list(csv.DictReader(open(joint_csv)))
    last = max(int(r["prefix_frames"]) for r in rows)
    entry["joint_2d_regret_bits_final"] = {
        r["method"]: float(r["regret_bits"]) for r in rows if int(r["prefix_frames"]) == last}
    entry["joint_2d_regret_bits_max_posterior_blend"] = max(
        float(r["regret_bits"]) for r in rows if r["method"] == "posterior_blend")
    entry["joint_2d_oracle_bits_final"] = float(
        [r for r in rows if int(r["prefix_frames"]) == last][0]["optimal_joint_h3_bits"])
    entry["joint_2d_oracle_largest_certified_gap_bits"] = max(float(r["oracle_optimality_gap_bits"]) for r in rows)
    entry["joint_2d_prefixes"] = len({r["prefix_frames"] for r in rows})
    return {L: entry}


def section6_values(N, T, F):
    """Formatted values of the text from the analysis (N), the theorem check (T) and the figure numbers (F)."""
    V = {}

    def put(key, value, fmt):
        V[key] = format(value, fmt) if fmt else str(value)

    def window(name):
        return "H" if name == "1H" else name

    # ---------------- Table I
    sw = N["_controlled_sweep"]
    cases = (("clean", "controlled_clean"), ("chirp", "hyperbolic_chirp"),
             ("whale", "humpback_whale_song"), ("shrimp", "snapping_shrimp"))
    for tag, name in cases:
        put(f"{tag}_M", N[name][L]["frames"], "d")
        put(f"{tag}_fwchg", N[name][L]["framewise_changes"], "d")
        put(f"{tag}_T", N[name][L]["mix_loss"], ".1f")
        put(f"{tag}_long", N[name][L]["loss_longest_window"], ".1f")
        put(f"{tag}_best", N[name][L]["loss_best_fixed_window"], ".1f")
        put(f"{tag}_bestw", window(N[name][L]["best_fixed_window"]), "")
    for snr, tag in (("20 dB", "s20"), ("10 dB", "s10"), ("0 dB", "s0"), ("-10 dB", "sm10")):
        e = sw[snr]
        assert e["seeds"] == 6
        put(f"{tag}_fwchg", e[L]["framewise_changes_median"], "g")
        put(f"{tag}_T", e[L]["mix_loss_median"], ".1f")
        put(f"{tag}_long", e[L]["loss_longest_window_median"], ".1f")
        put(f"{tag}_best", e[L]["loss_best_fixed_window_median"], ".1f")
        assert len(e[L]["best_fixed_windows"]) == 1
        put(f"{tag}_bestw", window(e[L]["best_fixed_windows"][0]), "")
    # differences to the best fixed window, as differences of the table entries
    for tag in ("chirp", "whale", "shrimp"):
        assert float(V[f"{tag}_T"]) < float(V[f"{tag}_best"])
        put(f"{tag}_below_best", float(V[f"{tag}_best"]) - float(V[f"{tag}_T"]), ".1f")

    # ---------------- regret bounds
    ts = T["_summary"]
    assert ts["stay_bounds_hold_in_all_cases"]
    put("n_runs", ts["cases"], "d")
    put("max_reg_long", math.ceil(100 * ts["largest_regret_to_longest_window_stay"]) / 100.0, ".2f")
    put("min_margin_fixed", math.floor(10 * ts["smallest_margin_fixed_windows_stay"]) / 10.0, ".1f")
    names = [n for n in T if not n.startswith("_")]
    put("kmax", min(T[n][L]["reset_and_grow"]["k_max"] for n in names), "d")
    pr = N["_priors"]
    put("bound_long", math.ceil(100 * pr["stay_longest_window_bound_loss_units"]["c_eta_over_beta"]) / 100.0, ".2f")

    # ---------------- chirp
    c = N["hyperbolic_chirp"][L]
    fw = c["framewise_minimum_runs"]
    dom = c["dominant_window_runs"]
    long_fw = [r for r in fw if r[1] - r[0] >= 5]             # runs longer than a few frames
    assert [r[2] for r in long_fw] == ["4H", "8H", "8H", "16H"], long_fw
    put("chirp_fw_8H", long_fw[1][0], "d"); put("chirp_fw_16H", long_fw[3][0], "d")
    assert sum(1 for r in fw if r[0] > 10 and r[1] - r[0] < 5) == 1          # one isolated frame after the start-up
    long_dom = [r for r in dom if r[1] - r[0] >= 20]
    assert [r[2] for r in long_dom] == ["4H", "8H", "16H"], long_dom
    put("chirp_dom_4H", long_dom[0][0], "d"); put("chirp_dom_8H", long_dom[1][0], "d"); put("chirp_dom_16H", long_dom[2][0], "d")
    put("chirp_dom_changes", c["dominant_window_changes"], "d")
    put("chirp_early_changes", sum(1 for r in dom[1:] if r[0] <= long_dom[0][0]), "d")
    put("chirp_reg_T", F[L]["U-STFT regret"]["final_nats_per_frame"], ".3f")
    put("chirp_code_T", F[L]["Path-code bound"]["final_nats_per_frame"], ".3f")
    assert F[L]["U-STFT regret"]["final_nats_per_frame"] < F[L]["Path-code bound"]["final_nats_per_frame"]
    put("chirp_h3_T", c["joint_h3_bits"]["posterior_blend"], ".2f")
    put("chirp_h3_long", c["fixed_window_h3_bits"]["16H"], ".2f")
    put("chirp_h3_best", c["joint_h3_bits"]["best_fixed_support"], ".2f")
    put("chirp_h3_greedy", c["joint_h3_bits"]["framewise_selection"], ".2f")
    put("chirp_h3_hind", c["joint_h3_bits"]["constrained_schedule"], ".2f")
    assert min(c["fixed_window_h3_bits"], key=c["fixed_window_h3_bits"].get) == "16H"
    j = F[L]["joint_2d_regret_bits_final"]
    put("chirp_j_T", j["posterior_blend"], ".2f"); put("chirp_j_16H", j["fixed_4"], ".2f"); put("chirp_j_8H", j["fixed_3"], ".2f")
    assert j["fixed_4"] < j["posterior_blend"] < j["fixed_3"]

    # ---------------- controlled
    cl = N["controlled_clean"][L]
    cd = cl["dominant_window_runs"]
    onset = cl["first_frame_of_the_two_tones"]
    put("clean_onset", onset, "d")
    after = [r for r in cd if r[0] > onset and r[2] == "16H"]
    assert len(after) == 1 and after[0][1] == cl["frames"]
    put("clean_back_16H", after[0][0], "d"); put("clean_back_delay", after[0][0] - onset, "d")
    during = [r for r in cd if r[0] < onset and r[1] - r[0] >= 20]
    assert [r[2] for r in during] == ["16H", "8H", "4H"], during
    put("clean_to_8H", during[1][0], "d"); put("clean_to_4H", during[2][0], "d")
    imp = cl["impulses"]
    put("clean_w_long", math.floor(1000 * min(v["min_posterior_weight_longest"] for v in imp.values())) / 1000.0, ".3f")
    assert all(v["frames_where_a_shorter_window_has_smaller_loss"] == 4 for v in imp.values())
    gain = max(v["sum_loss_gain_of_shorter_windows"] for v in imp.values())
    put("clean_gain", gain, ".2f"); put("clean_gain_nats", gain * 1.5, ".1f")
    put("reset_cost_257", imp["2s"]["cost_of_reset_out_of_root_nats"], ".1f")
    assert imp["2s"]["impulse_frame"] == 257 and gain * 1.5 < imp["2s"]["cost_of_reset_out_of_root_nats"]
    e0 = sw["0 dB"]
    put("s0_tone_T", e0[L]["tone_separation_db_median"], ".2f")
    put("s0_tone_fix", e0[L]["best_fixed_tone_separation_db_median"], ".2f"); put("s0_tone_gr", e0[L]["greedy_tone_separation_db_median"], ".2f")
    put("s0_wid_T", e0[L]["transient_width_ms_median"], ".1f")
    put("s0_wid_fix", e0[L]["best_fixed_transient_width_ms_median"], ".1f"); put("s0_wid_gr", e0[L]["greedy_transient_width_ms_median"], ".1f")
    assert V["s0_tone_T"] == V["s0_tone_fix"] and V["s0_wid_T"] == V["s0_wid_fix"] and V["s0_bestw"] == "16H"
    put("s0_wmin_T", math.floor(100 * e0[L]["min_posterior_weight_longest_at_impulses"][0]) / 100.0, ".2f")
    assert e0[L]["realizations_with_weight_below_half_at_an_impulse"] == 0
    put("s0_chg_T", e0[L]["dominant_window_changes_median"], ".1f")
    put("s0_chg_fw", e0[L]["framewise_changes_median"], ".0f")
    em = sw["-10 dB"]
    assert V["sm10_bestw"] == "H"
    put("sm10_fw", em[L]["framewise_changes_median"], ".0f")
    put("sm10_chg_T", em[L]["dominant_window_changes_median"], ".1f")
    put("sm10_Tb_lo", -em[L]["mix_minus_best_fixed_range"][0], ".1f"); put("sm10_Tb_hi", em[L]["mix_minus_best_fixed_range"][1], ".1f")

    # ---------------- marine
    for tag, name in (("whale", "humpback_whale_song"), ("shrimp", "snapping_shrimp")):
        x = N[name][L]
        put(f"{tag}_share_T", 100 * x["share_frames_longest_dominant"], ".0f")
        put(f"{tag}_chg_T", x["dominant_window_changes"], "d")
        put(f"{tag}_fw", x["framewise_changes"], "d")
        put(f"{tag}_h3_T", x["joint_h3_bits"]["posterior_blend"], ".2f")
        put(f"{tag}_h3_long", x["fixed_window_h3_bits"]["16H"], ".2f")
    sh = N["snapping_shrimp"][L]["fixed_window_h3_bits"]
    assert min(sh, key=sh.get) == "2H"
    put("shrimp_h3_2H", sh["2H"], ".2f")
    rec = max(N[n][L]["reconstruction_relative_l2"] for n in N if not n.startswith("_"))
    assert rec < 4e-16
    put("max_reconstruction_error", rec, ".1e")
    return V


def main():
    analysis, stay_edition, joint_csv = sys.argv[1:4]
    N = json.load(open(os.path.join(analysis, "rerun_numbers.json")))
    T = json.load(open(os.path.join(analysis, "theorem_check.json")))
    F = figure_numbers(stay_edition, joint_csv)
    json.dump(F, open(os.path.join(analysis, "figure_numbers.json"), "w"), indent=1)
    V = section6_values(N, T, F)
    json.dump(V, open(os.path.join(analysis, "section6_values.json"), "w"), indent=1)
    print(f"{len(V)} values written to {os.path.join(analysis, 'section6_values.json')}")


if __name__ == "__main__":
    main()
