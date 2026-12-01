"""Publish the figures of a WAV edition to the project page in ``docs/``.

The page shows four figures for each of seven recordings. This script takes
them from the dissertation set of an edition written by
``benchmarks.joint_entropy_collection`` (or ``benchmarks.wav_collection``),
resizes them for the web, writes them to ``docs/assets/plots/<recording>/`` and
rewrites the ``RECORDINGS`` table at the top of ``docs/assets/gallery.js``.
Nothing is recomputed.

    python -m benchmarks.site_gallery --from-edition results/paper_wavs/<edition>
"""

import argparse
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Recordings on the page, in page order. The other WAV files of an edition are
# local test material and are not published.
PAGE_RECORDINGS = (
    "humpback_whale_song.wav", "humpback_whale_and_dolphins.wav", "snapping_shrimp.wav",
    "fish_chorus.wav", "english_speech_1.wav", "english_speech_2.wav", "hyperbolic_chirp.wav",
)
# source figure of the edition -> (file on the page, width in pixels)
PAGE_FIGURES = (
    ("01_spectrograms", "spectrograms.jpg", 1600),
    ("02_regret_time_frequency_total", "entropy-gaps.png", 1400),
    ("03_regret_2d_renyi3", "renyi-regret.png", 1400),
    ("04_blend_weights_pmf", "blend-weights.png", 1400),
)


def window_label(length, hop):
    ratio = int(length) // int(hop)
    return "H" if ratio == 1 else f"{ratio}H"


def publish(edition, docs=None):
    edition = Path(edition).expanduser().resolve()
    docs = Path(docs or ROOT / "docs").resolve()
    index = json.loads((edition / "plot_index.json").read_text())
    inventory = {record["filename"]: record
                 for record in json.loads((edition / "data/wav_inventory.json").read_text())}
    names = {wav["filename"]: wav for wav in index["wavs"]}
    titles = {(plot["filename"], Path(plot["source"]).stem): plot["title"] for plot in index["plots"]}
    recordings = []
    for filename in PAGE_RECORDINGS:
        record, wav = inventory[filename], names[filename]
        slug = record["dataset"]
        target = docs / "assets" / "plots" / slug
        target.mkdir(parents=True, exist_ok=True)
        plots = []
        for stem, name, width in PAGE_FIGURES:
            with Image.open(edition / "dissertation" / slug / f"{stem}.png") as image:
                height = round(image.height * width / image.width)
                small = image.resize((width, height), Image.LANCZOS)
                dpi = image.info.get("dpi", (350, 350))
                if name.endswith(".jpg"):
                    flat = Image.new("RGB", small.size, "white")
                    flat.paste(small, mask=small.split()[3] if small.mode == "RGBA" else None)
                    flat.save(target / name, quality=85, optimize=True, dpi=dpi)
                else:
                    small.save(target / name, optimize=True, dpi=dpi)
            plots.append({"src": f"assets/plots/{slug}/{name}", "title": titles[(filename, stem)]})
        selected = record["selected_lengths_samples"]      # best, middle and worst fixed window
        selected = selected.values() if isinstance(selected, dict) else selected
        windows = sorted(int(length) for length in selected)
        recordings.append({
            "name": wav["name"], "file": filename, "duration": round(float(wav["duration"]), 2),
            "windows": [window_label(length, record["hop_samples"]) for length in windows],
            "plots": plots,
        })
    script = docs / "assets" / "gallery.js"
    text = script.read_text()
    relative = edition.relative_to(ROOT) if ROOT in edition.parents else edition.name
    header = f"/* Generated from {Path(relative).as_posix()}/plot_index.json */\n"
    table = "var RECORDINGS = " + json.dumps(recordings, ensure_ascii=False) + ";\n"
    text, count = re.subn(r"\A/\* Generated from [^\n]*\*/\nvar RECORDINGS = [^\n]*;\n",
                          lambda match: header + table, text)
    if count != 1:
        raise ValueError("gallery.js does not start with the generated RECORDINGS table")
    script.write_text(text)
    print(f"published {len(recordings)} recordings, {len(recordings) * len(PAGE_FIGURES)} figures to {docs}")
    return recordings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--from-edition", type=Path, required=True)
    parser.add_argument("--docs", type=Path, default=None, help="docs folder (default: the repository's)")
    arguments = parser.parse_args()
    publish(arguments.from_edition, arguments.docs)
