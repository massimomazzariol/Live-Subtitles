import csv
import wave
from pathlib import Path
from piper import PiperVoice

project = Path(__file__).resolve().parents[1]
corpus = project / "benchmark-results" / "corpus"
models = project / "benchmark-results" / "voices"

rows = list(csv.DictReader(
    (corpus / "manifest.csv").open(
        encoding="utf-8-sig"
    )
))

samples = {r["id"]: r for r in rows}
results = []

def join_samples(case, ids, gap):
    chunks = []
    references = []
    fmt = None

    for name in ids:
        row = samples[name]

        with wave.open(row["wav"], "rb") as wav:
            current = (
                wav.getnchannels(),
                wav.getsampwidth(),
                wav.getframerate()
            )

            if fmt is None:
                fmt = current

            assert fmt == current

            if chunks:
                silence = bytes(
                    round(fmt[2] * gap)
                    * fmt[0] * fmt[1]
                )
                chunks.append(silence)

            chunks.append(
                wav.readframes(wav.getnframes())
            )

        references.append(row["reference"])

    target = corpus / f"{case}.wav"

    with wave.open(str(target), "wb") as wav:
        wav.setnchannels(fmt[0])
        wav.setsampwidth(fmt[1])
        wav.setframerate(fmt[2])
        wav.writeframes(b"".join(chunks))

    results.append({
        "id": case,
        "wav": str(target),
        "reference": " ".join(references)
    })

dialogue = [
    "de_male_normal",
    "fr_female_normal",
    "de_female_fast"
]

join_samples("mix_turns_gap", dialogue, 0.6)
join_samples("mix_turns_fast", dialogue, 0.0)

voice = PiperVoice.load(str(
    models / "de_DE-thorsten-medium.onnx"
))

inline = {
    "mix_inline_fr":
        "Guten Abend, Monsieur. Wie geht es Ihnen?",

    "mix_inline_en":
        "Das war wirklich ein Game Changer."
}

for case, text in inline.items():
    target = corpus / f"{case}.wav"

    with wave.open(str(target), "wb") as wav:
        voice.synthesize_wav(text, wav)

    results.append({
        "id": case,
        "wav": str(target),
        "reference": text
    })

with (corpus / "mixed-manifest.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=["id", "wav", "reference"]
    )
    writer.writeheader()
    writer.writerows(results)

print("MIXED CORPUS READY")

for row in results:
    print(row["id"], row["reference"])
