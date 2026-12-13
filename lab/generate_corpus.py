import csv
import wave
import hashlib
from pathlib import Path

from piper import PiperVoice, SynthesisConfig

project = Path(__file__).resolve().parents[1]
models = project / "benchmark-results" / "voices"
output = project / "benchmark-results" / "corpus"

output.mkdir(parents=True, exist_ok=True)

cases = [
    (
        "de_male_normal",
        "de_DE-thorsten-medium",
        1.0,
        "Ich habe dir gestern gesagt, dass wir heute etwas frueher losfahren muessen."
    ),
    (
        "de_female_normal",
        "de_DE-kerstin-medium",
        1.0,
        "Ich habe dir gestern gesagt, dass wir heute etwas frueher losfahren muessen."
    ),
    (
        "de_male_fast",
        "de_DE-thorsten-medium",
        0.75,
        "Wenn du jetzt nicht sofort mitkommst, werden wir den letzten Zug verpassen."
    ),
    (
        "de_female_fast",
        "de_DE-kerstin-medium",
        0.75,
        "Wenn du jetzt nicht sofort mitkommst, werden wir den letzten Zug verpassen."
    ),
    (
        "de_male_slow",
        "de_DE-thorsten-medium",
        1.35,
        "Ich weiss wirklich nicht, was du damit sagen willst."
    ),
    (
        "de_female_short",
        "de_DE-kerstin-medium",
        1.0,
        "Nein. Doch. Warum? Wirklich? Natuerlich."
    ),
    (
        "fr_female_normal",
        "fr_FR-siwis-medium",
        1.0,
        "Bonjour monsieur. Je ne comprends pas ce que vous voulez dire."
    )
]

replacements = {
    "frueher": "fr\u00fcher",
    "muessen": "m\u00fcssen",
    "weiss": "wei\u00df",
    "Natuerlich": "Nat\u00fcrlich"
}

voices = {}
hashes = {}
rows = []

for case, model, speed, text in cases:

    for old, new in replacements.items():
        text = text.replace(old, new)

    if model not in voices:
        path = models / f"{model}.onnx"
        voices[model] = PiperVoice.load(str(path))

        with path.open("rb") as f:
            hashes[model] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

    target = output / f"{case}.wav"

    with wave.open(str(target), "wb") as wav:
        voices[model].synthesize_wav(
            text,
            wav,
            syn_config=SynthesisConfig(
                length_scale=speed
            )
        )

    with wave.open(str(target), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()

    rows.append({
        "id": case,
        "wav": str(target),
        "voice": model,
        "language": model[:2],
        "length_scale": speed,
        "duration": round(duration, 3),
        "reference": text,
        "model_sha256": hashes[model]
    })

    print(case, round(duration, 2), "seconds")

with (output / "manifest.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

print("CORPUS READY:", len(rows), "samples")
