"""Fetch only two short licensed interview excerpts for local evaluation."""
import argparse
import hashlib
import json
import subprocess
import urllib.request
import wave

from bench.acceptance import EVIDENCE as OUT, RATE, load, save

EPISODES = [("fg100-stellarator", 2472, "tune"),
            ("fg099-biodiversitaet-von-mikroorganismen", 2455, "holdout")]


def excerpt(episode, file_id, split):
    page = f"https://forschergeist.de/podcast/{episode}/"
    path = OUT / (episode[:5] + ".json")
    if not path.exists():
        urllib.request.urlretrieve(page + "?podlove_transcript=json_podcastindex", path)
    segments = load(path)["segments"]
    # Pick the most alternating contiguous passage without consulting ASR results.
    def turns(rows):
        return sum(a["speaker"] != b["speaker"] for a, b in zip(rows, rows[1:]))
    candidates = []
    for row in segments:
        t = row["startTime"]
        if 65 <= t <= 230:
            group = [s for s in segments if t <= s["startTime"] and s["endTime"] <= t+40]
            if group and group[-1]["endTime"] - t > 32:
                candidates.append(group)
    chosen = max(candidates, key=turns)
    start, end = chosen[0]["startTime"], chosen[-1]["endTime"]
    speakers = sorted(set(s["speaker"] for s in chosen))
    if len(speakers) < 2:
        raise ValueError("No speaker changes")
    name = split + "_de"
    wav = OUT / "human" / (name + ".wav")
    wav.parent.mkdir(exist_ok=True)
    url = f"https://forschergeist.de/podlove/file/{file_id}/s/feed/c/mp3/{episode}.mp3"
    if not wav.exists():
        req = urllib.request.Request(url, headers={"Range": "bytes=0-6999999"})
        with urllib.request.urlopen(req, timeout=40) as response:
            prefix = response.read(7000000)
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ss", str(start),
                              "-t", str(end-start), "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-"],
                             input=prefix, stdout=subprocess.PIPE, check=True).stdout
        if abs(len(pcm)/32000 - (end-start)) > .02:
            raise ValueError("Short MP3 prefix")
        with wave.open(str(wav), "wb") as writer:
            writer.setparams((1, 2, RATE, 0, "NONE", "NONE"))
            writer.writeframes(pcm)
    print(split, episode, start, end, speakers, turns(chosen))
    return dict(id=name, wav=wav.name, sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                source=page, start=start, end=end, speakers=speakers, author="Forschergeist / Tim Pritlove",
                license="https://creativecommons.org/licenses/by-sa/4.0/", modifications="excerpt, mono 16 kHz, rebased times",
                segments=[dict(speaker=speakers.index(s["speaker"]), start=s["startTime"]-start,
                               end=s["endTime"]-start, text=s["body"]) for s in chosen])


def whisper():
    """Non-commercial evaluation only. Human-read English whispered speech."""
    url = ("https://datasets-server.huggingface.co/filter?dataset=shangeth%2Fexpresso&config=read"
           "&split=test&where=%22style%22%3D%27whisper%27&offset=0&length=3")
    with urllib.request.urlopen(url,timeout=40) as response:
        rows = json.load(response)["rows"]
    parts, turns = [], []
    pos = 0
    for item in rows:
        row = item["row"]
        if row["style"] != "whisper" or row["speaker_id"] != 1:
            raise ValueError("unexpected Expresso sample")
        src = row["audio"][0]["src"]
        if not src.startswith("https://"):
            raise ValueError("unexpected audio URL")
        with urllib.request.urlopen(src,timeout=30) as response:
            audio = response.read(4000000)
        pcm = subprocess.run(["ffmpeg","-v","error","-i","pipe:0","-ar",str(RATE),"-ac","1","-f","s16le","-"],
                             input=audio,stdout=subprocess.PIPE,check=True).stdout
        turns.append(dict(speaker=0, start=pos, end=pos+len(pcm)/32000,text=row["text"],source=row["id"]))
        parts.extend([pcm,bytes(16000)])
        pos = turns[-1]["end"]+.5
    wav = OUT / "human/whisper.wav"
    with wave.open(str(wav),"wb") as writer:
        writer.setparams((1,2,RATE,0,"NONE","NONE"))
        writer.writeframes(b"".join(parts))
    return dict(id="whisper",wav=wav.name,sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                source="https://huggingface.co/datasets/shangeth/expresso",author="Nguyen et al., Expresso",
                license="https://creativecommons.org/licenses/by-nc/4.0/",modifications="mono 16 kHz, joined with pauses",
                segments=turns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--whisper", action="store_true", help="add CC BY-NC English samples for personal evaluation")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [excerpt(*e) for e in EPISODES]
    if args.whisper:
        rows.append(whisper())
    save(OUT / "human/manifest.json", rows)
