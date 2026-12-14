"""Re-score captured word spans with offsets in 80 ms native frames, without rerunning ASR."""
import argparse
from bench.acceptance import OUT, BASE, load, save
from bench.acceptance_metrics import summary
from live_subtitles.diarization_live import choose_speaker


def sweep(data):
    scores = []
    for frames in range(8):
        delay = frames*.08
        shifted = []
        for text, a, b, k, t, verified in data["words"]:
            if not verified:
                k = choose_speaker(max(0,a-delay), b-delay, data["segments"], 1e6)
            shifted.append([text,a,b,k,t,verified])
        score = summary(dict(data,words=shifted))
        scores.append([frames,score["cpwer"],score["strict"],score["unknown"]])
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+")
    parser.add_argument("--key",default=BASE)
    args = parser.parse_args()
    for folder in args.folders:
        table = sweep(load(OUT/folder/(args.key+".json")))
        save(OUT/(folder+"-"+args.key+"-sweep.json"),table)
        print(folder,table)
