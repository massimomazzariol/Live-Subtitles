"""German Unicode edit counts, speaker-time and rendered-word metrics for AMD acceptance."""
from collections import defaultdict
from functools import lru_cache
import re
import numpy as np

from lab.advanced_asr_lab import words


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b):
            nxt.append(min(row[j]+(x != y), row[j+1]+1, nxt[-1]+1))
        row = nxt
    return row[-1]


def final_outcome(target, predicted, edits):
    """Conservative last-token classification across equally good edit paths."""
    if not target:
        return "no_reference"
    if not predicted:
        return "deleted"
    if target[-1] == predicted[-1]:
        return "matched"
    choices = [kind for kind,a,b in (("deleted",target[:-1],predicted),
                                      ("substituted",target[:-1],predicted[:-1]),
                                      ("extra_tail",target,predicted[:-1]))
               if distance(a,b)+1 == edits]
    return choices[0] if len(choices)==1 else "ambiguous"


def assignment(cost):
    @lru_cache(None)
    def best(i, mask):
        if i == len(cost):
            return 0
        return min(cost[i][j]+best(i+1, mask | (1 << j))
                   for j in range(len(cost)) if not mask & (1 << j))
    return best(0, 0)


def cp_errors(ref, hyp, strict=False):
    a, b = defaultdict(list), defaultdict(list)
    for r in ref:
        a[r["speaker"]].extend(words(r["text"]))
    unknown = 0
    for w, _, _, k, *_ in hyp:
        if k is None and strict:
            unknown += len(words(w))
        else:
            b[k].extend(words(w))
    # Also report a conservative variant where unknown is never mapped to a speaker.
    m = max(len(a),len(b))
    left = list(a.values()) + [[]]*(m-len(a))
    right = list(b.values()) + [[]]*(m-len(b))
    return assignment([[distance(x,y) for y in right] for x in left]) + unknown


def der(ref, segments, duration):
    t = np.arange(.005, duration, .01)
    keep = np.ones(len(t),bool)
    def active(rows):
        by = {}
        for k,a,b in rows:
            by.setdefault(k, np.zeros(len(t),bool))
            by[k] |= (t >= a) & (t < b)
        return list(by.values())
    for r in ref:
        for edge in (r["start"],r["end"]):
            keep &= abs(t-edge) >= .15
    a = active([(r["speaker"],r["start"],r["end"]) for r in ref if r["text"]])
    b = active(segments)
    n = max(len(a),len(b))
    def grid(rows):
        return np.array(rows + [np.zeros(len(t),bool)]*(n-len(rows)),int)[:,keep]
    if not n:
        return 0,0
    r,h = grid(a), grid(b)
    errors = int(np.maximum(r.sum(axis=0),h.sum(axis=0)).sum()) + assignment((-r@h.T).tolist())
    return errors,int(r.sum())


def percent(x,n):
    return round(100*x/n,2) if n else None


def percentiles(values):
    return [round(float(x),2) for x in np.percentile(values,[50,95,99])] if values else []


def score_case(case, data):
    lo = case["start"]
    hi = lo + case["duration"]
    ref = case["ref"]
    hyp = [w for w in data["words"] if lo <= w[1] < hi]
    segments = [(s,max(0,a-lo),min(hi,b)-lo) for s,a,b in data["segments"] if b>lo and a<hi]
    text = " ".join(w[0] for w in hyp)
    target = words(" ".join(r["text"] for r in ref))
    predicted = words(text)
    errors = distance(target,predicted)
    final = final_outcome(target,predicted,errors)
    cp = cp_errors(ref,hyp)
    de, frames = der(ref,segments,case["duration"])
    ids = {w[3] for w in hyp if w[3] is not None}
    missing = sum(w[3] is None for w in hyp)
    switches = 0
    last_id = {}
    for r in ref:
        assigned = [w[3] for w in hyp if r["start"] <= w[1]-lo < r["end"] and w[3] is not None]
        if assigned:
            k = max(assigned, key=assigned.count)
            switches += int(last_id.get(r["speaker"], k) != k)
            last_id[r["speaker"]] = k
    duplicates = sum(words(a[0]) == words(b[0]) and a[1] == b[1] for a,b in zip(hyp,hyp[1:]))
    wrong_script = len(re.findall(r"[\u0400-\u052f\u0600-\u06ff\u4e00-\u9fff]+", text))
    return dict(name=case["name"], n=len(target), errors=errors, wer=percent(errors,len(target)),
                strict=cp_errors(ref,hyp,True),
                cp_errors=cp, cpwer=percent(cp,len(target)), der_errors=de, frames=frames,der=percent(de,frames),
                false_speakers=max(0,len(ids)-len({r["speaker"] for r in ref if r["text"]})),
                switches=switches, duplicates=duplicates, unknown=missing, emitted=len(hyp),
                final=final, missing_final=int(final=="deleted"),
                final_mismatch=int(final not in ("matched","no_reference")), unexpected_script=wrong_script,
                auxiliary=sum(w[5] for w in hyp))


def summary(data):
    cases = [score_case(c,data) for c in data["cases"]]
    def total(k):
        return sum(c[k] for c in cases)
    latency = data.get("latency",[])
    times = {k:percentiles([r[k] for r in latency if k in r])
             for k in ("visible","pending","confirmed","assigned")}
    lines = [t for t,frame in data.get("frames",[]) if frame and t>=0]
    # Anchor last words to the publisher's timed speech segments when available.
    # Unlike decoder times, these are independent of the recognizer.
    anchored = []
    for c in data["cases"]:
        if c["name"] not in ("tune_de","holdout_de"):
            continue
        for turn in c["ref"]:
            suffix = words(turn["text"])[-2:]
            end = c["start"]+turn["end"]
            if len(suffix) < 2:
                continue
            for t, frame in data.get("frames",[]):
                if end-1 <= t <= end+3:
                    painted = words(" ".join(text for line in frame for text,_ in line))
                    if any(painted[i:i+2]==suffix for i in range(len(painted)-1)):
                        anchored.append(round((t-end)*1000,2))
                        break
    return dict(key=data["key"],kind=data["kind"],cases=cases,wer=percent(total("errors"),total("n")),
                cpwer=percent(total("cp_errors"),total("n")),strict=percent(total("strict"),total("n")),
                der=percent(total("der_errors"),total("frames")),
                unknown=percent(total("unknown"),total("emitted")), process=percentiles(data["costs"]),
                first_ms=round(lines[0]*1000,1) if lines else None, latency=times,
                phrase_end_ms=anchored, rendered=sum("visible" in r for r in latency),
                latency_n={k:sum(k in r for r in latency) for k in times},
                **{k:total(k) for k in ("false_speakers","switches","duplicates","missing_final","final_mismatch",
                                        "unexpected_script","auxiliary")})


if __name__ == "__main__":
    import sys
    from bench.acceptance import OUT, load, save
    for folder in sys.argv[1:] or ["screen"]:
        results = [summary(load(p)) for p in sorted((OUT/folder).glob("*.json"))
                   if p.stem.endswith(("-slot","-memory","-overlap"))]
        save(OUT/(folder+"-metrics.json"),results)
        for r in results:
            print(r["key"], r["wer"],r["der"],r["cpwer"],r["unknown"],r["missing_final"],r["process"][1])
