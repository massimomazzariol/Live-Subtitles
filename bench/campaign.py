"""Run one stage at a time. Desktop, calibrated, audio-on and tray play sound. All evidence is local."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.acceptance import BASE, OUT, ROOT, save

FINALISTS = [BASE,"auto-3-wet-slot","auto-2-raw-slot","auto-2-wet-slot"]
GROUPS = {
    "human": ["holdout_de"],
    "similar": ["holdout_mm","holdout_ff","holdout_mf_fast"],
    "turns": ["holdout_four","holdout_mm_short","holdout_mm_extreme"],
    "overlap": ["holdout_mm_overlap","holdout_mm_noise5","holdout_mm_quiet_echo"],
    "pause": ["holdout_return","de_female_normal","de_male_normal"],
    "acoustic": ["music5","quiet35","pause_noise"],
    "switch": ["mixed","de_male_fast","silence","noise_only"],
}


def invoke(name, module, options, timeout, revision=None):
    OUT.mkdir(parents=True,exist_ok=True)
    env = os.environ.copy()
    tested_revision = revision or subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="amd-check-") as tmp:
        paths = [str(ROOT)]
        if revision:
            archive = Path(tmp)/"source.zip"
            subprocess.run(["git","archive","--format=zip","-o",str(archive),revision,"live_subtitles"],
                           cwd=ROOT,check=True)
            paths.insert(0,str(archive))
        env["PYTHONPATH"] = os.pathsep.join(paths)
        cmd = [sys.executable,"-P","-X","utf8","-u","-m","bench."+module,*options]
        log = OUT / (name+".log")
        print(name, flush=True)
        with log.open("w",encoding="utf-8") as f:
            try:
                code = subprocess.run(cmd, env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                      timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                code = -1
        text = log.read_text(encoding="utf-8",errors="replace")
        warnings = [s for s in text.splitlines() if any(x in s.lower() for x in
                    ("nanobind","leaked","warning","traceback","error:","disabled"))]
        save(OUT/(name+".status"),dict(exit=code, seconds=time.monotonic()-started,
             revision=tested_revision,
             options=options,warnings=warnings))
        if code:
            raise RuntimeError(text[-1200:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["screen","interviews","holdout","desktop","paced","soak","baseline",
                                         "whisper","recheck","languages","tray","duet","duet-de","calibrated","audio-on"])
    parser.add_argument("--key",default=BASE)
    parser.add_argument("--seconds",type=int,default=3600)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.stage in ("tray","desktop","calibrated","audio-on"):
        from bench.endpoint import output_level
        level = output_level()
        print("Default playback endpoint",level,flush=True)
        if level["muted"] or level["percent"] == 0:
            save(OUT/(args.stage+"-blocked.json"),level)
            raise SystemExit("BLOCKED: output muted or at zero. No playback attempted.")
    if args.stage in ("screen","interviews","holdout"):
        if args.stage == "screen":
            invoke("screen","acceptance",[],1200)
        elif args.stage == "interviews":
            keys = FINALISTS+["auto-1-raw-slot","auto-1-wet-slot","de-3-raw-slot","de-3-wet-slot"]
            invoke("interviews","acceptance",["--keys",*keys,"--cases","tune_de","--out","interviews"],300)
        else:
            for name, cases in GROUPS.items():
                invoke(name,"acceptance",["--keys",*FINALISTS,"--cases",*cases,"--out",name],300)
        return
    if args.stage in ("duet","duet-de"):
        keys = [BASE,"auto-3-raw-memory","auto-3-raw-overlap","de-3-raw-slot"]
        for key in (keys if args.stage == "duet" else keys[-1:]):
            invoke("duet-"+key,"desktop_amd",["--key",key,"--cases","holdout_mm","duet_holdout_mm_equal",
                   "duet_holdout_single","holdout_ff","duet_holdout_ff_equal","--out","duet"],115)
    elif args.stage == "tray":
        invoke("tray","tray_smoke",[],55)
    elif args.stage == "languages":
        invoke("languages","acceptance",["--keys",BASE,"de-3-raw-slot","--cases","human_switch","--out","languages"],180)
    elif args.stage == "whisper":
        invoke("whisper","acceptance",["--keys",*FINALISTS,"--cases","whisper","--out","whisper"],180)
    elif args.stage == "recheck":
        for name, cases in GROUPS.items():
            invoke("new-"+name,"acceptance",["--keys",args.key,"--cases",*cases,"--out","new-"+name],150)
    elif args.stage == "baseline":
        for rev in ("4e881aa","f01f3cf"):
            invoke(rev,"desktop_amd",["--cases","de_male_normal","de_female_short","holdout_de","--out",rev],120,rev)
    elif args.stage in ("desktop","calibrated","audio-on"):
        stage = "wasapi" if args.stage=="desktop" else args.stage
        invoke(stage+"-"+args.key,"desktop_amd",["--wasapi","--key",args.key,"--cases",
               "de_male_normal","de_female_short","holdout_de","--out",stage],110)
    elif args.stage == "paced":
        invoke("paced-"+args.key,"desktop_amd",["--key",args.key,"--cases","de_male_normal",
               "de_female_short","holdout_de","--out","paced"],110)
    else:
        name = f"soak-{args.seconds}"
        invoke(name+"-"+args.key,"desktop_amd",["--key",args.key,"--resample","--cases","tune_de","tune_mf_fast",
               "tune_mm_noise5","tune_mm_overlap","mixed","de_male_normal","--seconds",str(args.seconds),
               "--out",name],args.seconds+90)


if __name__ == "__main__":
    main()
