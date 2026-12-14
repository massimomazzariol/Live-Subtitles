"""Offline paired speech-enhancement ablation. No production edits.
Run from Live-Subtitles-AMD with .venv. Reuses extreme_speech_lab corpus.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, wave
from pathlib import Path
import numpy as np
import extreme_speech_lab as e

ROOT=Path.cwd(); OUT=ROOT/'benchmark-results'/'enhancement'; RATE=16000
VARIANTS={'baseline-full':('dpdfnet_baseline',0.),'dpdfnet2-full':('dpdfnet2',0.),'dpdfnet2-limit12':('dpdfnet2',12.)}

def sha(x): return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()
def dump(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def check(x,y):
    y=np.asarray(y,dtype=np.float32)
    if y.shape!=x.shape: raise ValueError(f'Length/shape mismatch: {x.shape} -> {y.shape}; do not score unaligned audio')
    if not np.all(np.isfinite(y)): raise ValueError('Nonfinite denoised samples')
    return np.ascontiguousarray(y)

def listen(p,x):
    # Listening copy only; scoring uses float32 without PCM clipping.
    y=x*min(1.,.98/max(float(np.max(np.abs(x))),1e-8))
    with wave.open(str(p),'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(np.rint(y*32767).astype('<i2').tobytes())

def sherpa():
    stage=ROOT/os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd"); handle=os.add_dll_directory(str(stage/'sherpa_onnx/lib')); sys.path.insert(0,str(stage))
    import sherpa_onnx as s
    assert Path(s.__file__).is_relative_to(stage),s.__file__
    for name in ('OfflineSpeechDenoiser','OfflineSpeechDenoiserConfig','OfflineSpeechDenoiserModelConfig','OfflineSpeechDenoiserDpdfNetModelConfig'):
        if not hasattr(s,name): raise RuntimeError(f'Native package lacks {name}')
    print('SHERPA',s.__file__, 'ORT',s.onnxruntime_version,flush=True)
    return s,handle

def enhance(cases,variant):
    s,handle=sherpa(); model,limit=VARIANTS[variant]; path=e.LAB/'models'/f'{model}.onnx'
    if not path.is_file(): raise FileNotFoundError(path)
    cfg=s.OfflineSpeechDenoiserConfig(model=s.OfflineSpeechDenoiserModelConfig(dpdfnet=s.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(path),attenuation_limit_db=limit),num_threads=1,provider='cpu',debug=False))
    if not cfg.validate(): raise RuntimeError('Invalid denoiser configuration')
    engine=s.OfflineSpeechDenoiser(cfg); model_hash=e.sha(path)
    dest=OUT/variant; dest.mkdir(parents=True,exist_ok=True)
    for c in cases:
        x=e.read_audio(c)
        padding = 1600 + (-len(x)) % 160
        padded = np.pad(x, (0, padding))
        tick = time.perf_counter()
        cpu = time.process_time()
        result = engine(padded, RATE)
        elapsed = time.perf_counter() - tick
        cpu = time.process_time() - cpu
        if result.sample_rate!=RATE: raise RuntimeError(f'Unexpected output rate {result.sample_rate}')
        full = check(padded, result.samples)
        y = check(x, full[:len(x)])
        print(f"ALIGNMENT input={len(x)} padded={len(padded)} output={len(full)} trimmed={len(y)}", flush=True)
        np.save(dest/f'{c["id"]}.npy',y,allow_pickle=False); listen(dest/f'{c["id"]}.wav',y)
        row=dict(case=c['id'],variant=variant,source_sha256=sha(x),output_sha256=sha(y),model_sha256=model_hash,attenuation_limit_db=limit,seconds=len(x)/RATE,wall_s=round(elapsed,4),cpu_s=round(cpu,4),rtf=round(elapsed/(len(x)/RATE),4),peak=float(np.max(np.abs(y))))
        dump(dest/f'{c["id"]}.json',row); print(json.dumps(row),flush=True)
    # Keep DLL search handle alive until model is released.
    del engine
    handle.close()

def audio(c,variant):
    x=e.read_audio(c)
    if variant=='raw': return x
    dest=OUT/variant; row=e.load(dest/f'{c["id"]}.json')
    if row['source_sha256']!=sha(x): raise ValueError('Original audio changed; regenerate enhancement')
    y=check(x,np.load(dest/f'{c["id"]}.npy',allow_pickle=False))
    if row['output_sha256']!=sha(y): raise ValueError('Enhanced audio hash mismatch')
    return y

def score_asr(cases,variants,backend,dest):
    from advanced_asr_lab import setup_backend,align
    os.environ['LIVE_SUBTITLES_DIARIZATION']='0'; os.environ['LIVE_SUBTITLES_VULKAN_PENDING']='1'
    factory,handle=setup_backend(backend); rows=[]
    try:
        for c in cases:
            if not c['asr_score']: continue
            for variant in variants:
                x=audio(c,variant); engine=factory(); engine.load(); committed=[]; pending=[]; times=[]; tick=time.perf_counter()
                try:
                    for i in range(0,len(x),800):
                        t=time.perf_counter(); updates=engine.process(x[i:i+800]); times.append((time.perf_counter()-t)*1000)
                        for new,p,phrase in updates: committed.extend(map(str,new)); pending=list(map(str,p))
                    raw=' '.join(committed+pending); elapsed=time.perf_counter()-tick
                    row=dict(case=c['id'],variant=variant,reference=c['reference'],text=raw,**align(c['reference'],raw),rtf=round(elapsed/(len(x)/RATE),4),p95_ms=round(float(np.percentile(times,95)),2))
                    rows.append(row); print(json.dumps(row,ensure_ascii=False),flush=True)
                finally:
                    close=getattr(engine,'close',None)
                    if callable(close): close()
                    del engine
    finally:
        if handle: handle.close()
    dump(dest/'summary.json',rows)
    for v in variants:
        r=[x for x in rows if x['variant']==v]; n=sum(x['n'] for x in r)
        print('AGGREGATE WER',v,round(100*sum(x['s']+x['d']+x['i'] for x in r)/n,2) if n else None,'words',n)

def score_diar(cases,variants,mode,dest):
    engine=e.NativeDiar('Vulkan0'); rows=[]
    try:
        for c in cases:
            for v in variants:
                x=audio(c,v); hyp,trace,perf=engine.run(x,mode); z=e.frame_score(c['segments'],hyp,c['duration'],.15); row=dict(case=c['id'],variant=v,**z,**perf); rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k not in ('turns','mapping')}),flush=True)
                dump(dest/f'{c["id"]}-{v}.json',dict(summary=row,segments=hyp,trace=trace))
    finally: engine.close()
    dump(dest/'summary.json',rows)
    for v in variants:
        r=[x for x in rows if x['variant']==v]; n=sum(x['ref_frames'] for x in r)
        print('AGGREGATE DER',v,round(100*sum(x['miss']+x['fa']+x['conf'] for x in r)/n,2) if n else None,'frames',n)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['selftest','check','enhance','asr','diar']); p.add_argument('--split',choices=['tune','holdout'],default='tune'); p.add_argument('--variant',choices=VARIANTS,default='dpdfnet2-full'); p.add_argument('--variants',nargs='+',choices=['raw',*VARIANTS],default=['raw',*VARIANTS]); p.add_argument('--cases',nargs='+'); p.add_argument('--backend',choices=['vulkan-auto','directml-auto'],default='vulkan-auto'); p.add_argument('--mode',type=int,choices=[1,2,3],default=3); a=p.parse_args()
    if a.action=='selftest':
        x=np.arange(100,dtype=np.float32); assert sha(x)==sha(check(x,x));
        try: check(x,x[:-1])
        except ValueError: pass
        else: raise AssertionError('Length mismatch not detected')
        print('SELF TEST OK'); return
    if a.action=='check':
        s,h=sherpa(); print('DPDFNET API AVAILABLE'); return
    cases=[c for c in e.load(e.AUDIO/'manifest.json') if c['split']==a.split and (not a.cases or c['id'] in a.cases)]
    if not cases or (a.cases and len(cases)!=len(set(a.cases))): p.error('Unknown/empty cases')
    if a.action=='enhance': return enhance(cases,a.variant)
    dest=OUT/'results'/f'{a.action}-{a.split}-{a.backend if a.action=="asr" else a.mode}-{time.strftime("%Y%m%d-%H%M%S")}-{time.time_ns()%1000000}'; dest.mkdir(parents=True); print('RESULTS',dest,flush=True)
    if a.action=='asr': score_asr(cases,a.variants,a.backend,dest)
    else: score_diar(cases,a.variants,a.mode,dest)

if __name__=='__main__': main()
