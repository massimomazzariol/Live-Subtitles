"""Offline CAM++ speaker-memory ablation. No production changes.
Diaris-inspired comparison, not a port of its tracker. Fixed enrolled identities.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time, wave
from pathlib import Path
import numpy as np

ROOT=Path.cwd()
DRY=ROOT/'benchmark-results'/'extreme'/'dry'
RATE=16000
DURATIONS=(0.35,0.8,1.5,None)
CONDITIONS=('clean','noise5','noise0')

def unit(x):
    x=np.asarray(x,dtype=np.float32)
    n=float(np.linalg.norm(x))
    if not np.isfinite(n) or n<1e-8: raise ValueError('Invalid embedding')
    return x/n

def similarity(x, bank, method):
    center=unit(np.mean(bank,axis=0))
    c=float(x@center)
    if method=='centroid': return c
    values=sorted([c]+[float(x@b) for b in bank],reverse=True)
    return sum(values[:2])/2

def decision(scores,threshold,margin):
    ranked=sorted(scores.items(),key=lambda z:z[1],reverse=True)
    if not ranked: return None
    if ranked[0][1]<threshold: return None
    if len(ranked)>1 and ranked[0][1]-ranked[1][1]<margin: return None
    return ranked[0][0]

def measure(rows,method,threshold,margin):
    n=len(rows); correct=wrong=unknown=fa=0
    for r in rows:
        scores=r[method]; actual=r['speaker']
        y=decision(scores,threshold,margin)
        if y==actual: correct+=1
        elif y is None: unknown+=1
        else: wrong+=1
        # Open set proxy: remove the true identity from the enrolled bank.
        if decision({k:v for k,v in scores.items() if k!=actual},threshold,margin) is not None: fa+=1
    return dict(n=n,correct=correct,wrong=wrong,rejected=unknown,unknown_false_accept=fa,
                correct_pct=round(100*correct/max(n,1),2),wrong_pct=round(100*wrong/max(n,1),2),
                unknown_fa_pct=round(100*fa/max(n,1),2))

def selftest():
    a=unit([1.,0.]); b=unit([0.,1.]); q=unit([.9,.1])
    assert similarity(q,[a,a],'centroid')>similarity(q,[b,b],'centroid')
    assert decision({0:.8,1:.78},.6,.06) is None
    assert decision({0:.8,1:.7},.6,.06)==0
    r=[dict(speaker=0,centroid={0:.9,1:.2})]
    assert measure(r,'centroid',.6,.05)['correct']==1
    assert measure(r,'centroid',.6,.05)['unknown_false_accept']==0
    print('SELF TEST OK')

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--selftest',action='store_true'); args=parser.parse_args()
    if args.selftest: return selftest()
    import soxr
    # Use existing isolated native package if present, with CPU embedding inference.
    stage=ROOT/os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd"); dll_handle=None
    if (stage/'sherpa_onnx'/'lib').is_dir():
        dll_handle=os.add_dll_directory(str(stage/'sherpa_onnx'/'lib'))
        sys.path.insert(0,str(stage))
    import sherpa_onnx as s
    model=Path(os.environ['LOCALAPPDATA'])/'Live-Subtitles-AMD'/'models'/'speaker'/'campplus.onnx'
    if not model.is_file(): raise FileNotFoundError(model)
    config=s.SpeakerEmbeddingExtractorConfig(model=str(model),num_threads=1,provider='cpu',debug=False)
    if not config.validate(): raise RuntimeError('Invalid extractor config')
    extractor=s.SpeakerEmbeddingExtractor(config)
    print('EXTRACTOR',s.__file__, 'dimensions',extractor.dim,flush=True)
    rows=json.loads((DRY/'manifest.json').read_text(encoding='utf-8-sig'))
    def audio(row):
        p=DRY/row['wav']; assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        with wave.open(str(p),'rb') as f:
            assert f.getsampwidth()==2
            x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32).reshape(-1,f.getnchannels()).mean(1)/32768
            rate=f.getframerate()
        if rate!=RATE: x=soxr.resample(x,rate,RATE)
        active=np.flatnonzero(np.abs(x)>max(float(np.max(np.abs(x)))*.01,1e-5))
        if not len(active): raise ValueError(f'Silent clip: {p}')
        return x[active[0]:active[-1]+1]
    def embed(x):
        st=extractor.create_stream(); st.accept_waveform(RATE,np.ascontiguousarray(x,dtype=np.float32)); st.input_finished()
        if not extractor.is_ready(st): return None
        return unit(extractor.compute(st))
    bank={}
    enrolled=set()
    for r in rows:
        if r['split']=='tune' and r['phrase']<4 and r['speed'] in ('normal','fast'):
            emb=embed(audio(r)); assert emb is not None
            bank.setdefault(r['speaker'],[]).append(emb); enrolled.add(r['wav'])
    assert len(bank)==4 and all(len(b)==8 for b in bank.values())
    print('ENROLLED', {k:len(v) for k,v in bank.items()},flush=True)
    probes=[]; skipped=0; rng=np.random.default_rng(20261214)
    for r in rows:
        if r['wav'] in enrolled: continue
        x=audio(r)
        for duration in DURATIONS:
            if duration is not None and len(x)<round(duration*RATE): continue
            n=len(x) if duration is None else round(duration*RATE)
            start=(len(x)-n)//2; clip=x[start:start+n].copy()
            if len(clip)<round(.35*RATE): continue
            for cond in CONDITIONS:
                sample=clip.copy()
                if cond!='clean':
                    snr=int(cond[5:]); noise=rng.normal(size=len(sample)).astype(np.float32)
                    sample+=noise*(np.sqrt(np.mean(sample**2))/np.sqrt(np.mean(noise**2)))*10**(-snr/20)
                sample*=min(1.,.98/max(float(np.max(np.abs(sample))),1e-8))
                tick=time.perf_counter(); emb=embed(sample); ms=(time.perf_counter()-tick)*1000
                if emb is None: skipped+=1; continue
                probes.append(dict(speaker=r['speaker'],split=r['split'],wav=r['wav'],speed=r['speed'],duration=duration or 'full',actual_duration_s=len(sample)/RATE,condition=cond,compute_ms=ms,
                    **{m:{k:similarity(emb,b,m) for k,b in bank.items()} for m in ('centroid','reservoir')}))
    print('PROBES',len(probes),'NOT_READY',skipped,flush=True)
    out=ROOT/'benchmark-results'/'speaker-memory'/time.strftime('%Y%m%d-%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    results=[]
    for m in ('centroid','reservoir'):
        tune=[r for r in probes if r['split']=='tune']; hold=[r for r in probes if r['split']=='holdout']
        # Tune only; wrong assignment costs twice abstention, false acceptance twice.
        candidates=[]
        for t in np.arange(.35,.91,.05):
            for g in (0.,.03,.06,.10,.15):
                z=measure(tune,m,float(t),g)
                loss=2*z['wrong']+z['rejected']+2*z['unknown_false_accept']
                candidates.append((loss,-z['correct'],float(t),g,z))
        _,_,t,g,z=min(candidates,key=lambda v:v[:4])
        print('TUNE',m,'threshold',round(t,2),'margin',g,z,flush=True)
        for cond in ('all',)+CONDITIONS:
            for dur in ('all',)+DURATIONS:
                if dur is None: dur='full'
                subset=[r for r in hold if (cond=='all' or r['condition']==cond) and (dur=='all' or r['duration']==dur)]
                if not subset: continue
                z=measure(subset,m,t,g)
                item=dict(method=m,threshold=round(t,2),margin=g,condition=cond,duration=dur,**z)
                results.append(item)
                if dur=='all' or cond=='all': print('HOLDOUT',json.dumps(item),flush=True)
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    (out/'probes.json').write_text(json.dumps(probes,indent=2),encoding='utf-8')
    print('EMBED P95 ms',round(float(np.percentile([r['compute_ms'] for r in probes],95)),2))
    print('RESULTS',out)
    # Keep DLL search handle alive for process lifetime.
    _=dll_handle

if __name__=='__main__': main()
