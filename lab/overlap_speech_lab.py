"""Independent two-speaker overlap experiment; no production changes.
Run from Live-Subtitles-AMD, prepare/score in .venv, separate in .venv-directml.
Only fixed independent 4-second windows: not continuous/live speaker tracking.
"""
from pathlib import Path
import argparse, hashlib, itertools, json, os, re, sys, time, wave
import numpy as np
ROOT=Path.cwd(); BASE=ROOT/'benchmark-results'/'extreme'/'dry'; OUT=ROOT/'benchmark-results'/'overlap'; RATE=16000; N=64000
LAB=Path(r'C:\temp\parakeet-vulkan-lab')
MODEL=LAB/'models'/'mossformer2_ss_16k.onnx'
HASH='54f956bd96736b6f8713d6d31599c31f12cfe591875768088cbe893193f7f1b6'
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def rms(x): return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def wav(p,x):
    with wave.open(str(p),'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(np.clip(np.rint(x*32768),-32768,32767).astype('<i2').tobytes())
def cp(ref,hyp):
    # Sum edit counts over both speaker streams; empty stream is valid.
    from advanced_asr_lab import align
    scores=[]
    for perm in ((0,1),(1,0)):
        rows=[align(ref[i],hyp[perm[i]]) for i in range(2)]
        c={k:sum(r[k] for r in rows) for k in ('n','s','d','i')}; c['errors']=c['s']+c['d']+c['i']; c['cpwer']=round(100*c['errors']/c['n'],2) if c['n'] else None; c['mapping']=list(perm); scores.append(c)
    return min(scores,key=lambda a:a['errors'])
def sisdr(ref,hyp):
    a=np.asarray(ref,dtype=np.float64); b=np.asarray(hyp,dtype=np.float64); a=a-a.mean(); b=b-b.mean()
    e=float(a@a)
    if e<1e-10: return None
    target=a*(float(a@b)/e)
    return float(10*np.log10((float(target@target)+1e-12)/(float((b-target)@(b-target))+1e-12)))
def acoustic(stems,mix,pred):
    ids=[i for i in range(2) if rms(stems[i])>1e-7]
    if len(ids)!=2: return None
    base=[sisdr(stems[i],mix) for i in ids]; best=max(itertools.permutations(range(2)),key=lambda p:sum(sisdr(stems[i],pred[p[i]]) for i in ids))
    scores=[sisdr(stems[i],pred[best[i]]) for i in ids]
    return dict(si_sdri_db=round(float(np.mean(np.array(scores)-base)),3),si_sdr_db=scores,reference_mapping=list(best))
def prepare():
    import soxr
    out=OUT/'audio'; out.mkdir(parents=True,exist_ok=True)
    rows=load(BASE/'manifest.json'); idx={(r['speaker'],r['phrase'],r['speed']):r for r in rows}; cache={}; manifest=[]
    def clip(sp,ph,maxlen):
        for speed in ('fast','extreme'):
            r=idx[sp,ph,speed]; p=BASE/r['wav']
            if p not in cache:
                if sha(p)!=r['sha256']: raise RuntimeError('Source hash mismatch: '+str(p))
                with wave.open(str(p),'rb') as f:
                    assert f.getsampwidth()==2
                    x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32).reshape(-1,f.getnchannels()).mean(1)/32768; rate=f.getframerate()
                if rate!=RATE: x=soxr.resample(x,rate,RATE)
                active=np.flatnonzero(np.abs(x)>max(1e-5,float(np.max(np.abs(x)))*.01)); assert active.size
                x=x[max(0,active[0]-320):min(len(x),active[-1]+321)]; cache[p]=np.asarray(x*.07/max(rms(x),1e-8),np.float32)
            if len(cache[p])<=maxlen: return cache[p],r
        raise ValueError(f'No untruncated clip fits: {sp}, {ph}, {maxlen/RATE}s')
    # relative voice level, independent additive noise, room echo and partial overlap.
    specs=[('mf_equal',0,2,0,0,None,False),('mm_equal',0,1,0,0,None,False),('ff_equal',2,3,0,0,None,False),('mm_offset',0,1,.65,0,None,False),('mm_weak',0,1,0,-12,None,False),('mm_noise5',0,1,0,0,5,False),('mm_noise0',0,1,0,0,0,False),('mm_echo',0,1,.3,0,5,True),('single',0,None,0,0,None,False)]
    for split,offset in [('tune',0),('holdout',8)]:
        for j,(name,a,b,delay,gain,snr,echo) in enumerate(specs):
            stems=np.zeros((2,N),np.float32); refs=['','']; origins=[]; intervals=[]
            for i,sp in enumerate((a,b)):
                if sp is None: continue
                start=round((.12+(delay if i else 0))*RATE); x,r=clip(sp,offset+((j+i)%4),N-start-round(.16*RATE)); x=x*(10**(gain/20) if i else 1); stems[i,start:start+len(x)]=x; refs[i]=r['reference']; origins.append(dict(track=i,**r)); intervals.append((start,start+len(x)))
            mix=stems.sum(0)
            if echo:
                dry=mix.copy()
                for d,g in [(.055,.4),(.12,.25),(.23,.18)]: k=round(d*RATE); mix[k:]+=g*dry[:-k]
            if snr is not None:
                rng=np.random.default_rng(18021+j+offset*100); noise=rng.standard_normal(N).astype(np.float32); mask=np.any(stems!=0,axis=0); mix+=noise*rms(mix[mask])/max(rms(noise[mask]),1e-8)*10**(-snr/20)
            scale=min(1.,.98/max(float(np.max(np.abs(mix))),1e-8)); mix*=scale; stems*=scale
            case=f'{split}_{name}'; p=out/f'{case}.npz'; np.savez(p,mix=mix,stems=stems); wav(out/f'{case}.wav',mix)
            overlap=0 if len(intervals)<2 else max(0,min(i[1] for i in intervals)-max(i[0] for i in intervals))/RATE
            manifest.append(dict(id=case,split=split,file=p.name,sha256=sha(p),reference=refs,origins=origins,intervals_samples=intervals,overlap_s=overlap,relative_voice_db=gain,snr_db=snr))
    dump(out/'manifest.json',manifest); print('PREPARED',len(manifest),'CASES',out)
def selected(args):
    cases=[c for c in load(OUT/'audio'/'manifest.json') if args.split=='all' or c['split']==args.split]
    if args.cases: cases=[c for c in cases if c['id'] in args.cases]; assert len(cases)==len(set(args.cases)), 'Unknown case'
    if not cases: raise ValueError('No cases')
    return cases
def audio(c):
    p=OUT/'audio'/c['file']; assert sha(p)==c['sha256']; return np.load(p,allow_pickle=False)
def separate(args):
    import onnxruntime as ort
    if sha(MODEL)!=HASH: raise RuntimeError('Unexpected model SHA256')
    dest=OUT/'separated'/args.provider; dest.mkdir(parents=True,exist_ok=True)
    provider='DmlExecutionProvider' if args.provider=='dml' else 'CPUExecutionProvider'
    if provider not in ort.get_available_providers(): raise RuntimeError(f'{provider} unavailable: {ort.get_available_providers()}')
    opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.inter_op_num_threads=1; opts.enable_mem_pattern=False; opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL; opts.enable_profiling=True; opts.profile_file_prefix=str(dest/'ort-profile')
    sess=ort.InferenceSession(str(MODEL),sess_options=opts,providers=[provider]+(['CPUExecutionProvider'] if provider!='CPUExecutionProvider' else []))
    if provider not in sess.get_providers(): raise RuntimeError(f'Provider fallback: {sess.get_providers()}')
    print('SESSION PROVIDERS',sess.get_providers(),flush=True)
    assert sess.get_inputs()[0].name=='mix' and sess.get_outputs()[0].name=='sources'
    rows=[]
    try:
        for c in selected(args):
            with audio(c) as z: x=z['mix']; stems=z['stems']
            tick=time.perf_counter(); pred=np.asarray(sess.run(['sources'],{'mix':x[None,:]})[0],np.float32); elapsed=time.perf_counter()-tick
            if pred.shape!=(2,N) or not np.isfinite(pred).all(): raise RuntimeError(f'Invalid output: {pred.shape}')
            p=dest/(c['id']+'.npy'); np.save(p,pred)
            for i in range(2): wav(dest/f'{c["id"]}-track{i+1}.wav',pred[i]*min(1,.98/max(float(np.max(np.abs(pred[i]))),1e-8)))
            row=dict(case=c['id'],input_sha256=c['sha256'],output_sha256=sha(p),wall_s=round(elapsed,4),rtf=round(elapsed/4,4),acoustic=acoustic(stems,x,pred),track_rms=[rms(a) for a in pred]); dump(dest/f'{c["id"]}.json',row); rows.append(row); print(json.dumps(row),flush=True)
    finally: print('ORT PROFILE:',sess.end_profiling())
    dump(dest/f'summary-{args.split}.json',rows)
def score(args):
    from live_subtitles.engines import Leveler
    sys.path.insert(0,str(LAB)); from parakeet_native import Parakeet
    dest=OUT/'separated'/args.provider; target=OUT/'scores'/args.provider; target.mkdir(parents=True,exist_ok=True)
    os.environ['PARAKEET_DEVICE']='Vulkan0'; engine=Parakeet(LAB/'source/build-vulkan/RelWithDebInfo/parakeet.dll',LAB/'models/nemotron-3.5-asr-streaming-0.6b-f16.gguf','Vulkan0')
    def transcribe(x):
        # Same bounded peak protection and leveler for mixture, clean and separated inputs.
        x=np.asarray(x,np.float32); x=x*min(1.,.98/max(float(np.max(np.abs(x))),1e-8)); lev=Leveler(); engine.start('auto'); words=[]; tick=time.perf_counter()
        for a in range(0,len(x),800):
            b=lev.process(x[a:a+800]);
            if b.size: words.extend(engine.feed(b)['words'])
        for _ in range(16): words.extend(engine.feed(np.zeros(800,np.float32))['words'])
        words.extend(engine.finalize()['words']); engine.stop()
        return dict(text=' '.join(re.sub(r'<[^>]*>','',w['w']).strip() for w in words).strip(),wall_s=round(time.perf_counter()-tick,4),words=words)
    rows=[]
    try:
        for c in selected(args):
            p=dest/(c['id']+'.npy'); meta=load(dest/(c['id']+'.json')); assert meta['input_sha256']==c['sha256'] and meta['output_sha256']==sha(p)
            with audio(c) as z: x=z['mix']; clean=z['stems']
            pred=np.load(p,allow_pickle=False); mixed=[transcribe(x),dict(text='',wall_s=0,words=[])]; isolated=[transcribe(a) for a in clean]; separated=[transcribe(a) for a in pred]; ref=c['reference']; scores={k:cp(ref,[a['text'] for a in v]) for k,v in [('mixed',mixed),('oracle_clean',isolated),('separated',separated)]}
            row=dict(case=c['id'],overlap_s=c['overlap_s'],reference=ref,scores=scores,separation=meta,asr_wall_s=sum(a['wall_s'] for a in separated),tracks=[a['text'] for a in separated]); dump(target/f'{c["id"]}.json',dict(summary=row,mixed=mixed,clean=isolated,separated=separated)); rows.append(row)
            print(c['id'], 'cpWER', {k:v['cpwer'] for k,v in scores.items()},flush=True)
            for i,a in enumerate(separated): print(f'  SPEAKER {i+1} (local track): {a["text"]}',flush=True)
        dump(target/f'summary-{args.split}.json',rows)
        print('AGGREGATE cpWER:',{k:round(100*sum(r['scores'][k]['errors'] for r in rows)/sum(r['scores'][k]['n'] for r in rows),2) for k in ('mixed','oracle_clean','separated')}); print('RESULTS:',target)
    finally: engine.close()
def selftest():
    assert cp(['eins zwei','drei'],['drei','eins zwei'])['cpwer']==0
    assert cp(['eins zwei','drei'],['eins zwei',''])['cpwer']==33.33
    assert cp(['eins',''],['eins','falsch'])['cpwer']==100
    rng=np.random.default_rng(10); a=rng.standard_normal((2,16000)); result=acoustic(a,a.sum(0),a[::-1]); assert result['reference_mapping']==[1,0] and result['si_sdri_db']>20
    print('SELF TEST OK')
def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['prepare','separate','score','selftest']); p.add_argument('--provider',choices=['cpu','dml'],default='cpu'); p.add_argument('--split',choices=['tune','holdout','all'],default='tune'); p.add_argument('--cases',nargs='+'); args=p.parse_args(); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'lab')); {'prepare':prepare,'selftest':selftest,'separate':lambda:separate(args),'score':lambda:score(args)}[args.action]()
if __name__=='__main__': main()
