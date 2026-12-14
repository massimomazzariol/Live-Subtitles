"""Controlled acoustic replay through the actual Live Subtitles engine adapters.
Run from the Live-Subtitles-AMD checkout. No downloads or production code changes.
"""
from __future__ import annotations
import argparse, csv, gc, hashlib, json, logging, os, re, sys, time, unicodedata, wave
from pathlib import Path
import numpy as np
import soxr

RATE = 16000
ROOT = Path.cwd()
CORPUS = ROOT / 'benchmark-results' / 'corpus'
OUT = ROOT / 'benchmark-results' / 'advanced'
LAB = Path(r'C:\temp\parakeet-vulkan-lab')
CHECKS = (0.25, 0.5, 1.0, 2.0, 3.0)


def words(s):
    return re.findall(r'\w+', unicodedata.normalize('NFKC', re.sub(r'<[^>]*>', '', s)).casefold())


def align(ref, hyp):
    a, b = words(ref), words(hyp)
    dp = np.zeros((len(a)+1, len(b)+1), dtype=np.int32)
    dp[:, 0] = np.arange(len(a)+1)
    dp[0, :] = np.arange(len(b)+1)
    for i in range(1, len(a)+1):
        for j in range(1, len(b)+1):
            dp[i,j] = min(dp[i-1,j]+1, dp[i,j-1]+1, dp[i-1,j-1]+(a[i-1]!=b[j-1]))
    i,j = len(a),len(b)
    s=d=ins=0; matched=set()
    while i or j:
        if i and j and dp[i,j] == dp[i-1,j-1]+(a[i-1]!=b[j-1]):
            if a[i-1]==b[j-1]: matched.add(i-1)
            else: s+=1
            i-=1; j-=1
        elif i and dp[i,j]==dp[i-1,j]+1:
            d+=1; i-=1
        else:
            ins+=1; j-=1
    return {'n':len(a),'s':s,'d':d,'i':ins,'wer':round(100*(s+d+ins)/len(a),2) if a else None,'last':len(a)-1 in matched if a else None}


def read_wav(path, trim=False):
    with wave.open(str(path),'rb') as f:
        if f.getsampwidth()!=2: raise ValueError(f'PCM16 WAV required: {path}')
        rate, ch = f.getframerate(), f.getnchannels()
        x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32).reshape(-1,ch).mean(1)/32768
    if rate!=RATE: x=soxr.resample(x,rate,RATE)
    if trim and x.size and np.max(np.abs(x))>0:
        idx=np.flatnonzero(np.abs(x)>=np.max(np.abs(x))*10**(-45/20))
        if idx.size: x=x[max(0,idx[0]-640):min(x.size,idx[-1]+641)]
    return np.asarray(x,dtype=np.float32)


def rms(x): return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def zeros(s): return np.zeros(round(s*RATE),np.float32)
def noise(n,seed=20261213,pink=False):
    x=np.random.default_rng(seed).standard_normal(n)
    if pink:
        f=np.fft.rfftfreq(n,1/RATE); spec=np.fft.rfft(x); spec/=np.sqrt(np.maximum(f,30)); spec[0]=0; x=np.fft.irfft(spec,n)
    return x.astype(np.float32)


def scale_bed(bed, signal, snr): return bed*(rms(signal)/max(rms(bed),1e-12))*10**(-snr/20)
def bed_music(n):
    t=np.arange(n)/RATE
    y=sum(np.sin(2*np.pi*f*t+0.4*i)*(0.65+0.35*np.sin(2*np.pi*(0.2+i*.11)*t)) for i,f in enumerate((110,164.81,220,261.63,329.63,440)))
    return y.astype(np.float32)


def build_cases():
    rows={}
    for name in ('manifest.csv','mixed-manifest.csv'):
        with (CORPUS/name).open(encoding='utf-8-sig',newline='') as f:
            rows.update({r['id']:r for r in csv.DictReader(f)})
    def get(name):
        row=rows[name]; path=Path(row['wav']); path=path if path.is_file() else CORPUS/f'{name}.wav'
        return read_wav(path,trim=True),row['reference']
    normal, nr=get('de_male_normal'); fast,fr=get('de_male_fast'); short,sr=get('de_female_short'); mixed,mr=get('mix_turns_fast'); foreign,forr=get('fr_female_normal'); probe,pr=get('de_male_slow')
    fade=normal.copy(); n=min(fade.size,round(.9*RATE)); fade[-n:]*=10**(np.linspace(0,-30,n)/20)
    echo=normal.copy()
    for delay,gain in ((.08,.4),(.16,.25),(.28,.15)):
        k=round(delay*RATE)
        if k<normal.size: echo[k:]+=gain*normal[:-k]
    competing=np.resize(foreign,normal.size)
    cases=[('clean',normal,nr,None),('fast',fast,fr,None),('short',short,sr,None),('mixed',mixed,mr,None),('quiet20',normal*.1,nr,None),('quiet35',normal*10**(-35/20),nr,None),('fade_tail',fade,nr,None),('white10',normal+scale_bed(noise(normal.size),normal,10),nr,None),('white0',fast+scale_bed(noise(fast.size),fast,0),fr,None),('pink5',normal+scale_bed(noise(normal.size,pink=True),normal,5),nr,None),('music5',normal,nr,'music'),('pause_noise',normal,nr,'pause'),('competing5',normal+scale_bed(competing,normal,5),nr,None),('echo',echo,nr,None)]
    custom=OUT/'human'/'manifest.csv'
    if custom.is_file():
        with custom.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                ident=row['id']; assert re.fullmatch(r'[A-Za-z0-9_-]+',ident),ident
                p=custom.parent/row['wav']; cases.append(('human_'+ident,read_wav(p,trim=True),row['reference'],None))
    result=[]
    for name,x,ref,bed in cases:
        a=np.concatenate([zeros(.5),x,zeros(3.2),probe,zeros(3.2)]).astype(np.float32)
        end=round(.5*RATE)+x.size; probe_start=end+round(3.2*RATE)
        if bed=='music': a+=scale_bed(bed_music(a.size),x,5)
        if bed=='pause': a[end:probe_start]+=scale_bed(noise(probe_start-end,pink=True),x,15)
        peak=float(np.max(np.abs(a)))
        if peak>.98: a*=.98/peak
        result.append((name,a,ref,pr,end,probe_start))
    result.append(('silence',zeros(6),'','',RATE*2,RATE*6))
    result.append(('noise_only',noise(RATE*6,pink=True)*(.01/max(rms(noise(RATE*6,pink=True)),1e-12)),'','',RATE*2,RATE*6))
    return result


def prepare():
    dest=OUT/'audio'; dest.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for name,a,ref,probe,end,ps in build_cases():
        path=dest/f'{name}.wav'
        pcm=np.clip(np.rint(a*32768),-32768,32767).astype('<i2')
        with wave.open(str(path),'wb') as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(pcm.tobytes())
        manifest.append(dict(id=name,wav=path.name,reference=ref,probe=probe,target_end_samples=end,probe_start_samples=ps,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Prepared {len(manifest)} cases: {dest}',flush=True)


def setup_backend(backend):
    sys.path.insert(0,str(ROOT))
    if backend.startswith('vulkan'):
        os.environ['LIVE_SUBTITLES_VULKAN_DLL']=str(LAB/'source/build-vulkan/RelWithDebInfo/parakeet.dll')
        os.environ['LIVE_SUBTITLES_VULKAN_MODEL']=str(LAB/'models/nemotron-3.5-asr-streaming-0.6b-f16.gguf')
        os.environ['LIVE_SUBTITLES_VULKAN_LANGUAGE']='auto' if backend=='vulkan-auto' else 'de-DE'
        os.environ['LIVE_SUBTITLES_VULKAN_LEVELER']='1'
        from live_subtitles.parakeet_engine import ParakeetVulkanEngine
        return ParakeetVulkanEngine,None
    stage=ROOT/os.environ.get("LIVE_SUBTITLES_SHERPA_STAGE", ".native-amd"); handle=os.add_dll_directory(str(stage/'sherpa_onnx/lib')); sys.path.insert(0,str(stage))
    import sherpa_onnx
    assert sherpa_onnx.onnxruntime_version=='1.24.4' and Path(sherpa_onnx.__file__).is_relative_to(stage)
    cpu=ROOT/'config/ort-low-power.conf'
    os.environ['LIVE_SUBTITLES_PROVIDER']=f'cpu:{cpu}'
    os.environ['NEMOTRON_DECODER_PROVIDER']=f'cpu:{cpu}'; os.environ['NEMOTRON_JOINER_PROVIDER']=f'cpu:{cpu}'
    os.environ['LIVE_SUBTITLES_AMD_ENCODER']=str(Path(os.environ['LOCALAPPDATA'])/'Live-Subtitles-AMD/models/nemotron-160ms-fp32/encoder.onnx')
    os.environ['LIVE_SUBTITLES_AMD_PROVIDER']=f'directml:{ROOT / "config/ort-amd-160ms.conf"}'
    from live_subtitles.engines import NemotronEngine
    from live_subtitles.models import live_model
    return lambda: NemotronEngine(live_model('auto' if backend=='directml-auto' else 'de-DE',160),threads=4,leveler=True),handle


def replay(factory,case,args,tracefile):
    path=OUT/'audio'/case['wav']; assert hashlib.sha256(path.read_bytes()).hexdigest()==case['sha256']
    x=read_wav(path); end=case['target_end_samples']; ps=case['probe_start_samples']; ref=case['reference']; full=(ref+' '+case['probe']).strip()
    engine=factory(); loaded=time.perf_counter(); committed=[]; pending=[]; checkpoints={}; timings=[]; raw_words=[]; raw_text=[]; first_visible=first_committed=None; max_lag=0.; records=[]
    try:
        engine.load(); load_s=time.perf_counter()-loaded
        if hasattr(engine,'native'):
            original=engine.native.feed
            def traced(block):
                r=original(block)
                raw_words.extend(str(w['w']) for w in r.get('words',[])); raw_text.append(r.get('text',''))
                return r
            engine.native.feed=traced
        step=round(args.block_ms*RATE/1000); started=time.perf_counter(); cpu0=time.process_time()
        def apply(updates):
            nonlocal pending
            for c,p,phrase in updates:
                committed.extend(c); pending=list(p)
        def visible(): return ' '.join(committed+pending)
        for offset in range(0,len(x),step):
            block=x[offset:offset+step]; n=offset+len(block)
            if args.realtime:
                delay=started+n/RATE-time.perf_counter()
                if delay>0: time.sleep(delay)
            tick=time.perf_counter(); updates=engine.process(block); timings.append((time.perf_counter()-tick)*1000); apply(updates)
            elapsed=time.perf_counter()-started
            if args.realtime: max_lag=max(max_lag,(elapsed-n/RATE)*1000)
            if updates: records.append({'audio_s':n/RATE,'wall_s':elapsed,'updates':updates,'visible':visible()})
            if n<=ps and ref:
                clock=elapsed if args.realtime else n/RATE
                if first_visible is None and align(ref,visible())['last']: first_visible=round((clock-end/RATE)*1000,1)
                if first_committed is None and align(ref,' '.join(committed))['last']: first_committed=round((clock-end/RATE)*1000,1)
            for sec in CHECKS:
                if sec not in checkpoints and n>=end+round(sec*RATE) and n<=ps:
                    checkpoints[sec]={'audio_s':n/RATE,'visible':visible(),'committed':' '.join(committed),'native_words':' '.join(raw_words) if hasattr(engine,'native') else None,'native_text':''.join(raw_text) if hasattr(engine,'native') else None}
        live=visible(); final=align(full,live); before=checkpoints.get(3.0,{}).get('visible',''); before_score=align(ref,before)
        wall=time.perf_counter()-started; cpu=time.process_time()-cpu0
        # Diagnostic only: a separate no-packet tail, excluded from the live score.
        for _ in range(10): apply(engine.process(None))
        after=visible()
        result=dict(case=case['id'],backend=args.backend,sha256=case['sha256'],block_ms=args.block_ms,realtime=args.realtime,load_s=round(load_s,3),audio_s=round(len(x)/RATE,3),wall_s=round(wall,3),rtf=round(wall/(len(x)/RATE),3),cpu_s=round(cpu,3),feed_p95_ms=round(float(np.percentile(timings,95)),2),feed_max_ms=round(max(timings),2),max_lag_ms=round(max_lag,2) if args.realtime else None,wer_live=final['wer'],ref_words=final['n'],sub=final['s'],deleted=final['d'],inserted=final['i'],wer_before_probe=before_score['wer'],last_at_500ms=align(ref,checkpoints.get(.5,{}).get('visible',''))['last'],last_at_1000ms=align(ref,checkpoints.get(1.,{}).get('visible',''))['last'],last_at_3000ms=before_score['last'],last_after_probe=align(full,live)['last'] if not case['probe'] else (len(words(ref))-1 in matched_indices(ref,full,live) if ref else None),first_visible_ms_from_clip_end=first_visible,first_committed_ms_from_clip_end=first_committed,false_words=len(words(live)) if not full else None,live_text=live,after_no_packets=after,reference=full)
        tracefile.write_text(json.dumps({'case':case,'summary':result,'checkpoints':checkpoints,'updates':records,'native_words':raw_words,'native_text':''.join(raw_text)},ensure_ascii=False,indent=2),encoding='utf-8')
        return result
    finally:
        close=getattr(engine,'close',None)
        if close: close()
        del engine; gc.collect()


def matched_indices(target,full,hyp):
    # Global alignment (including the known probe) identifies the first phrase's last word.
    a,b=words(full),words(hyp); dp=np.zeros((len(a)+1,len(b)+1),dtype=np.int32)
    dp[:,0]=np.arange(len(a)+1); dp[0,:]=np.arange(len(b)+1)
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1): dp[i,j]=min(dp[i-1,j]+1,dp[i,j-1]+1,dp[i-1,j-1]+(a[i-1]!=b[j-1]))
    i,j=len(a),len(b); out=set()
    while i or j:
        if i and j and dp[i,j]==dp[i-1,j-1]+(a[i-1]!=b[j-1]):
            if a[i-1]==b[j-1]: out.add(i-1)
            i-=1;j-=1
        elif i and dp[i,j]==dp[i-1,j]+1: i-=1
        else: j-=1
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepare',action='store_true'); p.add_argument('--self-test',action='store_true'); p.add_argument('--backend',choices=['vulkan-auto','vulkan-de','directml-auto','directml-de']); p.add_argument('--cases',nargs='+'); p.add_argument('--realtime',action='store_true'); p.add_argument('--block-ms',type=int,default=50,choices=[20,40,50,60,80]); args=p.parse_args()
    if args.self_test:
        assert align('eins zwei','eins')['d']==1 and align('eins zwei','eins zwei')['last']
        assert not align('eins zwei','eins drei')['last'] and align('','hallO')['i']==1
        assert 1 in matched_indices('eins zwei','eins zwei drei','eins zwei drei')
        assert 1 not in matched_indices('eins zwei','eins zwei drei','eins drei')
        x=noise(16000,pink=True); b=scale_bed(x,np.ones(16000),10); assert abs(rms(b)-10**(-.5))<1e-6
        print('SELF TEST OK'); return
    if args.prepare: prepare(); return
    if not args.backend: p.error('Choose --prepare or --backend')
    logging.basicConfig(level=logging.INFO,format='%(message)s')
    factory,handle=setup_backend(args.backend)
    cases=json.loads((OUT/'audio/manifest.json').read_text(encoding='utf-8'))
    if args.cases:
        selected=set(args.cases); assert selected<=set(c['id'] for c in cases),selected; cases=[c for c in cases if c['id'] in selected]
    dest=OUT/f'{args.backend}-{ "realtime" if args.realtime else "burst" }-{time.strftime("%Y%m%d-%H%M%S")}'; dest.mkdir(parents=True,exist_ok=False)
    rows=[]
    for case in cases:
        r=replay(factory,case,args,dest/f'{case["id"]}.json'); rows.append(r)
        with (dest/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(r)); writer.writeheader(); writer.writerows(rows)
        print(json.dumps({k:r[k] for k in ('case','wer_live','wer_before_probe','last_at_500ms','last_at_1000ms','last_at_3000ms','last_after_probe','false_words','feed_p95_ms','live_text')},ensure_ascii=False),flush=True)
    n=sum(r['ref_words'] for r in rows); errors=sum(r['sub']+r['deleted']+r['inserted'] for r in rows if r['ref_words']);
    print('AGGREGATE WER (speech cases):',round(100*errors/n,2) if n else None,'SILENCE/NOISE FALSE WORDS:',sum(r['false_words'] or 0 for r in rows)); print('RESULTS:',dest,flush=True)
    if handle: handle.close()

if __name__=='__main__': main()
