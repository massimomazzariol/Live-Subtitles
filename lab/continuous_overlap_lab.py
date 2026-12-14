"""Continuous two-track experiment. Run in Live-Subtitles-AMD; no app changes.
Uses overlap_speech_lab's verified source files. Four-second trailing windows,
fixed lookahead, no reference-dependent matching. Offline timing, not live UI.
"""
from pathlib import Path
import argparse, json, os, sys, time, re
import numpy as np
import overlap_speech_lab as old
ROOT=Path.cwd(); RATE=old.RATE; N=old.N
OUT=old.OUT/'continuous'

def cosine(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    a=a-a.mean(); b=b-b.mean()
    na=np.linalg.norm(a); nb=np.linalg.norm(b)
    if na<1e-5 or nb<1e-5: return 0.
    return float(np.dot(a,b)/(na*nb))

def match(prev,cur,shift):
    if not 0<shift<N: return cur,0.,False,False
    a=prev[:,shift:]; b=cur[:,:N-shift]
    sims=np.array([[cosine(x,y) for y in b] for x in a])
    # Compare both permutations. Absolute correlation handles polarity ambiguity.
    v=np.abs(sims); direct=v[0,0]+v[1,1]; swapped=v[0,1]+v[1,0]
    flip=swapped>direct; perm=[1,0] if flip else [0,1]
    margin=float(abs(direct-swapped)); uncertain=max(direct,swapped)<.25 or margin<.15
    return cur[perm],margin,flip,uncertain

def normalize(pred,mix):
    # Model output may have arbitrary common gain. Use mixture, not clean stems.
    summed=pred.sum(axis=0,dtype=np.float64); x=mix.astype(np.float64)
    scale=float(np.dot(summed,x)/max(np.dot(summed,summed),1e-12))
    # For nearly silent or degenerate windows avoid amplifying noise.
    if not np.isfinite(scale): raise ValueError('Nonfinite gain')
    scale=float(np.clip(scale,-10,10))
    return np.asarray(pred*scale,np.float32)

def rolling(mix,infer,hop,look):
    if not (0<hop<N and 0<=look and hop+look<=N): raise ValueError('Invalid hop/lookahead')
    output=np.zeros((2,len(mix)),np.float32); prev=None; times=[]; margins=[]; swaps=0; uncertain=0
    for start in range(0,len(mix),hop):
        end=start+hop+look; left=end-N
        x=np.zeros(N,np.float32); a=max(0,left); b=min(len(mix),end)
        if b>a: x[a-left:b-left]=mix[a:b]
        tick=time.perf_counter(); pred=np.asarray(infer(x),np.float32); times.append(time.perf_counter()-tick)
        if pred.shape!=(2,N) or not np.isfinite(pred).all(): raise ValueError(f'Bad prediction: {pred.shape}')
        pred=normalize(pred,x)
        if prev is not None:
            pred,margin,flip,ambiguous=match(prev,pred,hop)
            margins.append(margin); swaps+=int(flip); uncertain+=int(ambiguous)
        # Emit each sample once, with bounded lookahead. No retroactive overwrite.
        length=min(hop,len(mix)-start); p=start-left
        output[:,start:start+length]=pred[:,p:p+length]
        prev=pred
    return output,dict(windows=len(times),hop_s=hop/RATE,lookahead_s=look/RATE,sep_total_s=sum(times),sep_p95_ms=float(np.percentile(times,95)*1000),sep_max_ms=max(times)*1000,sep_duty=sum(times)/(len(mix)/RATE),window_swaps=swaps,ambiguous_matches=uncertain,match_margin_min=min(margins,default=None))

def cases(split):
    source={c['id']:c for c in old.load(old.OUT/'audio'/'manifest.json')}
    specs={'clean':['mm_equal','mm_offset','mm_weak','single'], 'stress':['mm_equal','mm_noise5','mm_weak','mm_noise0','mm_echo','mm_offset','single']}
    for name,ids in specs.items():
        mixes=[]; stems=[]; refs=[[],[]]
        for k in ids:
            c=source[f'{split}_{k}']
            with old.audio(c) as z: mixes.append(z['mix']); stems.append(z['stems'])
            for i,t in enumerate(c['reference']):
                if t: refs[i].append(t)
        yield f'{split}_{name}',np.concatenate(mixes),np.concatenate(stems,axis=1),[' '.join(t) for t in refs]

def tag(args): return f'{args.split}-hop{round(args.hop*1000)}-look{round(args.lookahead*1000)}'
def separate(args):
    import onnxruntime as ort
    if old.sha(old.MODEL)!=old.HASH: raise RuntimeError('Model hash mismatch')
    opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.inter_op_num_threads=1; opts.enable_mem_pattern=False; opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL; opts.enable_profiling=True
    dest=OUT/tag(args); dest.mkdir(parents=True,exist_ok=True); opts.profile_file_prefix=str(dest/'ort-profile')
    sess=ort.InferenceSession(str(old.MODEL),sess_options=opts,providers=['DmlExecutionProvider','CPUExecutionProvider'])
    if 'DmlExecutionProvider' not in sess.get_providers(): raise RuntimeError('DML unavailable')
    def infer(x): return sess.run(['sources'],{'mix':x[None,:]})[0]
    try:
        for name,x,stems,refs in cases(args.split):
            pred,stats=rolling(x,infer,round(args.hop*RATE),round(args.lookahead*RATE))
            p=dest/(name+'.npz'); np.savez(p,mix=x,stems=stems,pred=pred)
            for i in range(2): old.wav(dest/f'{name}-track{i+1}.wav',pred[i]*min(1,.98/max(float(np.max(np.abs(pred[i]))),1e-8)))
            row=dict(case=name,reference=refs,duration_s=len(x)/RATE,sha256=old.sha(p),acoustic=old.acoustic(stems,x,pred),**stats)
            old.dump(dest/(name+'.json'),row); print(json.dumps(row,ensure_ascii=False),flush=True)
    finally: print('ORT PROFILE:',sess.end_profiling())

def score(args):
    from live_subtitles.engines import Leveler
    sys.path.insert(0,str(old.LAB)); from parakeet_native import Parakeet
    dest=OUT/tag(args); engine=Parakeet(old.LAB/'source/build-vulkan/RelWithDebInfo/parakeet.dll',old.LAB/'models/nemotron-3.5-asr-streaming-0.6b-f16.gguf','Vulkan0')
    def transcribe(x):
        x=np.asarray(x,np.float32); x=x*min(1,.98/max(float(np.max(np.abs(x))),1e-8)); lev=Leveler(); engine.start('auto'); words=[]; tick=time.perf_counter()
        for a in range(0,len(x),800):
            b=lev.process(x[a:a+800]);
            if b.size: words.extend(engine.feed(b)['words'])
        for _ in range(16): words.extend(engine.feed(np.zeros(800,np.float32))['words'])
        words.extend(engine.finalize()['words']); engine.stop()
        return ' '.join(re.sub(r'<[^>]*>','',w['w']).strip() for w in words).strip(), time.perf_counter()-tick
    try:
        for name,_,_,refs in cases(args.split):
            p=dest/(name+'.npz'); meta=old.load(dest/(name+'.json')); assert old.sha(p)==meta['sha256'] and refs==meta['reference']
            with np.load(p,allow_pickle=False) as z: pred=z['pred']; clean=z['stems']
            a=[transcribe(x) for x in pred]; b=[transcribe(x) for x in clean]
            row=dict(case=name,separated=old.cp(refs,[t[0] for t in a]),oracle_clean=old.cp(refs,[t[0] for t in b]),tracks=[t[0] for t in a],asr_total_s=sum(t[1] for t in a),serial_compute_rtf=(meta['sep_total_s']+sum(t[1] for t in a))/meta['duration_s'])
            old.dump(dest/(name+'-score.json'),row); print(json.dumps(row,ensure_ascii=False),flush=True)
            for i,(text,_) in enumerate(a): print(f'SPEAKER {i+1}: {text}',flush=True)
    finally: engine.close()

def selftest():
    rng=np.random.default_rng(42); src=rng.normal(0,.01,(2,N*3)).astype(np.float32); mix=src.sum(0); hop=RATE; look=RATE//2; counter=[0]
    def infer(x):
        start=counter[0]*hop; end=start+hop+look; left=end-N; a=max(0,left); b=min(src.shape[1],end); y=np.zeros((2,N),np.float32); y[:,a-left:b-left]=src[:,a:b]; counter[0]+=1
        return y[::-1]*3 if counter[0]%2==0 else y*3
    out,stats=rolling(mix,infer,hop,look); assert np.max(np.abs(out-src))<1e-6; assert stats['window_swaps']>0 and stats['ambiguous_matches']==0
    print('SELF TEST OK: rolling alignment, variable gain and alternating track IDs')

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['selftest','separate','score']); p.add_argument('--split',choices=['tune','holdout'],default='tune'); p.add_argument('--hop',type=float,choices=[.5,1.,2.],default=1.); p.add_argument('--lookahead',type=float,choices=[.5,1.,2.],default=.5); args=p.parse_args(); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'lab')); {'selftest':selftest,'separate':lambda:separate(args),'score':lambda:score(args)}[args.action]()
if __name__=='__main__': main()
