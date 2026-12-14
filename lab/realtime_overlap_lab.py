"""Paced two-track replay, no application changes. Run from repo root in .venv.
The DirectML worker uses .venv-directml; two independent Vulkan ASR contexts
consume the aligned output. No primary mixed ASR or Sortformer in this test.
"""
import argparse, hashlib, json, os, queue, re, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import continuous_overlap_lab as cont
import overlap_speech_lab as old
RATE, N = old.RATE, old.N

def read_exact(stream, n):
    data = bytearray()
    while len(data) < n:
        part = stream.read(n-len(data))
        if not part: raise EOFError('Separator pipe closed')
        data.extend(part)
    return bytes(data)

def worker():
    import onnxruntime as ort
    if old.sha(old.MODEL) != old.HASH: raise RuntimeError('Model hash mismatch')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(old.MODEL), sess_options=opts,
        providers=['DmlExecutionProvider','CPUExecutionProvider'])
    if 'DmlExecutionProvider' not in sess.get_providers(): raise RuntimeError('DirectML unavailable')
    print('Separator providers:', sess.get_providers(), file=sys.stderr, flush=True)
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    dst.write(b'RDY!'); dst.flush()
    while True:
        head = read_exact(src, 4)
        if head == b'STOP': return
        if head != b'WAV!': raise ValueError('Bad request')
        x = np.frombuffer(read_exact(src, N*4), dtype='<f4').copy()
        p = np.asarray(sess.run(['sources'], {'mix':x[None,:]})[0], dtype='<f4')
        if p.shape != (2,N) or not np.isfinite(p).all(): raise ValueError('Bad separator output')
        dst.write(p.tobytes()); dst.flush()

class Separator:
    def __init__(self):
        exe = Path.cwd()/'.venv-directml/Scripts/python.exe'
        self.proc = subprocess.Popen([str(exe), '-X','utf8','-u',str(Path(__file__).resolve()),'--worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.responses = queue.Queue()
        def reader():
            try:
                self.responses.put(read_exact(self.proc.stdout,4))
                while True: self.responses.put(read_exact(self.proc.stdout,2*N*4))
            except Exception as e: self.responses.put(e)
        threading.Thread(target=reader, daemon=True).start()
        try:
            if self.receive(60) != b'RDY!': raise RuntimeError('Bad worker greeting')
        except BaseException:
            self.close(); raise
    def receive(self,timeout=30):
        try: result=self.responses.get(timeout=timeout)
        except queue.Empty: raise TimeoutError('Separator response timeout')
        if isinstance(result,Exception): raise result
        return result
    def infer(self,x):
        self.proc.stdin.write(b'WAV!'+np.asarray(x,dtype='<f4').tobytes()); self.proc.stdin.flush()
        return np.frombuffer(self.receive(),dtype='<f4').reshape(2,N).copy()
    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b'STOP'); self.proc.stdin.flush(); self.proc.wait(timeout=5)
            except (OSError,subprocess.TimeoutExpired):
                self.proc.kill(); self.proc.wait()
        for f in (self.proc.stdin,self.proc.stdout): f.close()

def window(x,start,hop,look):
    end=start+hop+look; left=end-N
    w=np.zeros(N,np.float32); a=max(0,left); b=min(len(x),end)
    if b>a: w[a-left:b-left]=x[a:b]
    return w,start-left

def text(words):
    return ' '.join(re.sub(r'<[^>]*>','',w['w']).strip() for w in words).strip()

def p95(x): return round(float(np.percentile(x,95)),2) if x else None

def replay(name,x,refs,sep,engines,hop,look):
    from live_subtitles.engines import Leveler
    for e in engines: e.start('auto')
    levels=[Leveler(),Leveler()]; words=[[],[]]; delays=[]; tail_delays=[]; timing=[]; swaps=ambiguous=0; prev=None
    def collect(i,result,started,tail=False):
        now=time.perf_counter()-started
        for w in result['words']:
            words[i].append(w)
            if text([w]) and isinstance(w.get('end'),(int,float)) and w['end']>=0:
                (tail_delays if tail else delays).append((now-w['end'])*1000)
    started=time.perf_counter()
    try:
        for start in range(0,len(x),hop):
            available=(start+hop+look)/RATE
            time.sleep(max(0,started+available-time.perf_counter()))
            tick=time.perf_counter(); w,pos=window(x,start,hop,look)
            pred=cont.normalize(sep.infer(w),w); sep_ms=(time.perf_counter()-tick)*1000
            if prev is not None:
                pred,margin,flip,uncertain=cont.match(prev,pred,hop); swaps+=int(flip); ambiguous+=int(uncertain)
            prev=pred; count=min(hop,len(x)-start)
            asr_tick=time.perf_counter()
            for i,e in enumerate(engines):
                # Per emitted block peak safety, no future-dependent normalization.
                a=pred[i,pos:pos+count].copy(); a*=min(1.,.98/max(float(np.max(np.abs(a))),1e-8))
                for j in range(0,len(a),800):
                    b=levels[i].process(a[j:j+800])
                    if b.size: collect(i,e.feed(b),started)
            finished=time.perf_counter()-started
            timing.append(dict(audio_available_s=available,finished_s=finished,sep_ms=sep_ms,asr_ms=(time.perf_counter()-asr_tick)*1000,deadline_overrun_ms=max(0,(finished-available-hop/RATE)*1000)))
        live=[text(w) for w in words]
        # Diagnostic finalization, not included in live latency or live cpWER.
        for i,e in enumerate(engines):
            for _ in range(16): collect(i,e.feed(np.zeros(800,np.float32)),started,True)
            collect(i,e.finalize(),started,True)
        final=[text(w) for w in words]
        return dict(case=name,input_pcm_sha256=hashlib.sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest(),duration_s=len(x)/RATE,hop_s=hop/RATE,lookahead_s=look/RATE,live_cpwer=old.cp(refs,live),final_cpwer=old.cp(refs,final),live_tracks=live,final_tracks=final,committed_delay_p50_ms=round(float(np.median(delays)),2) if delays else None,committed_delay_p95_ms=p95(delays),committed_timed_words=len(delays),tail_timed_words=len(tail_delays),separator_p95_ms=p95([r['sep_ms'] for r in timing]),two_asr_p95_ms=p95([r['asr_ms'] for r in timing]),max_deadline_overrun_ms=round(max(r['deadline_overrun_ms'] for r in timing),2),window_swaps=swaps,ambiguous_matches=ambiguous,word_delays_ms=delays,timing=timing)
    finally:
        for e in engines: e.stop()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',action='store_true'); p.add_argument('--selftest',action='store_true'); p.add_argument('--split',choices=['tune','holdout'],default='holdout'); p.add_argument('--hop',type=float,choices=[.5,1.,2.],default=1.); p.add_argument('--lookahead',type=float,choices=[.5,1.],default=.5); args=p.parse_args()
    if args.worker: return worker()
    if args.selftest:
        x=np.arange(N*2,dtype=np.float32); h=RATE; look=RATE//2
        for start in range(0,len(x),h):
            w,pos=window(x,start,h,look); np.testing.assert_array_equal(w[pos:pos+h],x[start:start+h])
        print('SELF TEST OK: causal windows and emitted sample alignment'); return
    sys.path.insert(0,str(Path.cwd())); sys.path.insert(0,str(old.LAB)); from parakeet_native import Parakeet
    dest=cont.OUT/f'realtime-{args.split}-hop{round(args.hop*1000)}-look{round(args.lookahead*1000)}-{time.strftime("%Y%m%d-%H%M%S")}'; dest.mkdir(parents=True,exist_ok=False)
    sep=Separator(); engines=[]
    try:
        # Warm the fixed-shape separator before timing; ASR retains two separate stream states.
        sep.infer(np.zeros(N,np.float32))
        for _ in range(2): engines.append(Parakeet(old.LAB/'source/build-vulkan/RelWithDebInfo/parakeet.dll',old.LAB/'models/nemotron-3.5-asr-streaming-0.6b-f16.gguf','Vulkan0'))
        for name,x,_,refs in cont.cases(args.split):
            r=replay(name,x,refs,sep,engines,round(args.hop*RATE),round(args.lookahead*RATE)); old.dump(dest/(name+'.json'),r); print(json.dumps({k:v for k,v in r.items() if k not in ('word_delays_ms','timing')},ensure_ascii=False),flush=True)
        print('RESULTS:',dest)
    finally:
        for e in reversed(engines): e.close()
        sep.close()
if __name__=='__main__': main()
