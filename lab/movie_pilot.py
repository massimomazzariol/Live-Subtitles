"""Experimental movie overlay; no app or repository code modifications.
Uses the existing realtime overlap lab's isolated DirectML worker.
Run from Live-Subtitles-AMD with .venv; Ctrl+C in terminal to stop.
No audio or transcript is saved to disk by this script.
"""
from __future__ import annotations
import argparse, os, queue, re, signal, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import realtime_overlap_lab as rt
import continuous_overlap_lab as cont
ROOT=Path.cwd(); RATE=rt.RATE; N=rt.N

class Rolling:
    def __init__(self, hop=RATE, look=RATE//2):
        if not (0<hop<N and 0<=look and hop+look<=N): raise ValueError('bad window size')
        self.hop=hop; self.look=look
        self.history=np.zeros(0,np.float32); self.pending=np.zeros(0,np.float32)
    def push(self,x):
        self.pending=np.concatenate((self.pending,np.asarray(x,np.float32).reshape(-1)))
    def pop(self):
        h,l=self.hop,self.look
        if len(self.pending)<h+l: return None
        data=np.concatenate((self.history,self.pending[:h+l]))[-N:]
        w=np.pad(data,(N-len(data),0))
        self.history=np.concatenate((self.history,self.pending[:h]))[-N:]
        self.pending=self.pending[h:]
        return w,N-h-l

def clean(x): return re.sub(r'<[^>]*>','',str(x)).strip()

class Caption:
    def __init__(self): self.words=[]; self.pending=[]; self.changed=0.
    def update(self,result):
        before=self.display()
        for w in result.get('words',[]):
            v=clean(w.get('w',''))
            if v: self.words.extend(v.split())
        self.words=self.words[-30:]
        self.pending=[clean(w) for w in result.get('pending',[]) if isinstance(w,str)]
        if before!=self.display(): self.changed=time.monotonic()
    def display(self): return ' '.join((self.words+[w for w in self.pending if w])[-18:])
    def visible(self): return self.display() if time.monotonic()-self.changed<6 else ''

def selftest():
    x=np.arange(N*3,dtype=np.float32); r=Rolling(); start=0
    for p in range(0,len(x),773):
        r.push(x[p:p+773])
        while (item:=r.pop()) is not None:
            w,pos=item; expected,ep=rt.window(x,start,r.hop,r.look)
            np.testing.assert_array_equal(w,expected); assert pos==ep
            start+=r.hop
    assert start==((len(x)-r.look)//r.hop)*r.hop
    c=Caption(); c.update({'words':[{'w':'Hallo'}],'pending':['Welt']}); assert c.display()=='Hallo Welt'
    c.update({'words':[{'w':'Welt'}],'pending':[]}); assert c.display()=='Hallo Welt'
    print('SELF TEST OK')

def device_info(pa,index):
    d=pa.get_default_wasapi_loopback() if index is None else pa.get_device_info_by_index(index)
    if not d.get('isLoopbackDevice'): raise ValueError('Selected device is not a WASAPI loopback')
    return d

def make_denoiser():
    import enhancement_lab as enh
    s,handle=enh.sherpa()
    cfg=s.OfflineSpeechDenoiserConfig(model=s.OfflineSpeechDenoiserModelConfig(dpdfnet=s.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(rt.old.LAB/'models/dpdfnet2.onnx'),attenuation_limit_db=12.),num_threads=1,provider='cpu',debug=False))
    if not cfg.validate(): raise RuntimeError('Invalid DPDFNet config')
    engine=s.OfflineSpeechDenoiser(cfg)
    def process(x):
        p=np.pad(x,(0,1600+(-len(x))%160)); y=engine(p,RATE)
        if y.sample_rate!=RATE: raise RuntimeError('Unexpected denoiser sample rate')
        return enh.check(x,enh.check(p,y.samples)[:len(x)])
    return process,handle

def run(args,stop,updates):
    import pyaudiowpatch as pyaudio
    import soxr
    from live_subtitles.engines import Leveler
    sys.path.insert(0,str(rt.old.LAB)); from parakeet_native import Parakeet
    pa=stream=sep=handle=denoise=None; engines=[]; levels=[]; cap=[Caption(),Caption()]
    inbox=queue.Queue(maxsize=100); overflow=threading.Event(); flags=[]
    def publish(payload):
        try: updates.put_nowait(payload)
        except queue.Full:
            try: updates.get_nowait()
            except queue.Empty: pass
            updates.put_nowait(payload)
    try:
        publish(('status','Loading MossFormer2 + two Nemotron streams…'))
        sep=rt.Separator(); sep.infer(np.zeros(N,np.float32))
        if args.denoise: denoise,handle=make_denoiser()
        for _ in range(2):
            e=Parakeet(rt.old.LAB/'source/build-vulkan/RelWithDebInfo/parakeet.dll',rt.old.LAB/'models/nemotron-3.5-asr-streaming-0.6b-f16.gguf','Vulkan0')
            engines.append(e); e.start(args.language); levels.append(Leveler())
        pa=pyaudio.PyAudio(); d=device_info(pa,args.device)
        channels=int(d['maxInputChannels']); rate=int(d['defaultSampleRate'])
        rs=soxr.ResampleStream(rate,RATE,1,dtype='float32',quality='HQ')
        print('CAPTURE',d['name'],channels,rate,'denoise',args.denoise,flush=True)
        def callback(data,frames,time_info,status):
            if stop.is_set(): return (None,pyaudio.paComplete)
            if status: flags.append(int(status))
            try: inbox.put_nowait(data)
            except queue.Full: overflow.set(); return (None,pyaudio.paComplete)
            return (None,pyaudio.paContinue)
        stream=pa.open(format=pyaudio.paFloat32,channels=channels,rate=rate,input=True,input_device_index=int(d['index']),frames_per_buffer=max(1,rate//20),stream_callback=callback,start=False)
        rolling=Rolling(RATE,round(args.lookahead*RATE)); prev=None; count=swaps=ambiguous=0
        stream.start_stream(); publish(('status','Listening — play the film now'))
        while not stop.is_set():
            if overflow.is_set(): raise RuntimeError('Capture queue overflow: cannot maintain realtime')
            try: raw=inbox.get(timeout=.25)
            except queue.Empty:
                if not stream.is_active() and not stop.is_set(): raise RuntimeError('Audio capture stopped')
                continue
            x=np.frombuffer(raw,dtype=np.float32).reshape(-1,channels).mean(axis=1,dtype=np.float32)
            rolling.push(rs.resample_chunk(x))
            while not stop.is_set() and (item:=rolling.pop()) is not None:
                w,pos=item; tick=time.perf_counter()
                if denoise is not None: w=denoise(w)
                pred=cont.normalize(sep.infer(w),w)
                if prev is not None:
                    pred,margin,flip,uncertain=cont.match(prev,pred,rolling.hop); swaps+=int(flip); ambiguous+=int(uncertain)
                prev=pred
                for i,e in enumerate(engines):
                    a=pred[i,pos:pos+rolling.hop].copy(); a*=min(1.,.98/max(float(np.max(np.abs(a))),1e-8))
                    for j in range(0,len(a),800):
                        b=levels[i].process(a[j:j+800])
                        if b.size: cap[i].update(e.feed(b))
                count+=1
                lines=[c.visible() for c in cap]; publish(('lines',lines))
                if lines[0] or lines[1]:
                    print(f'SPEAKER 1: {lines[0]}\nSPEAKER 2: {lines[1]}',flush=True)
                print(f'MOVIE blocks={count} compute_ms={(time.perf_counter()-tick)*1000:.0f} queue={inbox.qsize()} swaps={swaps} ambiguous={ambiguous} capture_flags={len(flags)}',flush=True)
        print('MOVIE STOP',flush=True)
    except Exception as exc:
        import traceback; traceback.print_exc(); publish(('error',str(exc)))
    finally:
        if stream is not None:
            try: stream.stop_stream()
            except Exception: pass
            stream.close()
        if pa is not None: pa.terminate()
        for e in reversed(engines):
            try: e.stop(); e.close()
            except Exception: pass
        if sep is not None: sep.close()
        denoise=None
        if handle is not None: handle.close()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--selftest',action='store_true'); p.add_argument('--list-devices',action='store_true'); p.add_argument('--device',type=int); p.add_argument('--screen',type=int); p.add_argument('--lookahead',type=float,choices=[.5,1.],default=.5); p.add_argument('--language',choices=['auto','de'],default='auto'); p.add_argument('--denoise',action='store_true'); args=p.parse_args()
    if args.selftest: return selftest()
    if args.list_devices:
        import pyaudiowpatch as pyaudio
        pa=pyaudio.PyAudio()
        try:
            for d in pa.get_loopback_device_info_generator(): print(d['index'],d['name'])
        finally: pa.terminate()
        return
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication,QWidget,QLabel,QVBoxLayout
    app=QApplication([sys.argv[0]]); screens=app.screens()
    for i,s in enumerate(screens): print('SCREEN',i,s.name(),s.geometry(),flush=True)
    if args.screen is not None and not 0<=args.screen<len(screens): p.error('Unknown screen')
    screen=app.primaryScreen() if args.screen is None else screens[args.screen]
    window=QWidget(None,Qt.WindowType.FramelessWindowHint|Qt.WindowType.WindowStaysOnTopHint|Qt.WindowType.Tool|Qt.WindowType.WindowTransparentForInput|Qt.WindowType.WindowDoesNotAcceptFocus)
    window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating); window.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    layout=QVBoxLayout(window); layout.setContentsMargins(8,8,8,8); layout.setSpacing(5)
    labels=[]
    for color in ('#86D8FF','#FFD28A'):
        label=QLabel(); label.setTextFormat(Qt.TextFormat.PlainText); label.setAlignment(Qt.AlignmentFlag.AlignCenter); label.setWordWrap(True); label.setStyleSheet(f'QLabel {{color:{color}; background-color:rgba(15,15,18,210); font-size:26px; font-weight:600; padding:8px; border-radius:8px;}}'); layout.addWidget(label); labels.append(label)
    labels[0].setText('Loading experimental movie pilot…'); labels[1].hide()
    geo=screen.availableGeometry(); width=int(geo.width()*.88); height=230; window.setGeometry(geo.x()+(geo.width()-width)//2,geo.y()+geo.height()-height-25,width,height); window.show()
    stop=threading.Event(); updates=queue.Queue(maxsize=8); worker=threading.Thread(target=run,args=(args,stop,updates),daemon=True); worker.start()
    def tick():
        while True:
            try: kind,value=updates.get_nowait()
            except queue.Empty: break
            if kind=='lines':
                for i,t in enumerate(value): labels[i].setText(f'SPEAKER {i+1}: {t}' if t else ''); labels[i].setVisible(bool(t))
            else:
                labels[0].setText(value); labels[0].show(); labels[1].hide()
    timer=QTimer(); timer.timeout.connect(tick); timer.start(50)
    signal.signal(signal.SIGINT,lambda *_:app.quit()); app.aboutToQuit.connect(stop.set)
    print('Ctrl+C in terminal to exit. Track numbers are provisional, not verified character identities.',flush=True)
    try: app.exec()
    finally: stop.set(); worker.join(timeout=10)

if __name__=='__main__': main()
