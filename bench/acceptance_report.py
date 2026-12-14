"""Re-score saved traces offline. No device or model required."""
from html import escape
from statistics import median

from bench.acceptance import OUT, BASE, load, matrix, save
from bench.acceptance_metrics import percentiles, summary
from bench.campaign import GROUPS, FINALISTS

WET = FINALISTS[1]


def resources(samples):
    rows = [s["resources"] for s in samples if s.get("resources")]
    result = {}
    for i, key in enumerate(("rss", "private", "gpu"), 1):
        values = [sum(row[i] for row in group)/2**20 for group in rows if all(len(row)>i for row in group)]
        if values:
            result[key] = dict(peak=round(max(values),1), n=len(values))
            if len(values) >= 11:
                result[key]["delta"] = round(median(values[-5:])-median(values[1:6]),1)
    return result


def measure(stage, key):
    raw = load(OUT/stage/(key+".json"))
    result = summary(raw) if not stage.startswith("soak-") else dict(key=key)
    for k in ("duration","worker_exit","queue_peak","queue_final","diar_peak","diar_final","drops",
              "callbacks","status_flags","idle_during_feed","startup","shutdown","alive","cpu","input_s",
              "offset","correlation","probe_rms_dbfs","probe_peak","resource_errors","errors","screenshots",
              "simulated_callback","sent"):
        if k in raw:
            result[k] = raw[k]
    result["fixtures"] = [c["sha256"] for c in raw["cases"]]
    if "samples" in raw:
        result.update(resources=resources(raw["samples"]), stale=len(raw["stale"]), commits=len(raw["words"]))
        if stage == "duet":
            # Known Latin-script regression in German overlap. Never filter application output.
            result["known_hu"] = " ".join(w[0].casefold() for w in raw["words"]).count("ez egy tulajdon")
        if stage.startswith("soak-"):
            result["process"] = percentiles(raw["costs"])
            result["visible"] = percentiles([r["visible"] for r in raw["latency"] if "visible" in r])
            window = min(300,raw["duration"]/3)
            for name, lo in (("early",0),("late",raw["duration"]-window)):
                result[name] = percentiles([r["visible"] for w,r in zip(raw["words"],raw["latency"])
                                            if "visible" in r and lo <= w[1] < lo+window])
    return result


def playback_stage(groups):
    pair = groups.get("audio-on",{})
    if all(k in pair and healthy(pair[k]) and pair[k].get("correlation",0) >= .8
           and pair[k]["rendered"] and pair[k]["screenshots"] for k in (BASE,WET)):
        if pair[BASE]["fixtures"] == pair[WET]["fixtures"]:
            return "audio-on"
    return "wasapi"


def rank(groups):
    playback = playback_stage(groups)
    def score(key):
        screen = groups["screen"][key]
        # Compare only within the furthest common evaluation stage.
        for i, stage in enumerate((playback,"human","interviews")):
            if key in groups.get(stage,{}):
                s = groups[stage][key]
                return (i, s["wer"], s["der"], s["cpwer"], key)
        return (3,screen["strict"],screen["wer"],screen["der"],key)
    return sorted(groups["screen"],key=score)


def healthy(s):
    return (s["worker_exit"] == 0 and not s["alive"] and not s["errors"] and s["commits"] > 0
            and not any(s[k] for k in ("drops","status_flags","queue_final","diar_final","idle_during_feed")))


def build():
    stages = ["screen","interviews",*GROUPS,"whisper","languages",*("new-"+g for g in GROUPS),
              "4e881aa","f01f3cf","paced","wasapi","duet","soak-180","soak-3600"]
    groups = {g:{k:measure(g,k) for k in matrix() if (OUT/g/(k+".json")).exists()} for g in stages}
    status = {p.stem:load(p) for p in OUT.glob("*.status")}
    if any(OUT.glob("calibrated-*.status")):
        stages.append("calibrated")
        groups["calibrated"] = {k:measure("calibrated",k) for k in (BASE,WET)
                                if (OUT/"calibrated"/(k+".json")).exists()}
    if any(OUT.glob("audio-on-*.status")):
        stages.append("audio-on")
        groups["audio-on"] = {k:measure("audio-on",k) for k in (BASE,WET)
                              if (OUT/"audio-on"/(k+".json")).exists()}
    playback = playback_stage(groups)
    checks = []

    def check(title, ok, detail):
        checks.append(["BLOCKED" if ok is None else "PASS" if ok else "FAIL",title,detail])

    check("Screening",len(groups["screen"]) == 48 and all(s["worker_exit"]==0 for s in groups["screen"].values()),
          f'{len(groups["screen"])}/48')
    for stage in stages[1:]:
        device = stage in ("wasapi","calibrated","audio-on")
        timed = device or stage in ("4e881aa","f01f3cf","paced","duet") or stage.startswith("soak-")
        if timed:
            keys = [BASE,WET] if device or stage=="paced" else [BASE]
            if stage=="duet":
                keys = [BASE,"auto-3-raw-memory","auto-3-raw-overlap","de-3-raw-slot"]
            for k in keys:
                s = groups[stage].get(k)
                log = status.get(stage if stage in ("4e881aa","f01f3cf") else stage+"-"+k)
                ok = None
                if log and log["exit"]:
                    ok = False
                elif s and log:
                    ok = healthy(s) and not log["warnings"]
                    if device:
                        ok &= bool(s["rendered"] and s["callbacks"] and s["screenshots"] and s.get("correlation",0) > 0)
                        check(stage+" · allineamento "+k,s.get("correlation",0) >= .8,
                              f'correlazione {s.get("correlation",0):.3f}')
                    if stage.startswith("soak-"):
                        ok &= s["sent"] == int(stage.split("-")[1])*20 and abs(s["input_s"]-s["duration"]) < .1
                check(stage+" · "+k,ok,str(log["warnings"][:2]) if log and log["warnings"] else "runtime")
        else:
            expected = 8 if stage=="interviews" else 2 if stage=="languages" else 1 if stage.startswith("new-") else 4
            results = groups[stage]
            check(stage,len(results)>=expected and all(s["worker_exit"]==0 for s in results.values()),
                  f"{len(results)} run")
    tray = status.get("tray")
    check("Tray + Qt",tray and tray["exit"]==0 and not tray["warnings"] and (OUT/"tray.png").exists(),"App.run")
    for g in GROUPS:
        if BASE in groups[g] and BASE in groups["new-"+g]:
            a,b = groups[g][BASE],groups["new-"+g][BASE]
            check("cpWER · "+g,b["fixtures"]==a["fixtures"] and b["cpwer"]<=a["cpwer"] and b["wer"]<=a["wer"],
                  f'{a["cpwer"]} → {b["cpwer"]}%')
    if BASE in groups[playback]:
        s = groups[playback][BASE]
        for k in ("duplicates","stale","missing_final","false_speakers","unexpected_script","switches"):
            check("WASAPI · "+k,s[k]==0,str(s[k]))
    if BASE in groups["paced"] and BASE in groups["f01f3cf"]:
        old, new = groups["f01f3cf"][BASE], groups["paced"][BASE]
        check("Replay · testo e attribuzione", old["fixtures"]==new["fixtures"] and new["wer"]<=old["wer"]
              and new["cpwer"]<=old["cpwer"],f'WER {old["wer"]} → {new["wer"]}%, cpWER {old["cpwer"]} → {new["cpwer"]}%')
        check("Replay · ricomparse",new["stale"]==0,f'{old["stale"]} → {new["stale"]}')
    for stage in [*("new-"+g for g in GROUPS),"whisper","languages"]:
        for case in groups[stage].get(BASE,{}).get("cases",[]):
            check(case["name"]+" · finale e duplicati" if case["n"] else case["name"]+" · nessuna parola",
                  not (case["final_mismatch"] or case["duplicates"]) if case["n"] else not case["emitted"],
                  f'{case["final"]}, WER {case["wer"]}%, cpWER {case["cpwer"]}%' if case["n"] else str(case["emitted"]))
    for stage in ("soak-180","soak-3600"):
        if BASE in groups[stage]:
            s = groups[stage][BASE]
            check(stage+" · ricomparse",not s["stale"],str(s["stale"]))
            check(stage+" · telemetria",not s["resource_errors"] and "gpu" in s["resources"],
                  str(s["resource_errors"][:2]))
    if BASE in groups["new-overlap"]:
        s = groups["new-overlap"][BASE]["cases"][0]
        check("Recupero integrale · sovrapposizione 450 ms",s["cpwer"]==0,f'cpWER {s["cpwer"]}%')
    if "auto-3-raw-overlap" in groups["duet"] and BASE in groups["duet"]:
        old,new = groups["duet"][BASE]["cases"],groups["duet"]["auto-3-raw-overlap"]["cases"]
        for a,b in zip(old,new):
            if b["name"].endswith("_equal"):
                check(b["name"]+" · recupero selettivo",b["auxiliary"]>0 and b["cpwer"]<a["cpwer"],
                      f'cpWER {a["cpwer"]} → {b["cpwer"]}%, parole ausiliarie {b["auxiliary"]}')
            elif b["name"].endswith("_single"):
                check(b["name"]+" · nessuna aggiunta",not b["auxiliary"] and not b["false_speakers"],
                      f'parole ausiliarie {b["auxiliary"]}')
    for k,s in groups["duet"].items():
        check("Duetto tedesco · "+k,not s["known_hu"],f'intrusioni ungheresi note {s["known_hu"]}')
    check("Separazione verificata su film",None,"Nessun beneficio dimostrato")
    check("16 scene upstream",None,"Coppie WAV/JSON assenti")
    check("Cambio lingua spontaneo",None,"Solo cambi montati e sintetici")
    check("Film reale",None,"Valutazione soggettiva")
    if (OUT/"level-probe"/(BASE+".json")).exists():
        probe = measure("level-probe",BASE)
        groups["level-probe"] = {BASE:probe}
        check("WASAPI · segnale decodificabile",healthy(probe),f'{probe["probe_rms_dbfs"]:.1f} dBFS')
    for p in OUT.glob("*-blocked.json"):
        level = load(p)
        check(p.stem,None,f'volume {level["percent"]}%, mute {level["muted"]}, {level["db"]} dB')
    return dict(groups=groups,rank=rank(groups),checks=checks,status=status,playback=playback)


def table(headers, rows):
    def cell(v):
        if isinstance(v,float):
            return str(round(v,3))
        return escape("—" if v is None else str(v))
    return ("<div><table><thead><tr>"+"".join(f"<th>{cell(h)}</th>" for h in headers.split("|"))+
            "</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{cell(v)}</td>" for v in row)+"</tr>"
                                            for row in rows)+"</tbody></table></div>")


def render(data):
    g = data["groups"]
    def section(title, text):
        return "<h2>"+escape(title)+"</h2>"+text
    page = """<!doctype html><html lang="it"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Live Subtitles · AMD</title>
    <style>body{background:#101820;color:#eef6fa;font:16px/1.5 system-ui;margin:4% auto;width:92%;max-width:1220px}
    h2{margin-top:2em;color:#91e5cb}div{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}
    th,td{padding:9px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
    td{border-bottom:1px solid #354450}th{background:#214255}tr:hover{background:#273845}
    img{max-width:100%;background:#000}a{color:#8ed8ff}</style>
    <h1>Live Subtitles · RX 6900 XT</h1>
    <p>Profilo consigliato per la prova film · <strong>auto-3-raw-slot</strong> · <code>.\\run_amd.ps1</code></p>
    <p>Dati locali · <a href="report.json">JSON completo</a> · valori in percentuale e millisecondi.
    Un PASS di esecuzione indica che la prova si è conclusa. La qualità viene valutata separatamente.</p>"""
    playback = data["playback"]
    timed = [(stage+" "+k,s) for stage in ("audio-on","4e881aa","f01f3cf","paced","wasapi","calibrated")
             for k,s in g.get(stage,{}).items()]
    if playback=="audio-on":
        page += ("<p><strong>Nuove misure WASAPI · audio-on</strong> con sonda corretta e audio attivo. "
                 "La classifica e le latenze usano questa coppia. Le righe wasapi e calibrated conservano "
                 "le prove precedenti con allineamento debole e uscita disattivata.</p>")
    elif "calibrated" in g:
        page += ("<p>Le misure WASAPI iniziali hanno correlazione debole. Le ripetizioni con sonda corretta "
                 "sono indicate come calibrated. Consultare gli esiti e il livello del dispositivo.</p>")
    page += section("Dal primo invio audio alla pittura Qt",table(
        "Prova|WER|cpWER|DER|Prima parola|Visibile P50/95/99|Processo P95|Picco coda|Persi",
        ([label,s["wer"],s["cpwer"],s["der"],s["first_ms"],s["latency"]["visible"],
          s["process"][1],s["queue_peak"],s["drops"]] for label,s in timed)))
    page += """<p>Solo WASAPI usa il dispositivo. Prima parola dal primo invio. Le altre latenze
    stimano la distanza dalla fine parola ASR alla prima pittura associata, con allineamento per correlazione.
    Non misurano il pannello fisico. Processo indica il costo di engine.process.</p>"""
    page += table("WASAPI|Evento|Parole|P50 / P95 / P99",
                  ([k,n,s["latency_n"][n],times] for k,s in g[playback].items() for n,times in s["latency"].items()))
    if (OUT/"tray.png").exists():
        page += '<img src="tray.png" alt="Overlay durante la prova della tray">'
    page += section("Durata · replay stereo 48 kHz con SOXR",table(
        "Secondi|Parole|CPU core|Picco ASR|Picco diar.|Persi|P50/95/99 iniziali|Finali|Avvio s|Arresto s",
        ([s["duration"],s["commits"],s["cpu"],s["queue_peak"],s["diar_peak"],s["drops"],s["early"],s["late"],
          s["startup"],s["shutdown"]] for stage in ("soak-180","soak-3600") for s in g[stage].values())))
    page += table("Secondi|Memoria MiB|Campioni|Picco|Δ mediane",
                  ([s["duration"],k,r["n"],r["peak"],r.get("delta")] for stage in ("soak-180","soak-3600")
                   for s in g[stage].values() for k,r in s["resources"].items()))
    checks = data["checks"]
    if playback=="audio-on":
        historical = ("wasapi ·","calibrated","WASAPI · segnale decodificabile")
        page += section("Esiti attuali",table("Stato|Prova|Dettaglio",
                        [row for row in checks if not row[1].startswith(historical)]))
        page += section("Storico delle prove audio precedenti",table("Stato|Prova|Dettaglio",
                        [row for row in checks if row[1].startswith(historical)]))
    else:
        page += section("Esiti",table("Stato|Prova|Dettaglio",checks))
    page += section("Classifica per livello di verifica","""<p>Prima le prove WASAPI, poi tedesco di verifica,
    intervista iniziale e infine solo screening. In ciascun gruppo contano WER, DER e cpWER del livello raggiunto.
    Solo screening ordinato per cpWER con penalità per identità ignote, WER e DER. Le prime quattro colonne
    numeriche riguardano il filtro iniziale. Wet indica DPDFNet2, overlap include CAM++.</p>""")
    page += table("#|Configurazione|WER|cpWER|DER|Ignote|WER intervista|WER verifica|WER WASAPI",
                  ([i,k,*(g["screen"][k][m] for m in ("wer","cpwer","der","unknown")),
                    *(g[stage].get(k,{}).get("wer") for stage in ("interviews","human",playback))]
                   for i,k in enumerate(data["rank"],1)))
    page += section("Dettagli per gruppo",table(
        "Gruppo|Profilo|WER|cpWER|DER|Ignote|Voci extra|Cambi ID|Duplicati|Finali omessi|Finali diversi|Script inattesi|Ausiliarie",
        ([stage,k,*(s[m] for m in ("wer","cpwer","der","unknown","false_speakers","switches","duplicates",
                                    "missing_final","final_mismatch","unexpected_script","auxiliary"))]
         for stage,runs in g.items() if stage!="screen" for k,s in runs.items() if "wer" in s)))
    return page+"<p>new indica il replay con compensazione di 240 ms. Un finale diverso comprende sostituzioni. Lo script è un indicatore parziale della lingua.</p></html>"


if __name__ == "__main__":
    report = build()
    save(OUT/"report.json",report)
    (OUT/"report.html").write_text(render(report),encoding="utf-8")
    print(report["rank"][:4])
    for row in report["checks"]:
        if row[0] != "PASS":
            print(*row)
