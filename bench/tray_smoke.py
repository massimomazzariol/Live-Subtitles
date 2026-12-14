"""Short audible App lifecycle check with isolated settings. Run via bench.campaign tray."""
import logging
import os
import tempfile
import threading
import time


def main():
    with tempfile.TemporaryDirectory(prefix="amd-tray-") as tmp:
        os.environ.update(APPDATA=tmp, LIVE_SUBTITLES_AMD_PROFILE="stable")
        from bench.desktop_amd import QApplication, QTimer, BASE, OUT, configure, play, playlist, save
        from live_subtitles.app import App
        configure(BASE)
        qt = QApplication([])
        qt.setQuitOnLastWindowClosed(False)
        app = App(qt)
        audio, _ = playlist(["de_male_normal"])
        start = time.perf_counter()
        stop = threading.Event()
        state = dict(errors=[], screenshot=False, paints=0)

        def playback():
            try:
                play(audio, stop, state)
            except Exception as exc:
                state["errors"].append(str(exc))

        player = threading.Thread(target=playback, daemon=True)

        def tick():
            now = time.perf_counter()
            if now-start > 35:
                state["errors"].append("timeout")
            if state["errors"] or now-state.get("play",now) > len(audio)/16000+2:
                app.quit()
                return
            if "startup" not in state and app.live.recognizer and app.live.recognizer.engine.diarizer:
                state["startup"] = now-start
                player.start()
            if app.overlay.lines and app.overlay._opacity > .95:
                state["paints"] += 1
                if not state["screenshot"]:
                    state["screenshot"] = app.overlay.grab().save(str(OUT/"tray.png"))

        timer = QTimer(interval=100, timeout=tick)
        timer.start()
        app.run()
        code = qt.exec()
        stop.set()
        if player.ident:
            player.join(2)
        state.update(exit=code, elapsed=time.perf_counter()-start)
        save(OUT/"tray.json",state)
        if code or state["errors"] or not state["screenshot"] or player.is_alive():
            raise SystemExit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
