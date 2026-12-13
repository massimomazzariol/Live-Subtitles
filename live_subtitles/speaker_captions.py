
"""Speaker-aware display, leaving the ordinary CaptionBuilder path intact."""
from .captions import CaptionBuilder, is_filler
from .diarization_live import ColoredLine, TimedWord


class SpeakerCaptionBuilder(CaptionBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.meta = []
        self.pending_meta = []

    def add(self, committed, pending, now):
        pending = pending.split() if isinstance(pending, str) else list(pending)
        self.meta.extend(w if isinstance(w, TimedWord) else None for w in committed
                         if not self.hide_fillers or not is_filler(str(w)))
        self.pending_meta = [w if isinstance(w, TimedWord) else None for w in pending
                             if not self.hide_fillers or not is_filler(str(w))]
        super().add([str(w) for w in committed], [str(w) for w in pending], now)

    def _trim(self):
        before = len(self.raw)
        super()._trim()
        del self.meta[:before - len(self.raw)]

    def clear(self):
        super().clear()
        self.meta.clear()
        self.pending_meta.clear()

    def has_speakers(self):
        return any(w is not None for w in self.meta + self.pending_meta)

    def display_lines(self):
        if not self.has_speakers():
            return super().display_lines()
        words = self.shown + self.pending.split()
        meta = self.meta + self.pending_meta
        # Guard against inconsistent state, never lose captions.
        if len(words) != len(meta):
            return super().display_lines()
        lines = []
        current = []
        last_known = None
        for text, word in zip(words, meta):
            speaker = word.resolve() if word is not None else None
            change = speaker is not None and last_known is not None and speaker != last_known
            if current and (change or self._next_line([w for w, _ in current], text)):
                lines.append(ColoredLine(current))
                current = []
            current.append((text, speaker))
            if speaker is not None:
                last_known = speaker
        if current:
            lines.append(ColoredLine(current))
        if self.mode == "pop":
            first = (len(lines) - 1) // self.max_lines * self.max_lines
            return lines[first:]
        return lines[-self.max_lines:]
