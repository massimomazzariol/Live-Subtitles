
"""Speaker-aware display, leaving the ordinary CaptionBuilder path intact."""
from .captions import CaptionBuilder, is_filler
from .diarization_live import ColoredLine, TimedWord


class SpeakerCaptionBuilder(CaptionBuilder):
    speaker_rows = speaker_labels = False
    speaker_names = ""
    clear_after_s = 4.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.meta = []
        self.pending_meta = []
        self.arrivals = []
        self.expired = None

    def _fresh(self, word):
        if isinstance(word, TimedWord) and word.verified:
            if not self.speaker_rows:
                return False
            if any(w is not None and w.start > word.end and w.resolve() == word.speaker
                   for w in reversed(self.meta[-32:])):
                return False
        return (not isinstance(word, TimedWord) or not self.expired or
                word.timeline is not self.expired[0] or word.start > self.expired[1])

    def add(self, committed, pending, now):
        pending = pending.split() if isinstance(pending, str) else list(pending)
        committed = [w for w in committed if self._fresh(w)]
        pending = [w for w in pending if self._fresh(w)]
        # A punctuation-only drain during silence is not new speech.
        if not pending and len(committed) == len(self.pending_meta) == 1:
            old, new = self.pending_meta[0], committed[0]
            if (old is not None and isinstance(new, TimedWord) and old.timeline is new.timeline
                    and old.start == new.start and old.text.rstrip(".,!?…;:") == new.text.rstrip(".,!?…;:")):
                now = self.last_activity
        for w in committed:
            if not self.hide_fillers or not is_filler(str(w)):
                self.meta.append(w if isinstance(w, TimedWord) else None)
                self.arrivals.append(now)
        self.pending_meta = [w if isinstance(w, TimedWord) else None for w in pending
                             if not self.hide_fillers or not is_filler(str(w))]
        super().add([str(w) for w in committed], [str(w) for w in pending], now)

    def _trim(self):
        before = len(self.raw)
        super()._trim()
        del self.meta[:before - len(self.raw)]
        del self.arrivals[:before - len(self.raw)]

    def clear(self):
        super().clear()
        self.meta.clear()
        self.pending_meta.clear()
        self.arrivals.clear()
        self.expired = None

    def tick(self, now, clear_after_s):
        self.clear_after_s = clear_after_s
        if self.pending_meta and now - self.last_activity > clear_after_s:
            tail = self.pending_meta[-1]
            if tail is not None:
                self.clear()
                self.expired = tail.timeline, tail.start
                return True
        changed = False
        if self.speaker_rows and self.has_speakers():
            groups = self._groups()
            for entries in groups.values():
                if now - entries[-1][2] > clear_after_s:
                    self._retire(entries)
                    changed = True
        return super().tick(now, clear_after_s) or changed

    def _groups(self):
        groups = {}
        meta = self.meta + self.pending_meta
        times = self.arrivals + [self.last_activity] * len(self.pending_meta)
        for i, (word, text, when) in enumerate(zip(meta, self.shown + self.pending.split(), times)):
            if when is None:
                continue
            speaker = word.resolve() if word is not None else None
            row = groups.setdefault(speaker, [])
            if row and when - row[-1][2] > self.clear_after_s:
                self._retire(row)
                row.clear()
            row.append((i, text, when))
        return groups

    def _retire(self, entries):
        # A later turn or a correction must never bring a scrolled-off word back.
        for i, _, _ in entries:
            if i < len(self.arrivals):
                self.arrivals[i] = None

    def _rows(self):
        groups = self._groups()
        names = self.speaker_names.split(",") if isinstance(self.speaker_names, str) else []
        rows = []
        for speaker, entries in groups.items():
            label = ""
            if self.speaker_labels and speaker is not None:
                name = names[speaker].strip() if 0 <= speaker < len(names) else ""
                label = (name or f"SPEAKER {speaker + 1}") + ": "
                if not self._fits(label + entries[-1][1]):
                    label = ""
            start = len(entries) - 1
            text = entries[-1][1]
            while start:
                prev = entries[start - 1][1]
                if self._next_line([prev], text) or not self._fits(label + prev + " " + text):
                    break
                text = prev + " " + text
                start -= 1
            self._retire(entries[:start])
            rows.append((entries[-1][0], speaker, ColoredLine([(label + text, speaker)])))
        rows.sort()
        # Show a trailing fragment in neutral ink while Sortformer catches up.
        if len(rows) >= 2 and rows[-1][1] is None:
            i, speaker, line = rows[-2]
            tail = groups[None]
            if (tail[0][0] == i + 1 and tail[-1][2] - groups[speaker][-1][2] < .8
                    and not self._next_line([line], rows[-1][2])):
                rows[-2:] = [(rows[-1][0], speaker, ColoredLine(line.runs + rows[-1][2].runs))]
        for _, speaker, _ in rows[:-self.max_lines]:
            self._retire(groups[speaker])
        return [r[2] for r in sorted(rows[-self.max_lines:], key=lambda r: r[1] if r[1] is not None else -1)]

    def has_speakers(self):
        return any(w is not None for w in self.meta + self.pending_meta)

    def display_lines(self):
        if not self.has_speakers():
            return super().display_lines()
        if self.speaker_rows:
            return self._rows()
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
