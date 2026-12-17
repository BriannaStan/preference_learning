class TurnAssembler:

    def __init__(self, *, speaker_labels, echo_tail=0.2):
        self._labels = list(speaker_labels)
        self.echo_tail = echo_tail

        self._finals = {}
        self._partials = {}
        self._turn_open = False
        self._active_channels = ()
        self._tts_active = False
        self._tts_ended_at = None

    def on_segment(self, seg, now):
        if self._is_echo(now):
            return
        text = seg.text.strip()
        if seg.is_final:
            self._partials.pop(seg.channel, None)
            if text:
                self._finals.setdefault(seg.channel, []).append(text)
        elif text:
            self._partials[seg.channel] = text

    def pending_channels(self):
        return set(self._partials)

    def on_activity(self, channels):
        channels = tuple(sorted(channels))
        if channels and not self._active_channels:
            self._turn_open = True
        self._active_channels = channels

    def has_open_turn(self):
        return self._turn_open or bool(self._finals) or bool(self._partials)

    def active(self):
        return self._active_channels

    def close_turn(self):
        by_channel = {ch: list(parts) for ch, parts in self._finals.items()}
        for ch, partial in self._partials.items():
            by_channel.setdefault(ch, []).append(partial)

        channels = self._active_channels or tuple(sorted(by_channel))
        self._turn_open = False
        self._active_channels = ()
        self._finals.clear()
        self._partials.clear()

        if not by_channel:
            return None

        lines = []
        for channel in list(channels) + sorted(set(by_channel) - set(channels)):
            if channel in by_channel:
                lines.append(f'{self._labels[channel]}: {" ".join(by_channel[channel])}')
        if not lines:
            return None
        labels = [self._labels[ch] for ch in channels]
        return labels, '\n'.join(lines)

    def on_tts_start(self):
        self._tts_active = True
        self._tts_ended_at = None

    def on_tts_stop(self, now):
        self._tts_active = False
        self._tts_ended_at = now

    def _is_echo(self, now):
        if self._active_channels:
            return False
        if self._tts_active:
            return True
        if self._tts_ended_at is not None and now <= self._tts_ended_at + self.echo_tail:
            return True
        return False
