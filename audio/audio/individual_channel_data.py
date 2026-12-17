from collections import deque
import math
import numpy as np
import webrtcvad


class IndividualChannelData:

    def __init__(self, _vad_criticality_level, channel, sample_rate=16000,
                 vad_frame_ms=20):
        self.vad = webrtcvad.Vad(_vad_criticality_level)
        self.channel = channel
        self.VAD_RATE = sample_rate
        self.NUM_WINDOW_CHUNKS = 300 // vad_frame_ms
        self.NUM_WINDOW_CHUNKS_END = 2 * self.NUM_WINDOW_CHUNKS
        self.triggered = False
        self.active = False
        self._reset_vad_buffers()

    def _reset_vad_buffers(self):
        self.vad_buffer_flags = deque([0] * self.NUM_WINDOW_CHUNKS, maxlen=self.NUM_WINDOW_CHUNKS)
        self.vad_buffer_flags_end = deque([0] * self.NUM_WINDOW_CHUNKS_END, maxlen=self.NUM_WINDOW_CHUNKS_END)

    def _compute_vad(self, chunk, min_db=None):
        if min_db is not None:
            samples = np.frombuffer(chunk, dtype='int16').astype(np.float64) / 32768.0
            rms = float(np.sqrt(np.mean(samples ** 2)))
            if 20 * math.log10(max(rms, 1e-12)) < min_db:
                self.active = False
                return
        self.active = bool(self.vad.is_speech(chunk, self.VAD_RATE))

    def compute_vad_second(self):
        self.vad_buffer_flags.append(int(self.active))
        self.vad_buffer_flags_end.append(int(self.active))
        if not self.triggered:
            if sum(self.vad_buffer_flags) > 0.8 * self.NUM_WINDOW_CHUNKS:
                self.triggered = True
        else:
            num_unvoiced = self.NUM_WINDOW_CHUNKS_END - sum(self.vad_buffer_flags_end)
            if num_unvoiced > 0.8 * self.NUM_WINDOW_CHUNKS_END:
                self.triggered = False
                self._reset_vad_buffers()
