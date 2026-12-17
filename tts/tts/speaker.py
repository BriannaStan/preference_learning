import re
import threading
import numpy as np
import sounddevice as sd
import soxr
from pocket_tts import TTSModel
from .audio_devices import lookup_output_device


class PocketStreamPlayer:

    def __init__(self, voice_name="alba", target_device="default", target_rate=0):
        self._tts = TTSModel.load_model()
        self._prompt_state = self._tts.get_state_for_audio_prompt(voice_name)
        self.model_rate = self._tts.sample_rate

        dev_idx = lookup_output_device(target_device)
        dev_meta = sd.query_devices(dev_idx)
        out_rate = target_rate or float(dev_meta["default_samplerate"])
        self._num_channels = min(2, int(dev_meta["max_output_channels"]))
        self._stream = sd.OutputStream(
            device=dev_idx,
            samplerate=out_rate,
            channels=self._num_channels,
            dtype="float32",
            latency="low",
        )
        self.output_rate = self._stream.samplerate
        self._chunk_frames = int(0.05 * self.output_rate)
        self._stream.start()

    def _iter_resampled(self, text_segment, stop_event):
        raw_gen = self._tts.generate_audio_stream(
            self._prompt_state, text_segment, copy_state=True, stop=stop_event
        )
        resampler = (
            soxr.ResampleStream(self.model_rate, self.output_rate, 1, dtype="float32")
            if self.model_rate != self.output_rate else None
        )
        for tensor_chunk in raw_gen:
            if stop_event.is_set():
                return
            pcm = tensor_chunk.detach().cpu().numpy().astype(np.float32, copy=False)
            if resampler is not None:
                pcm = resampler.resample_chunk(pcm)
            if pcm.size:
                yield pcm
        if resampler is not None:
            tail = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
            if tail.size:
                yield tail

    def play_utterance(self, full_text, should_abort):
        abort_flag = threading.Event()
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full_text.strip()) if s.strip()]
        for part in parts:
            if should_abort():
                abort_flag.set()
                self._reset_stream()
                return False
            for pcm in self._iter_resampled(part, abort_flag):
                cursor = 0
                total = len(pcm)
                while cursor < total:
                    if should_abort():
                        abort_flag.set()
                        self._reset_stream()
                        return False
                    window = pcm[cursor:cursor + self._chunk_frames]
                    frames = np.tile(window[:, np.newaxis], (1, self._num_channels))
                    self._stream.write(frames)
                    cursor += self._chunk_frames
        return True

    def _reset_stream(self):
        self._stream.abort()
        self._stream.start()

    def shutdown(self):
        self._stream.close()
