import numpy as np
from scipy.signal import butter, sosfilt


class HighPassFilter:
    def __init__(self, sample_rate, channels, cutoff_hz=80.0):
        self._sos_coef = None
        self._state = None
        if cutoff_hz != 0:
            self._sos_coef = butter(2, cutoff_hz, btype='highpass', fs=sample_rate, output='sos')
            self._state = np.zeros((len(self._sos_coef), 2, channels))

    def reset(self):
        if self._state is not None:
            self._state.fill(0)

    def process(self, samples):
        if self._sos_coef is None:
            return samples
        filtered, self._state = sosfilt(self._sos_coef, samples, axis=0, zi=self._state)
        return np.clip(np.rint(filtered), -32768, 32767).astype(np.int16)
