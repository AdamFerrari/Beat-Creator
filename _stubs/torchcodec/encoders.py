# Stub for torchcodec.encoders — satisfies torchaudio's deferred import in
# save_with_torchcodec(). The real torchcodec has no Python 3.14 wheel;
# this stub writes WAV files using soundfile (a librosa dependency).
#
# Interface consumed by torchaudio/_torchcodec.py:
#   encoder = AudioEncoder(data, sample_rate=sr)   # data: [channels, time] float32 tensor
#   encoder.to_file(uri, bit_rate=None)

import soundfile as sf


class AudioEncoder:
    def __init__(self, data, sample_rate, **kwargs):
        # data is a torch.Tensor of shape [channels, time], float32, range [-1, 1]
        self._data = data
        self._sample_rate = sample_rate

    def to_file(self, uri, bit_rate=None):
        arr = self._data.cpu().numpy()  # [channels, time]
        arr = arr.T                     # soundfile wants [time, channels]
        sf.write(uri, arr, self._sample_rate)
