# Stub for lameenc — satisfies demucs's unconditional top-level import.
# demucs only calls lameenc.Encoder in its MP3 output path; beat_creator
# always uses WAV output so these methods are never actually invoked.

class Encoder:
    def set_bit_rate(self, *a, **kw): pass
    def set_in_sample_rate(self, *a, **kw): pass
    def set_channels(self, *a, **kw): pass
    def set_quality(self, *a, **kw): pass
    def encode(self, data): return b""
    def flush(self): return b""
