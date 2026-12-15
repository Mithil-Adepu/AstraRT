import numpy as np
import _astrart


class Runtime:
    @classmethod
    def load(cls, path, **options):
        instance = cls()
        instance.native = _astrart.Runtime.load(str(path), **options)
        return instance

    def run(self, *inputs):
        if any(np.asarray(x).dtype != np.float32 for x in inputs):
            raise TypeError("float32 inputs required")
        result = self.native.run([np.ascontiguousarray(x) for x in inputs])
        return result[0] if len(result) == 1 else tuple(result)
