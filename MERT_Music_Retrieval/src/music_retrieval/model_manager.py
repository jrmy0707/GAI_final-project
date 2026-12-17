"""One process lock and at most one CUDA-resident audio checkpoint."""

from __future__ import annotations

import threading
from contextlib import contextmanager

from .common import ModelError

INFERENCE_LOCK = threading.RLock()


class ModelManager:
    def __init__(self):
        self.models = {}
        self.move_history = []

    def register(self, backend, runtime):
        with INFERENCE_LOCK:
            self.models[backend] = runtime
            runtime.backend = backend

    def activate(self, runtime):
        requested = runtime.requested_device
        if requested == "cuda":
            moved = False
            for backend, other in self.models.items():
                if other is not runtime and other.model is not None and other.device == "cuda":
                    other.model.to("cpu")
                    other.device = "cpu"
                    self.move_history.append({"backend": backend, "device": "cpu"})
                    moved = True
            if moved:
                import torch

                torch.cuda.empty_cache()
        if runtime.device != requested:
            try:
                runtime.model.to(requested)
                runtime.device = requested
                self.move_history.append({"backend": runtime.backend, "device": requested})
            except Exception as e:
                # A failed move must not leave a partially moved model active.
                runtime.model.to("cpu")
                runtime.device = "cpu"
                raise ModelError(
                    f"{runtime.backend} 裝置搬移失敗；已保留快取，可改 CPU 重試：{e}"
                ) from e

    @contextmanager
    def use(self, runtime):
        with INFERENCE_LOCK:
            self.activate(runtime)
            yield runtime

    def unload(self, backend):
        with INFERENCE_LOCK:
            runtime = self.models.pop(backend, None)
            if runtime is not None:
                runtime.model = None
                runtime.device = "cpu"
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def status(self):
        with INFERENCE_LOCK:
            return {
                key: {"device": value.device, "loaded": value.model is not None}
                for key, value in self.models.items()
            }


MODEL_MANAGER = ModelManager()
