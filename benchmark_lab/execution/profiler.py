from threading import Event, Thread
from time import perf_counter

from ..domain.models import ResourceUsage


class Profiler:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.samples: list[ResourceUsage] = []
        self.stage = "preparing"
        self.stop = Event()

    def __enter__(self):
        import psutil

        self.process = psutil.Process()
        self.started = perf_counter()
        self.process.cpu_percent()
        self._sample(None)
        self.thread = Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def _sample(self, cpu):
        self.samples.append(ResourceUsage(perf_counter() - self.started,
                                          self.process.memory_info().rss / 2**20,
                                          cpu, self.stage))

    def _poll(self):
        while not self.stop.wait(self.interval):
            self._sample(self.process.cpu_percent())

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self._sample(self.process.cpu_percent())
