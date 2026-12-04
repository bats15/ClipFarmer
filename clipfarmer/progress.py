import sys
from threading import Event, Lock, Thread
from typing import TextIO


class StatusLine:
    _frames = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, message: str, stream: TextIO | None = None) -> None:
        self._message = message
        self._stream = stream or sys.stderr
        self._interactive = self._stream.isatty()
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None

    def __enter__(self) -> "StatusLine":
        if self._interactive:
            self._thread = Thread(target=self._animate, daemon=True)
            self._thread.start()
        else:
            print(self._message, file=self._stream, flush=True)
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._stream.write("\r\033[2K\n")
            self._stream.flush()

    def update(self, message: str) -> None:
        message = " ".join(message.split())
        with self._lock:
            self._message = message
        if not self._interactive:
            print(message, file=self._stream, flush=True)

    def _animate(self) -> None:
        frame_index = 0
        while not self._stop.is_set():
            with self._lock:
                message = self._message
            frame = self._frames[frame_index]
            self._stream.write(f"\r\033[2K{frame} {message}")
            self._stream.flush()
            frame_index = (frame_index + 1) % len(self._frames)
            self._stop.wait(0.1)
