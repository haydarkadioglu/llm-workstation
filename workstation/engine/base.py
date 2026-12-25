import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Union

Message = Dict[str, Any]


@dataclass
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    max_tokens: int = 1024
    stop: List[str] = field(default_factory=list)
    seed: Optional[int] = None


@dataclass
class Capabilities:
    tools: bool = False
    vision: bool = False
    context_length: int = 4096


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    tokens_per_sec: float = 0.0
    first_token_sec: float = 0.0


class SpeedMeter:
    """Times the wait for the first token apart from the writing, since a long prompt
    would otherwise make a fast model look slow."""

    def __init__(self):
        self.started = time.perf_counter()
        self.first: Optional[float] = None
        self.last = self.started

    def tick(self) -> None:
        self.last = time.perf_counter()
        if self.first is None:
            self.first = self.last

    def usage(self, prompt_tokens: int, completion_tokens: int, finish: str) -> Usage:
        if self.first is None:
            return Usage(prompt_tokens, completion_tokens, finish)
        writing = self.last - self.first
        speed = (completion_tokens - 1) / writing if writing > 0 and completion_tokens > 1 else 0.0
        return Usage(prompt_tokens, completion_tokens, finish, round(speed, 2), round(self.first - self.started, 2))


class ChatBackend(ABC):
    capabilities: Capabilities
    device: str = ""
    precision: str = ""
    note: str = ""  # why this model runs slower than it could

    @abstractmethod
    def stream(
        self,
        messages: List[Message],
        tools: Optional[List[dict]],
        params: GenerationParams,
        cancel: threading.Event,
    ) -> Iterator[Union[str, Usage]]:
        """Yield text pieces, then exactly one Usage."""

    @abstractmethod
    def count_tokens(self, messages: List[Message], tools: Optional[List[dict]] = None) -> int:
        ...

    def close(self) -> None:
        pass


class StopFilter:
    """Cuts streamed text at the first stop string, holding back partial matches."""

    def __init__(self, stops: List[str]):
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buffer = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped:
            return ""
        if not self.stops:
            return text
        self.buffer += text
        hits = [i for i in (self.buffer.find(s) for s in self.stops) if i != -1]
        if hits:
            self.stopped = True
            out, self.buffer = self.buffer[: min(hits)], ""
            return out
        cut = max(len(self.buffer) - self.hold, 0)
        out, self.buffer = self.buffer[:cut], self.buffer[cut:]
        return out

    def flush(self) -> str:
        out, self.buffer = self.buffer, ""
        return "" if self.stopped else out
