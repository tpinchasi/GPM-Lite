"""An engine's memory figures, as the request log keeps them (D261) — written by the router from
an engine's `error.memory`, in words an operator reads."""

from __future__ import annotations

from typing import Any, Optional

#: Each figure an engine may give with a refusal for memory, and the words the log writes it as.
MEMORY_FIGURES = (("need_bytes", "needs"), ("available_bytes", "available"), ("reserve_bytes", "reserved"),
                  ("kept_bytes", "kept for other requests"), ("budget_bytes", "budget"),
                  ("counted_bytes", "counted for loaded builds"),
                  ("yielding_bytes", "of which idle builds could yield"))

def written(memory: Any) -> Optional[str]:
    """The figures of an engine's `error.memory`, as the log's `detail` — from numbers alone."""
    if not isinstance(memory, dict):
        return None
    parts = [f"{words} {memory[key] / 1e9:.2f} GB" for key, words in MEMORY_FIGURES
             if type(memory.get(key)) is int and 0 <= memory[key] < 1 << 50]
    return "; ".join(parts) or None
