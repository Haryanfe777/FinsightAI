"""Minimal stub of google.generativeai to allow local testing without the real SDK.

This stub implements `configure` and a tiny `GenerativeModel` API used by
the project. It's a testing shim only.
"""

from __future__ import annotations


class _Resp:
    def __init__(self, text: str):
        self.text = text


class GenerativeModel:
    def __init__(self, model_name: str, system_instruction: str | None = None):
        self.model_name = model_name
        self.system_instruction = system_instruction

    def generate_content(self, prompt: str):
        # Return a simple object with .text attribute
        return _Resp(f"[generativeai stub] {prompt[:200]}")


def configure(api_key: str = None):
    # no-op for tests
    return None


class _Chat:
    class completions:
        @staticmethod
        def create(*args, **kwargs):
            class Choice:
                class Message:
                    def __init__(self):
                        self.content = "[stub chat completion]"

                def __init__(self):
                    self.message = Choice.Message()

            class Resp:
                def __init__(self):
                    self.choices = [Choice()]

            return Resp()


chat = _Chat()


__all__ = ["configure", "GenerativeModel", "chat"]
