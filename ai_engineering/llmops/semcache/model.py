import os


class EchoModel:
    """Offline stand in so the cache can be run and tested without a model."""

    name = "echo"

    def complete(self, prompt: str, system: str) -> dict:
        return {"text": f"(offline answer) {prompt}", "tokens": len((system + prompt).split()) * 2}


class ClaudeModel:
    def __init__(self, model: str | None = None, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.name = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-5-6")

    def complete(self, prompt: str, system: str) -> dict:
        extra = {"system": system} if system else {}
        msg = self.client.messages.create(model=self.name, max_tokens=1000,
                                          messages=[{"role": "user", "content": prompt}], **extra)
        return {"text": "".join(b.text for b in msg.content if b.type == "text"),
                "tokens": msg.usage.input_tokens + msg.usage.output_tokens}
