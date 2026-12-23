import tiktoken


class TiktokenTokenizer:
    """Thin wrapper around OpenAI's tiktoken BPE encodings."""

    def __init__(self, encoding_name: str = "gpt2"):
        self.name = encoding_name
        self.enc = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.enc.n_vocab
        self.eot_token = self.enc.eot_token

    def encode(self, text: str) -> list[int]:
        # `disallowed_special=()` prevents crashes when raw web text contains literal "<|endoftext|>"
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)
