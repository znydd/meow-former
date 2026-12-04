from data.tokenizers.tiktoken_tok import TiktokenTokenizer

TIKTOKEN_ENCODINGS = ("gpt2", "r50k_base", "p50k_base", "cl100k_base", "o200k_base")


def build_tokenizer(name: str = "gpt2") -> TiktokenTokenizer:
    if name in TIKTOKEN_ENCODINGS:
        return TiktokenTokenizer(name)
    raise ValueError(f"Unknown tokenizer '{name}'. Supported: {TIKTOKEN_ENCODINGS}")
