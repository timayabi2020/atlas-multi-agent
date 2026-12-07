import tiktoken

encoding = tiktoken.get_encoding("o200k_harmony")

def count_tokens(text: str) -> int:
    return len(encoding.encode(text))