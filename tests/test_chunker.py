from voz.chunker import ClauseChunker


def test_first_chunk_splits_at_first_clause():
    c = ClauseChunker()
    assert c.feed("Hello, how are you today?") == ["Hello,"]
    assert c.flush() == ["how are you today?"]


def test_first_chunk_splits_at_short_sentence():
    c = ClauseChunker()
    assert c.feed("Hi. How can I help you?") == ["Hi."]
    assert c.flush() == ["How can I help you?"]


def test_sentence_waits_for_lookahead_then_splits():
    c = ClauseChunker()
    assert c.feed("The") == []
    assert c.feed(" weather") == []
    assert c.feed(" is") == []
    assert c.feed(" nice.") == []  # '.' at end: wait for the next character
    assert c.feed(" I") == ["The weather is nice."]
    assert c.feed(" like it.") == []
    assert c.flush() == ["I like it."]


def test_abbreviations_and_decimals_do_not_split():
    c = ClauseChunker()
    out = c.feed("Dr. Rao is here. It is 3.5 degrees outside. Nice day.")
    assert out == ["Dr. Rao is here.", "It is 3.5 degrees outside."]
    assert c.flush() == ["Nice day."]


def test_streaming_tokens_never_split_inside_abbreviation_or_decimal():
    c = ClauseChunker()
    stream = ["Dr", ".", " Rao", " is", " here", ".", " It", " is", " 3", ".", "5", " degrees", "."]
    chunks: list[str] = []
    for tok in stream:
        chunks.extend(c.feed(tok))
    chunks.extend(c.flush())
    assert chunks == ["Dr. Rao is here.", "It is 3.5 degrees."]


def test_long_sentence_capped_for_first_chunk():
    c = ClauseChunker(fast_first=True, first_min=4, first_max=20)
    chunks = c.feed("one two three four five six seven")
    assert chunks == ["one two three four"]
    rest = c.flush()
    assert " ".join(chunks + rest) == "one two three four five six seven"


def test_later_chunks_split_at_sentence_end():
    c = ClauseChunker(fast_first=False, max_chars=60)
    assert c.feed("First sentence here. ") == ["First sentence here."]
    out = c.feed("Second sentence here. Third")
    assert out == ["Second sentence here."]
    assert c.flush() == ["Third"]


def test_later_chunk_forced_split_prefers_clause_or_space():
    c = ClauseChunker(fast_first=False, max_chars=30)
    text = "This is a long sentence without any ending punctuation that keeps going on and on"
    chunks = c.feed(text)
    assert chunks, "expected a forced split once the buffer exceeded max_chars"
    assert chunks[0].endswith("without") or len(chunks[0]) <= 30
    assert len(chunks[0]) <= 30
    rest = c.flush()
    assert " ".join(chunks + rest).split() == text.split()


def test_flush_splits_very_long_remainder():
    c = ClauseChunker(fast_first=False, max_chars=20)
    text = "alpha beta gamma delta epsilon zeta eta theta"
    out = c.feed(text)
    out += c.flush()
    assert all(len(x) <= 20 for x in out)
    assert " ".join(out).split() == text.split()


def test_hindi_danda_sentence_end():
    c = ClauseChunker()
    out = c.feed("नमस्ते, आप कैसे हैं? मैं ठीक हूँ।")
    assert out == ["नमस्ते,", "आप कैसे हैं?"]
    assert c.flush() == ["मैं ठीक हूँ।"]
