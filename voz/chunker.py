"""Clause and sentence chunker for streaming LLM output.

The chunker turns a token stream into speakable pieces as early as possible:

* Chunk 0 is cut at the first sentence end, or at the first clause break
  (comma, semicolon, colon, dash) once it is long enough, or forced at
  ``first_max`` characters. This gets TTS started on the first few words.
* Later chunks are cut at sentence ends so prosody stays natural, with a
  ``max_chars`` cap and a preferred clause break near the cap.
* Abbreviations (Mr., Dr., e.g.), decimals (3.5) and initials (J. K.) are not
  treated as sentence ends.
"""

from __future__ import annotations

_SENTENCE_END = set(".?!।。！？…")
_CLAUSE_BREAKS = set(",;:—–")
_CLOSERS = set("\"')]}»”’")
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no",
    "fig", "inc", "ltd", "co", "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
}


class ClauseChunker:
    def __init__(
        self,
        *,
        fast_first: bool = True,
        first_min: int = 4,
        first_max: int = 40,
        max_chars: int = 140,
    ) -> None:
        self.fast_first = fast_first
        self.first_min = max(1, first_min)
        self.first_max = max(self.first_min, first_max)
        self.max_chars = max(1, max_chars)
        self.buf = ""
        self.first_done = False

    # -- public API ---------------------------------------------------------
    def feed(self, delta: str) -> list[str]:
        """Add a text delta and return any chunks that are ready to speak."""
        if not delta:
            return []
        self.buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut(self.buf)
            if cut is None or cut <= 0:
                break
            chunk = self.buf[:cut].strip()
            self.buf = self.buf[cut:].lstrip()
            if chunk:
                out.append(chunk)
            self.first_done = True
        return out

    def flush(self) -> list[str]:
        """Emit everything left in the buffer (end of LLM stream)."""
        out: list[str] = []
        buf = self.buf.strip()
        while buf:
            if len(buf) <= self.max_chars:
                out.append(buf)
                break
            cut = self._last_space(buf, self.max_chars)
            if cut <= 0:
                cut = self.max_chars
            piece = buf[:cut].strip()
            if piece:
                out.append(piece)
            buf = buf[cut:].lstrip()
        self.buf = ""
        if out:
            self.first_done = True
        return out

    # -- internals ----------------------------------------------------------
    def _find_cut(self, buf: str) -> int | None:
        n = len(buf)
        is_first = self.fast_first and not self.first_done

        if is_first:
            upper = min(n, self.first_max)
            for i in range(1, upper):
                ch = buf[i]
                if ch in _SENTENCE_END:
                    if self._sentence_ok(buf, i, final=False):
                        return i + 1
                elif ch in _CLAUSE_BREAKS and (i + 1) >= self.first_min:
                    if self._clause_ok(buf, i, final=False):
                        return i + 1
            if n >= self.first_max:
                cut = self._last_space(buf, self.first_max)
                return cut if cut > 0 else self.first_max
            return None

        # Later chunks: sentence end first.
        for i in range(n):
            if buf[i] in _SENTENCE_END and self._sentence_ok(buf, i, final=False):
                return i + 1
        if n >= self.max_chars:
            lo = self.max_chars // 2
            for i in range(self.max_chars - 1, lo - 1, -1):
                if buf[i] in _CLAUSE_BREAKS and self._clause_ok(buf, i, final=False):
                    return i + 1
            cut = self._last_space(buf, self.max_chars)
            return cut if cut > 0 else self.max_chars
        return None

    @staticmethod
    def _clause_ok(buf: str, i: int, *, final: bool) -> bool:
        n = len(buf)
        nxt_i = i + 1
        if nxt_i >= n:
            return final
        nxt = buf[nxt_i]
        if not (nxt.isspace() or nxt in _CLOSERS):
            return False
        if buf[i] in ",;:" and i > 0 and buf[i - 1].isdigit():
            # avoid "1,000" and also "10, 20" is still fine because nxt is space;
            # only block when the following char is a digit.
            j = nxt_i
            while j < n and buf[j] in _CLOSERS:
                j += 1
            if j < n and buf[j].isdigit():
                return False
        return True

    @staticmethod
    def _sentence_ok(buf: str, i: int, *, final: bool) -> bool:
        n = len(buf)
        j = i + 1
        while j < n and buf[j] in _CLOSERS:
            j += 1
        if j >= n:
            if not final:
                return False  # wait for the next delta to confirm a break
        elif not buf[j].isspace():
            return False
        ch = buf[i]
        if ch == ".":
            k = i - 1
            while k >= 0 and (buf[k].isalnum() or buf[k] == "."):
                k -= 1
            word = buf[k + 1 : i].lower()
            if word in _ABBREV:
                return False
            if len(word) == 1 and word.isalpha():
                return False  # initial like "J."
            if not word:
                return True  # ellipsis "..."
        return True

    @staticmethod
    def _last_space(buf: str, limit: int) -> int:
        k = min(len(buf), limit)
        while k > 0:
            if buf[k - 1].isspace():
                return k - 1
            k -= 1
        return -1
