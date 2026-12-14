"""Company segments: a request's company country, industry and headcount band, from a table.

The table maps a company domain's call-event key (the first 64 bits of `call_events.keyed`) to
three category words. It is built outside treg from stored `companies.enrich` answers and read
whole into each worker (`application/call/company_segments.py`), so a lookup is one binary search
in memory and never waits on the network. No domain is ever stored: only keys and categories.

Layout, little-endian: `MAGIC`, a 4-byte header length, a JSON header (`countries`, `industries`,
`sizes`: the words this table's codes index, and `n`: its rows), `n` sorted unsigned 64-bit keys,
then `n` 16-bit codes. A code holds three indexes, each 0 for unknown and otherwise one past the
word's place in its header list: country in bits 0-7, industry in 8-11, size in 12-15.
"""
from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass

MAGIC = b"TCS1"
UNKNOWN = "unknown"
# The sectors of treg-internal's company_sector_labels.json, as route rule words.
INDUSTRIES = frozenset({
    "manufacturing_industrial", "software_it", "retail_consumer", "real_estate_construction",
    "professional_services", "health_care", "finance_insurance", "transport_logistics",
    "energy_utilities", "media_telecom", "education_gov_nonprofit",
})
SIZES = ("1-10", "11-50", "51-200", "201-1000", "1001-5000", "5001+")
_ISO2 = re.compile(r"[A-Z]{2}")
_FIELDS = ("company_country", "company_industry", "company_size")


def is_country(value: str) -> bool:
    return value == UNKNOWN or bool(_ISO2.fullmatch(value))


VOCAB = {
    "company_country": is_country,
    "company_industry": (INDUSTRIES | {UNKNOWN}).__contains__,
    "company_size": (frozenset(SIZES) | {UNKNOWN}).__contains__,
}


def key_of(keyed_hex: str) -> int:
    """The table key of a call-event key (32 hex characters)."""
    return int(keyed_hex[:16], 16)


@dataclass(frozen=True)
class Table:
    keys: object      # numpy uint64, sorted
    codes: object     # numpy uint16
    words: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]

    def __len__(self) -> int:
        return len(self.keys)

    def lookup(self, keyed_hex: str) -> dict[str, str]:
        """Every field, `unknown` where the table has no row or no value for it."""
        import numpy as np

        k = np.uint64(key_of(keyed_hex))
        i = int(np.searchsorted(self.keys, k))
        code = int(self.codes[i]) if i < len(self.keys) and self.keys[i] == k else 0
        out = {}
        for field, words, shift, width in zip(_FIELDS, self.words, (0, 8, 12), (8, 4, 4)):
            idx = (code >> shift) & ((1 << width) - 1)
            out[field] = words[idx - 1] if 0 < idx <= len(words) else UNKNOWN
        return out


def encode(rows: dict[int, tuple[str | None, str | None, str | None]]) -> bytes:
    """A table from {key: (country, industry, size)}; None is unknown. For tests and the builder."""
    import numpy as np

    lists = [sorted({r[i] for r in rows.values() if r[i] is not None}) for i in range(3)]
    if len(lists[0]) > 255 or len(lists[1]) > 15 or len(lists[2]) > 15:
        raise ValueError("too many words for a code")
    index = [{w: n + 1 for n, w in enumerate(ws)} for ws in lists]
    keys = np.array(sorted(rows), dtype="<u8")
    codes = np.array([sum(index[i].get(rows[int(k)][i], 0) << s for i, s in enumerate((0, 8, 12)))
                      for k in keys], dtype="<u2")
    header = json.dumps({"countries": lists[0], "industries": lists[1], "sizes": lists[2],
                         "n": len(keys)}, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + keys.tobytes() + codes.tobytes()


def decode(body: bytes) -> Table:
    """The table in `body`; ValueError when it is damaged or names a word outside the vocabulary."""
    import numpy as np

    if len(body) < 8 or body[:4] != MAGIC:
        raise ValueError("not a company segments table")
    (hlen,) = struct.unpack("<I", body[4:8])
    header = json.loads(body[8:8 + hlen])
    n = header["n"]
    countries, industries, sizes = (tuple(header[k]) for k in ("countries", "industries", "sizes"))
    if not (all(_ISO2.fullmatch(c) for c in countries) and set(industries) <= INDUSTRIES
            and set(sizes) <= set(SIZES) and len(countries) <= 255
            and len(industries) <= 15 and len(sizes) <= 15):
        raise ValueError("a word outside the vocabulary")
    start = 8 + hlen
    if not isinstance(n, int) or n < 0 or len(body) != start + 10 * n:
        raise ValueError("wrong length")
    # The JSON header's length leaves the arrays wherever it ends: align them once here, or
    # searchsorted copies the whole key array on every lookup.
    keys = np.require(np.frombuffer(body, dtype="<u8", count=n, offset=start), requirements=["A"])
    codes = np.require(np.frombuffer(body, dtype="<u2", count=n, offset=start + 8 * n), requirements=["A"])
    if n > 1 and not bool(np.all(keys[1:] > keys[:-1])):
        raise ValueError("keys not sorted")
    # 0 is unknown, otherwise 1 + the word's place in its list: an index past the list would read
    # as unknown and could match an `unknown` rule, so the whole table is refused.
    if n and (int((codes & 0xFF).max()) > len(countries) or int(((codes >> 8) & 0xF).max()) > len(industries)
              or int(((codes >> 12) & 0xF).max()) > len(sizes)):
        raise ValueError("a code past its word list")
    return Table(keys, codes, (countries, industries, sizes))
