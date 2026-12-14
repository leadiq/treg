"""Company segments: a domain's country, industry and size band from an in-memory table."""
from __future__ import annotations

import pytest

from treg.application import call_events as ev
from treg.domain.catalog.routing import company_segments as T


def _key(domain: str) -> int:
    return T.key_of(ev.keyed(domain))


def test_a_table_round_trips_and_reads_unknown_for_what_it_lacks():
    table = T.decode(T.encode({_key("acme.de"): ("DE", "manufacturing_industrial", "51-200"),
                               _key("nolabel.com"): (None, "software_it", None)}))
    assert table.lookup(ev.keyed("acme.de")) == {
        "company_country": "DE", "company_industry": "manufacturing_industrial", "company_size": "51-200"}
    assert table.lookup(ev.keyed("nolabel.com")) == {
        "company_country": "unknown", "company_industry": "software_it", "company_size": "unknown"}
    assert set(table.lookup(ev.keyed("absent.io")).values()) == {"unknown"}


@pytest.mark.parametrize("mutate", [
    lambda b: b"XXXX" + b[4:],                                   # not a table
    lambda b: b[:-1],                                            # truncated
    lambda b: b.replace(b"software_it", b"software_xx"),         # a word outside the vocabulary
])
def test_a_damaged_table_is_refused(mutate):
    body = T.encode({1: ("US", "software_it", "1-10")})
    with pytest.raises(ValueError):
        T.decode(mutate(body))


def test_decode_aligns_keys_whatever_the_header_length():
    offsets = set()
    for pad in range(1, 9):
        rows = {i: ("A" + "ABCDEFGH"[i], None, None) for i in range(pad)}   # the header grows 5 bytes a country
        body = T.encode(rows)
        offsets.add((8 + int.from_bytes(body[4:8], "little")) % 8)
        table = T.decode(body)
        assert table.keys.flags.aligned and table.codes.flags.aligned
    assert len(offsets) > 1