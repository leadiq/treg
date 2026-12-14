"""Company segments: a domain's country, industry and size band from an in-memory table."""
from __future__ import annotations

import base64
import hashlib
import json

import pytest

from treg.application import call_events as ev
from treg.application.call import company_segments as app
from treg.domain.catalog import store as catalog_store
from treg.domain.catalog.routing import company_segments as T


def _key(domain: str) -> int:
    return T.key_of(ev.keyed(domain))


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("TREG_COMPANY_SEGMENTS_ENABLED", "true")
    monkeypatch.setenv("TREG_KV_URL", "redis://kv.invalid:6379")
    monkeypatch.setenv("TREG_CALL_EVENTS_HMAC_SECRET", "test-secret")
    from treg.config import get_settings
    get_settings.cache_clear()
    yield
    app.reset()
    get_settings.cache_clear()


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
    lambda b: b[:-2] + (2).to_bytes(2, "little"),                # country index past its list of one
    lambda b: b[:-2] + (2 << 8).to_bytes(2, "little"),           # industry index past its list
    lambda b: b[:-2] + (2 << 12).to_bytes(2, "little"),          # size index past its list
])
def test_a_damaged_table_is_refused(mutate):
    body = T.encode({1: ("US", "software_it", "1-10")})
    with pytest.raises(ValueError):
        T.decode(mutate(body))


def test_segment_adds_company_fields_only_when_on_and_loaded(on):
    contract = catalog_store.load().contracts["people.email.find"]
    given = {"full_name": "Ann Lee", "domain": "acme.de"}
    assert "company_country" not in ev.segment(contract, given)[1]           # on, nothing loaded
    app.reset(T.decode(T.encode({_key("acme.de"): ("DE", "manufacturing_industrial", "51-200")})))
    meta = ev.segment(contract, given)[1]
    assert (meta["company_country"], meta["company_industry"], meta["company_size"]) == (
        "DE", "manufacturing_industrial", "51-200")
    assert "acme" not in json.dumps(meta)
    assert ev.segment(contract, {"full_name": "Ann Lee", "domain": "other.com"})[1]["company_country"] == "unknown"
    # a webmail domain names no company
    assert "company_country" not in ev.segment(contract, {"full_name": "Ann Lee", "domain": "gmail.com"})[1]


def test_segment_records_nothing_when_off():
    app.reset(T.decode(T.encode({_key("acme.de"): ("DE", None, None)})))
    try:
        contract = catalog_store.load().contracts["people.email.find"]
        assert "company_country" not in ev.segment(contract, {"full_name": "Ann Lee", "domain": "acme.de"})[1]
    finally:
        app.reset()


def test_rules_may_match_company_words():
    checks = ev.segment_checks(catalog_store.load().contracts["people.search"])
    assert checks["company_country"]("AU") and checks["company_country"]("unknown")
    assert checks["company_industry"]("software_it") and not checks["company_industry"]("Software and IT")
    assert checks["company_size"]("5001+") and not checks["company_size"]("big")


async def test_the_reader_loads_the_published_table_and_keeps_it_on_failure(on, monkeypatch):
    body = T.encode({_key("acme.de"): ("DE", None, "1-10")})
    sha = hashlib.sha256(body).hexdigest()
    data = {app.META_KEY: json.dumps({"schema_version": 1, "version": 1, "sha256": sha}),
            app.TABLE_KEY.format(sha): base64.b64encode(body).decode()}
    reads = []

    class Client:
        async def get(self, key):
            reads.append(key)
            value = data.get(key)
            if isinstance(value, Exception):
                raise value
            return value

        async def aclose(self):
            pass

    monkeypatch.setattr(app, "_client", lambda: Client())
    app.reset()
    assert app.lookup(ev.keyed("acme.de")) is None                         # nothing loaded yet
    await app._reader.refresh()
    assert app.lookup(ev.keyed("acme.de"))["company_size"] == "1-10"
    reads.clear()
    await app._reader.refresh()
    assert reads == [app.META_KEY]                                         # same digest: body not read again
    other = "0" * 64                                                       # names a body that does not hash to it
    data[app.META_KEY] = json.dumps({"schema_version": 1, "version": 2, "sha256": other})
    data[app.TABLE_KEY.format(other)] = base64.b64encode(body).decode()
    await app._reader.refresh()
    assert app.lookup(ev.keyed("acme.de"))["company_country"] == "DE"     # last table kept
    data[app.META_KEY] = ConnectionError("down")
    await app._reader.refresh()
    assert app.loaded()                                                    # a failed read keeps it
    del data[app.META_KEY]
    await app._reader.refresh()
    assert not app.loaded() and app.lookup(ev.keyed("acme.de")) is None    # withdrawn
    data[app.META_KEY] = json.dumps({"schema_version": 1, "version": 1, "sha256": sha})
    await app._reader.refresh()
    assert app.lookup(ev.keyed("acme.de"))["company_country"] == "DE"     # republished from v1


def test_decode_aligns_keys_whatever_the_header_length():
    offsets = set()
    for pad in range(1, 9):
        rows = {i: ("A" + "ABCDEFGH"[i], None, None) for i in range(pad)}   # the header grows 5 bytes a country
        body = T.encode(rows)
        offsets.add((8 + int.from_bytes(body[4:8], "little")) % 8)
        table = T.decode(body)
        assert table.keys.flags.aligned and table.codes.flags.aligned
    assert len(offsets) > 1


def test_enabling_requires_the_hmac_secret(monkeypatch):
    from treg.config import Settings
    with pytest.raises(ValueError, match="hmac"):
        Settings(company_segments_enabled=True, kv_url="redis://kv.invalid:6379", call_events_hmac_secret="")


def test_a_routed_parent_records_the_company_fields_its_router_saw(on, monkeypatch):
    built = []
    monkeypatch.setattr(ev.sink, "enabled", lambda: True)
    monkeypatch.setattr(ev.sink, "emit", lambda event, build, **_: built.append(build()))
    identity = {"full_name": "Ann Lee", "domain": "acme.de"}
    app.reset(T.decode(T.encode({_key("acme.de"): ("US", None, None)})))  # the table swapped in mid-call

    def parent(route_rule):
        built.clear()
        ev.emit("call", org_id=1, endpoint_id="treg.people.email.find", call_ref="c", capability="people.email.find",
                identity=identity, route_rule=route_rule)
        return built[0]["input_meta"]

    planned = {"route_rules_version": "3", "route_rule": "de-only", "company_country": "DE"}
    assert parent(planned)["company_country"] == "DE"
    assert "company_country" not in parent({"route_rules_version": "3"})  # planned on a cold worker
    assert parent(None)["company_country"] == "US"                         # no router decision: the event's own lookup
