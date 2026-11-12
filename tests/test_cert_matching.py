from mad.data.cert_matching import (
    duplicate_keys,
    make_composite_key,
    normalize_event_id,
    normalize_source,
)


def test_normalize_event_id_removes_cert_braces_and_case() -> None:
    assert normalize_event_id("{Q1U6-Z0VP50BW-1523RIES}") == (
        "q1u6-z0vp50bw-1523ries"
    )


def test_normalize_event_id_accepts_already_normalized_value() -> None:
    assert normalize_event_id(" q1u6-z0vp50bw-1523ries ") == (
        "q1u6-z0vp50bw-1523ries"
    )


def test_normalize_source() -> None:
    assert normalize_source(" HTTP ") == "http"


def test_composite_key_keeps_modality() -> None:
    assert make_composite_key("Device", "{ABC}") == ("device", "abc")
    assert make_composite_key("HTTP", "{ABC}") == ("http", "abc")


def test_duplicate_keys_are_reported_once() -> None:
    keys = [("http", "a"), ("http", "a"), ("email", "a"), ("http", "a")]
    assert duplicate_keys(keys) == [("http", "a")]
