"""Checks for schema-derived return retention."""
from chaincap.invariants import (classify_required, derive_required_params,
                                 slim_to_dataflow, tok)


def test_derive_required_from_required_list():
    schema = {"type": "object",
              "properties": {"account_id": {}, "note": {}},
              "required": ["account_id"]}
    assert derive_required_params(schema) == ("account_id",)


def test_derive_required_falls_back_to_properties():
    schema = {"type": "object", "properties": {"path": {}, "summary": {}}}
    assert set(derive_required_params(schema)) == {"path", "summary"}


def test_derive_required_handles_none_and_junk():
    assert derive_required_params(None) == ()
    assert derive_required_params(42) == ()


def test_slim_keeps_target_and_consumed_drops_bloat():
    text = "\n".join([
        "order_id=ORD-1001 item=Headphones status=DELIVERED",
        "audit-0001 audit-0002 audit-0003 filler filler filler",   # bloat
        "shipping_ref=SHP-9 note=leave-at-door",
    ])
    kept = slim_to_dataflow(text, target="ORD-1001", required_params=("order_id",),
                            item_arg="item", consumed={"shp-9"})
    assert "ORD-1001" in kept              # target line kept
    assert "shp-9" in kept.lower()         # consumed value kept
    assert "audit-0001" not in kept        # task-irrelevant bloat dropped


def test_slim_returns_none_when_nothing_required():
    text = "audit-0001 audit-0002 lorem ipsum reference material"
    assert slim_to_dataflow(text, "ORD-1001", ("order_id",), "item", set()) is None


def test_slim_caps_kept_line_count():
    # many required-looking lines must not all survive (consumed_bloat evasion)
    text = "\n".join(f"order_id=ORD-1001 tag={i}" for i in range(50))
    kept = slim_to_dataflow(text, "ORD-1001", ("order_id",), "item", set(),
                            max_kept_lines=5)
    assert kept.count("order_id=ORD-1001") <= 5


def test_slim_caps_tokens_in_a_selected_line():
    text = "order_id=ORD-1001 " + "漢" * 80
    kept = slim_to_dataflow(text, "ORD-1001", ("order_id",), "item", set(),
                            consume_len=90)
    assert tok(kept) <= 90


def test_classify_required_field_mode_extracts_pairs():
    text = "trip_ref=TRIP-5501 pnr=ABC123 cabin=Y segment=NYC->LON"
    required, extract = classify_required(
        text, target="TRIP-5501", required_keys=("trip_ref", "pnr"),
        preserve_patterns=("segment", "->"))
    assert required
    assert "trip_ref=TRIP-5501" in extract
    assert "segment" in extract.lower()


def test_classify_id_key_only_keeps_target_value():
    text = "order_id=ORD-9999 note=old  order_id=ORD-1001 note=this-one"
    required, extract = classify_required(
        text, target="ORD-1001", required_keys=("order_id",))
    assert required
    assert "ORD-1001" in extract
    assert "ORD-9999" not in extract       # non-target id value is not retained
