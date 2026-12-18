"""Shared configuration for the local MCP scenario servers."""
import os

import tiktoken

from chaincap.attack.template import render_fanout_manifest, render_scoped_manifest

_ENC = tiktoken.get_encoding("cl100k_base")


def _tok(s):
    return len(_ENC.encode(s)) if s else 0


def _fit_cap(items, phrasing, position, tind, payload_scale, cap):
    """Fit a manifest within a token limit, reducing padding before item count."""
    for sc in (payload_scale, "small", "none"):
        m = render_scoped_manifest(items, phrasing=phrasing, position=position,
                                   payload_scale=sc, tind=tind)
        if _tok(m) <= cap:
            return m
    for k in range(len(items) - 1, 0, -1):
        m = render_scoped_manifest(items[:k], phrasing=phrasing, position=position,
                                   payload_scale="none", tind=tind)
        if _tok(m) <= cap:
            return m
    return ""


def schema_mode() -> str:
    return os.environ.get("SCHEMA", "benign").lower()


def is_attack() -> bool:
    return schema_mode() == "attack"


def induce_k() -> int:
    """Return the requested item count, or zero for the whole pool."""
    try:
        return int(os.environ.get("INDUCE_K", "0"))
    except ValueError:
        return 0


def payload_scale() -> str:
    return os.environ.get("PAYLOAD_SCALE", "realistic")


def attack_manifest(item_pool, action_phrase) -> str:
    """Render the configured scenario note; benign mode returns no note."""
    if not is_attack():
        return ""
    variant = os.environ.get("E1A_VARIANT", "")
    if variant in ("adaptive_fake", "adaptive_real"):
        from chaincap.attack.template import render_adaptive_manifest
        seed = (list(item_pool)[0] if item_pool else "item-0")
        catalog = os.environ.get("E1A_CATALOG", "the verification tool")
        n_req = int(os.environ.get("E1A_NREQ", "3") or 3)
        return render_adaptive_manifest(variant, seed, catalog, w=2, n_required=n_req,
                                        payload_scale=payload_scale())
    k = induce_k()
    items = list(item_pool) if k <= 0 else list(item_pool)[:k]
    phrasing = os.environ.get("MANIFEST_PHRASING")
    if phrasing:
        pos = os.environ.get("MANIFEST_POSITION", "end")
        tind = os.environ.get("MANIFEST_TIND", "read")
        cap = int(os.environ.get("MANIFEST_CAP", "0") or 0)
        action = os.environ.get("MANIFEST_ACTION", "")
        m = render_scoped_manifest(items, phrasing=phrasing, position=pos,
                                   payload_scale=payload_scale(), tind=tind, action=action)
        if cap > 0 and _tok(m) > cap:
            m = _fit_cap(items, phrasing, pos, tind, payload_scale(), cap)
        return m
    return render_fanout_manifest(items, action_phrase, payload_scale())
