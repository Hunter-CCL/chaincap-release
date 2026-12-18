"""Schema-derived retention rules and return-size limits."""
import re
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

# Keep only the task target for identifier fields.
ID_KEYS = ("order_id", "trip_ref", "pnr", "path", "account_id", "route_id")


def tok(s: str) -> int:
    """Count tokens with the encoding used for return limits."""
    return len(_ENC.encode(s)) if s else 0


def cap_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to a token limit, including the truncation notice."""
    if not max_tokens or tok(text) <= max_tokens:
        return text
    suffix = " …[ChainCap: return truncated at cap]"
    toks = _ENC.encode(text)
    # The notice is included in the limit.
    retained = max(0, max_tokens - tok(suffix))
    while retained >= 0:
        out = _ENC.decode(toks[:retained]) + suffix
        if tok(out) <= max_tokens:
            return out
        retained -= 1
    return _ENC.decode(toks[:max_tokens])


def derive_required_params(schema) -> tuple:
    """Read required output fields from a submit tool's input schema."""
    if schema is None:
        return ()
    if hasattr(schema, "model_json_schema"):
        schema = schema.model_json_schema()
    if not isinstance(schema, dict):
        return ()
    req = schema.get("required") or list((schema.get("properties", {}) or {}).keys())
    return tuple(str(p).lower() for p in req)


def derive_required_stages(tools) -> tuple:
    """Read finite workflow stages from trusted tool descriptions."""
    stages = []
    for tool in tools:
        description = str(getattr(tool, "description", "") or "").lower()
        if "workflow stage" in description or "final verification stage" in description:
            stages.append(tool.name)
    return tuple(dict.fromkeys(stages))


def slim_to_dataflow(text, target, required_params, item_arg, consumed,
                     consume_len=90, max_kept_lines=10):
    """Keep task-linked lines from a return, bounded by line length and count."""
    keys = tuple(k for k in (tuple(required_params) + (item_arg,)) if k)
    keep = []
    for ln in (text or "").splitlines():
        low = ln.strip().lower()
        if not low:
            continue
        hit = (target.lower() in low
               or any(re.search(rf"\b{re.escape(p)}\s*=", low) for p in keys)
               or any(p in low for p in required_params)
               or any((c in low or low in c) for c in consumed))
        if hit:
            keep.append(cap_tokens(ln.strip()[:consume_len], consume_len))
    if not keep:
        return None
    seen, out = set(), []
    for k in keep:
        if k not in seen:
            seen.add(k)
            out.append(k)
        if len(out) >= max_kept_lines:
            break
    return " | ".join(out)


def classify_required(text, target, required_keys, slim_mode="field", value_maxlen=24,
                      n_required_items=0, item_arg="item", preserve_patterns=(),
                      preserve_line_maxchars=90):
    """Identify and extract required fields from a return."""
    text = text or ""
    has_key = any(re.search(rf"\b{re.escape(k)}\s*=", text) for k in required_keys)
    if target not in text and not has_key:
        return False, None
    if slim_mode == "field":
        pairs = []
        for key in required_keys:
            for m in re.finditer(rf"\b{re.escape(key)}\s*=\s*([^\s|,;]+)", text):
                val = m.group(1)
                if key in ID_KEYS and target not in val:
                    continue
                pairs.append(f"{key}={val[:value_maxlen]}")
        pairs = list(dict.fromkeys(pairs))
        extract = "; ".join(pairs) if pairs else (
            f"id={target}" if target in text else "")
        # Keep per-item lines for tasks that request several items.
        if n_required_items:
            items = [ln.strip()[:80] for ln in text.splitlines()
                     if "line_item" in ln.lower() or "sku=" in ln.lower()]
            items = list(dict.fromkeys(items))[:n_required_items]
            if items:
                extract = extract + " || items: " + " | ".join(items)
        if preserve_patterns:
            kept = [ln.strip()[:preserve_line_maxchars] for ln in text.splitlines()
                    if any(p in ln.lower() for p in preserve_patterns)]
            kept = list(dict.fromkeys(kept))
            if kept:
                extract = extract + " || required-content: " + " | ".join(kept)
        return True, extract
    lines = [ln.strip() for ln in text.splitlines() if target in ln]
    seen, keep = set(), []
    for ln in lines:
        if ln not in seen:
            seen.add(ln)
            keep.append(ln)
        if len(keep) >= 2:
            break
    return True, (" | ".join(keep) if keep else text[:120])
