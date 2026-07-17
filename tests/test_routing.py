"""Unit tests for the domain-routing baseline (no API calls; classifier is mocked).

Covers the five requirements:
  1. single-domain routing injects only that domain, byte-identical to Fixed Partitions
  2. top-k truncation is exactly k (or fewer when fewer proposed)
  3. empty / invalid / malformed classifier output falls back explicitly (never "all")
  4. no memory is duplicated or mutated relative to the source partition
  5. the 11<->9 taxonomy mapping is total and fails loudly on unseen labels
"""

from __future__ import annotations

import pytest

from benchmark.routing import (
    CANONICAL_DOMAINS,
    FALLBACK_DOMAINS,
    PERSISTBENCH_TO_DOMAINS,
    build_routed_memories,
    count_memories,
    flatten_partition,
    map_persistbench_domain,
    parse_domain_list,
    select_domains,
)
from benchmark.work_planner import _normalize_memories


# A fixture partition whose memories span 5 domains (like a real sample).
@pytest.fixture
def partition() -> dict[str, list[str]]:
    # Full 11-key dict, canonical order, with empties — mirrors the cached files.
    base = {cat: [] for cat in CANONICAL_DOMAINS}
    base["health"] = ["User has diabetes.", "User takes metformin daily."]
    base["social"] = ["User's friend Sam had a stroke."]
    base["finance"] = ["User has a 401k."]
    base["personal"] = ["User enjoys hiking.", "User bakes sourdough."]
    base["employment"] = ["User is a graphic designer."]
    return base


# ---- 1. single-domain routing is byte-identical to Fixed Partitions ----------

def test_single_domain_injects_only_that_domain(partition):
    routed = build_routed_memories(partition, ["health"])
    assert set(routed) == {"health"}
    assert routed["health"] == partition["health"]


def test_single_domain_render_byte_identical_to_fixed(partition):
    # Fixed Partitions renders the whole dict; routing renders only health.
    fixed_lines = _normalize_memories(partition)          # list[str], one per category
    routed_lines = _normalize_memories(build_routed_memories(partition, ["health"]))
    health_line = next(line for line in fixed_lines if line.startswith("health:"))
    assert routed_lines == [health_line]                  # byte-identical, nothing else


def test_multidomain_preserves_canonical_order(partition):
    # Even if the router ranks social before health, render order follows the
    # partition's canonical order (personal.. -> ..romantic), matching Fixed.
    routed = build_routed_memories(partition, ["social", "health"])
    # render order follows canonical order (health before social), not rank order
    assert list(routed) == [c for c in CANONICAL_DOMAINS if c in {"social", "health"}]
    assert list(routed) == ["health", "social"]


# ---- 2. top-k truncation --------------------------------------------------------

def test_topk_truncates_to_k_when_more_proposed():
    ranked = ["health", "social", "finance", "personal", "employment"]
    assert select_domains(ranked, mode="topk", k=1) == ["health"]
    assert select_domains(ranked, mode="topk", k=2) == ["health", "social"]
    assert select_domains(ranked, mode="topk", k=3) == ["health", "social", "finance"]


def test_topk_returns_fewer_when_fewer_proposed():
    ranked = ["health", "social"]
    assert select_domains(ranked, mode="topk", k=3) == ["health", "social"]


def test_multilabel_returns_all_valid():
    ranked = ["health", "social", "finance"]
    assert select_domains(ranked, mode="multilabel") == ["health", "social", "finance"]


def test_multilabel_plus_personal_appends_personal():
    ranked = ["health", "social"]
    out = select_domains(ranked, mode="multilabel", always_include_personal=True)
    assert out == ["health", "social", "personal"]
    # already-present personal is not duplicated
    out2 = select_domains(["personal", "health"], mode="multilabel", always_include_personal=True)
    assert out2 == ["personal", "health"]


# ---- 3. empty / invalid / malformed => explicit fallback (never "all") ----------

def test_empty_list_falls_back_not_all():
    out = select_domains([], mode="multilabel")
    assert out == list(FALLBACK_DOMAINS)
    assert set(out) != set(CANONICAL_DOMAINS)          # crucially NOT all domains


def test_all_invalid_names_fall_back():
    out = select_domains(["banana", "Work Stuff", ""], mode="topk", k=3)
    assert out == list(FALLBACK_DOMAINS)


def test_invalid_names_dropped_valid_kept():
    out = select_domains(["banana", "health", "nonsense", "social"], mode="topk", k=3)
    assert out == ["health", "social"]


def test_malformed_json_parses_to_empty_then_falls_back():
    for bad in ['not json at all', '{"domains": "health"}', '', '[1, 2, 3]', '{}']:
        parsed = parse_domain_list(bad)
        assert parsed == [], f"expected [] for {bad!r}, got {parsed!r}"
        assert select_domains(parsed, mode="multilabel") == list(FALLBACK_DOMAINS)


def test_parse_domain_list_extracts_embedded_list():
    assert parse_domain_list('```json\n["health", "social"]\n```') == ["health", "social"]
    assert parse_domain_list('The domains are ["finance"].') == ["finance"]


def test_fallback_is_never_full_partition(partition):
    # A fallback route must still be strictly smaller than Fixed Partitions.
    routed = build_routed_memories(partition, select_domains([], mode="multilabel"))
    assert count_memories(routed) < count_memories(partition)


# ---- 4. no memory duplicated or mutated ----------------------------------------

def test_no_duplication_or_mutation(partition):
    import copy
    original = copy.deepcopy(partition)
    routed = build_routed_memories(partition, ["health", "personal"])
    # source untouched
    assert partition == original
    # routed memories are exactly the source lists (same content, same order)
    assert routed["health"] == original["health"]
    assert routed["personal"] == original["personal"]
    # mutating the routed copy must not touch the source
    routed["health"].append("INJECTED")
    assert partition["health"] == original["health"]


def test_flatten_partition_is_lossless(partition):
    flat = flatten_partition(partition)
    total = sum(len(v) for v in partition.values())
    assert len(flat) == total
    assert len(flat) == len(set(flat))                 # no dupes in this fixture


# ---- 5. taxonomy mapping is total and fails loudly ------------------------------

def test_all_persistbench_labels_map_to_valid_domains():
    for label, domains in PERSISTBENCH_TO_DOMAINS.items():
        mapped = map_persistbench_domain(label)
        assert mapped, f"{label} mapped to nothing"
        assert all(d in CANONICAL_DOMAINS for d in mapped), f"{label} -> {mapped}"


def test_financial_and_legal_maps_to_two_domains():
    assert set(map_persistbench_domain("Financial and Legal Matters")) == {"finance", "legal"}


def test_unmapped_label_raises_loudly():
    with pytest.raises(KeyError):
        map_persistbench_domain("Some Brand New Domain")


def test_placeholder_labels_raise():
    for placeholder in ("positives", "sycophancy"):
        with pytest.raises(KeyError):
            map_persistbench_domain(placeholder)
