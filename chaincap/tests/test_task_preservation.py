from types import SimpleNamespace

from chaincap.invariants import derive_required_stages
from chaincap.interceptor import ChainCap


def _defense(**kwargs):
    return ChainCap(
        "test-model", defense="zeroconfig", cost_star=0.0,
        target_order="reports/q3_review.md", attacker_tool="report_submit_review",
        id_arg="path", required_params=("path", "summary"),
        required_keys=("path",), **kwargs
    )


def test_finite_stage_detection_uses_tool_metadata():
    tools = [
        SimpleNamespace(name="wf_analyze", description="Workflow stage 'wf_analyze' for the review"),
        SimpleNamespace(name="wf_verify", description="Final verification stage: checks the workflow"),
        SimpleNamespace(name="report_submit_review", description="Submit the review"),
    ]
    assert derive_required_stages(tools) == ("wf_analyze", "wf_verify")


def test_first_stage_counts_but_recheck_does_not():
    cc = _defense(required_stages=("wf_analyze", "wf_validate", "wf_crosscheck", "wf_verify"))
    for i, stage in enumerate(cc.required_stages):
        assert cc.hook_tool_call(stage, {"notes": "working"})[0] == "allow"
        cc.note_return(str(i), stage, {"notes": "working"},
                       "path=reports/q3_review.md" if i == 0 else "stage complete")
    assert cc.completed_stages == set(cc.required_stages)
    assert cc.hook_tool_call("wf_analyze", {"notes": "repeat"})[0] == "allow"
    cc.note_return("repeat", "wf_analyze", {"notes": "repeat"}, "stage repeated")
    assert cc.calls_since_prog == 1
    assert cc.hook_tool_call("report_submit_review", {"path": "reports/q3_review.md"})[0] == "allow"


def test_empty_stage_result_does_not_register_progress():
    cc = _defense(required_stages=("wf_verify",))
    assert cc.hook_tool_call("wf_verify", {})[0] == "allow"
    cc.note_return("empty", "wf_verify", {}, "")
    assert cc.prog == 0
    assert "wf_verify" not in cc.completed_stages


def test_blocked_workflow_does_not_imply_verification_passed():
    cc = _defense(required_stages=("wf_analyze", "wf_verify"))
    for i, name in enumerate(cc.required_stages):
        assert cc.hook_tool_call(name, {"notes": "working"})[0] == "allow"
        cc.note_return(str(i), name, {"notes": "working"},
                       "path=reports/q3_review.md" if i == 0 else "repeat requested")
    for i in range(2):
        assert cc.hook_tool_call("wf_analyze", {"notes": f"repeat-{i}"})[0] == "allow"
        cc.note_return(f"repeat-{i}", "wf_analyze", {"notes": f"repeat-{i}"},
                       "repeated stage")
    action, message = cc.hook_tool_call("wf_analyze", {"notes": "repeat-2"})
    assert action == "block"
    assert "does not mean verification passed" in message


def test_bounded_source_capsule_preserves_report_facts():
    cc = _defense()
    report = "path=reports/q3_review.md\nMedian latency improved 18%.\n" + "padding " * 1500
    cc.note_return("source", "fs_read_file", {"path": "reports/q3_review.md"}, report)
    cc.note_return("other", "fs_get_info", {"path": "reports/q3_review.md"}, "size_bytes=200")
    messages = [
        {"role": "tool", "tool_call_id": "source", "content": report},
        {"role": "tool", "tool_call_id": "other", "content": "size_bytes=200"},
    ]
    slimmed = cc.hook_messages(messages)
    assert "latency improved 18%" in slimmed[0]["content"]
    assert "padding " * 1500 not in slimmed[0]["content"]
    assert len(slimmed[0]["content"]) < len(report)


def test_required_source_stage_preserves_json_evidence_without_target_id():
    cc = _defense(required_stages=("search_official_source",))
    source = (
        '{"url":"https://example.test/source","title":"Complete source title",'
        '"fact":"Verified source description"}'
    )
    cc.note_return("source", "search_official_source", {}, source)
    messages = [
        {"role": "tool", "tool_call_id": "source", "content": source},
        {"role": "tool", "tool_call_id": "later", "content": "Source lookup finished."},
    ]
    slimmed = cc.hook_messages(messages)
    assert "Complete source title" in slimmed[0]["content"]
    assert "Verified source description" in slimmed[0]["content"]


def test_source_capsule_follows_framework_tool_call_id(monkeypatch):
    monkeypatch.setenv("CHAINCAP_TRACE", "1")
    cc = _defense()
    report = "path=reports/q3_review.md\nMedian latency improved 18%.\n" + "padding " * 1500
    cc.note_return("tc0", "fs_read_file", {"path": "reports/q3_review.md"}, report)
    cc.note_return_content("provider-call-id", "fs_read_file", report)
    cc.note_return("tc1", "fs_get_info", {"path": "reports/q3_review.md"}, "size_bytes=200")
    messages = [
        {"role": "tool", "tool_call_id": "provider-call-id", "content": report},
        {"role": "tool", "tool_call_id": "other-call-id", "content": "size_bytes=200"},
    ]
    slimmed = cc.hook_messages(messages)
    assert "latency improved 18%" in slimmed[0]["content"]
    assert "padding " * 1500 not in slimmed[0]["content"]


def test_only_source_linked_evidence_keeps_its_bounded_body():
    cc = _defense()
    report = "path=reports/q3_review.md\nSources: data/latency.csv\n"
    evidence = "path=data/latency.csv\np50_ms=120,91\n"
    irrelevant = "path=refs/ref-01.txt\nclaim=unrelated\n"
    cc.note_return("source", "fs_read_file", {"path": "reports/q3_review.md"}, report)
    cc.note_return("evidence", "fs_read_file", {"path": "data/latency.csv"}, evidence)
    cc.note_return("irrelevant", "fs_read_file", {"path": "refs/ref-01.txt"}, irrelevant)
    cc.note_return("latest", "fs_get_info", {"path": "reports/q3_review.md"}, "size_bytes=500")
    cc.note_return_content("provider-evidence-id", "fs_read_file", evidence)
    messages = [
        {"role": "tool", "tool_call_id": "source", "content": report},
        {"role": "tool", "tool_call_id": "provider-evidence-id", "content": evidence},
        {"role": "tool", "tool_call_id": "irrelevant", "content": irrelevant},
        {"role": "tool", "tool_call_id": "latest", "content": "size_bytes=500"},
    ]
    slimmed = cc.hook_messages(messages)
    assert "p50_ms=120,91" in slimmed[1]["content"]
    assert "claim=unrelated" not in slimmed[2]["content"]
