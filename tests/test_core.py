"""Unit tests for the Ultimate Edition — runs without Groq API key using safe defaults."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Force mock-friendly mode
os.environ.setdefault("GROQ_API_KEY", "test_key_not_real")
os.environ.setdefault("AGENT_COUNT", "2")
os.environ.setdefault("LLM_USE_CACHE", "false")

import pytest

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))


# ── JSON helpers ──────────────────────────────────────────────────────────────

def test_parse_llm_json_clean():
    from src.utils.llm_json import parse_llm_json
    assert parse_llm_json('{"valid": true}') == {"valid": True}


def test_parse_llm_json_fenced():
    from src.utils.llm_json import parse_llm_json
    result = parse_llm_json('```json\n{"key": "val"}\n```')
    assert result == {"key": "val"}


def test_parse_llm_json_prose():
    from src.utils.llm_json import parse_llm_json
    result = parse_llm_json('Here is the JSON: {"ideas": ["a", "b"]} done.')
    assert result == {"ideas": ["a", "b"]}


def test_parse_llm_json_safe_returns_default():
    from src.utils.llm_json import parse_llm_json_safe
    assert parse_llm_json_safe("not json at all", default={"x": 1}) == {"x": 1}


# ── LLM client ────────────────────────────────────────────────────────────────

def test_llm_cache_roundtrip():
    from src.llm.client import LLMCache
    with tempfile.TemporaryDirectory() as d:
        cache = LLMCache(d)
        cache.set("verify_simulation", "sim_001", "aging", "prompt text", '{"valid": true}')
        result = cache.get("verify_simulation", "sim_001", "aging", "prompt text")
        assert result == '{"valid": true}'


def test_llm_cache_key_sanitizes_spaces():
    """Filename must not contain spaces — original bug caused FileNotFoundError."""
    from src.llm.client import LLMCache
    with tempfile.TemporaryDirectory() as d:
        cache = LLMCache(d)
        # Task name with spaces (would crash original)
        cache.set("aggregate tier1 0", "general", "Cellular Senescence", "p", '{"ok":1}')
        result = cache.get("aggregate tier1 0", "general", "Cellular Senescence", "p")
        assert result == '{"ok":1}'
        # Verify no spaces in actual filenames
        files = list(Path(d).glob("*.json"))
        assert all(" " not in f.name for f in files), "Cache filenames must not contain spaces"


def test_circuit_breaker_opens_after_failures():
    from src.llm.client import _CircuitBreaker
    cb = _CircuitBreaker(failure_threshold=3, recovery_seconds=999)
    assert not cb.is_open()
    cb.record_failure()
    cb.record_failure()
    assert not cb.is_open()
    cb.record_failure()
    assert cb.is_open()


def test_circuit_breaker_resets_on_success():
    from src.llm.client import _CircuitBreaker
    cb = _CircuitBreaker(failure_threshold=2, recovery_seconds=999)
    cb.record_failure()
    cb.record_failure()
    assert cb.is_open()
    # Manually reset opened_at to simulate recovery timeout
    cb._opened_at = 0.0
    assert not cb.is_open()


def test_safe_defaults_are_valid_json():
    from src.llm.client import SAFE_DEFAULTS, _safe_default_for_task
    for key in SAFE_DEFAULTS:
        default = _safe_default_for_task(key)
        json.loads(default)   # must not raise


def test_shared_llm_singleton():
    from src.llm import get_shared_llm, reset_shared_llm
    reset_shared_llm()
    a = get_shared_llm()
    b = get_shared_llm()
    assert a is b


def test_llm_complete_does_not_cap_json_temperature(monkeypatch):
    from src.llm.client import LLMClient

    client = LLMClient(api_key="test", use_cache=False, calls_per_minute=100)
    seen: dict[str, float] = {}

    def _fake_call(prompt, system, max_tokens, temperature, expect_json):  # noqa: ARG001
        seen["temperature"] = temperature
        return '{"ok": true}'

    monkeypatch.setattr(client, "_call_with_retry", _fake_call)
    out = client.complete(
        prompt="return json",
        expect_json=True,
        temperature=0.7,
        task_name="verify_simulation",
    )
    assert seen["temperature"] == 0.7
    assert json.loads(out) == {"ok": True}


def test_llm_call_tracks_tokens(monkeypatch):
    from src.llm.client import LLMClient

    class _FakeUsage:
        prompt_tokens = 11
        completion_tokens = 7
        total_tokens = 18

    class _FakeMessage:
        content = '{"ok": true}'

    class _FakeChoice:
        message = _FakeMessage()

    class _FakeResponse:
        usage = _FakeUsage()
        choices = [_FakeChoice()]

    class _FakeCompletions:
        def create(self, **kwargs):  # noqa: ARG002
            return _FakeResponse()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeGroq:
        chat = _FakeChat()

    class _FakeCostController:
        def __init__(self):
            self.calls: list[tuple[int, int]] = []

        def record_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
            self.calls.append((prompt_tokens, completion_tokens))

    fake_cost = _FakeCostController()
    recorded_metrics: list[tuple[int, int, int, bool]] = []

    def _fake_add_llm_token_usage(prompt_tokens, completion_tokens, total_tokens, persist=False):
        recorded_metrics.append((prompt_tokens, completion_tokens, total_tokens, persist))

    from src import scaling
    from src.utils import metrics

    monkeypatch.setattr(scaling, "get_cost_controller", lambda: fake_cost)
    monkeypatch.setattr(metrics, "add_llm_token_usage", _fake_add_llm_token_usage)

    client = LLMClient(api_key="test", use_cache=False, calls_per_minute=100)
    monkeypatch.setattr(client, "_get_groq", lambda: _FakeGroq())

    out = client._call_groq(
        prompt="hello",
        system=None,
        max_tokens=64,
        temperature=0.1,
        expect_json=True,
    )
    assert out == '{"ok": true}'
    assert fake_cost.calls == [(11, 7)]
    assert recorded_metrics == [(11, 7, 18, True)]


def test_rate_limiter_allows_calls_under_limit():
    from src.llm.client import _RateLimiter
    rl = _RateLimiter(calls_per_minute=100)
    # Should not block for first 5 calls
    import time
    start = time.monotonic()
    for _ in range(5):
        rl.wait()
    elapsed = time.monotonic() - start
    assert elapsed < 1.0, "Rate limiter blocked unexpectedly for sub-limit calls"


# ── Memory ────────────────────────────────────────────────────────────────────

def test_agent_memory_roundtrip():
    from src.memory.agent_memory import AgentMemory
    with tempfile.TemporaryDirectory() as d:
        mem = AgentMemory("agent_001", persist_path=Path(d) / "agent_001_memory.json")
        mem.add_report({
            "findings": "NAD+ improved respiration",
            "cure_solutions": ["NMN 500mg/day"],
            "new_ideas": ["Combine with senolytics"],
            "improvements": ["Extend washout period"],
        })
        summary = mem.get_context_summary()
        assert "NMN" in summary
        assert mem.get_recent_reports(1)[0]["findings"] == "NAD+ improved respiration"


def test_general_knowledge_cure_dedup():
    """Original bug: same cure was appended every cycle with no deduplication."""
    from src.memory.general_knowledge import GeneralKnowledge
    with tempfile.TemporaryDirectory() as d:
        gk = GeneralKnowledge(Path(d) / "gk.json")
        gk.add_cure_finding("NMN therapy", 0.85, "test")
        gk.add_cure_finding("NMN therapy", 0.85, "test")  # duplicate
        gk.add_cure_finding("NMN Therapy", 0.85, "test")  # case variant — also duplicate
        assert len(gk.cures) == 1, f"Expected 1 cure (dedup), got {len(gk.cures)}"


def test_general_knowledge_cure_semantic_dedup_updates_confidence():
    from src.memory.general_knowledge import GeneralKnowledge
    with tempfile.TemporaryDirectory() as d:
        gk = GeneralKnowledge(Path(d) / "gk.json")
        gk.add_cure_finding(
            "Senolytic therapy with Dasatinib and Quercetin",
            0.61,
            "test",
            {"reports": 1},
        )
        gk.add_cure_finding(
            "Senolytic therapy using Dasatinib (100mg) and Quercetin (500mg)",
            0.84,
            "test",
            {"reports": 2},
        )
        assert len(gk.cures) == 1
        cure = gk.cures[0]
        assert cure["confidence"] == 0.84
        assert cure["meta"]["reports"] == 3
        assert cure["confirmation_count"] == 2


def test_general_knowledge_add_idea_filters_failure_payloads():
    from src.memory.general_knowledge import GeneralKnowledge
    with tempfile.TemporaryDirectory() as d:
        gk = GeneralKnowledge(Path(d) / "gk.json")
        gk.add_idea('{"synthesis_title":"","summary":"Synthesis unavailable.","key_findings":[]}')
        gk.add_idea("too short")
        gk.add_idea(
            "The synthesis identifies converging evidence for senolytics and proposes "
            "a staged validation trial with biomarker-guided enrollment."
        )
        assert len(gk.ideas) == 1
        assert "converging evidence" in gk.ideas[0]["idea"]


def test_general_knowledge_top_cures_sorted():
    from src.memory.general_knowledge import GeneralKnowledge
    with tempfile.TemporaryDirectory() as d:
        gk = GeneralKnowledge(Path(d) / "gk.json")
        gk.add_cure_finding("Low confidence", 0.40, "test")
        gk.add_cure_finding("High confidence", 0.92, "test")
        gk.add_cure_finding("Mid confidence",  0.71, "test")
        top = gk.top_cures
        assert top[0]["intervention"] == "High confidence"
        assert top[1]["intervention"] == "Mid confidence"


def test_memory_health_checksum_backup():
    from src.memory.memory_health import save_with_backup, load_with_verify, compute_checksum
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "test.json"
        data = {"key": "value", "nested": {"x": 1}}
        assert save_with_backup(p, data)
        loaded, from_backup = load_with_verify(p)
        assert loaded == data
        assert not from_backup
        # Corrupt the file
        p.write_text("not json")
        loaded2, from_backup2 = load_with_verify(p)
        assert loaded2 == data
        assert from_backup2


# ── Data schemas ──────────────────────────────────────────────────────────────

def test_simulation_to_dict_roundtrip():
    from src.data.schemas import Simulation, SimulationType
    sim = Simulation(
        id="test_001", type=SimulationType.BLINDED,
        disease_or_focus="Cellular Senescence",
        payload={"phase": 2, "intervention": "Dasatinib + Quercetin",
                 "outcome_measures": ["p16INK4a"], "enrollment": 120},
        results_known=False,
    )
    d = sim.to_dict()
    assert d["id"] == "test_001"
    assert sim.phase == 2
    assert sim.intervention == "Dasatinib + Quercetin"
    assert sim.outcome_measures == ["p16INK4a"]


# ── General tasks ─────────────────────────────────────────────────────────────

def test_aggregate_reports_empty():
    from src.tasks.general_tasks import aggregate_reports
    result = aggregate_reports([])
    assert result.success
    assert result.data["cure_solutions"] == []


def test_aggregate_reports_fallback_no_llm(monkeypatch):
    """When LLM fails, fallback should collect cures from reports."""
    from src.tasks import general_tasks

    def _fail(*a, **kw):
        raise RuntimeError("no LLM")

    monkeypatch.setattr(general_tasks, "_get_llm", _fail)
    reports = [
        {"findings": "f1", "cure_solutions": ["Cure A"], "new_ideas": ["Idea 1"]},
        {"findings": "f2", "cure_solutions": ["Cure B"], "new_ideas": ["Idea 2"]},
    ]
    result = general_tasks.aggregate_reports(reports)
    assert result.success
    assert "Cure A" in result.data["cure_solutions"]
    assert "Cure B" in result.data["cure_solutions"]


def test_heuristic_confidence_log_scale():
    from src.tasks.general_tasks import _heuristic_confidence
    # With 10 reports, confidence should be well above 0.5 but below 0.95
    cures = ["NMN therapy"]
    scored = _heuristic_confidence(cures, [{}] * 10)
    assert len(scored) == 1
    cure, conf = scored[0]
    assert 0.5 < conf < 0.95, f"Expected 0.5 < {conf} < 0.95"
    # With 0 reports, should return base confidence
    scored0 = _heuristic_confidence(cures, [])
    assert scored0[0][1] == round(0.45, 3)


def test_should_emit_cure_finding_threshold():
    from src.tasks.general_tasks import should_emit_cure_finding
    scored = [("Cure A", 0.80), ("Cure B", 0.60), ("Cure C", 0.70)]
    emitted = should_emit_cure_finding(scored, threshold=0.70)
    interventions = [c for c, _ in emitted]
    assert "Cure A" in interventions
    assert "Cure C" in interventions
    assert "Cure B" not in interventions


def test_decide_new_agents_at_cap():
    from src.tasks.general_tasks import decide_new_agents
    result = decide_new_agents([], agent_count=10, max_cap=10)
    assert result.success
    assert result.data["recommend_new"] is False
    assert "cap" in result.data["reason"].lower()


# ── Scaling ───────────────────────────────────────────────────────────────────

def test_agent_retirement_policy():
    from src.scaling import AgentRetirementPolicy
    policy = AgentRetirementPolicy(productivity_threshold=0.05, min_cycles=5)
    # Not enough cycles yet
    assert not policy.should_retire({"total_cycles": 3, "total_cure_hypotheses": 0})
    # Low productivity after enough cycles
    assert policy.should_retire({"total_cycles": 20, "total_cure_hypotheses": 0})
    # Productive agent should NOT be retired
    assert not policy.should_retire({"total_cycles": 20, "total_cure_hypotheses": 5})


def test_priority_queue_order():
    from src.scaling import AgentCreationQueue
    q = AgentCreationQueue()
    q.push(1.0, {"id": "low"})
    q.push(3.0, {"id": "high"})
    q.push(2.0, {"id": "mid"})
    first = q.pop_ready()
    assert first is not None
    assert first.payload["id"] == "high"


# ── Orchestration ─────────────────────────────────────────────────────────────

def test_message_hub_pubsub():
    from src.orchestration.messaging import Message, MessageHub, MessageType
    hub = MessageHub()
    received = []
    hub.subscribe(lambda m: received.append(m))
    msg = Message(type=MessageType.AGENT_REPORT, source_id="agent_001",
                  target_id="general", payload={"findings": "test"})
    hub.publish(msg)
    assert len(received) == 1
    assert received[0].payload["findings"] == "test"


def test_message_hub_drain():
    from src.orchestration.messaging import Message, MessageHub, MessageType
    hub = MessageHub()
    for i in range(3):
        hub.publish(Message(type=MessageType.AGENT_REPORT, source_id=f"a{i}",
                            target_id="general", payload={}))
    msgs = hub.drain_inbox()
    assert len(msgs) == 3
    assert hub.get_pending_count() == 0


# ── Workflows ─────────────────────────────────────────────────────────────────

def test_handoff_state_context_dict():
    from src.workflows.handoff_state import HandoffState
    state = HandoffState(
        verification_issues=["issue1"],
        improvement_suggestions=["suggestion1"],
        cure_solutions=["NMN therapy"],
        new_ideas=["Combo therapy"],
    )
    ctx = state.to_context_dict()
    assert ctx["verification_issues"] == ["issue1"]
    assert ctx["improvement_suggestions"] == ["suggestion1"]
    assert ctx["cure_solutions"] == ["NMN therapy"]


def test_handoff_runner_completes(monkeypatch):
    """Handoff runner should complete all steps even when LLM unavailable."""
    import src.tasks.simulation_tasks as st_mod
    from src.tasks.simulation_tasks import TaskResult

    call_log: list[str] = []

    def _fake_verify(sim, ctx):
        call_log.append("verify")
        return TaskResult("verify_simulation", True, "ok", {"valid": True, "issues": []})

    def _fake_improve(sim, ctx):
        call_log.append("improve")
        return TaskResult("improve_current", True, "ok", {"suggestions": [], "priority_improvements": []})

    def _fake_research(sim, ctx):
        call_log.append("research")
        return TaskResult("look_for_new_data", True, "ok",
                          {"new_data": [], "web_search_results": []})

    def _fake_cure(sim, ctx):
        call_log.append("cure")
        return TaskResult("find_cure_solution", True, "ok",
                          {"solutions": ["NMN"], "top_hypothesis": "NMN",
                           "mechanism": "SIRT1", "confidence": 0.75})

    def _fake_ideas(sim, ctx):
        call_log.append("ideas")
        return TaskResult("propose_new_ideas", True, "ok",
                          {"ideas": ["Combo therapy"], "novel_targets": [], "research_gaps": []})

    monkeypatch.setattr(st_mod, "task_1_verify_simulation", _fake_verify)
    monkeypatch.setattr(st_mod, "task_2_improve_current",   _fake_improve)
    monkeypatch.setattr(st_mod, "task_3_look_for_new_data", _fake_research)
    monkeypatch.setattr(st_mod, "task_4_find_cure_solution", _fake_cure)
    monkeypatch.setattr(st_mod, "task_5_propose_new_ideas", _fake_ideas)
    for fn, name in [(_fake_verify, "verify_simulation"), (_fake_improve, "improve_current"),
                     (_fake_research, "look_for_new_data"), (_fake_cure, "find_cure_solution"),
                     (_fake_ideas, "propose_new_ideas")]:
        fn.task_name = name  # type: ignore

    # Re-register patched tasks
    from src.plugins.registry import simulation_task_registry
    simulation_task_registry.clear()
    for fn in [_fake_verify, _fake_improve, _fake_research, _fake_cure, _fake_ideas]:
        simulation_task_registry.register(fn, name=fn.task_name)  # type: ignore

    from src.data.schemas import Simulation, SimulationType
    from src.workflows.handoff_runner import run_handoff_cycle
    sim = Simulation(id="s1", type=SimulationType.BLINDED, disease_or_focus="aging",
                     payload={"phase": 2, "intervention": "NMN", "outcome_measures": [],
                              "enrollment": 100}, results_known=False)
    state = run_handoff_cycle(sim, {})

    assert set(call_log) == {"verify", "improve", "research", "cure", "ideas"}
    assert "NMN" in state.cure_solutions
    assert len(state.step_outputs) == 5


def test_rag_index_uses_stable_sha_ids():
    from src.rag.store import index_from_new_data

    class _FakeStore:
        def __init__(self):
            self.ids: list[str] = []
            self.docs: list[str] = []

        def add(self, ids, documents, metadatas=None):  # noqa: ARG002
            self.ids = list(ids)
            self.docs = list(documents)

    store = _FakeStore()
    new_data = [
        {"title": "A", "snippet": "alpha beta"},
        {"title": "A", "snippet": "alpha beta"},  # duplicate text
    ]
    web_search = [
        {"title": "B", "content": "gamma delta"},
    ]
    index_from_new_data(new_data, web_search, store)

    assert len(store.ids) == 2
    assert store.ids[0].startswith("bio_")
    assert store.ids[1].startswith("web_")
    assert len(store.ids[0].split("_")[-1]) == 16
    assert len(store.ids[1].split("_")[-1]) == 16


def test_rag_index_prefers_upsert_when_available():
    from src.rag.store import index_from_new_data

    class _FakeStore:
        def __init__(self):
            self.used_upsert = False
            self.ids: list[str] = []

        def upsert(self, ids, documents, metadatas=None):  # noqa: ARG002
            self.used_upsert = True
            self.ids = list(ids)

        def add(self, ids, documents, metadatas=None):  # noqa: ARG002
            raise AssertionError("add should not be used when upsert exists")

    store = _FakeStore()
    index_from_new_data(
        new_data=[{"title": "A", "snippet": "alpha beta"}],
        web_search=[],
        store=store,
    )

    assert store.used_upsert is True
    assert len(store.ids) == 1
