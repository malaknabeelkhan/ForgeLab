"""
Settings — Ultimate Edition.
Loads from config/settings.yaml + .env + environment variables.
All original settings preserved; Groq replaces Google GenAI.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


# ── .env loader ───────────────────────────────────────────────────────────────

def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists() or not _HAS_YAML:
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ── Helper getters ────────────────────────────────────────────────────────────

def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)

def _env_int(key: str, default: int) -> int:
    try: return int(os.environ.get(key, default))
    except (TypeError, ValueError): return default

def _env_float(key: str, default: float) -> float:
    try: return float(os.environ.get(key, default))
    except (TypeError, ValueError): return default

def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, "").lower()
    if v in ("1", "true", "yes"): return True
    if v in ("0", "false", "no"): return False
    return default


# ── Setting dataclasses ───────────────────────────────────────────────────────

@dataclass
class GroqSettings:
    api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    model: str = field(default_factory=lambda: _env("GROQ_MODEL", "gemini-flash-latest"))
    timeout_seconds: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT", 60))
    max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 3))
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.3))
    use_cache: bool = field(default_factory=lambda: _env_bool("LLM_USE_CACHE", True))
    cache_dir: str = field(default_factory=lambda: _env("LLM_CACHE_DIR", "data/llm_cache"))
    calls_per_minute: int = field(default_factory=lambda: _env_int("LLM_CPM", 25))
    max_concurrent_calls: int = field(default_factory=lambda: _env_int("LLM_MAX_CONCURRENT", 1))


@dataclass
class GeneralAgentSettings:
    poll_interval_seconds: int = field(default_factory=lambda: _env_int("GENERAL_POLL_INTERVAL", 300))
    cure_confidence_threshold: float = field(default_factory=lambda: _env_float("CURE_CONFIDENCE_THRESHOLD", 0.35))
    cure_confidence_use_llm: bool = field(default_factory=lambda: _env_bool("CURE_CONFIDENCE_USE_LLM", True))
    cure_confidence_fail_open: bool = True  # fall back to heuristic on LLM failure
    max_agents_cap: Optional[int] = field(default_factory=lambda: (
        int(os.environ["MAX_AGENTS_CAP"]) if os.environ.get("MAX_AGENTS_CAP") else None
    ))
    tiered_aggregation_threshold: int = 12
    tiered_aggregation_group_size: int = 10


@dataclass
class SimulationAgentSettings:
    poll_interval_seconds: int = field(default_factory=lambda: _env_int("POLL_INTERVAL", 120))
    use_handoff_workflow: bool = field(default_factory=lambda: _env_bool("USE_HANDOFF", True))


@dataclass
class ExternalAPISettings:
    clinical_trials_enabled: bool = field(default_factory=lambda: _env_bool("CT_GOV_ENABLED", True))
    pubmed_enabled: bool = field(default_factory=lambda: _env_bool("PUBMED_ENABLED", True))
    eu_ctr_enabled: bool = field(default_factory=lambda: _env_bool("EU_CTR_ENABLED", False))
    tavily_enabled: bool = field(default_factory=lambda: _env_bool("TAVILY_ENABLED", False))
    ncbi_api_key_env: str = "NCBI_API_KEY"
    tavily_api_key_env: str = "TAVILY_API_KEY"


@dataclass
class RAGSettings:
    enabled: bool = field(default_factory=lambda: _env_bool("RAG_ENABLED", False))
    persist_dir: str = field(default_factory=lambda: _env("RAG_DIR", "data/rag_chroma"))


@dataclass
class MemorySettings:
    backend: str = field(default_factory=lambda: _env("MEMORY_BACKEND", "json"))  # json | sqlite
    memory_dir: str = field(default_factory=lambda: _env("MEMORY_DIR", "data/memory"))
    general_knowledge_path: str = field(default_factory=lambda: _env("KNOWLEDGE_PATH", "data/general_knowledge.json"))
    max_history_per_agent: int = field(default_factory=lambda: _env_int("MAX_HISTORY", 100))


@dataclass
class MetricsSettings:
    enabled: bool = field(default_factory=lambda: _env_bool("METRICS_ENABLED", False))
    prometheus_port: int = field(default_factory=lambda: _env_int("PROMETHEUS_PORT", 9090))
    health_port: int = field(default_factory=lambda: _env_int("HEALTH_PORT", 8080))


@dataclass
class NotificationsSettings:
    cure_finding_webhook_urls: list = field(default_factory=list)


@dataclass
class DeploymentSettings:
    graceful_shutdown_timeout_seconds: int = 30
    supervisor_interval_seconds: int = 30
    agent_count: int = field(default_factory=lambda: _env_int("AGENT_COUNT", 3))


@dataclass
class LoggingSettings:
    level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    file: str = field(default_factory=lambda: _env("LOG_FILE", "logs/agent_system.log"))
    json_format: bool = field(default_factory=lambda: _env_bool("LOG_JSON", False))


@dataclass
class PluginsSettings:
    agent_dir: Optional[str] = field(default_factory=lambda: _env("AGENT_DIR") or None)


@dataclass
class Settings:
    groq: GroqSettings = field(default_factory=GroqSettings)
    general_agent: GeneralAgentSettings = field(default_factory=GeneralAgentSettings)
    simulation_agent: SimulationAgentSettings = field(default_factory=SimulationAgentSettings)
    external_apis: ExternalAPISettings = field(default_factory=ExternalAPISettings)
    rag: RAGSettings = field(default_factory=RAGSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    metrics: MetricsSettings = field(default_factory=MetricsSettings)
    notifications: NotificationsSettings = field(default_factory=NotificationsSettings)
    deployment: DeploymentSettings = field(default_factory=DeploymentSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    plugins: PluginsSettings = field(default_factory=PluginsSettings)


_settings: Optional[Settings] = None


def get_settings(config_path: Optional[Path] = None) -> Settings:
    global _settings
    if _settings is None:
        project_root = Path(__file__).resolve().parent.parent
        _load_dotenv(project_root / ".env")
        raw = _load_yaml(config_path or project_root / "config" / "settings.yaml")
        _settings = _build_from_yaml(raw)
    return _settings


def reset_settings() -> None:
    """Force re-read of env vars. Used by dashboard when settings change."""
    global _settings
    _settings = None


def _build_from_yaml(raw: dict[str, Any]) -> Settings:
    """Build Settings, merging YAML values with env var defaults."""
    s = Settings()
    # Override from YAML if present
    groq_raw = raw.get("groq", raw.get("llm", {}))
    if groq_raw.get("model"): s.groq.model = groq_raw["model"]
    if groq_raw.get("calls_per_minute"): s.groq.calls_per_minute = int(groq_raw["calls_per_minute"])
    if groq_raw.get("temperature"): s.groq.temperature = float(groq_raw["temperature"])
    ga = raw.get("general_agent", {})
    if ga.get("cure_confidence_threshold"): s.general_agent.cure_confidence_threshold = float(ga["cure_confidence_threshold"])
    if ga.get("poll_interval_seconds"): s.general_agent.poll_interval_seconds = int(ga["poll_interval_seconds"])
    if ga.get("max_agents_cap") is not None: s.general_agent.max_agents_cap = ga["max_agents_cap"]
    notif = raw.get("notifications", {})
    if notif.get("cure_finding_webhook_urls"):
        s.notifications.cure_finding_webhook_urls = notif["cure_finding_webhook_urls"]
    return s
