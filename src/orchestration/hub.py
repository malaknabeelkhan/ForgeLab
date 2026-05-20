"""OrchestrationHub: links N simulation agents to one General Agent via MessageHub."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .messaging import Message, MessageHub, MessageType

if TYPE_CHECKING:
    from ..agents.general_agent import GeneralAgent
    from ..agents.simulation_agent import SimulationAgent

logger = logging.getLogger(__name__)


class OrchestrationHub:
    def __init__(self, general_agent: "GeneralAgent") -> None:
        self.general_agent = general_agent
        self.message_hub   = MessageHub()
        self._agents: dict[str, "SimulationAgent"] = {}
        self._general_id   = "general"

    def register_simulation_agent(self, agent: "SimulationAgent") -> None:
        aid = agent.agent_id
        if aid in self._agents:
            logger.warning("Agent %s already registered", aid)
            return
        self._agents[aid] = agent
        agent.set_hub(self.message_hub)
        logger.info("Registered simulation agent: %s", aid)

    def unregister_simulation_agent(self, agent_id: str) -> None:
        self._agents.pop(agent_id, None)

    def link_all_to_general(self) -> None:
        self.message_hub.subscribe(self._route_to_general)

    def _route_to_general(self, msg: Message) -> None:
        if msg.target_id is None or msg.target_id == self._general_id:
            self.general_agent.receive_message(msg)

    def get_agent_count(self) -> int:
        return len(self._agents)

    def get_agent_ids(self) -> list[str]:
        return list(self._agents.keys())

    def is_alive(self, agent_id: str) -> bool:
        a = self._agents.get(agent_id)
        return a is not None and getattr(a, "is_alive", lambda: True)()
