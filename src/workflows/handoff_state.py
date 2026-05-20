"""
HandoffState: carries structured output from one pipeline step to the next.
Pipeline: verify → improve → research → hypothesise → innovate

Engineering notes:
  - new_data items are dicts with 'pmid', 'nct_id', 'title', 'abstract', 'source' keys.
  - new_data_summary includes PMID/NCT IDs as prefixes so the LLM can cite them.
  - The to_context_dict() output feeds directly into task_4's prompt builder.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HandoffState:
    # Step 1: verify
    verification_issues: list[str] = field(default_factory=list)
    verification_valid: bool = True

    # Step 2: improve (uses verification_issues)
    improvement_suggestions: list[str] = field(default_factory=list)

    # Step 3: research — structured dicts with pmid/nct_id fields
    new_data: list[dict[str, Any]] = field(default_factory=list)
    web_search_results: list[dict[str, Any]] = field(default_factory=list)

    # Step 4: hypothesise (uses new_data + improvements)
    cure_solutions: list[str] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)

    # Step 5: innovate
    new_ideas: list[str] = field(default_factory=list)

    # Accumulated step outputs for the report
    step_outputs: list[str] = field(default_factory=list)

    def to_context_dict(self) -> dict[str, Any]:
        # Build a rich summary that includes PMID/NCT IDs so task_4 can cite them
        summary_parts = []
        for d in (self.new_data + self.web_search_results)[:15]:
            pmid = d.get("pmid", "")
            nct = d.get("nct_id", "")
            title = d.get("title", d.get("snippet", ""))[:200]
            source = d.get("source", "Unknown")
            line = f"[{source}]"
            if pmid:
                line += f" [PMID: {pmid}]"
            if nct:
                line += f" [NCT: {nct}]"
            line += f" {title}"
            summary_parts.append(line)

        return {
            "verification_issues":    self.verification_issues,
            "verification_valid":     self.verification_valid,
            "improvement_suggestions": self.improvement_suggestions,
            "new_data_summary":       "\n".join(summary_parts),
            "new_data":               self.new_data,
            "web_search_results":     self.web_search_results,
            "cure_solutions":         self.cure_solutions,
            "hypotheses":             self.hypotheses,
            "new_ideas":              self.new_ideas,
            "step_outputs":           self.step_outputs,
        }
