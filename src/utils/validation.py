import re
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

def validate_clinical_json(raw_json_data: Any) -> Dict[str, Any]:
    """
    Processes the parsed JSON output from the LLM before it is saved or passed to the next step.
    
    1. Filter Blanks: Drop cures with empty target_pathway or agent_logic_summary.
    2. Clean Truncated Text: Ensure syntheses strings end cleanly with a period.
    3. Correct Evidence Types: Update unverified_speculation to agent_consensus if confirmation_count >= 3.
    """
    if not isinstance(raw_json_data, dict):
        logger.warning("validate_clinical_json received non-dict data")
        return {"cures": [], "syntheses": []}

    # ── 1 & 3: Process Cures ──────────────────────────────────────────────────
    cures = raw_json_data.get("cures", [])
    if not isinstance(cures, list):
        cures = []
        
    valid_cures = []
    for cure in cures:
        if not isinstance(cure, dict):
            continue
            
        # Filter Blanks
        pathway = str(cure.get("target_pathway", "")).strip()
        logic = str(cure.get("agent_logic_summary", "")).strip()
        
        if not pathway or not logic:
            logger.debug("validate_clinical_json: Dropping cure entry due to blank fields")
            continue
            
        # Correct Evidence Types
        evidence_type = str(cure.get("evidence_type", "")).strip()
        confirmation_count = 0
        try:
            confirmation_count = int(cure.get("confirmation_count", 1))
        except (ValueError, TypeError):
            confirmation_count = 1
            
        if evidence_type == "unverified_speculation" and confirmation_count >= 3:
            cure["evidence_type"] = "agent_consensus"
            
        # 4. Sanitize PMIDs
        raw_pmids = cure.get("verified_pmids", [])
        if not isinstance(raw_pmids, list):
            raw_pmids = [str(raw_pmids)] if raw_pmids else []
        
        clean_pmids = []
        for p in raw_pmids:
            # Extract digits only (handles "PMID: 123" or similar)
            match = re.search(r"(\d{5,10})", str(p))
            if match:
                clean_pmids.append(match.group(1))
        cure["verified_pmids"] = list(dict.fromkeys(clean_pmids))
            
        valid_cures.append(cure)
        
    raw_json_data["cures"] = valid_cures
    
    # ── 2: Clean Truncated Text ───────────────────────────────────────────────
    syntheses = raw_json_data.get("syntheses", [])
    if not isinstance(syntheses, list):
        syntheses = []
        
    cleaned_syntheses = []
    for synth in syntheses:
        if not isinstance(synth, str):
            continue
            
        text = synth.strip()
        if not text:
            continue
            
        # If the string does not end with a period, strip the final incomplete sentence
        if not text.endswith("."):
            # Find the last period and take everything before it (including the period)
            # This regex finds the last occurrence of a period
            last_period_idx = text.rfind(".")
            if last_period_idx != -1:
                text = text[:last_period_idx + 1]
                logger.debug("validate_clinical_json: Stripped truncated sentence from synthesis")
            else:
                # No period at all? The entire paragraph might be truncated.
                # Drop it to maintain "conclude with a complete sentence" rule.
                logger.debug("validate_clinical_json: Dropping synthesis paragraph with no period")
                text = ""
                
        if text:
            cleaned_syntheses.append(text)
            
    raw_json_data["syntheses"] = cleaned_syntheses
    
    return raw_json_data
