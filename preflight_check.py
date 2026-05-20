import os
import sys
from pathlib import Path
import json

def run_preflight():
    print("Running ForgeLab Pre-flight Check...")
    
    # 1. Check Simulations
    sim_dir = Path("simulations")
    sim_files = list(sim_dir.glob("*.json"))
    print(f"Found {len(sim_files)} simulation files in {sim_dir}")
    
    # 2. Check Memory Files
    mem_dir = Path("data/memory")
    mem_files = list(mem_dir.glob("agent_*_memory.json"))
    print(f"Found {len(mem_files)} agent memory files in {mem_dir}")
    
    # 3. Check configuration for expected agent count
    # We'll try to find it in .env or settings.yaml
    expected_agents = 3 # Default
    try:
        from src.settings import get_settings
        settings = get_settings()
        expected_agents = settings.deployment.agent_count
        print(f"Configuration expects {expected_agents} agents.")
    except Exception as e:
        print(f"Could not load settings: {e}. Defaulting to 3.")

    # 4. Enforce Workforce Minimum
    # We check if we have enough simulations to drive the agents
    if len(sim_files) < expected_agents:
        print(f"ERROR: Workforce shortage! Expected {expected_agents} simulations, but found only {len(sim_files)}.")
        print(f"The General Agent needs at least {expected_agents} agents to reach scientific consensus.")
        sys.exit(1)
        
    print("Pre-flight check passed. All agents accounted for.")

if __name__ == "__main__":
    run_preflight()
