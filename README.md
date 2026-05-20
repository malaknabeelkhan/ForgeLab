🧬 ForgeLab: Biomedical Intelligence Engine

Welcome to ForgeLab!

If you are a biomedical researcher, a pharma strategist, or an AI developer, you know the struggle of keeping up with the relentless flood of scientific literature. ForgeLab is an autonomous, multi-agent research pipeline built to automate literature surveillance, target identification, and pathway discovery.

Powered by lightning-fast inference via Groq, ForgeLab coordinates specialized AI agents that systematically query PubMed and ClinicalTrials.gov, synthesize real-world evidence, guard against search anchor fatigue, and output structured, citation-backed research hypotheses for longevity pathways, epigenetic reprogramming, and metabolic health.

✨ Key Capabilities

We engineered ForgeLab to maximize the utility of cost-effective, high-throughput LLM endpoints while maintaining strict scientific boundaries:

Zero Hallucination Guardrails: The agents are programmatically restricted to synthesize hypotheses and clinical relationships only from the exact, verified PMIDs and NCT IDs retrieved from live external databases during the surveillance cycle.

Graceful 429 & Quota Resilience: Features an intelligent backoff handler that intercepts Groq's token quota warnings, parses retry-after rate-limit headers, and seamlessly pauses execution before resuming once the daily or minute-based limit resets.

Dynamic "Anchor Fatigue" Redirection: If a simulation agent gets stuck retrieving zero results on a narrow target, the pipeline triggers an automated widening sequence, broadening search horizons to unearth hidden adjacent geroscience concepts.

Evidence Quality Tiering: Automatically categorizes discovered molecular observations into clear evidence hierarchies—ranging from Phase II Randomized Controlled Trials down to preclinical models and speculative computational hypotheses.

Programmatic Outputs: Outputs structured B2B intelligence files, translating raw literature streams into a unified general_knowledge.json asset and a clean, executive HTML reader report.

🚀 Quick Start

You can have the multi-agent surveillance pipeline running on your local machine in under 5 minutes.

1. Installation

Clone the repository and install the required dependencies:

git clone [https://github.com/yourusername/forgelab.git](https://github.com/yourusername/forgelab.git)
cd forgelab
pip install -r requirements.txt


2. Configuration

Secure your free Groq API key from console.groq.com.

cp .env.example .env


Edit your local .env file to populate your credentials:

GROQ_API_KEY=gsk_your_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile


3. Run the Engine

Execute the core orchestration layer to spin up the background simulation agents:

python -m src.main


To launch the interactive frontend web dashboard and explore the generated knowledge base:

streamlit run dashboard.py


🏗 System Architecture

ForgeLab uses a resilient Hub-and-Spoke coordination model to direct specialized agents:

SimulationAgent (Target Pathway A)  ─┐
SimulationAgent (Target Pathway B)  ─┤
                                     │
                                 MessageHub ─── GeneralAgent (Aggregator Core)
                                                     │
                                   ┌─────────────────┴─────────────────┐
                             PubMed / CT.gov                     Knowledge Store 
                             External APIs                       (Structured JSON)


Each simulation agent executes a rigorous, sequential state machine on every run:

Verify: Validates the incoming biological context and pathway anchors.

Improve: Dynamic prompt engineering to refine query terms and clinical search endpoints.

Research: Interacts with NCBI PubMed to extract matching article metadata and abstracts.

Hypothesize: Synthesizes a structured, citation-backed mechanism of action (MoA) mapping biological inputs to clinical observations.

Innovate: Suggests new research directions based on systemic patterns identified in current literature.

💡 Free-Tier Optimization Tips

Because the framework processes dense literature payloads using heavy model weights like llama-3.3-70b-versatile, running multiple parallel search loops will exhaust daily free-tier token allowances.

To maximize throughput and prevent rate-limit pauses:

Scale the engine down to a single agent when performing initial tests.

Swap the GROQ_MODEL inside your .env file to lighter models (such as llama-3.1-8b-instant) which offer significantly larger daily token volumes.

🤝 Contributing

Contributions are highly welcomed! We are actively seeking pull requests to expand the framework's RAG capabilities, integrate private PDF vector stores, and build out automated semantic caching layers.

📄 License

MIT License. See LICENSE for more details.