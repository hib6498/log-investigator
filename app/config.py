import os
from dotenv import load_dotenv

load_dotenv()
DB_URL = os.environ["DB_URL"]

# Primary LLM provider (any OpenAI-compatible service)
LLM_BASE_URL = os.environ.get("LLM_BASE_URL")
LLM_API_KEY = os.environ.get("LLM_API_KEY")
LLM_MODEL = os.environ.get("LLM_MODEL")

# Optional fallback provider (any OpenAI-compatible service), used automatically when the primary is busy or down
LLM_FALLBACK_BASE_URL = os.environ.get("LLM_FALLBACK_BASE_URL")
LLM_FALLBACK_API_KEY = os.environ.get("LLM_FALLBACK_API_KEY")
LLM_FALLBACK_MODEL = os.environ.get("LLM_FALLBACK_MODEL")

# Optional second fallback (any OpenAI-compatible service)
LLM_FALLBACK2_BASE_URL = os.environ.get("LLM_FALLBACK2_BASE_URL")
LLM_FALLBACK2_API_KEY = os.environ.get("LLM_FALLBACK2_API_KEY")
LLM_FALLBACK2_MODEL = os.environ.get("LLM_FALLBACK2_MODEL")

# Optional third fallback (for example a local Ollama server)
LLM_FALLBACK3_BASE_URL = os.environ.get("LLM_FALLBACK3_BASE_URL")
LLM_FALLBACK3_API_KEY = os.environ.get("LLM_FALLBACK3_API_KEY")
LLM_FALLBACK3_MODEL = os.environ.get("LLM_FALLBACK3_MODEL")

# failover (default) | primary (never use the fallback) | fallback (only use the fallback)
LLM_MODE = os.environ.get("LLM_MODE", "failover")
LLM_BREAKER_SECONDS = float(os.environ.get("LLM_BREAKER_SECONDS", "60"))

# LangGraph agent limits
AGENT_MAX_ATTEMPTS = int(os.environ.get("AGENT_MAX_ATTEMPTS", "3"))
AGENT_MAX_TOOL_CALLS = int(os.environ.get("AGENT_MAX_TOOL_CALLS", "6"))        # per attempt
AGENT_MAX_TOTAL_TOOL_CALLS = int(os.environ.get("AGENT_MAX_TOTAL_TOOL_CALLS", "12"))  # whole run, all attempts

# A run started with review on pauses for a human when the model's confidence is below this
AGENT_REVIEW_CONFIDENCE = float(os.environ.get("AGENT_REVIEW_CONFIDENCE", "0.6"))

# Prompt size guard in characters (JSON is roughly 3 chars per token). Keep it well under the model's REAL context window.
AGENT_PROMPT_CHARS = int(os.environ.get("AGENT_PROMPT_CHARS", "16000"))

# Answers the logs cannot confirm (request ids cannot link lines) are returned as leads for a human, with the
# model's confidence capped here: its own number says nothing about them (all wrong answers in the RE2 held-out runs had 0.95 to 1.0).
UNVERIFIABLE_CONFIDENCE_CAP = float(os.environ.get("UNVERIFIABLE_CONFIDENCE_CAP", "0.3"))

# Same guard for the fixed pipeline (one prompt per attempt). With num_ctx 8192 keep it at or below 14000 (about
# 2.5 to 3 characters per token, and the answer needs room too). Raise it only together with the model's num_ctx.
PIPELINE_PROMPT_CHARS = int(os.environ.get("PIPELINE_PROMPT_CHARS", "14000"))

# auto | function_calling | json_schema.  auto = json_schema for local Ollama, function_calling for hosted providers
LLM_STRUCTURED_METHOD = os.environ.get("LLM_STRUCTURED_METHOD", "auto")

# SQLite file where agent runs are stored (one thread per investigation)
AGENT_DB_PATH = os.environ.get("AGENT_DB_PATH", "data/agent_checkpoints.sqlite")