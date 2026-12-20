# Atlas Community

An early-stage local AI assistant extracted from the Atlas personal project. It delegates selected questions to specialist models and combines their advice into a single German-language response.

## Features

- Local conversational inference with Qwen.
- Optional specialist consultation (DeepSeek, Qwen Coder, Mistral, Gemma and Llama).
- Deterministic evaluation of a limited subset of Python and C# expressions, without running submitted programs.
- Conversation history in memory for the current terminal session.

## Quick start (Python 3.10+)

Install and start Ollama on your machine. The assistant uses its local HTTP interface on port 11434.

```sh
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.6:27b
ollama pull qwen3:14b
python atlas.py
```

For specialist advice, optionally pull the models in team_local.py. The main assistant can continue without specialist results. Model size and hardware requirements vary; local model weights are distributed separately under their own licenses.

Type /clear to discard the current conversation and /quit to exit. Try "Python was ergibt sum([1, 2, 3])?" for a simple deterministic example.

## Project stage

This initial release is a terminal interface for the local routing and reasoning components. It does not include the personal Atlas web interface, voice stack, account integrations, or persistent memory. Model answers are fallible. There is no automatic command execution.

Contributions and reproducible bug reports are welcome. Please keep keys and private conversation data out of reports.

## Diagnostics and regression tests

Specialist routing tries the primary Qwen 27B model, then the Qwen 14B fallback if the router is unavailable or returns an invalid selection. The terminal reports which specialists are consulted. Local errors and fallback events are recorded in `atlas-models.log` (rotated, without prompt or response contents).

Run the offline regression suite before changing shared code:

```sh
python -m unittest -v test_atlas
```

The tests cover 100 reference expressions across Python, C# and Unity, rejected expressions, primary and fallback routes, and error handling. Network calls are mocked for these tests; passing them does not establish accuracy on arbitrary programming problems.
