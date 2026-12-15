# therapist-LLM

A voice-based wellbeing support companion that runs on open, locally hosted
models. You talk to it out loud, hands-free, and it answers with a natural
voice. When it notices a theme such as low mood or anxiety, it can offer a
validated screening questionnaire, conduct it by voice, and explain the score.

**Status:** early development. The text-only core works and is tested: conversation
state machine, PHQ-9 and GAD-7 with scoring, and the crisis protocol. Voice and the web
client are not built yet.

## Important

This is a screening and support tool. It is not a therapist, it does not
diagnose or treat, and it is not for emergencies. If you are in crisis, call or
text 988 in the US, or find a local helpline at https://findahelpline.com.

## How it works

```
Browser (React)  ──WebRTC audio──▶  FastAPI server
                                      │
                         Pipecat voice pipeline
           Silero VAD → faster-whisper → Orchestrator → Kokoro TTS
                                           │
                                  Ollama (local LLM)
```

The design rule is that the code is in charge and the LLM only talks:

- **Conversation state** is a state machine in Python: chat, offer an
  assessment, conduct it, explain results, crisis.
- **Assessments** are data files. Items are read word for word and scores are
  computed in code, never by the model.
- **Crisis responses** are fixed, pre-written scripts triggered by a detection
  layer that runs independently of the chat model.
- **Privacy:** no third-party AI API. Audio is never saved, and transcripts
  stay in memory for the session only.

## Planned stack

| Part | Choice |
|---|---|
| Speech to text | faster-whisper |
| Turn detection | Silero VAD + smart turn |
| LLM | 4B-class open model through Ollama |
| Text to speech | Kokoro |
| Pipeline | Pipecat |
| Server | FastAPI, Python 3.12, uv |
| Client | Vite + React + TypeScript |

First instruments: PHQ-9, GAD-7, WHO-5, AUDIT-C, PCL-5.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```sh
uv sync                        # install dependencies
uv run pytest                  # run the tests (no model needed)

ollama pull gemma3:4b          # get a local model
uv run python -m server.cli    # chat in the terminal
```

In the terminal chat, type what you would say. During a questionnaire, `/tap 2`
picks answer 2 the way a tap on screen would, and `/quit` exits.

Settings are environment variables with the prefix `COMPANION_`, for example
`COMPANION_LLM_MODEL=qwen3:4b` or `COMPANION_LLM_BASE_URL=http://my-server:8000/v1`.
The full list is in [server/config.py](server/config.py).

## Code map

| Path | What it holds |
|---|---|
| [server/conversation/orchestrator.py](server/conversation/orchestrator.py) | The state machine that owns the conversation |
| [server/conversation/prompts.py](server/conversation/prompts.py) | Every prompt sent to the model |
| [server/conversation/themes.py](server/conversation/themes.py) | Theme detection and the rules for offering an assessment |
| [server/assessments/catalog/](server/assessments/catalog/) | One YAML file per instrument |
| [server/assessments/scoring.py](server/assessments/scoring.py) | Scoring in plain code |
| [server/safety/crisis.py](server/safety/crisis.py) | Crisis detection: phrase rules plus a model check |
| [server/safety/scripts.py](server/safety/scripts.py) | Every fixed line the companion says, including crisis responses |

Before any public use, the crisis wording in `scripts.py`, the phrase rules in
`crisis.py` and the result explanations in the catalog need review by a licensed
clinician, and the instrument wording needs checking against the official forms.

## Roadmap

1. Text-only core: orchestrator, assessment engine, scoring, safety layer (done)
2. Model benchmark on a 6 GB GPU
3. Hands-free voice loop in the browser
4. Assessments by voice with on-screen cards
5. Safety evaluation suite
6. Path to public launch: GPU server, clinical review, legal check
