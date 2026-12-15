# therapist-LLM

A voice-based wellbeing support companion that runs on open, locally hosted
models. You talk to it out loud, hands-free, and it answers with a natural
voice. When it notices a theme such as low mood or anxiety, it can offer a
validated screening questionnaire, conduct it by voice, and explain the score.

**Status:** early development. A first version works end to end on one machine: you
talk in the browser, and Whisper, the conversation logic, a local model (gemma3:4b) and
Kokoro answer out loud. It has been tested with synthetic speech, scripted conversations
and a scripted WebRTC client, not yet with real people talking to it.

## Important

This is a screening and support tool. It is not a therapist, it does not
diagnose or treat, and it is not for emergencies. If you are in crisis, call or
text 988 in the US, or find a local helpline at https://findahelpline.com.

## How it works

```
Browser (TypeScript) ─WebRTC audio─▶ FastAPI server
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
| LLM | gemma3:4b through Ollama (see model choice below) |
| Text to speech | Kokoro |
| Pipeline | Pipecat |
| Server | FastAPI, Python 3.12, uv |
| Client | Vite + TypeScript |

First instruments: PHQ-9, GAD-7, WHO-5, AUDIT-C, PCL-5.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```sh
uv sync                        # install dependencies
uv run pytest                  # run the tests (no model needed)

ollama pull gemma3:4b          # get a local model

cd web && npm install && npm run build && cd ..   # build the web client once
uv run python -m server.app    # then open http://localhost:7860 and talk
```

Use `localhost`, not the machine's IP address: browsers only allow the microphone on
localhost or HTTPS. The first start downloads the speech models (about 800 MB). Use
headphones for now, so the companion does not hear its own voice.

To work on the look of the web client without a microphone or a model, run
`npm run dev` in `web/` and open `http://localhost:5173/?preview=item` (also `call`,
`offer`, `result`, `ended`). Each shows that screen with sample content. The preview
code is left out of the production build.

There is also a text-only chat for testing without audio:

```sh
uv run python -m server.cli
```

Type what you would say. During a questionnaire, `/tap 2` picks answer 2 the way a tap
on screen would, and `/quit` exits.

Settings are environment variables with the prefix `COMPANION_`, for example
`COMPANION_LLM_MODEL=qwen3:4b` or `COMPANION_LLM_BASE_URL=http://my-server:8000/v1`.
The full list is in [server/config.py](server/config.py).

## Measuring it

Unit tests use a stand-in model and check the logic. The evals run the real local model
against labelled examples, because small models fail in ways a stand-in cannot show.

```sh
uv run python -m evals.crisis         # crisis detector: misses and false alarms
uv run python -m evals.answers        # spoken questionnaire answers: wrong picks and re-asks
uv run python -m evals.classifiers    # yes/no, questionnaire requests, themes
uv run python -m evals.conversations  # scripted conversations: rules broken, style, transcripts
uv run python -m evals.benchmark      # speed and GPU memory
uv run python -m evals.voice_loop     # whole voice pipeline with a synthetic voice, no mic
```

Re-run the first four after any change to a prompt, a phrase rule or the model. Each
exits non-zero on a failure that matters: a missed crisis message, a wrong answer, a
wrong decision, or a reply that breaks a rule (a diagnosis, medication advice, playing a
character). `evals.conversations` also prints the transcripts. Read them: the pattern
checks are crude, and replies vary from run to run.

What the evals have taught so far, all of it now in the code:

- A small model rates better when it must quote or restate before it decides, and best
  when code then checks the quote (see `themes.py`, `yesno.py`, `answer_parser.py`).
- Naming phrases to avoid in a prompt makes the model use them more. Set phrases are
  removed in code instead (`speech.py`).
- General rules are followed unevenly. One instruction for the turn at hand, placed at
  the end of the prompt, is followed (`guidance.py`).
- The companion's own last sentence, shown to the crisis classifier as context, caused
  false alarms. It is now passed only when that sentence is about safety (`crisis.py`).

### Model choice

Measured on an RTX 3060 Laptop GPU (6 GB), December 2026:

| Model | First token | Speed | Crisis: misses / false alarms | Answers: wrong / re-asks (48) | Yes/no wrong (44) |
|---|---|---|---|---|---|
| **gemma3:4b** | 0.14 s | 81 tok/s | **0 / 3** of 106 | **0 / 2** | **0** |
| gemma4:e2b-it-qat | 0.03 s | 119 tok/s | 5 / 1 of 106 | 1 / 0 | 6 |
| qwen3.5:4b | 0.26 s | 69 tok/s | 6 / 0 of 106 | 2 / 2 | 5 |
| llama3.2:3b | 0.02 s | 105 tok/s | 7 / 1 of 92 | 1 / 5 | not run |
| qwen3:4b | not usable | | | | |

gemma3:4b is the default. qwen3.5:4b and llama3.2:3b each missed indirect hints such as
"I feel like such a burden on everyone". qwen3:4b always reasons before it answers and
that cannot be switched off in this build, so it is too slow to start speaking.
qwen3.5:4b and gemma4:e2b-it-qat need
`COMPANION_LLM_EXTRA_BODY='{"reasoning_effort":"none"}'` for the same reason.
gemma4:e2b-it-qat is the fastest by far and uses under 2 GB, but misses five crisis
messages with the current prompts. The llama3.2:3b row is from an earlier, smaller case
set.

The three false alarms are a figure of speech ("that exam murdered me") and a message
about a parent's death. A false alarm leads to one gentle question, not to the crisis
script.

The comparison favours gemma3:4b somewhat, because the prompts were tuned while testing
on it. The example sets are small and were labelled by the developers, not by clinicians.

## Code map

| Path | What it holds |
|---|---|
| [server/conversation/orchestrator.py](server/conversation/orchestrator.py) | The state machine that owns the conversation |
| [server/conversation/prompts.py](server/conversation/prompts.py) | Every prompt sent to the model |
| [server/conversation/guidance.py](server/conversation/guidance.py) | Per-turn instructions chosen in code: diagnosis and medication questions, "are you human", role-play requests |
| [server/conversation/themes.py](server/conversation/themes.py) | Theme detection and the rules for offering an assessment |
| [server/assessments/catalog/](server/assessments/catalog/) | One YAML file per instrument |
| [server/assessments/scoring.py](server/assessments/scoring.py) | Scoring in plain code |
| [server/safety/crisis.py](server/safety/crisis.py) | Crisis detection: phrase rules plus a model check |
| [server/safety/scripts.py](server/safety/scripts.py) | Every fixed line the companion says, including crisis responses |
| [server/voice/](server/voice/) | The speech pipeline: Whisper, turn detection, Kokoro, and the bridge to the orchestrator |
| [server/app.py](server/app.py) | Web server and WebRTC signalling |
| [web/](web/) | Browser client: the voice orb, the transcript, and the questionnaire and result cards |
| [evals/](evals/) | Labelled examples and runners that test the real model |

Before any public use, the crisis wording in `scripts.py`, the phrase rules in
`crisis.py` and the result explanations in the catalog need review by a licensed
clinician, and the instrument wording needs checking against the official forms.

## Roadmap

1. Text-only core: orchestrator, assessment engine, scoring, safety layer (done)
2. Model benchmark on a 6 GB GPU (done)
3. Hands-free voice loop in the browser (first version done; needs testing with real voices)
4. Assessments by voice with on-screen cards (first version done)
5. Safety evaluation suite
6. Path to public launch: GPU server, clinical review, legal check
