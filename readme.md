# therapist-LLM

A voice-based wellbeing support companion that runs on open, locally hosted
models. You talk to it out loud, hands-free, and it answers with a natural
voice. When it notices a theme such as low mood or anxiety, it can offer a
validated screening questionnaire, conduct it by voice, and explain the score.

**Status:** early development. Nothing is runnable yet.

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

## Roadmap

1. Setup and model benchmark on a 6 GB GPU
2. Text-only core: orchestrator, assessment engine, scoring, safety layer
3. Hands-free voice loop in the browser
4. Assessments by voice with on-screen cards
5. Safety evaluation suite
6. Path to public launch: GPU server, clinical review, legal check
