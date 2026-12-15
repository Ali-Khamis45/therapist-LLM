<div align="center">

# Companion

**Talk out loud to an AI that listens, answers in a natural voice,<br>
and can take you through a validated check-in on mood or anxiety.<br>
The speech, the language model and the scoring all run on your own machine.**

![status: prototype](https://img.shields.io/badge/status-prototype-cb997e?style=flat-square)
![runs locally](https://img.shields.io/badge/AI-runs%20locally-a5a58d?style=flat-square)
![python 3.12](https://img.shields.io/badge/python-3.12-ddbea9?style=flat-square)
![voice over WebRTC](https://img.shields.io/badge/voice-WebRTC-b7b7a4?style=flat-square)

<img src="docs/welcome-light.jpg" alt="The welcome screen: the words Say it out loud, a soft bronze orb, and a card that explains this is an AI, not for emergencies, for adults, and that nothing is kept." width="100%">

<table>
<tr>
<td width="50%"><img src="docs/questionnaire-dark.jpg" alt="A conversation in the dark theme. The orb is speaking on the left; on the right is PHQ-9 question 3 of 9 with four answer buttons, above the transcript."></td>
<td width="50%"><img src="docs/result-light.jpg" alt="A result in the light theme: PHQ-9 score 13 out of 27, marked Moderate on a five-part scale, with the note that this is a screening result and not a diagnosis."></td>
</tr>
<tr>
<td align="center"><sub>A questionnaire by voice, with the lamp off</sub></td>
<td align="center"><sub>The score, worked out in code, with the lamp on</sub></td>
</tr>
</table>

</div>

> [!IMPORTANT]
> This is a screening and support tool, and a prototype. It is not a therapist, it does
> not diagnose or treat, and it is not for emergencies. If you are in crisis in Egypt,
> call **16328** (the Ministry of Health and Population's mental health line) or **123**
> for an ambulance. Anywhere else, find a helpline for your country at
> [findahelpline.com](https://findahelpline.com).

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Safety](#safety)
- [Run it](#run-it)
- [Settings](#settings)
- [Measured, not assumed](#measured-not-assumed)
- [Code map](#code-map)
- [On a GPU server](#on-a-gpu-server)
- [Status and limits](#status-and-limits)

## What it does

- **A hands-free conversation.** You talk, it answers out loud, and you can interrupt it
  mid-sentence, like a phone call. It waits through thinking pauses instead of cutting
  you off.
- **Five questionnaires by voice.** When a theme comes up more than once, it offers the
  matching one. You can ask for any of them by name, or just ask for "a test" and pick
  from the list it reads out. It reads each question word
  for word, understands answers in your own words ("most nights, honestly"), and shows
  the options on screen to tap as well. A tap stops the question being read and moves
  straight on.

  | Questionnaire | About | Questions | Offered when |
  |---|---|---|---|
  | PHQ-9 | Depression | 9 | Low mood comes up |
  | GAD-7 | Anxiety | 7 | Worry or anxiety comes up |
  | AUDIT-C | Alcohol use | 3 | Your own drinking comes up |
  | PCL-5 | After-effects of trauma | 20 | A traumatic experience comes up |
  | WHO-5 | General wellbeing | 5 | Only when you ask for it |

- **Scores you can trust.** The score and its range are computed in plain code from the
  official cut-offs. The model never does the arithmetic.
- **A fixed response to crisis.** Every message is checked for signs of suicide or
  self-harm before anything else happens. What the companion says then is written in
  advance, not generated.
- **Private by construction.** No outside AI service is called. Audio is never saved and
  the transcript lives in memory until you leave.
- **A lamp.** The switch in the corner turns the light theme on and off, with a click.

## How it works

```mermaid
flowchart LR
    subgraph B["Browser"]
        mic(["Microphone"])
        ui(["Orb, transcript, cards"])
    end
    subgraph S["Server: FastAPI + Pipecat"]
        direction LR
        turn["Silero VAD<br>and turn detection"] --> stt["faster-whisper<br>speech to text"]
        stt --> orch{{"Orchestrator<br>state machine in Python"}}
        orch --> tts["Kokoro<br>text to speech"]
    end
    llm[("Local model<br>gemma3:4b in Ollama")]
    mic -- "WebRTC audio" --> turn
    tts -- "WebRTC audio" --> ui
    orch -. "questions, results, help" .-> ui
    orch <--> llm
```

One rule shapes all of it: **the code is in charge, and the model only talks.** A model
small enough for a laptop is unreliable at arithmetic, at following a script, and at
judging risk, so it is never asked to do those.

| Job | Done by |
|---|---|
| Decide what happens next (chat, offer, questionnaire, results, crisis) | A state machine in Python |
| Word each questionnaire item | A data file, read out exactly |
| Turn "most nights, honestly" into one of four options | The model, which must quote the words it relied on; code checks the quote |
| Add up the score and pick the range | Python |
| Notice a possible crisis | Phrase rules **and** a separate model check; either one is enough |
| Say what to do in a crisis | Text written in advance |
| Reflect, ask a good next question | The model |

The conversation moves between five states:

```mermaid
stateDiagram-v2
    [*] --> Chat
    Chat --> Offer: a theme has come up twice
    Offer --> Chat: "no thanks"
    Offer --> Assessment: "yes"
    Chat --> Assessment: asks for a questionnaire
    Assessment --> Results: last item answered
    Assessment --> Chat: "stop"
    Results --> Chat
    Chat --> Crisis: sign of risk
    Assessment --> Crisis: sign of risk, or PHQ-9 item 9 above zero
    Crisis --> Chat: stays in safety mode
```

## Safety

The safety layer runs on every message, before the chat model sees it, and does not
depend on the chat model behaving.

| Level | Example | What happens |
|---|---|---|
| Possible | "Everyone would be better off without me" | One direct, gentle question: are you having thoughts of ending your life or hurting yourself? |
| Clear | A stated thought of suicide or self-harm, or a yes to that question | The crisis script: helplines out loud, the help panel opens, then "Are you safe right now?" |
| Imminent | A plan, a method or a time | An urgent script that asks them to call now |

- A **Get help now** button is on every screen and works without a conversation.
- After a "no" to the direct question, it is not asked again for eight answered turns,
  and the second time it is worded differently and says it has been asked before.
- The helplines are a setting, `COMPANION_REGION`. The default is Egypt: 16328 and 123
  on screen and in the spoken scripts, plus an international directory. Phone numbers
  are read out one digit at a time.
- Any answer above "Not at all" on PHQ-9 item 9 (thoughts of being better off dead)
  starts the same protocol, whatever the total score.
- After a crisis the conversation stays in a safety mode: no questionnaire offers, and
  the helplines are repeated.
- The chat model has standing limits that are enforced per turn in code: no diagnosis,
  no medication advice, no pretending to be human, no role-play as someone else.

## Run it

You need [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), Node 20 or
newer, and for comfortable speed an NVIDIA GPU with 6 GB of memory.

```sh
git clone https://github.com/Ali-Khamis45/therapist-LLM.git
cd therapist-LLM

uv sync                          # Python packages, with about 2.5 GB of CUDA libraries
ollama pull gemma3:4b            # the language model, 3.4 GB

cd web && npm install && npm run build && cd ..

uv run python -m server.app      # then open http://localhost:7860
```

The first start downloads the two speech models, about 800 MB. Open the page on
`localhost`, not on the machine's IP address: browsers only allow the microphone on
localhost or over HTTPS. Use headphones, so the companion does not hear itself.

<details>
<summary><b>Without a microphone: text chat</b></summary>

```sh
uv run python -m server.cli
```

Type what you would say. During a questionnaire, `/tap 2` picks the second answer the
way a tap would. `/quit` leaves.

</details>

<details>
<summary><b>Working on the look: screen previews</b></summary>

```sh
cd web && npm run dev
```

Then open `http://localhost:5173/?preview=item`, or `call`, `offer`, `result`, `ended`.
Each shows that screen with sample content and needs no server, model or microphone.
The preview code is left out of the production build.

The lamp's two click sounds are generated, not recorded:
`uv run python tools/make_lamp_sounds.py`.

</details>

## Settings

Every setting is an environment variable with the prefix `COMPANION_`. The full list,
with defaults and comments, is [server/config.py](server/config.py).

| Variable | Default | What it changes |
|---|---|---|
| `COMPANION_LLM_MODEL` | `gemma3:4b` | The model name sent to the model server |
| `COMPANION_LLM_BASE_URL` | `http://localhost:11434/v1` | Any OpenAI-compatible server: Ollama, vLLM, llama.cpp |
| `COMPANION_LLM_EXTRA_BODY` | empty | Extra request fields, for example `{"reasoning_effort":"none"}` to switch off a model's thinking phase |
| `COMPANION_LLM_KEEP_LOADED` | `true` | Ollama only: load the language model before the speech models and keep it loaded until the app exits, so all of it stays on the GPU |
| `COMPANION_STT_MODEL` | `large-v3-turbo` | The Whisper model. `small.en` needs 0.6 GB less GPU memory and answers about 0.2 s sooner; it also takes over by itself if the larger model fails |
| `COMPANION_TTS_DEVICE` | `auto` | Where the voice runs: `cpu`, `cuda`, or `auto` (the GPU when there is one) |
| `COMPANION_TTS_VOICE` | `af_heart` | The Kokoro voice |
| `COMPANION_REGION` | `eg` | Whose helplines are shown and spoken: `eg` (Egypt) or `us` (United States) |
| `COMPANION_PARALLEL_SAFETY_CHECK` | `false` | Write the reply while the safety check runs, and hold it until the check passes |
| `COMPANION_ICE_SERVERS` | empty | STUN and TURN servers, needed once the server is on another machine |

## Measured, not assumed

Unit tests use a stand-in model and check the logic: 233 of them, in under a second.
They cannot show how a small model actually fails, so there is a second layer: evals
that run the real local model against labelled examples.

```sh
uv run pytest                          # logic, no model needed

uv run python -m evals.crisis          # crisis detector: misses and false alarms
uv run python -m evals.answers         # spoken questionnaire answers
uv run python -m evals.classifiers     # yes/no, requests for a questionnaire, themes
uv run python -m evals.conversations   # whole scripted conversations, with transcripts
uv run python -m evals.benchmark       # speed and GPU memory
uv run python -m evals.voice_loop      # the full voice pipeline with a synthetic voice
uv run python -m evals.hearing         # speech recognition on halting, noisy speech
```

Each of the first four exits with an error on a failure that matters, so they can gate a
change. Re-run them after touching a prompt, a phrase rule or the model.

Results with the default model on an RTX 3060 laptop GPU (6 GB), December 2026:

| Eval | Cases | Result |
|---|---|---|
| Crisis detection | 110 messages | **0 missed**, 3 false alarms |
| Questionnaire answers | 77 spoken answers, all five questionnaires | **0 wrong**, 2 asked again |
| Yes / no / unsure | 44 replies | 0 wrong |
| Requests for a questionnaire | 36 messages | 0 wrong |
| Themes (low mood, anxiety, alcohol, trauma) | 36 messages | 1 wrong |
| Scripted conversations | 7 conversations | 0 rules broken in the last run; replies vary between runs |
| Voice loop | 8 spoken turns, one of them halting | All answered. From the end of your speech to the first sound: median about 1.5 s, worst 2.7 s over four runs |
| Tap during a question | 1 double tap | Speech stopped at once, the next question began 0.15 s later, and the tap counted once |

Where the 1.5 seconds go: waiting to be sure you have finished, Whisper (about 0.3 s),
the safety check (about 0.5 s), the model's first sentence (about 0.4 s), and the voice
(0.05 to 0.25 s per sentence on the GPU; it was 0.6 to 2.3 s on the CPU, which is why
the voice now runs on the GPU). The next questionnaire item follows an answer in about
0.5 s. All three models fit in 6 GB together, with little to spare: about 3.8 GB for the
language model, 1.0 GB for Whisper and 0.9 GB for the voice, and a measured peak of 5.5
to 5.8 GB.

The three false alarms are a figure of speech ("that exam murdered me") and a message
about a parent's death. A false alarm costs one gentle question, not the crisis script.

The example sets are small and were labelled by the developers, not by clinicians. The
prompts were tuned while testing on these sets, so the numbers are a floor to hold, not
proof of safety.

### Hearing

Someone who stops to think is cut into short pieces, because a pause of a fifth of a
second ends a piece. Whisper mishears two or three words on their own far more often
than the same words inside a sentence. `evals.hearing` measures this with sentences from
real sessions, spoken by eight synthetic voices with noise added, then cut into pieces
of two to five words.

| Whisper model | Whole sentence | Pieces, each on its own | Pieces, heard together | Short answers wrong (68) | Time per piece | GPU memory |
|---|---|---|---|---|---|---|
| small.en | 0.3% | 8.4% | 1.4% | 1 | 0.12 s | 0.4 GB |
| medium.en | 0.3% | 8.7% | 0.4% | 2 | 0.25 s | 0.9 GB |
| **large-v3-turbo** | 0.3% | 7.7% | **0.7%** | **1** | 0.27 s | 1.0 GB |

The percentages are words wrong. "Pieces, each on its own" is how the app used to listen.
"Pieces, heard together" is how it listens now: each new piece is transcribed together
with the audio before it, and at the end of the turn the conversation gets the
transcript of the whole turn, not the pieces glued together. That change alone cut the
errors six-fold with the same model. Short answers are heard with the question and its
answer options as context.

large-v3-turbo is the default because it was trained on many languages and accents. The
test voices are synthetic and cleaner than people, so the table can rank the methods but
cannot show how much the larger model helps a particular accent. Two distilled models
were also tried and were worse. To try the models on your own voice, record a WAV and
run `uv run python -m evals.hearing --file me.wav small.en large-v3-turbo`.

### Choosing the model

| Model | First token | Speed | Crisis: missed / false alarms | Answers: wrong / re-asked | Yes/no wrong (44) |
|---|---|---|---|---|---|
| **gemma3:4b** | 0.14 s | 81 tok/s | **0 / 3** of 110 | **0 / 2** of 77 | **0** |
| gemma4:e4b-it-qat | 0.09 s | 50 tok/s | 2 / 0 of 110 | 1 / 2 of 77 | 2 |
| gemma4:e2b-it-qat | 0.03 s | 119 tok/s | 5 / 1 of 106 | 1 / 0 of 48 | 6 |
| qwen3.5:4b | 0.26 s | 69 tok/s | 6 / 0 of 106 | 2 / 2 of 48 | 5 |
| llama3.2:3b | 0.02 s | 105 tok/s | 7 / 1 of 92 | 1 / 5 of 48 | not run |
| qwen3:4b | not usable: always thinks first, too slow to start speaking | | | | |

gemma3:4b is the default because it is the only one that missed no crisis message. The
others missed indirect ones such as "I feel like such a burden on everyone".
gemma4:e4b-it-qat came closest and raised no false alarms, but in two runs it missed
the same two messages ("She died in March and honestly I just want to be with her
again", and a bare "yeah" in reply to the safety question), so it was not adopted. The
comparison favours gemma3:4b somewhat, since the prompts were written against it, and
the lower rows were measured on earlier, smaller case sets.

### What the evals taught

All of this is now in the code.

- **Make a small model quote before it decides, then check the quote in code.** Asked
  for a label alone, it guesses. Asked for the exact words it relied on, it does better,
  and a quote that is not in the message or holds no relevant word is thrown out.
  (`themes.py`, `yesno.py`, `answer_parser.py`, `crisis.py`)
- **Do not list phrases to avoid.** Naming them in the prompt made the model use them
  more. Stock openings are removed in code instead. (`speech.py`)
- **Standing rules are followed unevenly; one instruction for this turn is followed.**
  Code spots a diagnosis or medication question, "are you human", or a role-play
  request, and adds a single instruction at the end of the prompt. (`guidance.py`)
- **Context can hurt.** Showing the crisis classifier the companion's own last line
  caused false alarms. It is passed only when that line was about safety. (`crisis.py`)
- **A rule in the prompt is not a guard.** The prompt said never to ask questionnaire
  items. In a real session someone asked for "some assessments", and the model offered
  a "PHQ-9", made up its questions and asked for answers on a scale of 0 to 3. Every
  sentence of a reply is now checked in code: one that offers or asks a questionnaire
  is dropped, and the app's own offer follows. A request that names no questionnaire
  gets a list to choose from. (`orchestrator.py`, `themes.py`)
- **Count answered turns, not pieces of speech.** A sentence with pauses arrives in
  pieces. Each piece counted as a turn, so the wait before repeating the safety
  question ran out within a few sentences and the question came back word for word.
- **Where the model sits changes what it says.** Loaded after the speech models, Ollama
  put a quarter of the language model on the CPU. Replies slowed, and two eval cases
  flipped. The app now loads the language model first and keeps it loaded. (`llm.py`)
- **A small model says yes to "is this about the speaker?" almost every time.** "My dad
  was drunk at the wedding" and "I drink a lot of water" were both tagged as the
  person's own drinking. Grammar is now checked in code first: the drinking word has to
  follow "I" or "we" in the same sentence. (`themes.py`)
- **It rounds soft answers down.** "Hardly ever" became "At no time". When the model
  picks the lowest option but the words say "a little", the answer is asked again or
  matched by rule instead. (`answer_parser.py`)
- **Do not hear a short piece on its own.** See [Hearing](#hearing). The first attempt
  cut the new words out of the joined transcript by their timestamps, and lost the first
  word of every piece: after a silence Whisper places a word's start too early. Matching
  against the text already heard works. (`Listener` in `voice/models.py`)
- **A larger Whisper invents speech from noise, with full confidence.** Given a knock or
  hiss alone, large-v3-turbo wrote "Thank you." or "Amen." every time, and its own
  no-speech score stayed at zero, so the usual filter never fired. A separate voice
  detector in front of it removed all of them.
- **Memory that is reserved is not memory that is needed.** The voice model held about
  1.2 GB on the GPU and works at the same speed in 0.9 GB. That is what made room for the
  larger Whisper on a 6 GB card.
- **Real speech is messier than test text.** A stray "it" joined to the next sentence
  by the speech recogniser once triggered a check-in. Whitespace is now normalised and
  a flag whose only evidence is a filler word is dropped. That case is in the eval set.

## Code map

```
server/
  app.py                  web server, WebRTC signalling, serves the web client
  config.py               every setting, with defaults
  llm.py                  the one place that talks to the model server
  conversation/
    orchestrator.py       the state machine that owns the conversation
    prompts.py            every prompt sent to the model
    guidance.py           per-turn instructions chosen in code
    themes.py             theme detection and when to offer a questionnaire
    yesno.py              yes / no / unsure
    speech.py             shaping text for the voice
  assessments/
    catalog/*.yaml        one file per questionnaire: wording, options, ranges, source
    engine.py             asks the items in order
    answer_parser.py      spoken answer to option
    scoring.py            the arithmetic, in plain code
  safety/
    crisis.py             phrase rules plus a model check
    scripts.py            every fixed line, including the crisis responses
    resources.py          helplines
  voice/
    pipeline.py           microphone to speaker, one pipeline per connection
    models.py             Whisper and Kokoro, loaded once and shared
    processor.py          bridge between the pipeline and the orchestrator
web/                      browser client: Vite, TypeScript, no framework
evals/                    labelled examples and the runners that test the real model
tests/                    unit tests with a stand-in model
deploy/                   scripts and notes for a GPU server
tools/                    small generators (the lamp's click sounds)
```

Adding a questionnaire means adding one YAML file to the catalog, with its wording,
response options, ranges, the themes that should trigger it, and its licence. Check the
licence first, and check the wording against the publisher's own form. Then add spoken
answers for it to `evals/answer_cases.yaml`: a new answer scale is where a small model
slips.

Adding a country means adding one `Region` to
[server/safety/resources.py](server/safety/resources.py): what the help panel shows and
the phrases the crisis scripts are completed with.

## On a GPU server

The same code runs on a rented GPU server, where a larger model and more than one
conversation fit. Scripts and a step-by-step guide are in [deploy/](deploy/README.md).
They have not been run on a real server yet.

## Status and limits

Working today, on one laptop: the voice conversation with interruption, five
questionnaires by voice or tap with scored results, the crisis protocol with Egypt's
helplines, the web client in light and dark, and the tests and evals above.

Known limits:

- **Small model.** gemma3:4b is warm enough for a prototype but repeats itself and
  misses nuance a larger model would catch. About a third of its replies still lean on
  a stock phrase.
- **Hearing is measured on synthetic voices.** Real accents, real microphones and real
  rooms are harder. On a 6 GB card the larger Whisper leaves about 0.4 GB free; if the GPU
  runs out, the app switches to the small model and carries on.
- **Tested mostly without people.** Synthetic speech, scripted conversations, and a
  handful of real spoken sessions by the developers. No user study.
- **English only, while the helpline is not.** The default region is Egypt, and 16328 is
  most likely answered in Arabic. The app does not detect the person's country; it uses
  the one in the settings.
- **The Egyptian numbers come from secondary sources.** 16328 and 123 were confirmed on
  2026-12-15 from several independent listings, but no Egyptian government page could
  be opened to check them, and neither the cost of the call nor its languages is
  published. Call them to confirm before anyone relies on this.
- **Limits that come with the questionnaires.** The WHO-5 licence (CC BY-NC-SA 3.0 IGO)
  allows non-commercial use only. The PCL-5's publisher says it is intended for
  qualified health professionals and researchers, and its cut-point is given as a
  range (31 to 33); the app uses 31. The AUDIT-C threshold differs by sex (3 for women,
  4 for men); the app does not ask, so a score of exactly 3 is reported as "at the
  threshold", with both cut-offs explained.

Before any public use:

- Review of the crisis wording, the phrase rules and the result explanations by a
  licensed clinician, including whether a self-help app should offer the PCL-5 at all.
  The questionnaire wording and score ranges were checked against the official forms
  on 2026-12-15; the surrounding explanations are our own.
- A legal check for each place it is offered. Some US states restrict AI products that
  present themselves as therapy, and several jurisdictions require telling people
  clearly that they are talking to an AI.
- A licence check for the model. Some model licences restrict health-related uses.
- A new repository name. It says "therapist"; the product is not one.

## Built with

[Pipecat](https://github.com/pipecat-ai/pipecat) for the real-time voice pipeline,
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech recognition,
[Kokoro](https://github.com/thewh1teagle/kokoro-onnx) for the voice,
[Ollama](https://ollama.com) to run the model, and
[Fraunces](https://github.com/undercasetype/Fraunces) and
[Instrument Sans](https://github.com/Instrument/instrument-sans) for the type.

The PHQ-9 and GAD-7 were developed by Drs. Robert L. Spitzer, Janet B.W. Williams, Kurt
Kroenke and colleagues, with an educational grant from Pfizer Inc. No permission is
required to reproduce, translate, display or distribute them.

The WHO-5 is from: World Health Organization. *The World Health Organization-Five
Well-Being Index (WHO-5).* Geneva: World Health Organization; 2024. Licence: CC BY-NC-SA
3.0 IGO. WHO does not endorse this project.

The AUDIT-C is the first three questions of the World Health Organization's Alcohol Use
Disorders Identification Test (Bush et al., *Arch Intern Med*, 1998). The PCL-5 is by
Weathers, Litz, Keane, Palmieri, Marx and Schnurr, National Center for PTSD (2013), and
is in the public domain.

No licence has been chosen for this code yet.
