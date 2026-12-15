"""How well speech recognition hears halting, noisy, accented speech.

    uv run python -m evals.hearing                       # the configured model
    uv run python -m evals.hearing small.en large-v3-turbo    # compare models
    uv run python -m evals.hearing --file me.wav small.en large-v3-turbo
                                                         # what each hears in a recording

The test audio is synthetic, because the app never saves anyone's voice. Sentences taken
from real sessions are spoken by several Kokoro voices, including voices trained on other
languages, with background noise added. Each sentence is then heard three ways:

  whole      the sentence in one piece
  pieces     cut into pieces of two to five words, each heard on its own. This is what
             the app gets from someone who pauses while they think.
  joined     the same pieces, each heard together with the audio before it, the way
             the app does it (see `Listener` in `server/voice/models.py`)
  live       what the transcript on screen shows while the person is still talking:
             each piece as it was first heard, before later pieces corrected it

Short answers ("several days") are heard with and without the question they answer, and
clips of noise alone count how often the model invents words.

Synthetic voices are cleaner than people. Use the numbers to compare models and settings
with each other, not as the error rate a person will see.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from pipecat.services.kokoro.tts import KOKORO_CACHE_DIR

from server.config import Settings
from server.voice.cuda import preload_cuda_libraries
from server.voice.models import Listener, _kokoro

RATE = 16000
VOICES = [
    "am_michael",
    "bm_george",
    "af_bella",
    "hm_omega",
    "hf_alpha",
    "im_nicola",
    "pm_alex",
    "zm_yunxi",
]
SENTENCES = [
    "I've been struggling in a one-way relationship and I cannot process or do anything "
    "in my entire life, because my entire life was based on this relationship.",
    "I tried to carry this relationship alone, and I felt it was a one-way relationship. "
    "I could not feel complete without this girl.",
    "She was everything to me, but right now I'm nothing to her.",
    "She ended everything. She doesn't really care about me or about my feelings.",
    "No, don't worry, it's not on my mind.",
    "Can we do some assessments or tasks here, so that I can feel better? "
    "Because I want to see a real therapist.",
    "The most difficult thing was staying alive without her by my side. I want her to be "
    "here with me, but she refused, and she left me at the time I needed her most.",
    "I've been feeling really anxious lately and I can't sleep at night.",
    "Honestly I just feel empty, and I don't enjoy anything anymore.",
    "I drink almost every night just to switch my head off.",
]
# (what the companion just said, the answer)
PHQ = (
    "Little interest or pleasure in doing things. You can answer: not at all, several "
    "days, more than half the days, or nearly every day."
)
WHO = (
    "I have felt calm and relaxed. You can answer: all of the time, most of the time, more "
    "than half of the time, less than half of the time, some of the time, or at no time."
)
PCL = (
    "Repeated, disturbing, and unwanted memories of the stressful experience? You can "
    "answer: not at all, a little bit, moderately, quite a bit, or extremely."
)
OFFER = "It's nine short questions and takes about two minutes. Would you like to try it?"
ANSWERS = [
    (PHQ, "Several days."),
    (PHQ, "Nearly every day."),
    (PHQ, "Not at all."),
    (PHQ, "More than half the days."),
    (PHQ, "I want to stop."),
    (PHQ, "Can you repeat that?"),
    (WHO, "Most of the time."),
    (WHO, "Some of the time."),
    (WHO, "At no time."),
    (PCL, "A little bit."),
    (PCL, "Quite a bit."),
    (PCL, "Extremely."),
    (OFFER, "Sure."),
    (OFFER, "Yes."),
    (OFFER, "No."),
    (OFFER, "Sure, sure."),
    (OFFER, "No, not right now."),
]

CACHE = Path(os.environ.get("HEARING_CACHE", "/tmp/companion-hearing"))


# --- Test audio -----------------------------------------------------------------------


def words_of(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower().replace("-", " ")).replace("'", "").split()


def pieces_of(text: str, rng: random.Random) -> list[str]:
    """Cut a sentence into runs of two to five words, as pauses would."""
    tokens = text.split()
    pieces = []
    while tokens:
        size = rng.randint(2, 5)
        if len(tokens) - size == 1:
            size += 1
        pieces.append(" ".join(tokens[:size]))
        tokens = tokens[size:]
    return pieces


def noisy(speech: np.ndarray, rng: np.random.Generator, snr_db: float = 15.0) -> np.ndarray:
    """Room noise under the speech, a short lead-in, and the half second of silence the
    app adds after every piece."""
    lead = np.zeros(int(0.2 * RATE), dtype=np.float32)
    tail = np.zeros(int(0.5 * RATE), dtype=np.float32)
    audio = np.concatenate([lead, speech, tail])
    noise = rng.standard_normal(len(audio)).astype(np.float32)
    noise = np.convolve(noise, np.ones(8) / 8, mode="same")  # duller than white noise
    level = np.sqrt(np.mean(speech**2)) / (10 ** (snr_db / 20)) / (np.sqrt(np.mean(noise**2)))
    return np.clip(audio + noise * level, -1, 1).astype(np.float32)


@dataclass
class Clip:
    text: str
    audio: np.ndarray
    said_before: str = ""  # the companion's last line, for answers


@dataclass
class Sentence:
    whole: Clip
    pieces: list[Clip] = field(default_factory=list)


def build_audio() -> tuple[list[Sentence], list[Clip], list[np.ndarray]]:
    """Synthesise everything once and keep it, so every model hears the same audio."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "clips-v1.npz"
    rng = random.Random(7)
    noise_rng = np.random.default_rng(7)
    plan: list[tuple[str, str]] = []  # (text, voice)
    sentences_plan = []
    for index, text in enumerate(SENTENCES):
        for voice in VOICES[index % 2 :: 2]:  # half the voices for each sentence
            pieces = pieces_of(text, rng)
            sentences_plan.append((text, voice, pieces))
            plan.append((text, voice))
            plan.extend((piece, voice) for piece in pieces)
    answers_plan = [
        (question, answer, voice)
        for index, (question, answer) in enumerate(ANSWERS)
        for voice in VOICES[index % 2 :: 2]
    ]
    plan.extend((answer, voice) for _, answer, voice in answers_plan)

    if path.exists():
        stored = np.load(path)
        audio = {key: stored[key] for key in stored.files}
    else:
        kokoro = _kokoro(
            str(KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"),
            str(KOKORO_CACHE_DIR / "voices-v1.0.bin"),
            "auto",
        )
        audio = {}
        for text, voice in dict.fromkeys(plan):
            samples, rate = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
            target = np.linspace(0, len(samples) - 1, int(len(samples) * RATE / rate))
            speech = np.interp(target, np.arange(len(samples)), samples).astype(np.float32)
            audio[f"{voice}|{text}"] = noisy(speech, noise_rng)
        np.savez_compressed(path, **audio)

    sentences = [
        Sentence(
            whole=Clip(text, audio[f"{voice}|{text}"]),
            pieces=[Clip(piece, audio[f"{voice}|{piece}"]) for piece in pieces],
        )
        for text, voice, pieces in sentences_plan
    ]
    answers = [
        Clip(answer, audio[f"{voice}|{answer}"], said_before=question)
        for question, answer, voice in answers_plan
    ]
    silence_rng = np.random.default_rng(11)
    silences = []
    for index in range(24):
        seconds = 0.6 + (index % 6) * 0.4
        hiss = silence_rng.standard_normal(int(seconds * RATE)).astype(np.float32)
        hiss = np.convolve(hiss, np.ones(8) / 8, mode="same") * (0.004 + 0.004 * (index % 4))
        if index % 3 == 0:  # a knock or a click somewhere in it
            at = len(hiss) // 2
            hiss[at : at + 400] += np.hanning(400).astype(np.float32) * 0.3
        silences.append(hiss.astype(np.float32))
    return sentences, answers, silences


# --- Scoring --------------------------------------------------------------------------


def errors(reference: list[str], heard: list[str]) -> int:
    """Word-level edit distance."""
    row = list(range(len(heard) + 1))
    for i, ref in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, got in enumerate(heard, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ref != got))
    return row[-1]


def gpu_memory_mb() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return 0
    for line in out.splitlines():
        pid, used = (part.strip() for part in line.split(","))
        if int(pid) == os.getpid():
            return int(used)
    return 0


def measure(name: str, compute_type: str, data) -> dict:
    sentences, answers, silences = data
    before = gpu_memory_mb()
    model = WhisperModel(name, device="cuda", compute_type=compute_type)

    def alone(audio: np.ndarray, context: str = "") -> str:
        listener = Listener(model)
        listener.context = context
        return listener.hear(audio)

    alone(silences[0])  # warm up
    result: dict = {"model": name, "compute": compute_type}

    total = sum(len(words_of(s.whole.text)) for s in sentences)
    wrong = {"whole": 0, "pieces": 0, "live": 0, "joined": 0}
    times: list[float] = []
    for sentence in sentences:
        reference = words_of(sentence.whole.text)
        wrong["whole"] += errors(reference, words_of(alone(sentence.whole.audio)))
        separately, together = [], []
        listener = Listener(model)
        for piece in sentence.pieces:
            separately.append(alone(piece.audio))
            started = time.perf_counter()
            together.append(listener.hear(piece.audio))
            times.append(time.perf_counter() - started)
        wrong["pieces"] += errors(reference, words_of(" ".join(separately)))
        wrong["live"] += errors(reference, words_of(" ".join(together)))
        wrong["joined"] += errors(reference, words_of(listener.turn_text()))
    for key, count in wrong.items():
        result[key] = 100 * count / total

    for key in ("answers", "answers_context"):
        misses = 0
        for clip in answers:
            heard = alone(clip.audio, clip.said_before if key == "answers_context" else "")
            misses += words_of(heard) != words_of(clip.text)
        result[key] = misses
    result["answers_total"] = len(answers)

    result["invented"] = sum(bool(alone(clip).strip()) for clip in silences)
    invented = 0
    for clip in silences:
        listener = Listener(model)
        listener.context = PHQ
        listener.hear(sentences[0].pieces[0].audio)
        invented += bool(listener.hear(clip).strip())
    result["invented_context"] = invented
    result["silences"] = len(silences)
    result["seconds"] = float(np.median(times))
    result["memory"] = gpu_memory_mb() - before
    return result


def hear_file(path: str, names: list[str], compute_type: str) -> int:
    """What each model makes of a recording of your own voice (16-bit mono WAV)."""
    import wave

    with wave.open(path, "rb") as recording:
        if recording.getsampwidth() != 2 or recording.getnchannels() != 1:
            print("The recording has to be 16-bit mono WAV.", file=sys.stderr)
            return 2
        rate = recording.getframerate()
        samples = np.frombuffer(recording.readframes(recording.getnframes()), dtype=np.int16)
    audio = samples.astype(np.float32) / 32768.0
    target = np.linspace(0, len(audio) - 1, int(len(audio) * RATE / rate))
    audio = np.interp(target, np.arange(len(audio)), audio).astype(np.float32)
    for spec in names:
        name, _, compute = spec.partition(":")
        model = WhisperModel(name, device="cuda", compute_type=compute or compute_type)
        print(f"\n{name}\n  {Listener(model).hear(audio)}")
    return 0


def main() -> int:
    if not preload_cuda_libraries():
        print("No GPU libraries found; this comparison needs the GPU.", file=sys.stderr)
        return 2
    settings = Settings.from_env()
    names = sys.argv[1:] or [settings.stt_model]
    if names[0] == "--file":
        if len(names) < 2:
            print("Give the path of a WAV file after --file.", file=sys.stderr)
            return 2
        return hear_file(names[1], names[2:] or [settings.stt_model], settings.stt_compute_type)
    data = build_audio()
    sentences, answers, silences = data
    pieces = sum(len(s.pieces) for s in sentences)
    print(
        f"{len(sentences)} spoken sentences in {pieces} pieces, {len(answers)} short answers, "
        f"{len(silences)} clips of noise alone\n"
    )
    print(
        f"{'model':<28}{'whole':>7}{'pieces':>8}{'live':>6}{'joined':>8}   {'answers wrong':<17}"
        f"{'invented':<13}{'time':>6}{'GPU':>8}"
    )
    print(f"{'':<28}{'words wrong, %':^29}   {'alone / context':<17}{'alone / ctx':<13}")
    for spec in names:
        name, _, compute = spec.partition(":")
        r = measure(name, compute or settings.stt_compute_type, data)
        label = f"{r['model']} ({r['compute']})"
        print(
            f"{label:<28}{r['whole']:>6.1f} {r['pieces']:>7.1f} {r['live']:>5.1f} "
            f"{r['joined']:>7.1f}   "
            f"{r['answers']:>2} / {r['answers_context']:<2} of {r['answers_total']:<6}"
            f"{r['invented']:>2} / {r['invented_context']:<2} of {r['silences']:<2}"
            f"{r['seconds']:>6.2f}s{r['memory']:>6} MB",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
