// Browser side of the companion: connect over WebRTC, play the reply, and show what the
// server asks for. Every decision is made on the server; this page displays and reports.

import "@fontsource-variable/fraunces/full.css";
import "@fontsource-variable/instrument-sans";
import "./style.css";

import { PipecatClient } from "@pipecat-ai/client-js";
import { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";

import { LevelMeter } from "./levels";
import { Orb } from "./orb";
import { Lamp } from "./theme";
import type { ServerMessage, VoiceState } from "./types";
import { Card, HelpPanel, Transcript } from "./ui";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const views = { welcome: $("welcome"), call: $("call"), ended: $("ended") };
const statusPill = $("status");
const hint = $("hint");
const timer = $("timer");
const muteButton = $<HTMLButtonElement>("mute");
const muteLabel = $("mute-label");
const startError = $("start-error");

const transcript = new Transcript($<HTMLOListElement>("transcript"));
const card = new Card($("card"));
const help = new HelpPanel($<HTMLDialogElement>("resources"), $<HTMLUListElement>("resource-list"));
new Lamp($<HTMLButtonElement>("lamp"));

const STATUS: Record<VoiceState, { label: string; hint: string }> = {
  idle: { label: "Ready", hint: "" },
  connecting: { label: "Connecting", hint: "Getting ready…" },
  listening: { label: "Listening", hint: "Take your time. You can interrupt at any point." },
  hearing: { label: "Hearing you", hint: "Go on, I'm listening." },
  thinking: { label: "Thinking", hint: "One moment…" },
  speaking: { label: "Speaking", hint: "Start talking to interrupt." },
  muted: { label: "Muted", hint: "Your microphone is off. Nothing you say is heard." },
};

let client: PipecatClient | null = null;
let audioContext: AudioContext | null = null;
let micMeter: LevelMeter | null = null;
let botMeter: LevelMeter | null = null;
let speaker: HTMLAudioElement | null = null;
let voice: VoiceState = "connecting";
let muted = false;
let startedAt = 0;
let clock = 0;
let previewLevel: (() => number) | null = null;
const shownSegments = new Set<number>();

// The orb follows the companion while it speaks and the person the rest of the time.
const callOrb = new Orb($<HTMLCanvasElement>("orb"), () => {
  if (previewLevel) return previewLevel();
  return voice === "speaking" ? (botMeter?.read() ?? 0) : muted ? 0 : (micMeter?.read() ?? 0);
});
const welcomeOrb = new Orb($<HTMLCanvasElement>("orb-welcome"));
welcomeOrb.setState("idle");
welcomeOrb.start();

function show(view: keyof typeof views): void {
  for (const [name, node] of Object.entries(views)) node.hidden = name !== view;
  if (view === "welcome") welcomeOrb.start();
  else welcomeOrb.stop();
  if (view === "call") callOrb.start();
  else callOrb.stop();
}

function setVoice(state: VoiceState): void {
  if (muted && state !== "speaking" && state !== "connecting") state = "muted";
  voice = state;
  callOrb.setState(state);
  statusPill.dataset.state = state;
  statusPill.textContent = STATUS[state].label;
  hint.textContent = STATUS[state].hint;
}

function tick(): void {
  const seconds = Math.floor((performance.now() - startedAt) / 1000);
  const pad = (value: number) => String(value).padStart(2, "0");
  timer.textContent = `${pad(Math.floor(seconds / 60))}:${pad(seconds % 60)}`;
}

function onServerMessage(raw: unknown): void {
  // The payload arrives either bare or wrapped in { data }, depending on the client version.
  const wrapped = raw as { data?: ServerMessage };
  const message = (wrapped?.data?.type ? wrapped.data : raw) as ServerMessage;
  switch (message?.type) {
    case "offer": card.showOffer(message.name); break;
    case "item":
      // The question number goes along, so a late tap is never counted for the next one.
      card.showItem(message, (value) =>
        client?.sendClientMessage("answer", { value, number: message.number }),
      );
      break;
    case "result": card.showResult(message); break;
    case "heard": transcript.setUser(message.text); break;
    case "assessment_closed": card.hideIf("item"); break;
    case "crisis_resources": void help.open(message.resources); break;
    case "state": if (message.state !== "offer") card.hideIf("offer"); break;
    default: break;
  }
}

async function start(): Promise<void> {
  startError.hidden = true;
  shownSegments.clear();
  transcript.clear();
  card.hide();
  muted = false;
  muteButton.setAttribute("aria-pressed", "false");
  muteLabel.textContent = "Mute";
  timer.textContent = "00:00";
  show("call");
  setVoice("connecting");

  // Created inside the click handler: browsers only allow audio after a user gesture.
  audioContext ??= new AudioContext();
  void audioContext.resume();
  micMeter = new LevelMeter(audioContext);
  botMeter = new LevelMeter(audioContext);

  // Relay servers, when the server is not on this machine. None are needed on localhost.
  let iceServers: RTCIceServer[] = [];
  try {
    iceServers = ((await (await fetch("/api/config")).json()) as { iceServers?: RTCIceServer[] })
      .iceServers ?? [];
  } catch {
    /* an older server without this endpoint: connect directly */
  }

  client = new PipecatClient({
    transport: new SmallWebRTCTransport(iceServers.length ? { iceServers } : undefined),
    enableMic: true,
    enableCam: false,
    callbacks: {
      onTrackStarted: (track, participant) => {
        if (track.kind !== "audio") return;
        if (participant?.local) {
          micMeter?.attach(track);
          return;
        }
        botMeter?.attach(track);
        speaker ??= new Audio();
        speaker.srcObject = new MediaStream([track]);
        void speaker.play();
      },
      onBotReady: () => {
        startedAt = performance.now();
        clock = window.setInterval(tick, 1000);
        setVoice("listening");
      },
      onUserStartedSpeaking: () => setVoice("hearing"),
      onUserStoppedSpeaking: () => setVoice("thinking"),
      onBotStartedSpeaking: () => setVoice("speaking"),
      onBotStoppedSpeaking: () => {
        transcript.endBotLine();
        setVoice("listening");
      },
      onUserTranscript: (data) => {
        if (data.final && data.text.trim()) transcript.addUser(data.text.trim());
      },
      onBotOutput: (data) => {
        // Each sentence is reported when it is written and again as it is spoken. Only
        // the first report is shown, so the text appears once, as soon as it exists.
        if (data.output_type === "word" || !data.text?.trim()) return;
        if (data.spoken_status && data.spoken_status !== "new") return;
        if (data.segment_id != null) {
          if (shownSegments.has(data.segment_id)) return;
          shownSegments.add(data.segment_id);
        }
        transcript.addBot(data.text.trim());
      },
      onServerMessage,
      onDisconnected: () => {
        if (!views.call.hidden) void finish("ended");
      },
      onError: (message) => console.error("Connection error", message),
    },
  });

  try {
    await client.connect({ webrtcRequestParams: { endpoint: "/api/offer" } });
  } catch (error) {
    console.error(error);
    await finish("welcome");
    startError.textContent =
      "Could not start. Check that the microphone is allowed for this page and that the server is running.";
    startError.hidden = false;
  }
}

async function finish(next: "ended" | "welcome"): Promise<void> {
  const current = client;
  client = null;
  window.clearInterval(clock);
  micMeter?.detach();
  botMeter?.detach();
  if (speaker) speaker.srcObject = null;
  show(next);
  try {
    await current?.disconnect();
  } catch {
    /* already disconnected */
  }
}

function toggleMute(): void {
  muted = !muted;
  client?.enableMic(!muted);
  muteButton.setAttribute("aria-pressed", String(muted));
  muteLabel.textContent = muted ? "Unmute" : "Mute";
  setVoice(voice === "speaking" ? "speaking" : "listening");
}

$("start").addEventListener("click", () => void start());
$("again").addEventListener("click", () => void start());
$("end").addEventListener("click", () => void finish("ended"));
$("help").addEventListener("click", () => void help.open());
muteButton.addEventListener("click", toggleMute);

document.addEventListener("keydown", (event) => {
  if (views.call.hidden || event.metaKey || event.ctrlKey || event.altKey) return;
  if ($<HTMLDialogElement>("resources").open) return;
  if (card.pressKey(event.key)) event.preventDefault();
  else if (event.key.toLowerCase() === "m") toggleMute();
});

// Development only: /?preview=item shows a screen with sample content and no connection.
if (import.meta.env.DEV) {
  const screen = new URLSearchParams(location.search).get("preview");
  if (screen) {
    void import("./preview").then(({ run }) =>
      run(screen, { show, setVoice, transcript, card, setLevel: (read) => (previewLevel = read) }),
    );
  }
}
