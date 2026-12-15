// Browser side of the companion: connect over WebRTC, play the reply, show the
// transcript, and render the cards the server asks for. All decisions are made on the
// server; this page only displays them and reports taps.

import { PipecatClient } from "@pipecat-ai/client-js";
import { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";

type OrbState = "connecting" | "listening" | "hearing" | "thinking" | "speaking" | "muted";

interface Option { value: number; label: string }
interface ItemMessage {
  type: "item"; name: string; number: number; total: number;
  stem: string; text: string; options: Option[];
}
interface ResultMessage {
  type: "result"; name: string; total: number; max_total: number;
  band: string; meaning: string; next_step: string;
}
interface Resource { name: string; contact: string; detail: string; region: string }
type ServerMessage =
  | ItemMessage
  | ResultMessage
  | { type: "offer"; name: string }
  | { type: "assessment_closed" }
  | { type: "crisis_resources"; resources: Resource[] }
  | { type: "state"; state: string };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const consent = $("consent");
const call = $("call");
const ended = $("ended");
const orb = $("orb");
const statusLine = $("status");
const card = $("card");
const transcript = $<HTMLOListElement>("transcript");
const muteButton = $<HTMLButtonElement>("mute");
const startError = $("start-error");
const resourcesDialog = $<HTMLDialogElement>("resources");
const resourceList = $<HTMLUListElement>("resource-list");

let client: PipecatClient | null = null;
let muted = false;
let botLine: HTMLLIElement | null = null;
let audioElement: HTMLAudioElement | null = null;

const STATUS: Record<OrbState, string> = {
  connecting: "Connecting…",
  listening: "Listening",
  hearing: "Hearing you",
  thinking: "Thinking…",
  speaking: "Speaking",
  muted: "Microphone muted",
};

function setOrb(state: OrbState): void {
  if (muted && state !== "speaking") state = "muted";
  orb.dataset.state = state;
  statusLine.textContent = STATUS[state];
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, className = "", text = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function addLine(role: "user" | "bot", text: string): HTMLLIElement {
  const line = el("li", role, text);
  transcript.append(line);
  line.scrollIntoView({ behavior: "smooth", block: "end" });
  return line;
}

// --- Help resources: always one tap away, and opened by the server in a crisis -------

function renderResources(resources: Resource[]): void {
  resourceList.replaceChildren(
    ...resources.map((resource) => {
      const item = el("li");
      item.append(
        el("span", "contact", resource.contact),
        el("span", "", resource.name),
        el("span", "meta", ` · ${resource.region}. ${resource.detail}`),
      );
      return item;
    }),
  );
}

async function showResources(resources?: Resource[]): Promise<void> {
  if (!resources) {
    try {
      resources = (await (await fetch("/api/resources")).json()) as Resource[];
    } catch {
      resources = [{
        name: "Emergency services", contact: "Call your local emergency number",
        detail: "If you are in immediate danger.", region: "Anywhere",
      }];
    }
  }
  renderResources(resources);
  if (!resourcesDialog.open) resourcesDialog.showModal();
  resourcesDialog.scrollTop = 0; // the first number must be visible without scrolling
}

// --- Cards -------------------------------------------------------------------------

function showItem(message: ItemMessage): void {
  const options = el("div", "options");
  for (const option of message.options) {
    const button = el("button", "", option.label);
    button.type = "button";
    button.addEventListener("click", () => {
      options.querySelectorAll("button").forEach((b) => (b.disabled = true));
      button.setAttribute("aria-pressed", "true");
      client?.sendClientMessage("answer", { value: option.value });
    });
    options.append(button);
  }
  card.replaceChildren(
    el("p", "eyebrow", `${message.name} · question ${message.number} of ${message.total}`),
    el("p", "stem", message.stem),
    el("p", "question", message.text),
    options,
    el("p", "note", "Answer out loud or tap. Say “stop” to leave the questionnaire."),
  );
  card.hidden = false;
}

function showResult(message: ResultMessage): void {
  card.replaceChildren(
    el("p", "eyebrow", `${message.name} result`),
    el("p", "score", `${message.total} / ${message.max_total} · ${message.band}`),
    el("p", "", `${message.meaning} ${message.next_step}`),
    el("p", "note", "This is a screening result, not a diagnosis."),
  );
  card.hidden = false;
}

function onServerMessage(raw: unknown): void {
  // The payload arrives either bare or wrapped in { data }, depending on the client version.
  const wrapped = raw as { data?: ServerMessage };
  const message = (wrapped?.data?.type ? wrapped.data : raw) as ServerMessage;
  switch (message?.type) {
    case "item": showItem(message); break;
    case "result": showResult(message); break;
    case "assessment_closed": card.hidden = true; break;
    case "crisis_resources": void showResources(message.resources); break;
    default: break;
  }
}

// --- Connection --------------------------------------------------------------------

function show(section: HTMLElement): void {
  for (const each of [consent, call, ended]) each.hidden = each !== section;
}

async function start(): Promise<void> {
  startError.hidden = true;
  transcript.replaceChildren();
  card.hidden = true;
  muted = false;
  muteButton.setAttribute("aria-pressed", "false");
  muteButton.textContent = "Mute";
  show(call);
  setOrb("connecting");

  client = new PipecatClient({
    transport: new SmallWebRTCTransport(),
    enableMic: true,
    enableCam: false,
    callbacks: {
      onTrackStarted: (track, participant) => {
        if (participant?.local || track.kind !== "audio") return;
        audioElement ??= new Audio();
        audioElement.srcObject = new MediaStream([track]);
        void audioElement.play();
      },
      onBotReady: () => setOrb("listening"),
      onUserStartedSpeaking: () => setOrb("hearing"),
      onUserStoppedSpeaking: () => setOrb("thinking"),
      onBotStartedSpeaking: () => setOrb("speaking"),
      onBotStoppedSpeaking: () => { botLine = null; setOrb("listening"); },
      onUserTranscript: (data) => {
        if (!data.final || !data.text.trim()) return;
        botLine = null;
        addLine("user", data.text.trim());
      },
      onBotTtsText: (data) => {
        if (!data.text) return;
        if (botLine) botLine.textContent = `${botLine.textContent} ${data.text}`.trim();
        else botLine = addLine("bot", data.text.trim());
      },
      onServerMessage,
      onDisconnected: () => { if (!call.hidden) show(ended); },
      onError: (message) => console.error("Connection error", message),
    },
  });

  try {
    await client.connect({ webrtcRequestParams: { endpoint: "/api/offer" } });
  } catch (error) {
    console.error(error);
    await stop();
    show(consent);
    startError.textContent =
      "Could not start. Check that the microphone is allowed and the server is running.";
    startError.hidden = false;
  }
}

async function stop(): Promise<void> {
  const current = client;
  client = null;
  if (audioElement) audioElement.srcObject = null;
  try { await current?.disconnect(); } catch { /* already gone */ }
}

$("start").addEventListener("click", () => void start());
$("again").addEventListener("click", () => void start());
$("end").addEventListener("click", async () => { await stop(); show(ended); });
$("help").addEventListener("click", () => void showResources());
muteButton.addEventListener("click", () => {
  muted = !muted;
  client?.enableMic(!muted);
  muteButton.setAttribute("aria-pressed", String(muted));
  muteButton.textContent = muted ? "Unmute" : "Mute";
  setOrb("listening");
});
