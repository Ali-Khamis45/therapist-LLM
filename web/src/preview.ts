// Design preview, development only: `npm run dev`, then open /?preview=item (or call,
// offer, result, ended). Shows a screen with sample content and no connection, so the
// layout can be checked without a microphone or a running model. Not part of the build.

import type { ItemMessage, ResultMessage, VoiceState } from "./types";
import type { Card, Transcript } from "./ui";

export interface PreviewHooks {
  show(view: "welcome" | "call" | "ended"): void;
  setVoice(state: VoiceState): void;
  setLevel(read: () => number): void;
  transcript: Transcript;
  card: Card;
}

const ITEM: ItemMessage = {
  type: "item", instrument: "phq9", name: "PHQ-9", number: 3, total: 9,
  stem: "Over the last 2 weeks, how often have you been bothered by any of the following problems?",
  text: "Trouble falling or staying asleep, or sleeping too much",
  options: [
    { value: 0, label: "Not at all" }, { value: 1, label: "Several days" },
    { value: 2, label: "More than half the days" }, { value: 3, label: "Nearly every day" },
  ],
};

const RESULT: ResultMessage = {
  type: "result", instrument: "phq9", name: "PHQ-9", total: 13, max_total: 27, band: "Moderate",
  meaning: "Scores in this range often go with low mood that is getting in the way of daily life.",
  next_step: "It would be worth talking it through with a doctor or a therapist.",
  bands: [
    { min: 0, max: 4, label: "Minimal" }, { min: 5, max: 9, label: "Mild" },
    { min: 10, max: 14, label: "Moderate" }, { min: 15, max: 19, label: "Moderately severe" },
    { min: 20, max: 27, label: "Severe" },
  ],
};

const ITEM_SIX: ItemMessage = {
  type: "item", instrument: "who5", name: "WHO-5", number: 2, total: 5,
  stem: "Please indicate for each of the five statements which is closest to how you have been feeling over the last two weeks.",
  text: "I have felt calm and relaxed",
  options: [
    { value: 5, label: "All of the time" }, { value: 4, label: "Most of the time" },
    { value: 3, label: "More than half of the time" }, { value: 2, label: "Less than half of the time" },
    { value: 1, label: "Some of the time" }, { value: 0, label: "At no time" },
  ],
};

const RESULT_GOOD: ResultMessage = {
  type: "result", instrument: "who5", name: "WHO-5", total: 64, max_total: 100,
  band: "50 or above", higher_is_better: true,
  meaning: "That is in the range that suggests your wellbeing has been fair to good.",
  next_step: "If something still feels off, it is worth paying attention to.",
  bands: [{ min: 0, max: 49, label: "Below 50" }, { min: 50, max: 100, label: "50 or above" }],
};

export function run(screen: string, hooks: PreviewHooks): void {
  if (screen === "ended") return hooks.show("ended");
  hooks.show("call");
  hooks.setLevel(() => 0.35 + 0.3 * Math.sin(performance.now() / 180));
  hooks.setVoice(screen === "call" ? "listening" : "speaking");

  hooks.transcript.addBot("Hi, I'm glad you're here. What's been on your mind lately?");
  hooks.transcript.endBotLine();
  hooks.transcript.addUser("Honestly I've been sleeping badly and I can't switch my head off at night.");
  hooks.transcript.addBot("That sounds exhausting. When the nights go like that, what do the days feel like?");
  hooks.transcript.endBotLine();

  if (screen === "offer") hooks.card.showOffer("PHQ-9");
  if (screen === "item") hooks.card.showItem(ITEM, () => {});
  if (screen === "result") hooks.card.showResult(RESULT);
  if (screen === "item6") hooks.card.showItem(ITEM_SIX, () => {});
  if (screen === "result-good") hooks.card.showResult(RESULT_GOOD);
}
