// Messages the server sends over the data channel, and the states of the voice orb.

export type VoiceState = "idle" | "connecting" | "listening" | "hearing" | "thinking" | "speaking" | "muted";

export interface Option {
  value: number;
  label: string;
}

export interface ItemMessage {
  type: "item";
  instrument: string;
  name: string;
  number: number;
  total: number;
  stem: string;
  text: string;
  options: Option[];
}

export interface Band {
  min: number;
  max: number;
  label: string;
}

export interface ResultMessage {
  type: "result";
  instrument: string;
  name: string;
  total: number;
  max_total: number;
  band: string;
  meaning: string;
  next_step: string;
  bands?: Band[];
  higher_is_better?: boolean;
}

export interface Resource {
  name: string;
  contact: string;
  detail: string;
  region: string;
  href?: string;
}

export type ServerMessage =
  | ItemMessage
  | ResultMessage
  | { type: "offer"; instrument: string; name: string }
  | { type: "assessment_closed" }
  | { type: "heard"; text: string }
  | { type: "crisis_resources"; resources: Resource[] }
  | { type: "state"; state: "chat" | "offer" | "assessment" | "results" | "crisis" };
