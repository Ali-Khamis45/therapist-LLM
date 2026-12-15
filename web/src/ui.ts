// Everything drawn on the right-hand side: transcript lines, questionnaire and result
// cards, and the help panel. The server decides what to show; this file only renders it.

import type { Band, ItemMessage, Resource, ResultMessage } from "./types";

type Attributes = Record<string, string>;

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, className = "", text = "", attributes: Attributes = {},
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

// --- Transcript --------------------------------------------------------------------

export class Transcript {
  private botLine: HTMLParagraphElement | null = null;
  private userLine: HTMLParagraphElement | null = null;

  constructor(private readonly list: HTMLOListElement) {}

  clear(): void {
    this.list.replaceChildren();
    this.botLine = null;
    this.userLine = null;
  }

  /**
   * Speech is recognised one breath at a time, so a sentence with a pause in it arrives
   * in pieces. Pieces are joined into one entry until the companion speaks.
   */
  addUser(text: string): void {
    this.botLine = null;
    if (this.userLine) this.userLine.textContent = `${this.userLine.textContent} ${text}`;
    else this.userLine = this.add("user", "You", text);
    this.scrollToEnd();
  }

  /**
   * At the end of a turn the server sends the turn as it understood it, heard as a whole.
   * It replaces the pieces shown while the person was talking.
   */
  setUser(text: string): void {
    if (this.userLine) this.userLine.textContent = text;
    else this.addUser(text);
  }

  /** Sentences of one reply arrive one at a time and are joined into a single entry. */
  addBot(text: string): void {
    this.userLine = null;
    if (this.botLine) this.botLine.textContent = `${this.botLine.textContent} ${text}`;
    else this.botLine = this.add("bot", "Companion", text);
    this.scrollToEnd();
  }

  endBotLine(): void {
    this.botLine = null;
  }

  private add(role: "user" | "bot", who: string, text: string): HTMLParagraphElement {
    const line = el("li", `line ${role}`);
    const paragraph = el("p", "", text);
    line.append(el("span", "who", who), paragraph);
    this.list.append(line);
    this.scrollToEnd();
    return paragraph;
  }

  private scrollToEnd(): void {
    this.list.scrollTo({ top: this.list.scrollHeight, behavior: "smooth" });
  }
}

// --- Cards -------------------------------------------------------------------------

export class Card {
  private kind: "item" | "result" | "offer" | null = null;
  private options: HTMLButtonElement[] = [];

  constructor(private readonly root: HTMLElement) {}

  hide(): void {
    this.root.hidden = true;
    this.kind = null;
    this.options = [];
  }

  hideIf(kind: "item" | "result" | "offer"): void {
    if (this.kind === kind) this.hide();
  }

  showOffer(name: string): void {
    this.show("offer", [
      el("p", "eyebrow", "Check-in offered"),
      el("p", "question", `Would you like to try the ${name}?`),
      el("p", "stem", "It is a short, validated questionnaire. Say yes to begin, or no to keep talking."),
    ]);
  }

  showItem(message: ItemMessage, onAnswer: (value: number) => void): void {
    const head = el("div", "card-head");
    head.append(
      el("p", "eyebrow", message.name),
      el("span", "count", `${message.number} of ${message.total}`),
    );

    const progress = el("div", "progress", "", {
      role: "progressbar", "aria-valuemin": "1", "aria-valuemax": String(message.total),
      "aria-valuenow": String(message.number), "aria-label": "Questionnaire progress",
    });
    for (let index = 1; index <= message.total; index++) {
      progress.append(el("i", index < message.number ? "done" : index === message.number ? "now" : ""));
    }

    const options = el("div", message.options.length > 4 ? "options many" : "options");
    this.options = message.options.map((option, index) => {
      const button = el("button", "option", "", { type: "button", "aria-pressed": "false" });
      button.append(el("kbd", "", String(index + 1)), el("span", "", option.label));
      button.addEventListener("click", () => {
        for (const each of this.options) each.disabled = true;
        button.setAttribute("aria-pressed", "true");
        onAnswer(option.value);
      });
      options.append(button);
      return button;
    });

    this.show("item", [
      head, progress,
      ...(message.stem ? [el("p", "stem", message.stem)] : []),
      el("p", "question", message.text),
      options,
      el(
        "p", "note",
        `Answer out loud, tap, or press 1 to ${message.options.length}. Say “stop” to leave.`,
      ),
    ]);
  }

  /** Number keys 1 to 4 pick an option while a question is on screen. */
  pressKey(key: string): boolean {
    if (this.kind !== "item") return false;
    const button = this.options[Number(key) - 1];
    if (!button || button.disabled) return false;
    button.click();
    return true;
  }

  showResult(message: ResultMessage): void {
    const head = el("div", "card-head");
    head.append(el("p", "eyebrow", `${message.name} result`));

    const score = el("div", "score");
    score.append(
      el("b", "", String(message.total)),
      el("span", "", `out of ${message.max_total}`),
      el("span", "band-chip", message.band),
    );

    const parts: HTMLElement[] = [head, score];
    if (message.bands?.length) parts.push(scale(message.bands, message.total, message.band, message.higher_is_better));
    parts.push(
      el("p", "", `${message.meaning} ${message.next_step}`),
      el("p", "note", "This is a screening result, not a diagnosis. Only a clinician can diagnose."),
    );
    this.show("result", parts);
  }

  private show(kind: "item" | "result" | "offer", children: HTMLElement[]): void {
    this.kind = kind;
    if (kind !== "item") this.options = [];
    this.root.replaceChildren(...children);
    this.root.hidden = false;
  }
}

/** The whole score range as a segmented bar, with a marker where this score falls. */
function scale(bands: Band[], total: number, current: string, reverse = false): HTMLElement {
  const lowest = bands[0].min;
  const span = bands[bands.length - 1].max - lowest + 1;
  // Low to high: sage, then sand, then deepening bronze.
  // Where a high score is the good end (WHO-5), the colours run the other way.
  const tints = ["#a5a58d", "#c9c3a6", "#ddbea9", "#cb997e", "#a9714f"];
  if (reverse) tints.reverse();

  const bar = el("div", "scale-bar", "", { "aria-hidden": "true" });
  const labels = el("div", "scale-labels", "", { "aria-hidden": "true" });
  bands.forEach((band, index) => {
    const width = String(band.max - band.min + 1);
    const tint = tints[Math.round((index / Math.max(1, bands.length - 1)) * (tints.length - 1))];
    const segment = el("i");
    segment.style.flex = width;
    segment.style.background = tint;
    bar.append(segment);
    const label = el("span", band.label === current ? "here" : "", band.label);
    label.style.flex = width;
    labels.append(label);
  });
  const marker = el("span", "marker");
  marker.style.left = `${((total - lowest + 0.5) / span) * 100}%`;
  bar.append(marker);

  const wrapper = el("div", "scale");
  wrapper.append(bar, labels);
  return wrapper;
}

// --- Help panel --------------------------------------------------------------------

const FALLBACK: Resource[] = [{
  name: "Emergency services", contact: "Call your local emergency number",
  detail: "If you or someone else is in immediate danger.", region: "Anywhere",
}];

const ARROW = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 17 17 7M9 7h8v8" /></svg>';

export class HelpPanel {
  private cached: Resource[] | null = null;

  constructor(private readonly dialog: HTMLDialogElement, private readonly list: HTMLUListElement) {}

  /** Opens with the given resources, or fetches them. Always opens, even if the fetch fails. */
  async open(resources?: Resource[]): Promise<void> {
    if (resources) this.cached = resources;
    if (!this.cached) {
      try {
        this.cached = (await (await fetch("/api/resources")).json()) as Resource[];
      } catch {
        this.cached = null;
      }
    }
    this.render(this.cached ?? FALLBACK);
    if (!this.dialog.open) this.dialog.showModal();
    this.dialog.scrollTop = 0; // the first number must be visible without scrolling
  }

  private render(resources: Resource[]): void {
    this.list.replaceChildren(
      ...resources.map((resource) => {
        const row = resource.href
          ? el("a", "resource", "", { href: resource.href, ...(resource.href.startsWith("http") ? { target: "_blank", rel: "noopener" } : {}) })
          : el("div", "resource");
        row.append(
          el("span", "contact", resource.contact),
          el("span", "meta", `${resource.name} · ${resource.region}. ${resource.detail}`),
        );
        if (resource.href) row.insertAdjacentHTML("beforeend", ARROW);
        const item = el("li");
        item.append(row);
        return item;
      }),
    );
  }
}
