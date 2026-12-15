// The light switch: a lamp in the top bar. Lamp on is the light theme, lamp off the dark
// one. The choice is kept in this browser only (one word, "on" or "off").

import offSound from "./sounds/lamp-off.mp3";
import onSound from "./sounds/lamp-on.mp3";

const STORAGE_KEY = "companion-light";
const PAGE_COLOUR = { light: "#fff1e6", dark: "#1b1714" };

type Theme = keyof typeof PAGE_COLOUR;

export class Lamp {
  private readonly root = document.documentElement;
  private readonly themeColour = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  private readonly sounds = { light: new Audio(onSound), dark: new Audio(offSound) };

  constructor(private readonly button: HTMLButtonElement) {
    for (const sound of Object.values(this.sounds)) {
      sound.preload = "auto";
      sound.volume = 0.6;
    }
    this.reflect(this.theme);
    button.addEventListener("click", () => this.toggle());
    button.addEventListener("animationend", () => button.classList.remove("pulled"));
  }

  private get theme(): Theme {
    return this.root.dataset.theme === "dark" ? "dark" : "light";
  }

  private toggle(): void {
    const next: Theme = this.theme === "dark" ? "light" : "dark";
    this.click(next);
    this.button.classList.remove("pulled");
    void this.button.offsetWidth; // lets the pull animation start again on a fast second click
    this.button.classList.add("pulled");

    try {
      localStorage.setItem(STORAGE_KEY, next === "light" ? "on" : "off");
    } catch {
      // Private browsing can refuse storage. The switch still works for this visit.
    }
    this.spread(next);
  }

  private click(next: Theme): void {
    const sound = this.sounds[next];
    sound.currentTime = 0;
    sound.play().catch(() => {}); // a browser that blocks the sound still switches the light
  }

  /** Change the theme, with the light spreading from the lamp or closing back into it. */
  private spread(next: Theme): void {
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (calm || !("startViewTransition" in document)) {
      this.reflect(next);
      return;
    }

    const box = this.button.getBoundingClientRect();
    const x = box.left + box.width / 2;
    const y = box.top + box.height * 0.4;
    const reach = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    const small = `circle(0px at ${x}px ${y}px)`;
    const full = `circle(${reach}px at ${x}px ${y}px)`;
    const goingOut = next === "dark";

    // Going dark, the old (light) picture sits on top and shrinks into the lamp.
    this.root.classList.toggle("light-going-out", goingOut);
    const transition = document.startViewTransition(() => this.reflect(next));
    transition.ready
      .then(() => {
        this.root.animate(
          { clipPath: goingOut ? [full, small] : [small, full] },
          {
            duration: goingOut ? 480 : 620,
            easing: "cubic-bezier(0.3, 0.6, 0.2, 1)",
            fill: "forwards",
            pseudoElement: goingOut ? "::view-transition-old(root)" : "::view-transition-new(root)",
          },
        );
      })
      .catch(() => {});
    transition.finished.finally(() => this.root.classList.remove("light-going-out"));
  }

  private reflect(theme: Theme): void {
    this.root.dataset.theme = theme;
    this.themeColour?.setAttribute("content", PAGE_COLOUR[theme]);
    const on = theme === "light";
    this.button.setAttribute("aria-checked", String(on));
    this.button.title = on ? "Turn the light off" : "Turn the light on";
  }
}
