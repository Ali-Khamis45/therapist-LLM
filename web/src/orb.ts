// The voice orb: a soft, slowly moving shape drawn on a canvas. Its colour shows whose
// turn it is and its size follows the loudness of whoever is speaking.

import type { VoiceState } from "./types";

type RGB = [number, number, number];

interface Look {
  core: RGB; // main body colour
  edge: RGB; // darker rim
  wobble: number; // how much the outline moves, as a share of the radius
  speed: number; // how fast it moves
  react: number; // how strongly it follows the audio level
}

const BRONZE: RGB = [203, 153, 126];
const BRONZE_DEEP: RGB = [176, 124, 96];
const SAND: RGB = [221, 190, 169];
const SAGE: RGB = [165, 165, 141];
const SAGE_DEEP: RGB = [132, 134, 108];
const ASH: RGB = [183, 183, 164];
const LINEN: RGB = [255, 241, 230];

const LOOKS: Record<VoiceState, Look> = {
  idle: { core: BRONZE, edge: BRONZE_DEEP, wobble: 0.05, speed: 0.35, react: 0 },
  connecting: { core: ASH, edge: SAGE, wobble: 0.03, speed: 0.6, react: 0 },
  listening: { core: SAGE, edge: SAGE_DEEP, wobble: 0.035, speed: 0.3, react: 0.5 },
  hearing: { core: SAGE, edge: SAGE_DEEP, wobble: 0.06, speed: 0.7, react: 1 },
  thinking: { core: SAND, edge: BRONZE, wobble: 0.07, speed: 1.1, react: 0 },
  speaking: { core: BRONZE, edge: BRONZE_DEEP, wobble: 0.07, speed: 0.8, react: 1 },
  muted: { core: ASH, edge: ASH, wobble: 0.012, speed: 0.15, react: 0 },
};

const mix = (from: number, to: number, amount: number) => from + (to - from) * amount;
const mixColour = (from: RGB, to: RGB, amount: number): RGB => [
  mix(from[0], to[0], amount),
  mix(from[1], to[1], amount),
  mix(from[2], to[2], amount),
];
const rgba = (colour: RGB, alpha = 1) =>
  `rgba(${colour[0] | 0}, ${colour[1] | 0}, ${colour[2] | 0}, ${alpha})`;

export class Orb {
  private readonly context: CanvasRenderingContext2D;
  private readonly reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  private look: Look = { ...LOOKS.idle };
  private target: Look = LOOKS.idle;
  private level = 0;
  private time = Math.random() * 100;
  private last = 0;
  private frame = 0;
  private size = 0;

  /** `readLevel` returns the current loudness, 0 to 1, of whoever the orb should follow. */
  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly readLevel: () => number = () => 0,
  ) {
    this.context = canvas.getContext("2d")!;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setState(state: VoiceState): void {
    this.target = LOOKS[state];
    if (this.reducedMotion.matches) {
      this.look = { ...this.target };
      this.draw();
    }
  }

  start(): void {
    if (this.frame || this.reducedMotion.matches) {
      this.draw();
      return;
    }
    const tick = (now: number) => {
      const elapsed = Math.min(0.05, (now - (this.last || now)) / 1000);
      this.last = now;
      this.step(elapsed);
      this.draw();
      this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }

  stop(): void {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.last = 0;
  }

  private resize(): void {
    const ratio = Math.min(2, devicePixelRatio || 1);
    const side = Math.round(this.canvas.clientWidth * ratio);
    if (!side || side === this.size) return;
    this.size = this.canvas.width = this.canvas.height = side;
    this.draw();
  }

  private step(elapsed: number): void {
    const ease = 1 - Math.exp(-elapsed * 5); // colours and motion glide between states
    this.look.core = mixColour(this.look.core, this.target.core, ease);
    this.look.edge = mixColour(this.look.edge, this.target.edge, ease);
    this.look.wobble = mix(this.look.wobble, this.target.wobble, ease);
    this.look.speed = mix(this.look.speed, this.target.speed, ease);
    this.look.react = mix(this.look.react, this.target.react, ease);
    this.level = mix(this.level, this.readLevel() * this.look.react, 0.35);
    this.time += elapsed * this.look.speed;
  }

  /** A closed, gently irregular outline around the centre. */
  private outline(radius: number, wobble: number, phase: number): void {
    const { context, time, size } = this;
    const centre = size / 2;
    const points = 96;
    context.beginPath();
    for (let index = 0; index <= points; index++) {
      const angle = (index / points) * Math.PI * 2;
      const wave =
        Math.sin(angle * 2 + time * 1.1 + phase) * 0.5 +
        Math.sin(angle * 3 - time * 0.8 + phase * 2.3) * 0.32 +
        Math.sin(angle * 5 + time * 1.7 + phase * 0.7) * 0.18;
      const distance = radius * (1 + wave * wobble);
      const x = centre + Math.cos(angle) * distance;
      const y = centre + Math.sin(angle) * distance;
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    context.closePath();
  }

  private draw(): void {
    const { context, size, look, level } = this;
    if (!size) return;
    const centre = size / 2;
    const base = size * 0.27 * (1 + level * 0.2);
    const wobble = look.wobble * (1 + level * 1.6);
    context.clearRect(0, 0, size, size);

    // Glow that spreads with the voice.
    const glowRadius = size * (0.4 + level * 0.09);
    const glow = context.createRadialGradient(centre, centre, base * 0.6, centre, centre, glowRadius);
    glow.addColorStop(0, rgba(look.core, 0.42));
    glow.addColorStop(1, rgba(look.core, 0));
    context.fillStyle = glow;
    context.fillRect(0, 0, size, size);

    // Two faint outer shapes give the edge depth.
    context.fillStyle = rgba(look.core, 0.2);
    this.outline(base * 1.24, wobble * 1.7, 1.9);
    context.fill();
    context.fillStyle = rgba(look.core, 0.32);
    this.outline(base * 1.11, wobble * 1.3, 4.2);
    context.fill();

    // Body, lit from the upper left.
    const body = context.createRadialGradient(
      centre - base * 0.38, centre - base * 0.42, base * 0.05,
      centre, centre, base * 1.08,
    );
    body.addColorStop(0, rgba(mixColour(look.core, LINEN, 0.72)));
    body.addColorStop(0.5, rgba(look.core));
    body.addColorStop(1, rgba(look.edge));
    context.fillStyle = body;
    this.outline(base, wobble, 0);
    context.fill();

    // Soft highlight.
    const shine = context.createRadialGradient(
      centre - base * 0.3, centre - base * 0.36, 0,
      centre - base * 0.3, centre - base * 0.36, base * 0.62,
    );
    shine.addColorStop(0, rgba(LINEN, 0.5));
    shine.addColorStop(1, rgba(LINEN, 0));
    context.fillStyle = shine;
    this.outline(base, wobble, 0);
    context.fill();
  }
}
