// Loudness of an audio track, 0 to 1, for driving the orb. Nothing is recorded: the
// analyser only looks at the most recent few milliseconds of sound.

export class LevelMeter {
  private readonly analyser: AnalyserNode;
  private readonly samples: Uint8Array<ArrayBuffer>;
  private source: MediaStreamAudioSourceNode | null = null;
  private smoothed = 0;

  constructor(private readonly context: AudioContext) {
    this.analyser = context.createAnalyser();
    this.analyser.fftSize = 512;
    this.samples = new Uint8Array(this.analyser.fftSize);
  }

  attach(track: MediaStreamTrack): void {
    this.detach();
    this.source = this.context.createMediaStreamSource(new MediaStream([track]));
    this.source.connect(this.analyser);
  }

  detach(): void {
    this.source?.disconnect();
    this.source = null;
    this.smoothed = 0;
  }

  /** Call once per animation frame. Rises quickly and falls slowly, like a level meter. */
  read(): number {
    if (!this.source) return 0;
    this.analyser.getByteTimeDomainData(this.samples);
    let sum = 0;
    for (const sample of this.samples) {
      const centred = (sample - 128) / 128;
      sum += centred * centred;
    }
    const level = Math.min(1, Math.sqrt(sum / this.samples.length) * 4.2);
    const rate = level > this.smoothed ? 0.45 : 0.08;
    this.smoothed += (level - this.smoothed) * rate;
    return this.smoothed;
  }
}
