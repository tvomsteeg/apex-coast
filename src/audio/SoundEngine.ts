import type { VehicleTelemetry } from '../types';

export type EngineSoundType = 'flat6' | 'v8' | 'turbo4';
export type AmbientSoundType = 'coastal' | 'forest' | 'alpine';

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Generates a warm soft-clipping waveshaper curve for rich exhaust harmonics.
 */
function createSaturationCurve(drive: number): Float32Array<ArrayBuffer> {
  const samples = 1024;
  const curve = new Float32Array(samples);
  for (let i = 0; i < samples; i++) {
    const x = (i * 2) / samples - 1;
    curve[i] = Math.tanh(x * drive) / Math.tanh(drive);
  }
  return curve;
}

/**
 * Generates a procedural stereo stone-tunnel impulse response for ConvolverNode reverb.
 */
function createTunnelImpulseResponse(ctx: AudioContext, durationSec = 1.15): AudioBuffer {
  const sampleRate = ctx.sampleRate;
  const length = Math.floor(sampleRate * durationSec);
  const buffer = ctx.createBuffer(2, length, sampleRate);

  for (let ch = 0; ch < 2; ch++) {
    const data = buffer.getChannelData(ch);
    // Deterministic pseudo-random reflection taps + decaying diffuse tail
    let seed = ch === 0 ? 1337 : 7919;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed / 2147483647) * 2 - 1;
    };

    let lp = 0;
    for (let i = 0; i < length; i++) {
      const t = i / length;
      const decay = Math.pow(1 - t, 2.35);
      // Warm stone absorption lowpass on tail
      const white = rand();
      lp = lp * 0.62 + white * 0.38;
      data[i] = lp * decay * 0.55;
    }

    // Distinct early rock-wall slapback reflections (18ms, 34ms, 58ms, 86ms)
    const reflections: [number, number][] = [
      [0.018 + ch * 0.003, 0.45],
      [0.036 + ch * 0.004, 0.32],
      [0.061 - ch * 0.003, 0.22],
      [0.092 + ch * 0.005, 0.14],
    ];
    for (const [delaySec, amp] of reflections) {
      const idx = Math.floor(delaySec * sampleRate);
      if (idx < length) {
        data[idx] += amp;
      }
    }
  }

  return buffer;
}

/**
 * Generates a seamless pink-tinted noise buffer for tire, wind, gravel, and surf beds.
 */
function createNoiseBuffer(ctx: AudioContext, durationSec = 2.5, pink = false): AudioBuffer {
  const length = Math.floor(ctx.sampleRate * durationSec);
  const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
  const data = buffer.getChannelData(0);

  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let b3 = 0;
  let b4 = 0;
  let b5 = 0;
  let b6 = 0;

  for (let i = 0; i < length; i++) {
    const white = Math.random() * 2 - 1;
    if (!pink) {
      data[i] = white;
    } else {
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
      b6 = white * 0.115926;
    }
  }

  return buffer;
}

export class SoundEngine {
  private ctx: AudioContext | null = null;
  private isBuilt = false;
  private isDisposed = false;

  private soundType: EngineSoundType = 'flat6';
  private ambientType: AmbientSoundType = 'coastal';
  private muted = false;
  private volume = 0.72;

  // Master & routing nodes
  private masterGain: GainNode | null = null;
  private engineBus: GainNode | null = null;
  private engineDryGain: GainNode | null = null;
  private tunnelSendGain: GainNode | null = null;
  private tunnelConvolver: ConvolverNode | null = null;
  private tunnelReturnFilter: BiquadFilterNode | null = null;

  // Multi-harmonic engine oscillator bank (fundamental + 2nd, 3rd, 5th harmonics + sub)
  private engOscSub: OscillatorNode | null = null;
  private engOscFund: OscillatorNode | null = null;
  private engOscHarm2: OscillatorNode | null = null;
  private engOscHarm3: OscillatorNode | null = null;
  private engOscHarm5: OscillatorNode | null = null;
  private engGainSub: GainNode | null = null;
  private engGainFund: GainNode | null = null;
  private engGainHarm2: GainNode | null = null;
  private engGainHarm3: GainNode | null = null;
  private engGainHarm5: GainNode | null = null;
  private engShaper: WaveShaperNode | null = null;
  private engLowpass: BiquadFilterNode | null = null;
  private engResonator: BiquadFilterNode | null = null;
  private v8Lfo: OscillatorNode | null = null;
  private v8LfoDepth: GainNode | null = null;

  // Turbocharger spool whine
  private turboOsc: OscillatorNode | null = null;
  private turboFilter: BiquadFilterNode | null = null;
  private turboGain: GainNode | null = null;

  // Continuous noise buffers & layers
  private whiteNoiseBuffer: AudioBuffer | null = null;
  private pinkNoiseBuffer: AudioBuffer | null = null;

  private tireScrubFilter: BiquadFilterNode | null = null;
  private tireScrubGain: GainNode | null = null;
  private tireScreechFilter: BiquadFilterNode | null = null;
  private tireScreechGain: GainNode | null = null;

  private windFilter: BiquadFilterNode | null = null;
  private windGain: GainNode | null = null;

  private gravelFilter: BiquadFilterNode | null = null;
  private gravelGain: GainNode | null = null;

  private ambientFilter: BiquadFilterNode | null = null;
  private ambientGain: GainNode | null = null;
  private ambientLfo: OscillatorNode | null = null;
  private ambientLfoGain: GainNode | null = null;

  // Event edge tracking
  private lastShiftPopTrigger = 0;
  private prevThrottle = 0;
  private prevTurboSpool = 0;
  private bovCooldown = 0;

  public unlock(): void {
    if (this.isDisposed) return;

    try {
      if (!this.ctx) {
        const AudioCtxCtor =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
        if (!AudioCtxCtor) return;
        this.ctx = new AudioCtxCtor();
      }

      if (!this.isBuilt && this.ctx) {
        this.buildGraph(this.ctx);
        this.isBuilt = true;
      }

      if (this.ctx && this.ctx.state === 'suspended') {
        void this.ctx.resume().catch(() => {
          // Ignore Safari/autoplay rejection until next gesture
        });
      }
    } catch {
      // Gracefully ignore if browser restricts Web Audio
    }
  }

  private buildGraph(ctx: AudioContext): void {
    const now = ctx.currentTime;

    // Dynamics compressor to keep peaks velvety and prevent distortion clipping
    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.setValueAtTime(-14, now);
    compressor.knee.setValueAtTime(18, now);
    compressor.ratio.setValueAtTime(4, now);
    compressor.attack.setValueAtTime(0.006, now);
    compressor.release.setValueAtTime(0.14, now);

    this.masterGain = ctx.createGain();
    this.masterGain.gain.setValueAtTime(0.0001, now);
    this.masterGain.connect(compressor);
    compressor.connect(ctx.destination);

    // Engine bus -> dry + tunnel stone reverb send
    this.engineBus = ctx.createGain();
    this.engineBus.gain.setValueAtTime(0.58, now);

    this.engineDryGain = ctx.createGain();
    this.engineDryGain.gain.setValueAtTime(1.0, now);
    this.engineBus.connect(this.engineDryGain);
    this.engineDryGain.connect(this.masterGain);

    this.tunnelSendGain = ctx.createGain();
    this.tunnelSendGain.gain.setValueAtTime(0.0, now);
    this.tunnelConvolver = ctx.createConvolver();
    this.tunnelConvolver.buffer = createTunnelImpulseResponse(ctx, 1.15);
    this.tunnelReturnFilter = ctx.createBiquadFilter();
    this.tunnelReturnFilter.type = 'lowpass';
    this.tunnelReturnFilter.frequency.setValueAtTime(2200, now);

    this.engineBus.connect(this.tunnelSendGain);
    this.tunnelSendGain.connect(this.tunnelConvolver);
    this.tunnelConvolver.connect(this.tunnelReturnFilter);
    this.tunnelReturnFilter.connect(this.masterGain);

    // --- Engine Multi-Harmonic Synthesizer ---
    this.engShaper = ctx.createWaveShaper();
    this.engShaper.curve = createSaturationCurve(2.6);
    this.engShaper.oversample = '2x';

    this.engLowpass = ctx.createBiquadFilter();
    this.engLowpass.type = 'lowpass';
    this.engLowpass.frequency.setValueAtTime(420, now);
    this.engLowpass.Q.setValueAtTime(1.8, now);

    this.engResonator = ctx.createBiquadFilter();
    this.engResonator.type = 'peaking';
    this.engResonator.frequency.setValueAtTime(195, now);
    this.engResonator.Q.setValueAtTime(1.4, now);
    this.engResonator.gain.setValueAtTime(5.5, now);

    this.engShaper.connect(this.engLowpass);
    this.engLowpass.connect(this.engResonator);
    this.engResonator.connect(this.engineBus);

    const makeEngOsc = (type: OscillatorType, freq: number, initGain: number) => {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, now);
      g.gain.setValueAtTime(initGain, now);
      osc.connect(g);
      g.connect(this.engShaper!);
      osc.start(now);
      return { osc, g };
    };

    const sub = makeEngOsc('sawtooth', 40, 0.24);
    const fund = makeEngOsc('sawtooth', 80, 0.42);
    const h2 = makeEngOsc('triangle', 160, 0.26);
    const h3 = makeEngOsc('sawtooth', 240, 0.20);
    const h5 = makeEngOsc('sine', 400, 0.08);

    this.engOscSub = sub.osc;
    this.engGainSub = sub.g;
    this.engOscFund = fund.osc;
    this.engGainFund = fund.g;
    this.engOscHarm2 = h2.osc;
    this.engGainHarm2 = h2.g;
    this.engOscHarm3 = h3.osc;
    this.engGainHarm3 = h3.g;
    this.engOscHarm5 = h5.osc;
    this.engGainHarm5 = h5.g;

    // Cross-plane V8 low-RPM lope modulation on sub/fundamental
    this.v8Lfo = ctx.createOscillator();
    this.v8Lfo.type = 'sine';
    this.v8Lfo.frequency.setValueAtTime(15, now);
    this.v8LfoDepth = ctx.createGain();
    this.v8LfoDepth.gain.setValueAtTime(0, now);
    this.v8Lfo.connect(this.v8LfoDepth);
    this.v8LfoDepth.connect(this.engGainSub.gain);
    this.v8Lfo.start(now);

    // Turbocharger spool whine oscillator
    this.turboOsc = ctx.createOscillator();
    this.turboOsc.type = 'triangle';
    this.turboOsc.frequency.setValueAtTime(1800, now);
    this.turboFilter = ctx.createBiquadFilter();
    this.turboFilter.type = 'bandpass';
    this.turboFilter.frequency.setValueAtTime(2200, now);
    this.turboFilter.Q.setValueAtTime(4.5, now);
    this.turboGain = ctx.createGain();
    this.turboGain.gain.setValueAtTime(0.0, now);
    this.turboOsc.connect(this.turboFilter);
    this.turboFilter.connect(this.turboGain);
    this.turboGain.connect(this.engineBus);
    this.turboOsc.start(now);

    // Shared noise buffers
    this.whiteNoiseBuffer = createNoiseBuffer(ctx, 2.5, false);
    this.pinkNoiseBuffer = createNoiseBuffer(ctx, 3.0, true);

    const makeLoopingNoise = (buf: AudioBuffer) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.start(now);
      return src;
    };

    // --- Tire Scrub & High-Pitched Screech ---
    const tireSrc = makeLoopingNoise(this.whiteNoiseBuffer);

    this.tireScrubFilter = ctx.createBiquadFilter();
    this.tireScrubFilter.type = 'bandpass';
    this.tireScrubFilter.frequency.setValueAtTime(760, now);
    this.tireScrubFilter.Q.setValueAtTime(2.2, now);
    this.tireScrubGain = ctx.createGain();
    this.tireScrubGain.gain.setValueAtTime(0, now);
    tireSrc.connect(this.tireScrubFilter);
    this.tireScrubFilter.connect(this.tireScrubGain);
    this.tireScrubGain.connect(this.masterGain);

    this.tireScreechFilter = ctx.createBiquadFilter();
    this.tireScreechFilter.type = 'bandpass';
    this.tireScreechFilter.frequency.setValueAtTime(1850, now);
    this.tireScreechFilter.Q.setValueAtTime(8.5, now);
    this.tireScreechGain = ctx.createGain();
    this.tireScreechGain.gain.setValueAtTime(0, now);
    tireSrc.connect(this.tireScreechFilter);
    this.tireScreechFilter.connect(this.tireScreechGain);
    this.tireScreechGain.connect(this.masterGain);

    // --- Speed-Scaled Wind Rush ---
    const windSrc = makeLoopingNoise(this.pinkNoiseBuffer);
    this.windFilter = ctx.createBiquadFilter();
    this.windFilter.type = 'bandpass';
    this.windFilter.frequency.setValueAtTime(360, now);
    this.windFilter.Q.setValueAtTime(0.9, now);
    this.windGain = ctx.createGain();
    this.windGain.gain.setValueAtTime(0, now);
    windSrc.connect(this.windFilter);
    this.windFilter.connect(this.windGain);
    this.windGain.connect(this.masterGain);

    // --- Low-Frequency Gravel Shoulder Rumble ---
    const gravelSrc = makeLoopingNoise(this.pinkNoiseBuffer);
    this.gravelFilter = ctx.createBiquadFilter();
    this.gravelFilter.type = 'lowpass';
    this.gravelFilter.frequency.setValueAtTime(175, now);
    this.gravelFilter.Q.setValueAtTime(2.6, now);
    this.gravelGain = ctx.createGain();
    this.gravelGain.gain.setValueAtTime(0, now);
    gravelSrc.connect(this.gravelFilter);
    this.gravelFilter.connect(this.gravelGain);
    this.gravelGain.connect(this.masterGain);

    // --- Scenic Ambient Bed (Coastal Surf / Redwood Breeze / Alpine Wind) ---
    const ambSrc = makeLoopingNoise(this.pinkNoiseBuffer);
    this.ambientFilter = ctx.createBiquadFilter();
    this.ambientFilter.type = 'bandpass';
    this.ambientFilter.frequency.setValueAtTime(290, now);
    this.ambientFilter.Q.setValueAtTime(0.75, now);
    this.ambientGain = ctx.createGain();
    this.ambientGain.gain.setValueAtTime(0.05, now);

    this.ambientLfo = ctx.createOscillator();
    this.ambientLfo.type = 'sine';
    this.ambientLfo.frequency.setValueAtTime(0.14, now);
    this.ambientLfoGain = ctx.createGain();
    this.ambientLfoGain.gain.setValueAtTime(110, now);
    this.ambientLfo.connect(this.ambientLfoGain);
    this.ambientLfoGain.connect(this.ambientFilter.frequency);
    this.ambientLfo.start(now);

    ambSrc.connect(this.ambientFilter);
    this.ambientFilter.connect(this.ambientGain);
    this.ambientGain.connect(this.masterGain);

    this.configureEngineCharacter();
    this.configureAmbientCharacter();
  }

  private configureEngineCharacter(): void {
    if (!this.ctx || !this.isBuilt) return;
    const now = this.ctx.currentTime;

    if (this.soundType === 'flat6') {
      // Singing high-pitched flat-six harmonic howl
      this.engOscSub!.type = 'sawtooth';
      this.engOscFund!.type = 'sawtooth';
      this.engOscHarm2!.type = 'sawtooth';
      this.engOscHarm3!.type = 'triangle';
      this.engOscHarm5!.type = 'sine';
      this.engShaper!.curve = createSaturationCurve(2.4);
      this.engResonator!.frequency.setTargetAtTime(420, now, 0.08);
      this.engResonator!.gain.setTargetAtTime(6.0, now, 0.08);
    } else if (this.soundType === 'v8') {
      // Deep muscular cross-plane V8 burble & sub-harmonic thunder
      this.engOscSub!.type = 'sawtooth';
      this.engOscFund!.type = 'sawtooth';
      this.engOscHarm2!.type = 'square';
      this.engOscHarm3!.type = 'sawtooth';
      this.engOscHarm5!.type = 'triangle';
      this.engShaper!.curve = createSaturationCurve(3.6);
      this.engResonator!.frequency.setTargetAtTime(135, now, 0.08);
      this.engResonator!.gain.setTargetAtTime(8.5, now, 0.08);
    } else {
      // Punchy rally turbo-4 growl
      this.engOscSub!.type = 'sawtooth';
      this.engOscFund!.type = 'sawtooth';
      this.engOscHarm2!.type = 'triangle';
      this.engOscHarm3!.type = 'sawtooth';
      this.engOscHarm5!.type = 'sine';
      this.engShaper!.curve = createSaturationCurve(3.0);
      this.engResonator!.frequency.setTargetAtTime(240, now, 0.08);
      this.engResonator!.gain.setTargetAtTime(6.5, now, 0.08);
    }
  }

  private configureAmbientCharacter(): void {
    if (!this.ctx || !this.isBuilt || !this.ambientFilter || !this.ambientLfo || !this.ambientLfoGain) {
      return;
    }
    const now = this.ctx.currentTime;

    if (this.ambientType === 'coastal') {
      // Slow rolling Pacific ocean surf swell
      this.ambientFilter.type = 'lowpass';
      this.ambientFilter.frequency.setTargetAtTime(360, now, 0.2);
      this.ambientFilter.Q.setTargetAtTime(0.85, now, 0.2);
      this.ambientLfo.frequency.setTargetAtTime(0.13, now, 0.2);
      this.ambientLfoGain.gain.setTargetAtTime(165, now, 0.2);
    } else if (this.ambientType === 'forest') {
      // Soft rustling redwood canopy breeze
      this.ambientFilter.type = 'bandpass';
      this.ambientFilter.frequency.setTargetAtTime(620, now, 0.2);
      this.ambientFilter.Q.setTargetAtTime(1.1, now, 0.2);
      this.ambientLfo.frequency.setTargetAtTime(0.21, now, 0.2);
      this.ambientLfoGain.gain.setTargetAtTime(140, now, 0.2);
    } else {
      // High-altitude crisp alpine ridge wind
      this.ambientFilter.type = 'bandpass';
      this.ambientFilter.frequency.setTargetAtTime(840, now, 0.2);
      this.ambientFilter.Q.setTargetAtTime(2.6, now, 0.2);
      this.ambientLfo.frequency.setTargetAtTime(0.17, now, 0.2);
      this.ambientLfoGain.gain.setTargetAtTime(210, now, 0.2);
    }
  }

  public setCarSoundType(type: EngineSoundType): void {
    this.soundType = type;
    this.configureEngineCharacter();
  }

  public setAmbientType(type: AmbientSoundType): void {
    this.ambientType = type;
    this.configureAmbientCharacter();
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
  }

  public setVolume(volume: number): void {
    this.volume = clamp(volume, 0, 1);
  }

  public update(telemetry: VehicleTelemetry, dt: number, paused: boolean): void {
    if (this.isDisposed || !this.ctx || !this.isBuilt || !this.masterGain) return;

    const now = this.ctx.currentTime;
    const isAudible = !paused && !this.muted && this.ctx.state === 'running';
    const targetMaster = isAudible ? this.volume : 0.0001;
    this.masterGain.gain.setTargetAtTime(targetMaster, now, 0.045);

    if (!isAudible) {
      this.lastShiftPopTrigger = telemetry.shiftPopTrigger;
      return;
    }

    if (this.bovCooldown > 0) this.bovCooldown = Math.max(0, this.bovCooldown - dt);

    const rpm = Math.max(600, telemetry.rpm);
    const rpmNorm = clamp((rpm - 800) / Math.max(1000, telemetry.redlineRpm - 800), 0, 1.05);
    const load = clamp(telemetry.throttle, 0, 1);
    const speedMps = telemetry.speedMps;
    const tunnel = clamp(telemetry.tunnelFactor, 0, 1);

    // --- 1. Multi-Harmonic Engine Pitch & Mix ---
    let baseFreq: number;
    if (this.soundType === 'flat6') {
      // 3x firing order per rev (high-singing Porsche howl)
      baseFreq = (rpm / 60) * 3.0;
      this.engOscSub!.frequency.setTargetAtTime(baseFreq * 0.5, now, 0.022);
      this.engOscFund!.frequency.setTargetAtTime(baseFreq, now, 0.022);
      this.engOscHarm2!.frequency.setTargetAtTime(baseFreq * 2.0, now, 0.022);
      this.engOscHarm3!.frequency.setTargetAtTime(baseFreq * 3.0, now, 0.022);
      this.engOscHarm5!.frequency.setTargetAtTime(baseFreq * 5.0, now, 0.022);

      this.engGainSub!.gain.setTargetAtTime(0.18 + 0.06 * load, now, 0.03);
      this.engGainFund!.gain.setTargetAtTime(0.34 + 0.14 * load, now, 0.03);
      this.engGainHarm2!.gain.setTargetAtTime(0.22 + 0.18 * rpmNorm, now, 0.03);
      this.engGainHarm3!.gain.setTargetAtTime(0.12 + 0.24 * rpmNorm * (0.4 + 0.6 * load), now, 0.03);
      this.engGainHarm5!.gain.setTargetAtTime(0.03 + 0.12 * Math.pow(rpmNorm, 2), now, 0.03);
      this.v8LfoDepth!.gain.setTargetAtTime(0, now, 0.05);
    } else if (this.soundType === 'v8') {
      // Deep cross-plane V8 rumble + pulsing idle lope
      baseFreq = (rpm / 60) * 2.0;
      this.engOscSub!.frequency.setTargetAtTime(baseFreq * 0.5, now, 0.022);
      this.engOscFund!.frequency.setTargetAtTime(baseFreq, now, 0.022);
      this.engOscHarm2!.frequency.setTargetAtTime(baseFreq * 1.5, now, 0.022);
      this.engOscHarm3!.frequency.setTargetAtTime(baseFreq * 2.0, now, 0.022);
      this.engOscHarm5!.frequency.setTargetAtTime(baseFreq * 3.0, now, 0.022);

      this.engGainSub!.gain.setTargetAtTime(0.36 + 0.12 * load, now, 0.03);
      this.engGainFund!.gain.setTargetAtTime(0.38 + 0.16 * load, now, 0.03);
      this.engGainHarm2!.gain.setTargetAtTime(0.18 + 0.14 * load, now, 0.03);
      this.engGainHarm3!.gain.setTargetAtTime(0.14 + 0.16 * rpmNorm, now, 0.03);
      this.engGainHarm5!.gain.setTargetAtTime(0.04 + 0.08 * rpmNorm * load, now, 0.03);

      // Authentic cross-plane burble LFO strongest at idle / low RPM
      this.v8Lfo!.frequency.setTargetAtTime(11 + rpmNorm * 22, now, 0.04);
      this.v8LfoDepth!.gain.setTargetAtTime((1 - rpmNorm * 0.7) * 0.14, now, 0.04);
    } else {
      // Punchy rally turbo-4 growl
      baseFreq = (rpm / 60) * 2.0;
      this.engOscSub!.frequency.setTargetAtTime(baseFreq * 0.5, now, 0.022);
      this.engOscFund!.frequency.setTargetAtTime(baseFreq, now, 0.022);
      this.engOscHarm2!.frequency.setTargetAtTime(baseFreq * 2.0, now, 0.022);
      this.engOscHarm3!.frequency.setTargetAtTime(baseFreq * 3.0, now, 0.022);
      this.engOscHarm5!.frequency.setTargetAtTime(baseFreq * 4.0, now, 0.022);

      this.engGainSub!.gain.setTargetAtTime(0.24 + 0.10 * load, now, 0.03);
      this.engGainFund!.gain.setTargetAtTime(0.38 + 0.16 * load, now, 0.03);
      this.engGainHarm2!.gain.setTargetAtTime(0.20 + 0.14 * rpmNorm, now, 0.03);
      this.engGainHarm3!.gain.setTargetAtTime(0.10 + 0.14 * rpmNorm * load, now, 0.03);
      this.engGainHarm5!.gain.setTargetAtTime(0.02 + 0.06 * rpmNorm, now, 0.03);
      this.v8LfoDepth!.gain.setTargetAtTime(0, now, 0.05);
    }

    // Dynamic engine lowpass opens brightly with throttle load & RPM; slightly mellowed inside stone tunnel
    const baseCutoff = this.soundType === 'flat6' ? 360 : this.soundType === 'v8' ? 240 : 300;
    const maxCutoff = this.soundType === 'flat6' ? 4200 : this.soundType === 'v8' ? 2600 : 3200;
    const tunnelMuffle = 1 - tunnel * 0.24;
    const targetCutoff = (baseCutoff + (maxCutoff - baseCutoff) * (0.28 * rpmNorm + 0.72 * load * (0.45 + 0.55 * rpmNorm))) * tunnelMuffle;
    this.engLowpass!.frequency.setTargetAtTime(clamp(targetCutoff, 180, 6500), now, 0.035);
    this.engLowpass!.Q.setTargetAtTime(1.4 + load * 1.4, now, 0.04);

    // Engine overall presence scales up naturally with load & RPM
    const engLevel = 0.28 + 0.24 * load + 0.20 * rpmNorm;
    this.engineBus!.gain.setTargetAtTime(engLevel, now, 0.035);

    // --- 2. Turbocharger Spool Whine & Blow-Off Flutter Chirp ---
    if (this.soundType === 'turbo4') {
      const spool = clamp(telemetry.turboSpool, 0, 1);
      const spoolFreq = 1650 + spool * 4200 + rpmNorm * 650;
      this.turboOsc!.frequency.setTargetAtTime(spoolFreq, now, 0.03);
      this.turboFilter!.frequency.setTargetAtTime(spoolFreq, now, 0.03);
      this.turboGain!.gain.setTargetAtTime(spool * spool * 0.13, now, 0.04);

      // Detect rapid throttle lift-off under boost -> crisp rally BOV flutter ("stututu")
      if (
        this.prevThrottle > 0.55 &&
        load < 0.16 &&
        this.prevTurboSpool > 0.36 &&
        this.bovCooldown <= 0
      ) {
        this.triggerBlowOffFlutter(this.prevTurboSpool);
        this.bovCooldown = 0.65;
      }
      this.prevTurboSpool = spool;
    } else {
      this.turboGain!.gain.setTargetAtTime(0, now, 0.05);
      this.prevTurboSpool = 0;
    }
    this.prevThrottle = load;

    // --- 3. Sport Downshift / Lift-off Exhaust Pops & Burbles ---
    if (telemetry.shiftPopTrigger !== this.lastShiftPopTrigger) {
      this.lastShiftPopTrigger = telemetry.shiftPopTrigger;
      this.triggerExhaustPops();
    }

    // --- 4. Tunnel Reverb & Acoustic Reflection Mix ---
    this.engineDryGain!.gain.setTargetAtTime(1.0 - tunnel * 0.18, now, 0.09);
    this.tunnelSendGain!.gain.setTargetAtTime(tunnel * 0.95, now, 0.09);

    // --- 5. Progressive Tire Scrub & High-Pitched Screech ---
    const slip = clamp(telemetry.totalSlip, 0, 1);
    const isGravel = telemetry.surface === 'gravel';
    const isDamp = telemetry.surface === 'damp';
    const scrubAmt = clamp((slip - 0.10) / 0.55, 0, 1) * (isGravel ? 0.35 : 1.0);
    const screechAmt = clamp((slip - 0.24) / 0.65, 0, 1) * (isGravel ? 0.08 : isDamp ? 0.55 : 1.0);

    this.tireScrubFilter!.frequency.setTargetAtTime(640 + speedMps * 8 + slip * 260, now, 0.04);
    this.tireScrubGain!.gain.setTargetAtTime(scrubAmt * 0.22, now, 0.04);

    this.tireScreechFilter!.frequency.setTargetAtTime(1620 + slip * 540 + Math.min(350, speedMps * 6), now, 0.04);
    this.tireScreechGain!.gain.setTargetAtTime(screechAmt * 0.16, now, 0.04);

    // --- 6. Speed-Scaled Wind Rush ---
    const windRatio = clamp(speedMps / 62, 0, 1.15);
    const windLevel = Math.pow(windRatio, 1.75) * 0.28 * (1 - tunnel * 0.45);
    this.windFilter!.frequency.setTargetAtTime(240 + windRatio * 740, now, 0.08);
    this.windGain!.gain.setTargetAtTime(windLevel, now, 0.08);

    // --- 7. Gravel Shoulder Rumble ---
    const gravelLevel =
      isGravel && speedMps > 1.0 ? clamp(speedMps / 24, 0.15, 1.0) * 0.46 : 0;
    this.gravelFilter!.frequency.setTargetAtTime(115 + Math.min(180, speedMps * 4.5), now, 0.05);
    this.gravelGain!.gain.setTargetAtTime(gravelLevel, now, 0.05);

    // --- 8. Scenic Ambient Bed (Coastal Surf / Redwood Breeze / Alpine Wind) ---
    // Clearly audible when parked or cruising slowly; gently ducks at high speed & in tunnels
    const speedDuck = 1 - clamp(speedMps / 55, 0, 0.65);
    const ambLevel = 0.095 * speedDuck * (1 - tunnel * 0.78);
    this.ambientGain!.gain.setTargetAtTime(ambLevel, now, 0.15);
  }

  /**
   * Triggers 2-3 staggered crisp exhaust crackle/pop impulses routed through the engine bus
   * (so they echo authentically inside stone tunnels).
   */
  private triggerExhaustPops(): void {
    if (!this.ctx || !this.engineBus || !this.whiteNoiseBuffer) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const popCount = this.soundType === 'v8' ? 3 : 2;

    for (let i = 0; i < popCount; i++) {
      const start = now + i * (0.07 + Math.random() * 0.045);
      const dur = 0.055 + Math.random() * 0.035;
      const amp = (0.34 - i * 0.08) * (this.soundType === 'flat6' ? 0.92 : 1.1);

      // Filtered noise crackle burst
      const noise = ctx.createBufferSource();
      noise.buffer = this.whiteNoiseBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(340 + Math.random() * 380, start);
      bp.Q.setValueAtTime(1.8, start);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, start);
      g.gain.exponentialRampToValueAtTime(Math.max(0.01, amp), start + 0.006);
      g.gain.exponentialRampToValueAtTime(0.0001, start + dur);

      noise.connect(bp);
      bp.connect(g);
      g.connect(this.engineBus);
      noise.start(start, Math.random() * 1.5, dur + 0.02);

      // Low-end exhaust thump impulse
      const thump = ctx.createOscillator();
      thump.type = 'triangle';
      thump.frequency.setValueAtTime(145 + Math.random() * 35, start);
      thump.frequency.exponentialRampToValueAtTime(52, start + dur);
      const tg = ctx.createGain();
      tg.gain.setValueAtTime(0.0001, start);
      tg.gain.exponentialRampToValueAtTime(Math.max(0.01, amp * 0.85), start + 0.005);
      tg.gain.exponentialRampToValueAtTime(0.0001, start + dur);

      thump.connect(tg);
      tg.connect(this.engineBus);
      thump.start(start);
      thump.stop(start + dur + 0.01);
    }
  }

  /**
   * Triggers a 3-pulse rally turbo blow-off valve flutter chirp on throttle lift-off.
   */
  private triggerBlowOffFlutter(spoolStrength: number): void {
    if (!this.ctx || !this.engineBus || !this.whiteNoiseBuffer) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const pulses = 3;

    for (let i = 0; i < pulses; i++) {
      const start = now + i * 0.068;
      const dur = 0.058;
      const amp = spoolStrength * (0.20 - i * 0.052);

      const noise = ctx.createBufferSource();
      noise.buffer = this.whiteNoiseBuffer;

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      const fStart = 3200 - i * 420;
      bp.frequency.setValueAtTime(fStart, start);
      bp.frequency.exponentialRampToValueAtTime(fStart * 0.52, start + dur);
      bp.Q.setValueAtTime(5.5, start);

      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, start);
      g.gain.exponentialRampToValueAtTime(Math.max(0.008, amp), start + 0.008);
      g.gain.exponentialRampToValueAtTime(0.0001, start + dur);

      noise.connect(bp);
      bp.connect(g);
      g.connect(this.engineBus);
      noise.start(start, Math.random() * 1.2, dur + 0.01);
    }
  }

  public dispose(): void {
    this.isDisposed = true;
    if (this.ctx) {
      void this.ctx.close().catch(() => {
        // Ignore close errors
      });
      this.ctx = null;
    }
    this.isBuilt = false;
  }
}
