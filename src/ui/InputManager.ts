import type { ControlInput, ControlScheme } from '../types';

export type ShortcutAction = 'camera' | 'photo' | 'reset' | 'shiftUp' | 'shiftDown';

interface DeviceOrientationEventWithPermission {
  requestPermission?: () => Promise<'granted' | 'denied'>;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function moveTowards(current: number, target: number, maxDelta: number): number {
  if (Math.abs(target - current) <= maxDelta) return target;
  return current + Math.sign(target - current) * maxDelta;
}

export class InputManager {
  private readonly onFirstGesture: () => void;
  private readonly onShortcut: (action: ShortcutAction) => void;

  private gestureFired = false;
  private controlScheme: ControlScheme = 'slider';

  // Keyboard state
  private readonly keysDown = new Set<string>();
  private keySteerSmoothed = 0;
  private keyThrottleSmoothed = 0;
  private keyBrakeSmoothed = 0;

  // Touch state
  private touchSteerTarget = 0;
  private touchSteerSmoothed = 0;
  private touchThrottle = 0;
  private touchBrake = 0;
  private touchHandbrake = false;

  // Gyroscope tilt state
  private gyroEnabled = false;
  private gyroListening = false;
  private gyroRawSteer = 0;
  private gyroSmoothedSteer = 0;
  private gyroLastEventTs = 0;

  // One-frame shift pulses
  private pendingShiftUp = false;
  private pendingShiftDown = false;

  // Bound handlers
  private readonly onFirstGestureBound: () => void;
  private readonly onKeyDownBound: (e: KeyboardEvent) => void;
  private readonly onKeyUpBound: (e: KeyboardEvent) => void;
  private readonly onBlurBound: () => void;
  private readonly onDeviceOrientationBound: (e: DeviceOrientationEvent) => void;

  constructor(
    onFirstGesture: () => void,
    onShortcut: (action: ShortcutAction) => void
  ) {
    this.onFirstGesture = onFirstGesture;
    this.onShortcut = onShortcut;

    this.onFirstGestureBound = this.handleFirstGesture.bind(this);
    this.onKeyDownBound = this.handleKeyDown.bind(this);
    this.onKeyUpBound = this.handleKeyUp.bind(this);
    this.onBlurBound = this.handleBlur.bind(this);
    this.onDeviceOrientationBound = this.handleDeviceOrientation.bind(this);

    window.addEventListener('pointerdown', this.onFirstGestureBound, {
      capture: true,
      passive: true,
    });
    window.addEventListener('touchstart', this.onFirstGestureBound, {
      capture: true,
      passive: true,
    });
    window.addEventListener('keydown', this.onFirstGestureBound, {
      capture: true,
    });

    window.addEventListener('keydown', this.onKeyDownBound);
    window.addEventListener('keyup', this.onKeyUpBound);
    window.addEventListener('blur', this.onBlurBound);
  }

  public setControlScheme(scheme: ControlScheme): void {
    this.controlScheme = scheme;
    if (scheme !== 'gyro') {
      this.touchSteerTarget = 0;
    }
  }

  public async requestGyroPermission(): Promise<boolean> {
    if (typeof window === 'undefined' || !('DeviceOrientationEvent' in window)) {
      this.gyroEnabled = false;
      return false;
    }

    const ctor = window.DeviceOrientationEvent as unknown as DeviceOrientationEventWithPermission;
    try {
      if (typeof ctor.requestPermission === 'function') {
        const result = await ctor.requestPermission();
        if (result !== 'granted') {
          this.gyroEnabled = false;
          return false;
        }
      }
    } catch {
      this.gyroEnabled = false;
      return false;
    }

    if (!this.gyroListening) {
      window.addEventListener('deviceorientation', this.onDeviceOrientationBound);
      this.gyroListening = true;
    }
    this.gyroEnabled = true;
    return true;
  }

  public setTouchSteer(val: number): void {
    this.touchSteerTarget = clamp(val, -1, 1);
  }

  public setTouchThrottle(val: number): void {
    this.touchThrottle = clamp(val, 0, 1);
  }

  public setTouchBrake(val: number): void {
    this.touchBrake = clamp(val, 0, 1);
  }

  public setTouchHandbrake(active: boolean): void {
    this.touchHandbrake = active;
  }

  public triggerShift(dir: 1 | -1): void {
    if (dir === 1) {
      this.pendingShiftUp = true;
    } else {
      this.pendingShiftDown = true;
    }
  }

  public getGyroSteer(): number {
    return this.gyroSmoothedSteer;
  }

  public isGyroActive(): boolean {
    return this.gyroEnabled && performance.now() - this.gyroLastEventTs < 2000;
  }

  public getInput(dt: number): ControlInput {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.1);

    // 1. Keyboard progressive smoothing
    const leftHeld = this.keysDown.has('KeyA') || this.keysDown.has('ArrowLeft');
    const rightHeld = this.keysDown.has('KeyD') || this.keysDown.has('ArrowRight');
    const keySteerTarget = (rightHeld ? 1 : 0) - (leftHeld ? 1 : 0);

    if (keySteerTarget !== 0) {
      // Snappy counter-steer if reversing direction, progressive turn-in otherwise
      const reversing =
        this.keySteerSmoothed !== 0 &&
        Math.sign(keySteerTarget) !== Math.sign(this.keySteerSmoothed);
      const rate = reversing ? 7.2 : 3.7;
      this.keySteerSmoothed = moveTowards(this.keySteerSmoothed, keySteerTarget, rate * safeDt);
    } else {
      this.keySteerSmoothed = moveTowards(this.keySteerSmoothed, 0, 5.8 * safeDt);
    }

    const throttleHeld = this.keysDown.has('KeyW') || this.keysDown.has('ArrowUp');
    const brakeHeld = this.keysDown.has('KeyS') || this.keysDown.has('ArrowDown');
    const handbrakeHeld = this.keysDown.has('Space');

    this.keyThrottleSmoothed = moveTowards(
      this.keyThrottleSmoothed,
      throttleHeld ? 1 : 0,
      (throttleHeld ? 6.5 : 9.5) * safeDt
    );
    this.keyBrakeSmoothed = moveTowards(
      this.keyBrakeSmoothed,
      brakeHeld ? 1 : 0,
      (brakeHeld ? 7.5 : 10.5) * safeDt
    );

    // 2. Touch steering smoothing (snappy 1:1 in slider mode, progressive in button mode)
    if (this.controlScheme === 'buttons') {
      if (this.touchSteerTarget !== 0) {
        const reversing =
          this.touchSteerSmoothed !== 0 &&
          Math.sign(this.touchSteerTarget) !== Math.sign(this.touchSteerSmoothed);
        const rate = reversing ? 7.5 : 3.9;
        this.touchSteerSmoothed = moveTowards(
          this.touchSteerSmoothed,
          this.touchSteerTarget,
          rate * safeDt
        );
      } else {
        this.touchSteerSmoothed = moveTowards(this.touchSteerSmoothed, 0, 6.2 * safeDt);
      }
    } else {
      const alpha = 1 - Math.exp(-26 * safeDt);
      this.touchSteerSmoothed += (this.touchSteerTarget - this.touchSteerSmoothed) * alpha;
      if (Math.abs(this.touchSteerSmoothed) < 0.002 && this.touchSteerTarget === 0) {
        this.touchSteerSmoothed = 0;
      }
    }

    // 3. Gyro low-pass smoothing
    const gyroAlpha = 1 - Math.exp(-16 * safeDt);
    this.gyroSmoothedSteer += (this.gyroRawSteer - this.gyroSmoothedSteer) * gyroAlpha;

    // 4. Combine sources seamlessly (keyboard overrides if active, else active touch/gyro scheme)
    const keyboardSteerActive = leftHeld || rightHeld || Math.abs(this.keySteerSmoothed) > 0.015;
    let steer = 0;
    if (keyboardSteerActive) {
      // Gentle non-linear precision curve for keyboard micro-adjustments
      steer =
        Math.sign(this.keySteerSmoothed) * Math.pow(Math.abs(this.keySteerSmoothed), 1.15);
    } else if (this.controlScheme === 'gyro' && this.gyroEnabled) {
      steer = this.gyroSmoothedSteer;
    } else {
      steer = this.touchSteerSmoothed;
    }

    const throttle = clamp(Math.max(this.keyThrottleSmoothed, this.touchThrottle), 0, 1);
    const brake = clamp(Math.max(this.keyBrakeSmoothed, this.touchBrake), 0, 1);
    const handbrake = handbrakeHeld || this.touchHandbrake;

    const shiftUp = this.pendingShiftUp;
    const shiftDown = this.pendingShiftDown;
    this.pendingShiftUp = false;
    this.pendingShiftDown = false;

    return {
      steer: clamp(steer, -1, 1),
      throttle,
      brake,
      handbrake,
      shiftUp,
      shiftDown,
    };
  }

  private handleFirstGesture(): void {
    if (this.gestureFired) return;
    this.gestureFired = true;
    window.removeEventListener('pointerdown', this.onFirstGestureBound, { capture: true });
    window.removeEventListener('touchstart', this.onFirstGestureBound, { capture: true });
    window.removeEventListener('keydown', this.onFirstGestureBound, { capture: true });
    this.onFirstGesture();
  }

  private handleKeyDown(e: KeyboardEvent): void {
    const target = e.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT')
    ) {
      return;
    }

    const code = e.code;
    if (
      code === 'ArrowUp' ||
      code === 'ArrowDown' ||
      code === 'ArrowLeft' ||
      code === 'ArrowRight' ||
      code === 'Space'
    ) {
      e.preventDefault();
    }

    this.keysDown.add(code);

    if (e.repeat) return;

    if (code === 'KeyC') {
      this.onShortcut('camera');
    } else if (code === 'KeyP') {
      this.onShortcut('photo');
    } else if (code === 'KeyR') {
      this.onShortcut('reset');
    } else if (code === 'KeyE' || code === 'ShiftRight') {
      this.pendingShiftUp = true;
      this.onShortcut('shiftUp');
    } else if (code === 'KeyQ' || code === 'ControlRight') {
      this.pendingShiftDown = true;
      this.onShortcut('shiftDown');
    }
  }

  private handleKeyUp(e: KeyboardEvent): void {
    this.keysDown.delete(e.code);
  }

  private handleBlur(): void {
    this.keysDown.clear();
    this.touchSteerTarget = 0;
    this.touchThrottle = 0;
    this.touchBrake = 0;
    this.touchHandbrake = false;
  }

  private getScreenOrientationAngle(): number {
    if (typeof screen !== 'undefined' && screen.orientation && typeof screen.orientation.angle === 'number') {
      return ((screen.orientation.angle % 360) + 360) % 360;
    }
    const legacy = (window as unknown as { orientation?: number }).orientation;
    if (typeof legacy === 'number') {
      return ((legacy % 360) + 360) % 360;
    }
    return window.innerWidth >= window.innerHeight ? 90 : 0;
  }

  private handleDeviceOrientation(e: DeviceOrientationEvent): void {
    if (e.beta === null && e.gamma === null) return;
    this.gyroLastEventTs = performance.now();

    const angle = this.getScreenOrientationAngle();
    let tiltDeg = 0;

    if (angle === 90) {
      // Landscape-left: top of device is on the left, +beta tilts right side down -> turn right
      tiltDeg = e.beta ?? 0;
    } else if (angle === 270) {
      // Landscape-right: top of device is on the right, -beta tilts right side down -> turn right
      tiltDeg = -(e.beta ?? 0);
    } else if (angle === 180) {
      // Portrait upside-down
      tiltDeg = -(e.gamma ?? 0);
    } else {
      // Portrait upright: +gamma tilts right side down -> turn right
      tiltDeg = e.gamma ?? 0;
    }

    const deadzoneDeg = 2.2;
    const maxTiltDeg = 28.0;
    const absTilt = Math.abs(tiltDeg);

    if (absTilt <= deadzoneDeg) {
      this.gyroRawSteer = 0;
      return;
    }

    const normalized = clamp((absTilt - deadzoneDeg) / (maxTiltDeg - deadzoneDeg), 0, 1);
    // Slight non-linear response for effortless straight-line stability & full hairpin lock
    const curved = Math.pow(normalized, 1.22);
    this.gyroRawSteer = Math.sign(tiltDeg) * curved;
  }

  public dispose(): void {
    window.removeEventListener('pointerdown', this.onFirstGestureBound, { capture: true });
    window.removeEventListener('touchstart', this.onFirstGestureBound, { capture: true });
    window.removeEventListener('keydown', this.onFirstGestureBound, { capture: true });
    window.removeEventListener('keydown', this.onKeyDownBound);
    window.removeEventListener('keyup', this.onKeyUpBound);
    window.removeEventListener('blur', this.onBlurBound);
    if (this.gyroListening) {
      window.removeEventListener('deviceorientation', this.onDeviceOrientationBound);
      this.gyroListening = false;
    }
    this.keysDown.clear();
  }
}
