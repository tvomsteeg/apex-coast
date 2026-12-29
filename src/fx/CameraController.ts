import * as THREE from 'three';
import type { CameraMode, VehicleTelemetry } from '../types';

interface ActivePointer {
  x: number;
  y: number;
}

const DRIVE_CYCLE: CameraMode[] = ['chase', 'sport', 'hood'];

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function damp(current: number, target: number, lambda: number, dt: number): number {
  return current + (target - current) * (1 - Math.exp(-lambda * dt));
}

export class CameraController {
  private readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;

  private mode: CameraMode = 'chase';
  private initialized = false;

  // Smoothed chase/sport state
  private readonly camPos = new THREE.Vector3();
  private readonly camVel = new THREE.Vector3();
  private readonly lookTarget = new THREE.Vector3();
  private readonly smoothedForward = new THREE.Vector3(0, 0, 1);
  private readonly smoothedUp = new THREE.Vector3(0, 1, 0);
  private smoothedLatSwing = 0;
  private smoothedLongLag = 0;
  private smoothedRoll = 0;
  private smoothedFov = 56;
  private smoothedHeave = 0;

  // Photo mode spherical orbit state
  private targetAzimuth = 0.65;
  private targetElevation = 0.24;
  private targetDistance = 6.2;
  private orbitAzimuth = 0.65;
  private orbitElevation = 0.24;
  private orbitDistance = 6.2;
  private photoIdleSeconds = 0;
  private lastCarYaw = 0;

  // Multi-pointer tracking for Photo Mode orbit & pinch zoom
  private readonly pointers = new Map<number, ActivePointer>();
  private prevPinchDist: number | null = null;

  // Scratch objects to avoid per-frame GC churn
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpLeft = new THREE.Vector3();
  private readonly tmpDesiredPos = new THREE.Vector3();
  private readonly tmpDesiredLook = new THREE.Vector3();
  private readonly tmpRollAxis = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly worldUp = new THREE.Vector3(0, 1, 0);

  // Bound event listeners for clean disposal
  private readonly onPointerDownBound: (e: PointerEvent) => void;
  private readonly onPointerMoveBound: (e: PointerEvent) => void;
  private readonly onPointerUpBound: (e: PointerEvent) => void;
  private readonly onWheelBound: (e: WheelEvent) => void;

  constructor(camera: THREE.PerspectiveCamera, domElement: HTMLElement) {
    this.camera = camera;
    this.domElement = domElement;

    this.onPointerDownBound = this.handlePointerDown.bind(this);
    this.onPointerMoveBound = this.handlePointerMove.bind(this);
    this.onPointerUpBound = this.handlePointerUp.bind(this);
    this.onWheelBound = this.handleWheel.bind(this);

    this.domElement.addEventListener('pointerdown', this.onPointerDownBound);
    window.addEventListener('pointermove', this.onPointerMoveBound);
    window.addEventListener('pointerup', this.onPointerUpBound);
    window.addEventListener('pointercancel', this.onPointerUpBound);
    this.domElement.addEventListener('wheel', this.onWheelBound, { passive: false });
  }

  public setMode(mode: CameraMode): void {
    if (this.mode === mode) return;
    const enteringPhoto = mode === 'photo' && this.mode !== 'photo';
    this.mode = mode;
    this.pointers.clear();
    this.prevPinchDist = null;

    if (enteringPhoto) {
      // Frame a dramatic 3/4 hero angle on the open scenic/ocean side of the car
      this.targetAzimuth = this.lastCarYaw - 0.68;
      this.orbitAzimuth = this.targetAzimuth;
      this.targetElevation = 0.22;
      this.orbitElevation = 0.22;
      this.targetDistance = 5.6;
      this.orbitDistance = 5.6;
      this.photoIdleSeconds = 0;
    }
  }

  public getMode(): CameraMode {
    return this.mode;
  }

  public cycleMode(): CameraMode {
    const idx = DRIVE_CYCLE.indexOf(this.mode);
    const next = idx >= 0 ? DRIVE_CYCLE[(idx + 1) % DRIVE_CYCLE.length] : 'chase';
    this.setMode(next);
    return next;
  }

  public snapToCar(carPos: THREE.Vector3, carQuat: THREE.Quaternion): void {
    // Car local +Z is forward, +Y is up, +X is left
    this.tmpForward.set(0, 0, 1).applyQuaternion(carQuat).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(carQuat).normalize();

    this.smoothedForward.copy(this.tmpForward);
    this.smoothedUp.copy(this.tmpUp);
    this.lastCarYaw = Math.atan2(this.tmpForward.x, this.tmpForward.z);

    this.smoothedLatSwing = 0;
    this.smoothedLongLag = 0;
    this.smoothedRoll = 0;
    this.smoothedHeave = 0;
    this.camVel.set(0, 0, 0);

    if (this.mode === 'hood') {
      this.camPos
        .copy(carPos)
        .addScaledVector(this.tmpForward, 0.55)
        .addScaledVector(this.tmpUp, 1.08);
      this.lookTarget
        .copy(carPos)
        .addScaledVector(this.tmpForward, 18.0)
        .addScaledVector(this.tmpUp, 0.72);
      this.smoothedFov = 62;
    } else if (this.mode === 'sport') {
      this.camPos
        .copy(carPos)
        .addScaledVector(this.tmpForward, -4.05)
        .addScaledVector(this.worldUp, 1.42);
      this.lookTarget
        .copy(carPos)
        .addScaledVector(this.tmpForward, 8.0)
        .addScaledVector(this.worldUp, 0.74);
      this.smoothedFov = 60;
    } else if (this.mode === 'photo') {
      this.targetAzimuth = this.lastCarYaw + 0.62;
      this.orbitAzimuth = this.targetAzimuth;
      this.computePhotoPos(carPos, this.camPos);
      this.lookTarget.copy(carPos).add(new THREE.Vector3(0, 0.78, 0));
      this.smoothedFov = 48;
    } else {
      this.camPos
        .copy(carPos)
        .addScaledVector(this.tmpForward, -5.65)
        .addScaledVector(this.worldUp, 2.05);
      this.lookTarget
        .copy(carPos)
        .addScaledVector(this.tmpForward, 6.5)
        .addScaledVector(this.worldUp, 0.88);
      this.smoothedFov = 56;
    }

    this.camera.position.copy(this.camPos);
    this.camera.up.copy(this.worldUp);
    this.camera.lookAt(this.lookTarget);
    this.camera.fov = this.smoothedFov;
    this.camera.updateProjectionMatrix();
    this.initialized = true;
  }

  public update(
    dt: number,
    carPos: THREE.Vector3,
    carQuat: THREE.Quaternion,
    telemetry: VehicleTelemetry
  ): void {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.06);

    if (!this.initialized) {
      this.snapToCar(carPos, carQuat);
      return;
    }

    // Car local +Z is forward, +Y is up, +X is left
    this.tmpForward.set(0, 0, 1).applyQuaternion(carQuat).normalize();
    this.tmpUp.set(0, 1, 0).applyQuaternion(carQuat).normalize();
    this.tmpLeft.set(1, 0, 0).applyQuaternion(carQuat).normalize();
    this.lastCarYaw = Math.atan2(this.tmpForward.x, this.tmpForward.z);

    if (this.mode === 'photo') {
      this.updatePhotoMode(safeDt, carPos);
      return;
    }

    if (this.mode === 'hood') {
      this.updateHoodMode(safeDt, carPos, telemetry);
      return;
    }

    this.updateChaseOrSportMode(safeDt, carPos, telemetry, this.mode === 'sport');
  }

  private updateChaseOrSportMode(
    dt: number,
    carPos: THREE.Vector3,
    telemetry: VehicleTelemetry,
    isSport: boolean
  ): void {
    // Smooth heading & gentle slope tracking
    const forwardFollowRate = isSport ? 10.5 : 7.2;
    this.smoothedForward.lerp(this.tmpForward, 1 - Math.exp(-forwardFollowRate * dt));
    // Keep slight vertical slope bias without harsh pitch snaps
    this.smoothedForward.y = damp(
      this.smoothedForward.y,
      clamp(this.tmpForward.y, -0.35, 0.35),
      5.5,
      dt
    );
    this.smoothedForward.normalize();

    // Compute horizontal left axis perpendicular to smoothedForward and worldUp
    const lateralAxis = this.tmpLeft.crossVectors(this.worldUp, this.smoothedForward);
    if (lateralAxis.lengthSq() < 0.0001) {
      lateralAxis.set(1, 0, 0);
    } else {
      lateralAxis.normalize();
    }

    // Kinesthetic G-force offsets
    const latG = clamp(telemetry.lateralG, -1.7, 1.7);
    const longG = clamp(telemetry.longitudinalG, -1.6, 1.3);

    const targetLatSwing = latG * (isSport ? 0.36 : 0.52);
    const targetLongLag =
      longG >= 0
        ? longG * (isSport ? 0.44 : 0.62)
        : longG * (isSport ? 0.28 : 0.38);

    this.smoothedLatSwing = damp(this.smoothedLatSwing, targetLatSwing, 5.2, dt);
    this.smoothedLongLag = damp(this.smoothedLongLag, targetLongLag, 6.0, dt);

    const baseDist = isSport ? 4.45 : 6.15;
    const baseHeight = isSport ? 1.72 : 2.38;
    const dist = baseDist + this.smoothedLongLag;

    // Behind car is -smoothedForward
    this.tmpDesiredPos
      .copy(carPos)
      .addScaledVector(this.smoothedForward, -dist)
      .addScaledVector(this.worldUp, baseHeight)
      .addScaledVector(lateralAxis, this.smoothedLatSwing);

    // Ensure camera never clips into asphalt on sharp crest transitions
    const minY = carPos.y + (isSport ? 0.82 : 1.15);
    if (this.tmpDesiredPos.y < minY) {
      this.tmpDesiredPos.y = minY;
    }

    // Critically damped spring follow on camera position
    const omega = isSport ? 15.5 : 11.2;
    const exp = Math.exp(-omega * dt);
    const dx = this.camPos.x - this.tmpDesiredPos.x;
    const dy = this.camPos.y - this.tmpDesiredPos.y;
    const dz = this.camPos.z - this.tmpDesiredPos.z;

    const tx = (this.camVel.x + omega * dx) * dt;
    const ty = (this.camVel.y + omega * dy) * dt;
    const tz = (this.camVel.z + omega * dz) * dt;

    this.camVel.x = (this.camVel.x - omega * tx) * exp;
    this.camVel.y = (this.camVel.y - omega * ty) * exp;
    this.camVel.z = (this.camVel.z - omega * tz) * exp;

    this.camPos.x = this.tmpDesiredPos.x + (dx + tx) * exp;
    this.camPos.y = this.tmpDesiredPos.y + (dy + ty) * exp;
    this.camPos.z = this.tmpDesiredPos.z + (dz + tz) * exp;

    // Look target smoothly leads into corners (framed so hero car sits cleanly above HUD)
    const lookAhead = isSport ? 9.0 : 7.8;
    const lookHeight = isSport ? 0.56 : 0.62;
    this.tmpDesiredLook
      .copy(carPos)
      .addScaledVector(this.smoothedForward, lookAhead)
      .addScaledVector(this.worldUp, lookHeight)
      .addScaledVector(lateralAxis, -this.smoothedLatSwing * 0.45);

    this.lookTarget.lerp(this.tmpDesiredLook, 1 - Math.exp(-(isSport ? 16 : 12) * dt));

    // Subtle horizon roll feel proportional to cornering G-force & body roll
    const targetRoll = clamp(
      latG * (isSport ? 0.022 : 0.018) + telemetry.rollRad * 0.18,
      -0.055,
      0.055
    );
    this.smoothedRoll = damp(this.smoothedRoll, targetRoll, 7.5, dt);

    this.camera.position.copy(this.camPos);
    this.camera.up.copy(this.worldUp);
    this.camera.lookAt(this.lookTarget);

    if (Math.abs(this.smoothedRoll) > 0.0005) {
      this.tmpRollAxis.subVectors(this.lookTarget, this.camPos).normalize();
      this.tmpQuat.setFromAxisAngle(this.tmpRollAxis, this.smoothedRoll);
      this.camera.up.copy(this.worldUp).applyQuaternion(this.tmpQuat);
      this.camera.lookAt(this.lookTarget);
    }

    // Dynamic speed-based FOV expansion: chase 56->74°, sport 60->78°
    const speedRatio = clamp(telemetry.speedMph / 150, 0, 1);
    const curvedSpeed = Math.pow(speedRatio, 1.15);
    const minFov = isSport ? 60 : 56;
    const maxFov = isSport ? 78 : 74;
    const targetFov = minFov + (maxFov - minFov) * curvedSpeed;
    this.applyFov(targetFov, 6.5, dt);
  }

  private updateHoodMode(
    dt: number,
    carPos: THREE.Vector3,
    telemetry: VehicleTelemetry
  ): void {
    // Mounted cleanly above cowl looking down sculpted bonnet lines onto the apex
    this.smoothedHeave = damp(this.smoothedHeave, clamp(telemetry.heaveM, -0.09, 0.09), 18, dt);
    const pitchKick = clamp(-telemetry.longitudinalG * 0.018 + telemetry.pitchRad * 0.4, -0.06, 0.06);

    this.camPos
      .copy(carPos)
      .addScaledVector(this.tmpForward, 0.56)
      .addScaledVector(this.tmpUp, 1.08 + this.smoothedHeave * 0.35);

    this.lookTarget
      .copy(carPos)
      .addScaledVector(this.tmpForward, 19.0)
      .addScaledVector(this.tmpUp, 0.72 + pitchKick * 12.0);

    // Blend car up slightly with worldUp so road camber feels visceral without disorienting
    this.smoothedUp.copy(this.worldUp).lerp(this.tmpUp, 0.65).normalize();

    this.camera.position.copy(this.camPos);
    this.camera.up.copy(this.smoothedUp);
    this.camera.lookAt(this.lookTarget);

    // Hood cam speed FOV: 62° -> 78°
    const speedRatio = clamp(telemetry.speedMph / 150, 0, 1);
    const targetFov = 62 + 16 * Math.pow(speedRatio, 1.1);
    this.applyFov(targetFov, 7.0, dt);
  }

  private computePhotoPos(carPos: THREE.Vector3, out: THREE.Vector3): void {
    const cosElev = Math.cos(this.orbitElevation);
    const sinElev = Math.sin(this.orbitElevation);
    const x = Math.sin(this.orbitAzimuth) * cosElev * this.orbitDistance;
    const y = sinElev * this.orbitDistance;
    const z = Math.cos(this.orbitAzimuth) * cosElev * this.orbitDistance;
    out.set(carPos.x + x, carPos.y + 0.75 + y, carPos.z + z);
  }

  private updatePhotoMode(dt: number, carPos: THREE.Vector3): void {
    if (this.pointers.size === 0) {
      this.photoIdleSeconds += dt;
      if (this.photoIdleSeconds > 2.0) {
        this.targetAzimuth += 0.085 * dt;
      }
    } else {
      this.photoIdleSeconds = 0;
    }

    this.orbitAzimuth = damp(this.orbitAzimuth, this.targetAzimuth, 9.0, dt);
    this.orbitElevation = damp(this.orbitElevation, this.targetElevation, 9.0, dt);
    this.orbitDistance = damp(this.orbitDistance, this.targetDistance, 9.0, dt);

    this.computePhotoPos(carPos, this.camPos);
    this.lookTarget.set(carPos.x, carPos.y + 0.78, carPos.z);

    this.camera.position.copy(this.camPos);
    this.camera.up.copy(this.worldUp);
    this.camera.lookAt(this.lookTarget);
    this.applyFov(48, 6.0, dt);
  }

  private applyFov(targetFov: number, rate: number, dt: number): void {
    const next = damp(this.smoothedFov, targetFov, rate, dt);
    if (Math.abs(next - this.smoothedFov) > 0.01) {
      this.smoothedFov = next;
      this.camera.fov = next;
      this.camera.updateProjectionMatrix();
    }
  }

  private handlePointerDown(e: PointerEvent): void {
    if (this.mode !== 'photo') return;
    if (e.target !== this.domElement) return;

    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.photoIdleSeconds = 0;

    if (this.pointers.size === 2) {
      this.prevPinchDist = this.getTwoPointerDistance();
    }
  }

  private handlePointerMove(e: PointerEvent): void {
    if (this.mode !== 'photo') return;
    const prev = this.pointers.get(e.pointerId);
    if (!prev) return;

    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    prev.x = e.clientX;
    prev.y = e.clientY;
    this.photoIdleSeconds = 0;

    if (this.pointers.size === 1) {
      this.targetAzimuth -= dx * 0.0075;
      this.targetElevation = clamp(this.targetElevation + dy * 0.0055, 0.05, 1.15);
    } else if (this.pointers.size === 2) {
      const dist = this.getTwoPointerDistance();
      if (this.prevPinchDist !== null && dist > 1) {
        const delta = this.prevPinchDist - dist;
        this.targetDistance = clamp(this.targetDistance + delta * 0.025, 3.5, 14.0);
      }
      this.prevPinchDist = dist;
    }
  }

  private handlePointerUp(e: PointerEvent): void {
    if (!this.pointers.has(e.pointerId)) return;
    this.pointers.delete(e.pointerId);
    if (this.pointers.size < 2) {
      this.prevPinchDist = null;
    }
  }

  private handleWheel(e: WheelEvent): void {
    if (this.mode !== 'photo') return;
    e.preventDefault();
    this.photoIdleSeconds = 0;
    const zoomStep = e.deltaY * 0.0055;
    this.targetDistance = clamp(this.targetDistance + zoomStep, 3.5, 14.0);
  }

  private getTwoPointerDistance(): number {
    const it = this.pointers.values();
    const a = it.next().value;
    const b = it.next().value;
    if (!a || !b) return 0;
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  public dispose(): void {
    this.domElement.removeEventListener('pointerdown', this.onPointerDownBound);
    window.removeEventListener('pointermove', this.onPointerMoveBound);
    window.removeEventListener('pointerup', this.onPointerUpBound);
    window.removeEventListener('pointercancel', this.onPointerUpBound);
    this.domElement.removeEventListener('wheel', this.onWheelBound);
    this.pointers.clear();
  }
}
