import * as THREE from 'three';
import type {
  AssistMode,
  CarSpec,
  ControlInput,
  SurfaceType,
  TransmissionMode,
  VehicleTelemetry,
  WheelTelemetry,
} from '../types';
import { RoadSpline, type GroundQueryResult, type RoadSample } from '../world/RoadSpline';

const GRAVITY = 9.81;
const AIR_DENSITY = 1.225;
const WHEEL_RADIUS = 0.345;
const WHEEL_NAMES: ['FL', 'FR', 'RL', 'RR'] = ['FL', 'FR', 'RL', 'RR'];

const SURFACE_PROPS: Record<SurfaceType, { grip: number; drag: number; rumble: number }> = {
  asphalt: { grip: 1.0, drag: 1.0, rumble: 0.0 },
  damp: { grip: 0.82, drag: 1.08, rumble: 0.002 },
  paint: { grip: 0.88, drag: 1.0, rumble: 0.001 },
  gravel: { grip: 0.62, drag: 3.4, rumble: 0.018 },
};

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Pacejka-inspired Magic Formula curve:
 * D * sin(C * atan(B * x - E * (B * x - atan(B * x))))
 */
function pacejka(x: number, B: number, C: number, D: number, E: number): number {
  const bx = B * x;
  return D * Math.sin(C * Math.atan(bx - E * (bx - Math.atan(bx))));
}

/**
 * Distinct torque curve shape (0..1+) per engine character.
 */
function engineTorqueFactor(
  rpm: number,
  spec: CarSpec,
  turboSpool: number
): number {
  const norm = clamp((rpm - spec.idleRpm) / Math.max(1000, spec.redlineRpm - spec.idleRpm), 0, 1.15);

  if (spec.engineSoundType === 'flat6') {
    // High-revving naturally aspirated flat-six: eager linear climb to screaming 7200-8600 RPM peak
    const lowMid = 0.66 + 0.24 * Math.sin(Math.min(1, norm) * Math.PI * 0.65);
    const highCam = 0.16 * Math.exp(-Math.pow((norm - 0.86) / 0.22, 2));
    const overrev = norm > 1.0 ? Math.max(0.2, 1.0 - (norm - 1.0) * 5.0) : 1.0;
    return (lowMid + highCam) * overrev;
  }

  if (spec.engineSoundType === 'v8') {
    // Broad, muscular cross-plane V8 torque plateau from low-mid RPM
    const base = 0.82 + 0.20 * Math.sin(Math.min(1, norm) * Math.PI * 0.85);
    const taper = norm > 0.82 ? 1.0 - (norm - 0.82) * 0.55 : 1.0;
    const overrev = norm > 1.0 ? Math.max(0.2, 1.0 - (norm - 1.0) * 5.0) : 1.0;
    return base * taper * overrev;
  }

  // Turbo-4 (Strada RS): off-boost base + ferocious mid-range boost punch
  const naBase = 0.56 + 0.22 * Math.sin(Math.min(1, norm) * Math.PI * 0.9);
  const boostAdd = 0.42 * turboSpool * (1.0 - 0.18 * Math.max(0, norm - 0.8));
  const overrev = norm > 1.0 ? Math.max(0.2, 1.0 - (norm - 1.0) * 5.0) : 1.0;
  return (naBase + boostAdd) * overrev;
}

interface WheelRuntime {
  compressionM: number;
  compressionNorm: number;
  loadNormalized: number;
  slipRatio: number;
  slipAngleRad: number;
  surface: SurfaceType;
  skidIntensity: number;
  steerAngleRad: number;
  spinAngleRad: number;
  angularVel: number;
  brakeTemp: number;
  worldPos: THREE.Vector3;
  prevRoadDeltaY: number;
}

export class VehiclePhysics {
  public position = new THREE.Vector3();
  public quaternion = new THREE.Quaternion();
  public velocity = new THREE.Vector3();
  public roadS = 0;

  private spec: CarSpec;
  private spline: RoadSpline;
  private assistMode: AssistMode = 'sport';
  private transmission: TransmissionMode = 'auto';

  // Planar & heading state
  private forward = new THREE.Vector3(0, 0, 1);
  private right = new THREE.Vector3(-1, 0, 0);
  private up = new THREE.Vector3(0, 1, 0);
  private smoothNormal = new THREE.Vector3(0, 1, 0);
  private yawRate = 0;

  // Dynamic chassis suspension degrees of freedom
  private heaveM = 0;
  private heaveVel = 0;
  private pitchRad = 0; // positive = nose up (squat), negative = nose down (dive)
  private pitchVel = 0;
  private rollRad = 0; // positive = rolling right (left lifts), negative = rolling left (right lifts)
  private rollVel = 0;

  // Road vertical tracking for crest unloading & dip compression
  private prevRoadGroundY = 0;
  private prevRoadVertVel = 0;
  private hasInitializedRoadY = false;

  // Filtered inputs & powertrain state
  private steerFiltered = 0;
  private steerAngleRad = 0;
  private rpm = 950;
  private gear = 1;
  private shiftTimer = 0;
  private shiftCooldown = 0;
  private prevShiftUp = false;
  private prevShiftDown = false;
  private prevThrottle = 0;
  private shiftPopTrigger = 0;
  private popCooldown = 0;
  private turboSpool = 0;

  // Telemetry state
  private lateralG = 0;
  private longitudinalG = 0;
  private distanceKm = 0;
  private absActive = false;
  private tcsActive = false;
  private isDrifting = false;
  private totalSlip = 0;
  private surface: SurfaceType = 'asphalt';
  private inTunnel = false;
  private tunnelFactor = 0;
  private onBridge = false;
  private telemetry: VehicleTelemetry;

  // 4-wheel runtime state
  private wheels: [WheelRuntime, WheelRuntime, WheelRuntime, WheelRuntime];

  // Reusable scratch objects (zero per-step GC allocations)
  private readonly centerSample: RoadSample = {
    s: 0,
    position: new THREE.Vector3(),
    tangent: new THREE.Vector3(0, 0, 1),
    right: new THREE.Vector3(1, 0, 0),
    normal: new THREE.Vector3(0, 1, 0),
    bankRad: 0,
    curvature: 0,
    slope: 0,
    roadWidth: 10,
    shoulderWidth: 2,
    isBridge: false,
    isTunnel: false,
    tunnelFactor: 0,
    dampness: 0,
    biome: 'coast',
    cliffSide: -1,
  };
  private readonly wheelSamples: [RoadSample, RoadSample, RoadSample, RoadSample];
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();
  private readonly tmpLeft = new THREE.Vector3();
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly tmpQuatBase = new THREE.Quaternion();
  private readonly tmpQuatDyn = new THREE.Quaternion();
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'ZXY');

  constructor(spec: CarSpec, spline: RoadSpline) {
    this.spec = spec;
    this.spline = spline;
    this.rpm = spec.idleRpm;

    this.wheelSamples = [
      this.createRoadSample(),
      this.createRoadSample(),
      this.createRoadSample(),
      this.createRoadSample(),
    ];

    this.wheels = [
      this.createWheelRuntime(),
      this.createWheelRuntime(),
      this.createWheelRuntime(),
      this.createWheelRuntime(),
    ];

    this.telemetry = this.createInitialTelemetry();
    this.setSpline(spline, 0);
  }

  private createRoadSample(): RoadSample {
    return {
      s: 0,
      position: new THREE.Vector3(),
      tangent: new THREE.Vector3(0, 0, 1),
      right: new THREE.Vector3(1, 0, 0),
      normal: new THREE.Vector3(0, 1, 0),
      bankRad: 0,
      curvature: 0,
      slope: 0,
      roadWidth: 10,
      shoulderWidth: 2,
      isBridge: false,
      isTunnel: false,
      tunnelFactor: 0,
      dampness: 0,
      biome: 'coast',
      cliffSide: -1,
    };
  }

  private createWheelRuntime(): WheelRuntime {
    return {
      compressionM: this.spec.suspensionRestLength * 0.48,
      compressionNorm: 0.48,
      loadNormalized: 1.0,
      slipRatio: 0,
      slipAngleRad: 0,
      surface: 'asphalt',
      skidIntensity: 0,
      steerAngleRad: 0,
      spinAngleRad: 0,
      angularVel: 0,
      brakeTemp: 0,
      worldPos: new THREE.Vector3(),
      prevRoadDeltaY: 0,
    };
  }

  private createInitialTelemetry(): VehicleTelemetry {
    const makeWheel = (name: 'FL' | 'FR' | 'RL' | 'RR'): WheelTelemetry => ({
      name,
      compression: 0.48,
      loadNormalized: 1.0,
      slipRatio: 0,
      slipAngleRad: 0,
      surface: 'asphalt',
      skidIntensity: 0,
      steerAngleRad: 0,
      spinAngleRad: 0,
      brakeTemp: 0,
      worldPos: [0, 0, 0],
    });

    return {
      speedMps: 0,
      speedMph: 0,
      rpm: this.spec.idleRpm,
      redlineRpm: this.spec.redlineRpm,
      gear: 1,
      throttle: 0,
      brake: 0,
      steerAngle: 0,
      lateralG: 0,
      longitudinalG: 0,
      pitchRad: 0,
      rollRad: 0,
      heaveM: 0,
      surface: 'asphalt',
      inTunnel: false,
      tunnelFactor: 0,
      onBridge: false,
      progress01: 0,
      distanceKm: 0,
      headingRad: 0,
      isDrifting: false,
      absActive: false,
      tcsActive: false,
      shiftPopTrigger: 0,
      turboSpool: 0,
      totalSlip: 0,
      wheels: [makeWheel('FL'), makeWheel('FR'), makeWheel('RL'), makeWheel('RR')],
    };
  }

  public setCar(spec: CarSpec): void {
    this.spec = spec;
    this.rpm = clamp(this.rpm, spec.idleRpm, spec.maxRpm);
    if (this.gear > spec.gearRatios.length) {
      this.gear = spec.gearRatios.length;
    }
    this.turboSpool = 0;
    this.telemetry.redlineRpm = spec.redlineRpm;
    for (let i = 0; i < 4; i++) {
      this.wheels[i].compressionM = spec.suspensionRestLength * 0.48;
      this.wheels[i].compressionNorm = 0.48;
      this.wheels[i].brakeTemp = 0;
    }
  }

  public setSpline(spline: RoadSpline, startS = 0, lateralOffset?: number): void {
    this.spline = spline;
    this.distanceKm = 0;
    const s = spline.wrapS(startS);
    const sample = spline.sampleAtS(s, this.centerSample);
    const laneOffset = lateralOffset !== undefined ? lateralOffset : sample.roadWidth * 0.22;
    this.placeAtRoad(s, laneOffset);
  }

  public resetToRoad(sOffset = 0): void {
    const s = this.spline.wrapS(this.roadS + sOffset);
    const sample = this.spline.sampleAtS(s, this.centerSample);
    this.placeAtRoad(s, sample.roadWidth * 0.22);
  }

  private placeAtRoad(s: number, lateralOffset: number): void {
    const sample = this.spline.sampleAtS(s, this.centerSample);
    this.roadS = sample.s;

    this.position.copy(sample.position);
    this.position.addScaledVector(sample.right, lateralOffset);

    const ground = this.spline.queryGroundAt(this.position, this.roadS, this.centerSample);
    this.position.y = ground.groundY;

    this.forward.copy(ground.tangent).normalize();
    this.smoothNormal.copy(ground.normal).normalize();
    this.right.crossVectors(this.forward, this.smoothNormal).normalize();
    this.up.crossVectors(this.right, this.forward).normalize();

    this.velocity.set(0, 0, 0);
    this.yawRate = 0;
    this.heaveM = 0;
    this.heaveVel = 0;
    this.pitchRad = 0;
    this.pitchVel = 0;
    this.rollRad = 0;
    this.rollVel = 0;
    this.steerFiltered = 0;
    this.steerAngleRad = 0;
    this.gear = 1;
    this.rpm = this.spec.idleRpm;
    this.shiftTimer = 0;
    this.shiftCooldown = 0;
    this.turboSpool = 0;
    this.lateralG = 0;
    this.longitudinalG = 0;
    this.absActive = false;
    this.tcsActive = false;
    this.isDrifting = false;
    this.totalSlip = 0;
    this.surface = ground.surface;
    this.inTunnel = ground.isTunnel;
    this.tunnelFactor = ground.tunnelFactor;
    this.onBridge = ground.isBridge;
    this.prevRoadGroundY = ground.groundY;
    this.prevRoadVertVel = 0;
    this.hasInitializedRoadY = true;

    this.rebuildQuaternion();

    const staticComp = this.spec.suspensionRestLength * 0.48;
    const halfTrack = this.spec.trackWidthM * 0.5;
    const frontZ = this.spec.wheelbaseM * (1 - this.spec.weightDistributionFront);
    const rearZ = this.spec.wheelbaseM * this.spec.weightDistributionFront;
    const offsets: [number, number][] = [
      [-halfTrack, frontZ],
      [halfTrack, frontZ],
      [-halfTrack, -rearZ],
      [halfTrack, -rearZ],
    ];

    for (let i = 0; i < 4; i++) {
      const w = this.wheels[i];
      w.compressionM = staticComp;
      w.compressionNorm = 0.48;
      w.loadNormalized = 1.0;
      w.slipRatio = 0;
      w.slipAngleRad = 0;
      w.surface = ground.surface;
      w.skidIntensity = 0;
      w.steerAngleRad = 0;
      w.angularVel = 0;
      w.brakeTemp = 0;
      w.prevRoadDeltaY = 0;
      w.worldPos
        .copy(this.position)
        .addScaledVector(this.right, offsets[i][0])
        .addScaledVector(this.forward, offsets[i][1]);
      const wg = this.spline.queryGroundAt(w.worldPos, this.roadS, this.wheelSamples[i]);
      w.worldPos.y = wg.groundY;
    }

    this.syncTelemetry(0, 0);
  }

  public setAssistMode(mode: AssistMode): void {
    this.assistMode = mode;
  }

  public setTransmission(mode: TransmissionMode): void {
    this.transmission = mode;
  }

  public getTelemetry(): VehicleTelemetry {
    return this.telemetry;
  }

  public getChassisPose(): {
    position: THREE.Vector3;
    quaternion: THREE.Quaternion;
    forward: THREE.Vector3;
    right: THREE.Vector3;
    up: THREE.Vector3;
  } {
    return {
      position: this.position,
      quaternion: this.quaternion,
      forward: this.forward,
      right: this.right,
      up: this.up,
    };
  }

  /**
   * Builds a right-handed Three.js rotation quaternion matching:
   *   local +Z = forward (along road tangent at spawn)
   *   local +Y = up (along road normal at spawn)
   *   local +X = left (-right)
   * Check: (-right) x up = -(right x up) = -(-forward) = +forward (det = +1).
   */
  private rebuildQuaternion(): void {
    this.tmpLeft.copy(this.right).negate();
    this.tmpMat4.makeBasis(this.tmpLeft, this.up, this.forward);
    this.tmpQuatBase.setFromRotationMatrix(this.tmpMat4);

    // Local X = left: rotating by -pitchRad lifts nose (+Z) when pitchRad > 0 (squat) and dips nose when pitchRad < 0 (dive)
    // Local Z = forward: rotating by +rollRad lifts left (+X) / drops right (-X) when rollRad > 0
    this.tmpEuler.set(-this.pitchRad, 0, this.rollRad, 'ZXY');
    this.tmpQuatDyn.setFromEuler(this.tmpEuler);

    this.quaternion.copy(this.tmpQuatBase).multiply(this.tmpQuatDyn).normalize();
  }

  public step(rawDt: number, input: ControlInput): VehicleTelemetry {
    if (!Number.isFinite(rawDt) || rawDt <= 0) {
      return this.telemetry;
    }

    // Substep if caller passes a larger dt so solver always runs near 120 Hz
    const clampedDt = Math.min(rawDt, 0.05);
    const maxSubDt = 1 / 95;
    const substeps = clampedDt > maxSubDt ? Math.ceil(clampedDt / (1 / 120)) : 1;
    const dt = clampedDt / substeps;

    for (let s = 0; s < substeps; s++) {
      this.stepInternal(dt, input, s === 0);
    }

    return this.telemetry;
  }

  private stepInternal(dt: number, input: ControlInput, handleShiftEdges: boolean): void {
    const spec = this.spec;
    const mass = spec.massKg;

    const rawThrottle = clamp(input.throttle, 0, 1);
    const rawBrake = clamp(input.brake, 0, 1);
    const rawSteer = clamp(input.steer, -1, 1);
    const handbrake = !!input.handbrake;

    // Query road ground under chassis center
    const centerGround = this.spline.queryGroundAt(this.position, this.roadS, this.centerSample);
    this.roadS = centerGround.s;
    this.surface = centerGround.surface;
    this.inTunnel = centerGround.isTunnel;
    this.tunnelFactor = centerGround.tunnelFactor;
    this.onBridge = centerGround.isBridge;

    // Smoothly align road normal so rapid micro-steps between frames never jitter
    const normalAlpha = 1 - Math.exp(-26 * dt);
    this.smoothNormal.lerp(centerGround.normal, normalAlpha).normalize();

    // Project car forward onto current road plane
    const fwdDotN = this.forward.dot(this.smoothNormal);
    this.forward.addScaledVector(this.smoothNormal, -fwdDotN);
    if (this.forward.lengthSq() < 1e-6) {
      this.forward.copy(centerGround.tangent);
    } else {
      this.forward.normalize();
    }
    this.right.crossVectors(this.forward, this.smoothNormal).normalize();
    this.up.crossVectors(this.right, this.forward).normalize();

    // Decompose current velocity in road-plane car frame
    let vLong = this.velocity.dot(this.forward);
    let vLat = this.velocity.dot(this.right);
    const speedMps = Math.hypot(vLong, vLat);

    // Steering response: speed-sensitive max steer angle & smooth hydraulic rack rate
    const maxSteerLow = this.assistMode === 'touring' ? 0.50 : 0.56;
    const speedSteerScale = 1 / (1 + Math.pow(speedMps / 29, 1.55));
    const maxSteerRad = Math.max(0.095, maxSteerLow * speedSteerScale);

    // Mild counter-steer assistance in touring mode when drifting
    let targetSteer = rawSteer;
    const bodySlipAngle = speedMps > 3.0 ? Math.atan2(vLat, Math.max(Math.abs(vLong), 2.0)) : 0;
    if (this.assistMode === 'touring' && speedMps > 7 && Math.abs(bodySlipAngle) > 0.08) {
      // If sliding right (bodySlipAngle > 0), countersteer right (+steer)
      targetSteer = clamp(targetSteer + bodySlipAngle * 0.48, -1, 1);
    }

    const steerRate = Math.abs(targetSteer) > Math.abs(this.steerFiltered) ? 10.5 : 13.5;
    this.steerFiltered += (targetSteer - this.steerFiltered) * (1 - Math.exp(-steerRate * dt));
    this.steerAngleRad = this.steerFiltered * maxSteerRad;

    // Transmission & reverse engagement
    let effectiveThrottle = rawThrottle;
    let effectiveBrake = rawBrake;

    if (this.shiftTimer > 0) this.shiftTimer = Math.max(0, this.shiftTimer - dt);
    if (this.shiftCooldown > 0) this.shiftCooldown = Math.max(0, this.shiftCooldown - dt);
    if (this.popCooldown > 0) this.popCooldown = Math.max(0, this.popCooldown - dt);

    if (this.transmission === 'manual') {
      if (handleShiftEdges) {
        const upEdge = input.shiftUp && !this.prevShiftUp;
        const downEdge = input.shiftDown && !this.prevShiftDown;
        if (upEdge && this.gear < spec.gearRatios.length) {
          this.triggerShift(this.gear === -1 ? 1 : this.gear + 1, vLong);
        } else if (downEdge) {
          if (this.gear > 1) {
            this.triggerShift(this.gear - 1, vLong);
          } else if (this.gear === 1 && vLong < 1.5) {
            this.triggerShift(-1, vLong);
          }
        }
        this.prevShiftUp = input.shiftUp;
        this.prevShiftDown = input.shiftDown;
      }
      if (this.gear === -1) {
        // In manual reverse, throttle drives backwards, brake stops
        effectiveThrottle = rawThrottle;
        effectiveBrake = rawBrake;
      }
    } else {
      // Auto transmission with intuitive brake-to-reverse when stopped
      if (this.gear === -1) {
        if (rawThrottle > 0.12 && vLong > -1.0) {
          this.triggerShift(1, vLong);
        } else {
          // While in auto reverse, holding brake accelerates backward and throttle brakes
          effectiveThrottle = rawBrake;
          effectiveBrake = rawThrottle;
        }
      } else {
        if (rawBrake > 0.25 && rawThrottle < 0.08 && vLong < 0.6) {
          this.triggerShift(-1, vLong);
          effectiveThrottle = rawBrake;
          effectiveBrake = 0;
        } else if (this.shiftCooldown <= 0) {
          const upshiftRpm =
            spec.redlineRpm * (rawThrottle > 0.72 ? 0.96 : 0.62 + 0.30 * rawThrottle);
          const downshiftRpm =
            spec.idleRpm + (spec.redlineRpm - spec.idleRpm) * (rawBrake > 0.2 ? 0.42 : 0.28);

          if (this.gear < spec.gearRatios.length && this.rpm > upshiftRpm && rawThrottle > 0.15) {
            this.triggerShift(this.gear + 1, vLong);
          } else if (this.gear > 1 && this.rpm < downshiftRpm) {
            // Check that target lower gear won't severely over-rev
            const lowerRatio = spec.gearRatios[this.gear - 2] * spec.finalDrive;
            const projectedRpm = (Math.max(0, vLong) / WHEEL_RADIUS) * lowerRatio * (60 / (2 * Math.PI));
            if (projectedRpm < spec.redlineRpm * 0.90) {
              this.triggerShift(this.gear - 1, vLong);
            }
          }
        }
      }
    }

    // Lift-off exhaust burble pop trigger
    if (
      this.prevThrottle > 0.62 &&
      effectiveThrottle < 0.12 &&
      this.rpm > spec.redlineRpm * 0.56 &&
      this.popCooldown <= 0 &&
      this.gear >= 1
    ) {
      this.shiftPopTrigger += 1;
      this.popCooldown = 0.55;
    }
    this.prevThrottle = effectiveThrottle;

    // Turbo spool dynamics (meaningful for turbo4, mild intake pressure proxy for others)
    const rpmNorm = clamp((this.rpm - spec.idleRpm) / (spec.redlineRpm - spec.idleRpm), 0, 1);
    if (spec.engineSoundType === 'turbo4') {
      const targetSpool =
        effectiveThrottle > 0.15 && rpmNorm > 0.18
          ? clamp(effectiveThrottle * Math.pow(rpmNorm, 0.72) * 1.18, 0, 1)
          : 0;
      const spoolRate = targetSpool > this.turboSpool ? 4.8 : 6.2;
      this.turboSpool += (targetSpool - this.turboSpool) * (1 - Math.exp(-spoolRate * dt));
    } else {
      this.turboSpool = 0;
    }

    // Compute exact 4-wheel world positions & query road ground at each wheel
    const halfTrack = spec.trackWidthM * 0.5;
    const frontZ = spec.wheelbaseM * (1 - spec.weightDistributionFront);
    const rearZ = spec.wheelbaseM * spec.weightDistributionFront;
    const wheelCoords: [number, number][] = [
      [-halfTrack, frontZ], // FL (latPos along +right is -halfTrack)
      [halfTrack, frontZ],  // FR (+halfTrack)
      [-halfTrack, -rearZ], // RL
      [halfTrack, -rearZ],  // RR
    ];

    // Road vertical curvature acceleration for authentic crest unloading & dip compression
    let roadVertAccel = 0;
    if (this.hasInitializedRoadY) {
      const roadVertVel = (centerGround.groundY - this.prevRoadGroundY) / dt;
      const smoothRoadVertVel = this.prevRoadVertVel + (roadVertVel - this.prevRoadVertVel) * (1 - Math.exp(-18 * dt));
      roadVertAccel = clamp((smoothRoadVertVel - this.prevRoadVertVel) / dt, -14, 14);
      this.prevRoadVertVel = smoothRoadVertVel;
    }
    this.prevRoadGroundY = centerGround.groundY;
    this.hasInitializedRoadY = true;

    // Aerodynamic drag & downforce
    const speedSq = speedMps * speedMps;
    const aeroDrag = 0.5 * AIR_DENSITY * spec.dragCoeff * spec.frontalAreaM2 * speedSq;
    const aeroDownforce = 0.5 * AIR_DENSITY * spec.downforceCoeff * spec.frontalAreaM2 * speedSq;

    // 4-wheel independent spring-damper + anti-roll bar suspension solver
    const restLen = spec.suspensionRestLength;
    const staticComp = restLen * 0.48;
    const staticWeightFront = 0.5 * mass * GRAVITY * spec.weightDistributionFront;
    const staticWeightRear = 0.5 * mass * GRAVITY * (1 - spec.weightDistributionFront);

    const compM = [0, 0, 0, 0];
    const compVel = [0, 0, 0, 0];
    const springDamperF = [0, 0, 0, 0];
    const wheelNormalLoad = [0, 0, 0, 0];
    const wheelGroundResults: GroundQueryResult[] = new Array(4);

    for (let i = 0; i < 4; i++) {
      const [latPos, longPos] = wheelCoords[i];
      const w = this.wheels[i];

      // World position of wheel contact patch
      w.worldPos
        .copy(this.position)
        .addScaledVector(this.right, latPos)
        .addScaledVector(this.forward, longPos);

      const wg = this.spline.queryGroundAt(w.worldPos, this.roadS, this.wheelSamples[i]);
      wheelGroundResults[i] = wg;
      w.surface = wg.surface;
      w.worldPos.y = wg.groundY;

      // Expected ground Y on flat center road plane
      const expectedY =
        centerGround.groundY +
        latPos * this.right.y +
        longPos * this.forward.y;

      // Local road bump/undulation + gravel micro-rumble
      const surfProps = SURFACE_PROPS[wg.surface];
      const gravelRumble =
        surfProps.rumble > 0 && speedMps > 1.0
          ? Math.sin(this.roadS * 9.5 + i * 2.1 + w.spinAngleRad * 2.3) *
            surfProps.rumble *
            Math.min(1, speedMps / 15)
          : 0;

      const roadDeltaY = clamp(wg.groundY - expectedY + gravelRumble, -0.10, 0.10);
      const roadDeltaVel = clamp((roadDeltaY - w.prevRoadDeltaY) / dt, -2.5, 2.5);
      w.prevRoadDeltaY = roadDeltaY;

      // Compression from chassis heave, pitch, roll, and local road surface delta
      // Remember: lx = -latPos (local +X is left).
      // pitchRad > 0 = nose up -> front (longPos > 0) compresses LESS
      // rollRad > 0 = roll right (left lifts) -> left (latPos < 0, lx > 0) compresses LESS
      const lx = -latPos;
      const cM = clamp(
        staticComp - this.heaveM - this.pitchRad * longPos - this.rollRad * lx + roadDeltaY,
        0,
        restLen
      );
      const cVel =
        -this.heaveVel - this.pitchVel * longPos - this.rollVel * lx + roadDeltaVel * 0.45;

      compM[i] = cM;
      compVel[i] = cVel;
      w.compressionM = cM;
      w.compressionNorm = clamp(cM / restLen, 0, 1);

      const isFront = i < 2;
      const kSpring = isFront ? spec.springStiffnessFront : spec.springStiffnessRear;
      const cDamp = cVel >= 0 ? spec.damperBump : spec.damperRebound;
      const fStatic = isFront ? staticWeightFront : staticWeightRear;

      springDamperF[i] = fStatic + kSpring * (cM - staticComp) + cDamp * cVel;
    }

    // Front & rear anti-roll bar transfer forces
    const arbFront = spec.antiRollFront * (compM[0] - compM[1]);
    const arbRear = spec.antiRollRear * (compM[2] - compM[3]);

    const wheelForcesTotal = [
      springDamperF[0] + arbFront,
      springDamperF[1] - arbFront,
      springDamperF[2] + arbRear,
      springDamperF[3] - arbRear,
    ];

    // Add aerodynamic downforce (42% front / 58% rear aero balance)
    for (let i = 0; i < 4; i++) {
      const aeroShare = i < 2 ? 0.21 : 0.29;
      wheelNormalLoad[i] = Math.max(0, wheelForcesTotal[i] + aeroDownforce * aeroShare);
      this.wheels[i].loadNormalized = clamp(wheelNormalLoad[i] / (0.25 * mass * GRAVITY), 0, 2.0);
    }

    // Compute engine torque & drive distribution
    const gearRatio =
      this.gear === -1
        ? spec.reverseRatio
        : spec.gearRatios[clamp(this.gear - 1, 0, spec.gearRatios.length - 1)];
    const totalRatio = Math.abs(gearRatio) * spec.finalDrive;
    const driveSign = this.gear === -1 ? -1 : 1;

    // Wheel-coupled target RPM
    const drivenWheelSpeed =
      spec.drivetrain === 'AWD'
        ? (this.wheels[0].angularVel +
            this.wheels[1].angularVel +
            this.wheels[2].angularVel +
            this.wheels[3].angularVel) *
          0.25
        : (this.wheels[2].angularVel + this.wheels[3].angularVel) * 0.5;
    const coupledRpm = Math.abs(drivenWheelSpeed) * totalRatio * (60 / (2 * Math.PI));

    // Smooth sport-clutch slip off the line so launches stay crisp in the powerband
    const clutchEngage = clamp(speedMps / 8.5, 0, 1);
    const freeRevTarget = spec.idleRpm + effectiveThrottle * (spec.redlineRpm * 0.56);
    const targetRpm = Math.max(
      spec.idleRpm,
      coupledRpm * clutchEngage + Math.max(coupledRpm, freeRevTarget) * (1 - clutchEngage)
    );
    const rpmTrackRate = this.shiftTimer > 0 ? 18 : 22;
    this.rpm += (clamp(targetRpm, spec.idleRpm, spec.maxRpm) - this.rpm) * (1 - Math.exp(-rpmTrackRate * dt));

    // Torque output at crankshaft
    const torqueCurve = engineTorqueFactor(this.rpm, spec, this.turboSpool);
    const revLimiterCut = this.rpm >= spec.maxRpm - 120 ? 0.08 : 1.0;
    const shiftCut = this.shiftTimer > 0 ? 0.12 : 1.0;

    // Engine torque (positive) vs engine braking (when off throttle)
    const engineTorqueNm =
      effectiveThrottle > 0.02
        ? spec.peakTorqueNm * torqueCurve * effectiveThrottle * revLimiterCut * shiftCut
        : -spec.peakTorqueNm * (0.09 + 0.14 * rpmNorm) * clutchEngage;

    // Traction Control System (TCS)
    let tcsScale = 1.0;
    this.tcsActive = false;
    if (this.assistMode !== 'pure' && effectiveThrottle > 0.15 && this.gear >= 1) {
      const slipThreshold = this.assistMode === 'touring' ? 0.12 : 0.24;
      let maxDrivenSlip = 0;
      const startIdx = spec.drivetrain === 'AWD' ? 0 : 2;
      for (let i = startIdx; i < 4; i++) {
        maxDrivenSlip = Math.max(maxDrivenSlip, Math.max(0, this.wheels[i].slipRatio));
      }
      if (maxDrivenSlip > slipThreshold) {
        this.tcsActive = true;
        const excess = maxDrivenSlip - slipThreshold;
        const strength = this.assistMode === 'touring' ? 4.2 : 2.1;
        tcsScale = clamp(1 - excess * strength, this.assistMode === 'touring' ? 0.18 : 0.42, 1.0);
      }
    }

    const wheelDriveTorqueTotal =
      engineTorqueNm * totalRatio * 0.90 * (engineTorqueNm > 0 ? tcsScale : 1.0) * driveSign;

    // ABS modulation check
    this.absActive = false;
    let absBrakeScale = 1.0;
    if (this.assistMode !== 'pure' && effectiveBrake > 0.2 && speedMps > 3.5) {
      const absThreshold = this.assistMode === 'touring' ? 0.14 : 0.22;
      let maxBrakeSlip = 0;
      for (let i = 0; i < 4; i++) {
        maxBrakeSlip = Math.max(maxBrakeSlip, Math.max(0, -this.wheels[i].slipRatio));
      }
      if (maxBrakeSlip > absThreshold) {
        this.absActive = true;
        absBrakeScale = this.assistMode === 'touring' ? 0.72 : 0.84;
      }
    }

    // Trail-braking front bite boost (subtle load/compliance bonus when braking gently into turn-in)
    const trailBrakeBoost =
      effectiveBrake > 0.08 &&
      effectiveBrake < 0.75 &&
      Math.abs(this.steerFiltered) > 0.12 &&
      vLong > 6
        ? 1.06
        : 1.0;

    // Accumulate planar forces & yaw moment across all 4 contact patches
    let sumFx = 0;
    let sumFy = 0;
    let sumYawMoment = 0;
    let slipAccum = 0;

    // Ackermann steering geometry for crisp turn-in
    const innerBoost = 1.07;
    const outerReduce = 0.94;

    for (let i = 0; i < 4; i++) {
      const [latPos, longPos] = wheelCoords[i];
      const w = this.wheels[i];
      const isFront = i < 2;
      const isLeft = i === 0 || i === 2;
      const surf = SURFACE_PROPS[w.surface];

      // Wheel steer angle (front wheels only)
      let delta = 0;
      if (isFront) {
        if (this.steerAngleRad > 0) {
          // Turning right: FR is inner, FL is outer
          delta = this.steerAngleRad * (isLeft ? outerReduce : innerBoost);
        } else {
          // Turning left: FL is inner, FR is outer
          delta = this.steerAngleRad * (isLeft ? innerBoost : outerReduce);
        }
      }
      w.steerAngleRad = delta;

      // Wheel hub velocity in car road-plane coordinates
      // (-yawRate * normal) x (longPos * forward + latPos * right)
      const vxHub = vLong - this.yawRate * latPos;
      const vyHub = vLat + this.yawRate * longPos;

      const cosD = Math.cos(delta);
      const sinD = Math.sin(delta);
      const vWheelLong = vxHub * cosD + vyHub * sinD;
      const vWheelLat = -vxHub * sinD + vyHub * cosD;

      // Tire load sensitivity: slightly diminishing mu at heavy loads
      const loadNorm = Math.max(0.05, w.loadNormalized);
      const effectiveFz = wheelNormalLoad[i] * Math.pow(loadNorm, -0.09);
      const baseTireGrip = isFront ? spec.tireGripFront * trailBrakeBoost : spec.tireGripRear;
      const maxFriction = Math.max(0, effectiveFz * baseTireGrip * surf.grip);

      // Slip angle (positive alpha -> positive lateral force pushing +wRight)
      const lowSpeedFade = clamp(speedMps / 1.8, 0, 1);
      const slipDenom = Math.hypot(vWheelLong, 1.8);
      const slipAngle = -Math.atan2(vWheelLat, slipDenom) * lowSpeedFade;
      w.slipAngleRad = slipAngle;

      // Requested longitudinal force from drive + brakes + rolling resistance
      let driveShare = 0;
      if (spec.drivetrain === 'AWD') {
        driveShare = isFront ? 0.19 : 0.31; // 38/62 rally-biased AWD
      } else {
        driveShare = isFront ? 0 : 0.5;
      }

      const driveForce = (wheelDriveTorqueTotal * driveShare) / WHEEL_RADIUS;
      const brakeShare = isFront ? spec.brakeBiasFront * 0.5 : (1 - spec.brakeBiasFront) * 0.5;
      let brakeForceMag = effectiveBrake * spec.brakeForceMax * brakeShare * absBrakeScale;
      if (!isFront && handbrake) {
        brakeForceMag = Math.max(brakeForceMag, spec.brakeForceMax * 0.42);
      }

      // Apply braking opposing wheel rolling direction
      const rollingDrag = 0.015 * wheelNormalLoad[i] * surf.drag;
      let brakeForce = 0;
      if (Math.abs(vWheelLong) > 0.12) {
        const dir = Math.sign(vWheelLong);
        brakeForce = -dir * (brakeForceMag + rollingDrag);
      } else if (Math.abs(driveForce) < brakeForceMag + rollingDrag) {
        // Static hold when stopped on slopes or braking to standstill
        brakeForce = -driveForce - vWheelLong * mass * 3.5;
      }

      const requestedFx = driveForce + brakeForce;

      // Longitudinal slip ratio estimate for Pacejka & wheel spin dynamics
      const fxNormReq = maxFriction > 10 ? requestedFx / maxFriction : 0;
      const targetSlipRatio =
        !isFront && handbrake && speedMps > 2
          ? -0.85 * Math.sign(vWheelLong || 1)
          : clamp(fxNormReq * 0.16, -0.9, 0.9);
      w.slipRatio += (targetSlipRatio - w.slipRatio) * (1 - Math.exp(-24 * dt));

      // Pacejka Magic Formula longitudinal & lateral tire forces
      const pacejkaLong = pacejka(w.slipRatio, 11.5, 1.55, maxFriction, 0.35);
      // Use direct requested force within linear grip envelope to eliminate low-speed springiness
      let fxTire =
        Math.abs(requestedFx) < maxFriction * 0.88
          ? requestedFx
          : Math.sign(requestedFx) * Math.min(Math.abs(requestedFx), Math.abs(pacejkaLong) * 1.05);

      // Lateral Pacejka force (handbrake slashes rear lateral grip for hairpin rotation)
      const handbrakeLatCut = !isFront && handbrake ? 0.24 : 1.0;
      let fyTire = pacejka(slipAngle, 9.2, 1.48, maxFriction * handbrakeLatCut, 0.24);

      // Combined friction circle (traction ellipse)
      if (maxFriction > 10) {
        const nx = fxTire / (maxFriction * 1.04);
        const ny = fyTire / (maxFriction * 1.0);
        const mag = Math.hypot(nx, ny);
        if (mag > 1.0) {
          // Prioritize longitudinal slightly on exit so power-oversteer steps the rear out cleanly
          fxTire /= Math.pow(mag, 0.72);
          fyTire /= Math.pow(mag, 1.18);
        }
      } else {
        fxTire = 0;
        fyTire = 0;
      }

      // Rotate tire forces back to car road-plane coordinates
      const fxCar = fxTire * cosD - fyTire * sinD;
      const fyCar = fxTire * sinD + fyTire * cosD;

      sumFx += fxCar;
      sumFy += fyCar;
      // Yaw moment (positive = turns nose right): +fyCar * longPos - fxCar * latPos
      sumYawMoment += fyCar * longPos - fxCar * latPos;

      // Wheel angular velocity & visual spin angle
      const freeAngVel = vWheelLong / WHEEL_RADIUS;
      const slipSpinVel =
        !isFront && handbrake
          ? 0
          : freeAngVel + w.slipRatio * Math.max(Math.abs(freeAngVel), 14) * (Math.abs(fxNormReq) > 0.75 ? 0.65 : 0.12);
      w.angularVel += (slipSpinVel - w.angularVel) * (1 - Math.exp(-20 * dt));
      w.spinAngleRad += w.angularVel * dt;

      // Brake rotor thermal model (heats under hard high-speed braking, cools with airflow)
      const brakeHeat =
        effectiveBrake > 0.12 && speedMps > 5
          ? effectiveBrake * brakeShare * 2.1 * Math.min(1.6, speedMps / 28) * 0.42
          : 0;
      const brakeCool = (0.045 + 0.0045 * speedMps) * w.brakeTemp;
      w.brakeTemp = clamp(w.brakeTemp + (brakeHeat - brakeCool) * dt, 0, 1);

      // Skid intensity (0..1)
      const latSkid = clamp((Math.abs(slipAngle) - 0.15) / 0.28, 0, 1);
      const longSkid = clamp((Math.abs(w.slipRatio) - 0.19) / 0.38, 0, 1);
      const loadGate = clamp((w.loadNormalized - 0.12) / 0.4, 0, 1);
      const speedGate = clamp((speedMps - 2.2) / 4.5, 0, 1);
      const rawSkid = Math.max(latSkid, longSkid) * loadGate * speedGate;
      w.skidIntensity += (rawSkid - w.skidIntensity) * (1 - Math.exp(-16 * dt));
      slipAccum = Math.max(slipAccum, w.skidIntensity);
    }

    // Add aerodynamic drag opposing motion + road gravity slope component
    if (speedMps > 0.05) {
      sumFx -= aeroDrag * (vLong / speedMps);
      sumFy -= aeroDrag * (vLat / speedMps);
    }

    // Gravity projection onto road plane (authentic uphill pull & downhill acceleration!)
    const gravLong = -GRAVITY * this.forward.y * mass;
    const gravLat = -GRAVITY * this.right.y * mass;
    sumFx += gravLong;
    sumFy += gravLat;

    // Yaw stability & natural aerodynamic yaw damping
    const I_yaw = mass * (spec.wheelbaseM * spec.wheelbaseM * 0.26 + spec.trackWidthM * spec.trackWidthM * 0.16);
    let espYawTorque = -this.yawRate * (180 + speedMps * 28); // subtle natural damping
    if (this.assistMode === 'touring' && speedMps > 4) {
      // Gentle yaw-rate matching to Ackermann desired yaw rate
      const desiredYaw = (vLong * Math.tan(this.steerAngleRad)) / spec.wheelbaseM;
      espYawTorque += (desiredYaw - this.yawRate) * mass * 2.6;
      // Gentle lateral slide damping
      sumFy -= vLat * mass * 1.4;
    } else if (this.assistMode === 'sport' && speedMps > 8 && Math.abs(bodySlipAngle) > 0.46) {
      // Only catches extreme spin-outs > 26 deg so lively drifts stay fully controllable
      espYawTorque -= Math.sign(this.yawRate) * (Math.abs(bodySlipAngle) - 0.46) * mass * 6.0;
    }

    // Integrate road-plane accelerations
    const longAccel = sumFx / mass;
    const latAccel = sumFy / mass;
    const yawAccel = (sumYawMoment + espYawTorque) / I_yaw;

    // Centrifugal acceleration coupling in rotating car frame:
    // dvLong/dt = aLong + yawRate * vLat
    // dvLat/dt  = aLat  - yawRate * vLong
    vLong += (longAccel + this.yawRate * vLat) * dt;
    vLat += (latAccel - this.yawRate * vLong) * dt;
    this.yawRate = clamp(this.yawRate + yawAccel * dt, -3.5, 3.5);

    // Clean full stop deadband so car never creeps at rest
    if (effectiveThrottle < 0.02 && Math.hypot(vLong, vLat) < 0.18 && (effectiveBrake > 0.05 || Math.abs(this.forward.y) < 0.05)) {
      vLong *= Math.max(0, 1 - 14 * dt);
      vLat *= Math.max(0, 1 - 14 * dt);
      this.yawRate *= Math.max(0, 1 - 14 * dt);
    }

    // Cap extreme top speed safely
    const maxSpeed = 88; // ~197 mph
    const newSpeed = Math.hypot(vLong, vLat);
    if (newSpeed > maxSpeed) {
      const s = maxSpeed / newSpeed;
      vLong *= s;
      vLat *= s;
    }

    // Rotate forward heading around smooth road normal by yawRate * dt
    const dYaw = this.yawRate * dt;
    if (Math.abs(dYaw) > 1e-7) {
      const cosY = Math.cos(dYaw);
      const sinY = Math.sin(dYaw);
      // d(forward)/dt = +yawRate * right
      this.tmpVecA
        .copy(this.forward)
        .multiplyScalar(cosY)
        .addScaledVector(this.right, sinY)
        .normalize();
      this.forward.copy(this.tmpVecA);
      this.right.crossVectors(this.forward, this.smoothNormal).normalize();
      this.up.crossVectors(this.right, this.forward).normalize();
    }

    // Reconstruct world velocity and advance position
    this.velocity
      .copy(this.forward)
      .multiplyScalar(vLong)
      .addScaledVector(this.right, vLat);

    this.position.addScaledVector(this.velocity, dt);
    this.distanceKm += Math.abs(vLong) * dt * 0.001;

    // Re-query ground at updated position for exact road-surface coupling & wall containment
    const nextGround = this.spline.queryGroundAt(this.position, this.roadS, this.centerSample);
    this.roadS = nextGround.s;
    this.surface = nextGround.surface;
    this.inTunnel = nextGround.isTunnel;
    this.tunnelFactor = nextGround.tunnelFactor;
    this.onBridge = nextGround.isBridge;

    // Guardrail / cliff wall containment (smooth tangent deflection, no sticking!)
    const carHalfWidth = spec.trackWidthM * 0.5 + 0.16;
    const maxLat = Math.max(2.0, nextGround.wallLimit - carHalfWidth);
    if (Math.abs(nextGround.lateralOffset) > maxLat) {
      const wallSign = Math.sign(nextGround.lateralOffset);
      const excess = Math.abs(nextGround.lateralOffset) - maxLat;

      // Push car cleanly back inside guardrail
      this.position.addScaledVector(nextGround.right, -wallSign * excess);

      // Deflect outward velocity along road tangent with mild scrubbing loss
      const vOut = this.velocity.dot(nextGround.right) * wallSign;
      if (vOut > 0) {
        const vTan = this.velocity.dot(nextGround.tangent);
        // Remove outward component, gently nudge inward, and scrub 7% speed
        this.velocity.addScaledVector(nextGround.right, -wallSign * (vOut * 1.18));
        this.velocity.addScaledVector(nextGround.tangent, -vTan * Math.min(0.10, 0.02 + vOut * 0.015));
        // Dampen yaw spinning into wall
        this.yawRate *= 0.65;
      }

      // Gently align nose away from hard wall wedge if angled sharply into barrier
      const noseIntoWall = this.forward.dot(nextGround.right) * wallSign;
      if (noseIntoWall > 0.25) {
        this.forward.addScaledVector(nextGround.right, -wallSign * noseIntoWall * 0.22).normalize();
        this.right.crossVectors(this.forward, this.smoothNormal).normalize();
        this.up.crossVectors(this.right, this.forward).normalize();
      }
    }

    // Solve chassis dynamic vertical heave, pitch, and roll from actual 4-wheel suspension forces
    // Inertial G-forces (excluding gravity slope so level steady-state pitch/roll is driven by accel/cornering)
    const inertialLongAccel = (sumFx - gravLong) / mass;
    const inertialLatAccel = (sumFy - gravLat) / mass;

    const gFilter = 1 - Math.exp(-14 * dt);
    this.longitudinalG += (inertialLongAccel / GRAVITY - this.longitudinalG) * gFilter;
    this.lateralG += (inertialLatAccel / GRAVITY - this.lateralG) * gFilter;

    // Heave dynamics
    const netVertForce =
      wheelForcesTotal[0] +
      wheelForcesTotal[1] +
      wheelForcesTotal[2] +
      wheelForcesTotal[3] -
      mass * GRAVITY;
    const heaveAccel = (netVertForce - mass * roadVertAccel * 0.85 - aeroDownforce * 0.35) / mass;
    this.heaveVel = (this.heaveVel + heaveAccel * dt) * Math.exp(-4.5 * dt);
    this.heaveM = clamp(this.heaveM + this.heaveVel * dt, -0.11, 0.12);

    // Pitch dynamics (nose dive under braking, rear squat under acceleration)
    const pitchMomentScale = 1.65; // tactile visual pitch expression while remaining taut
    const pitchInertialTorque = mass * inertialLongAccel * spec.cgHeightM * pitchMomentScale;
    const pitchRestoringTorque =
      (springDamperF[0] - staticWeightFront) * frontZ +
      (springDamperF[1] - staticWeightFront) * frontZ +
      (springDamperF[2] - staticWeightRear) * -rearZ +
      (springDamperF[3] - staticWeightRear) * -rearZ;
    const I_pitch = mass * spec.wheelbaseM * spec.wheelbaseM * 0.24;
    const pitchAccel = (pitchInertialTorque + pitchRestoringTorque) / I_pitch;
    this.pitchVel = (this.pitchVel + pitchAccel * dt) * Math.exp(-5.0 * dt);
    this.pitchRad = clamp(this.pitchRad + this.pitchVel * dt, -0.075, 0.068);

    // Roll dynamics (body leans outward in corners, governed by springs + ARBs)
    const rollMomentScale = 1.65;
    const rollInertialTorque = -mass * inertialLatAccel * spec.cgHeightM * rollMomentScale;
    const rollRestoringTorque =
      (wheelForcesTotal[0] - staticWeightFront) * halfTrack +
      (wheelForcesTotal[1] - staticWeightFront) * -halfTrack +
      (wheelForcesTotal[2] - staticWeightRear) * halfTrack +
      (wheelForcesTotal[3] - staticWeightRear) * -halfTrack;
    const I_roll = mass * spec.trackWidthM * spec.trackWidthM * 0.22;
    const rollAccel = (rollInertialTorque + rollRestoringTorque) / I_roll;
    this.rollVel = (this.rollVel + rollAccel * dt) * Math.exp(-5.2 * dt);
    this.rollRad = clamp(this.rollRad + this.rollVel * dt, -0.095, 0.095);

    // Couple chassis vertical position cleanly to exact road elevation + dynamic heave
    this.position.y = nextGround.groundY + this.heaveM;

    // Guard against any numerical NaN (defensive invariant)
    if (!Number.isFinite(this.position.x) || !Number.isFinite(this.position.y) || !Number.isFinite(this.position.z)) {
      this.resetToRoad(0);
      return;
    }

    // Recompute final chassis quaternion & telemetry
    this.rebuildQuaternion();

    // Update wheel worldPos to post-step coordinates for accurate smoke/skid placement
    for (let i = 0; i < 4; i++) {
      const [latPos, longPos] = wheelCoords[i];
      const w = this.wheels[i];
      w.worldPos
        .copy(this.position)
        .addScaledVector(this.right, latPos)
        .addScaledVector(this.forward, longPos);
      w.worldPos.y = wheelGroundResults[i].groundY;
    }

    // Smooth total slip & drift flag
    this.totalSlip += (slipAccum - this.totalSlip) * (1 - Math.exp(-14 * dt));
    const finalSlipAngle = newSpeed > 4 ? Math.atan2(vLat, Math.max(Math.abs(vLong), 2.0)) : 0;
    this.isDrifting = newSpeed > 7.5 && Math.abs(finalSlipAngle) > 0.165;

    this.syncTelemetry(rawThrottle, rawBrake);
  }

  private triggerShift(newGear: number, vLong: number): void {
    const oldGear = this.gear;
    if (newGear === oldGear) return;

    this.gear = newGear;
    this.shiftTimer = 0.085;
    this.shiftCooldown = 0.28;

    // Sport downshift rev-match + exhaust crackle pop!
    if (newGear < oldGear && newGear >= 1) {
      const targetRatio = this.spec.gearRatios[newGear - 1] * this.spec.finalDrive;
      const revMatchRpm = (Math.max(0, vLong) / WHEEL_RADIUS) * targetRatio * (60 / (2 * Math.PI));
      this.rpm = clamp(Math.max(this.rpm + 650, revMatchRpm * 1.04), this.spec.idleRpm, this.spec.redlineRpm);
      if (this.rpm > this.spec.redlineRpm * 0.44 && this.popCooldown <= 0) {
        this.shiftPopTrigger += 1;
        this.popCooldown = 0.22;
      }
    }
  }

  private syncTelemetry(throttle: number, brake: number): void {
    const speedMps = this.velocity.length();
    const t = this.telemetry;

    t.speedMps = speedMps;
    t.speedMph = speedMps * 2.23693629;
    t.rpm = this.rpm;
    t.redlineRpm = this.spec.redlineRpm;
    t.gear = this.gear;
    t.throttle = throttle;
    t.brake = brake;
    t.steerAngle = this.steerAngleRad;
    t.lateralG = this.lateralG;
    t.longitudinalG = this.longitudinalG;
    t.pitchRad = this.pitchRad;
    t.rollRad = this.rollRad;
    t.heaveM = this.heaveM;
    t.surface = this.surface;
    t.inTunnel = this.inTunnel;
    t.tunnelFactor = this.tunnelFactor;
    t.onBridge = this.onBridge;
    t.progress01 = this.spline.totalLength > 0 ? this.roadS / this.spline.totalLength : 0;
    t.distanceKm = this.distanceKm;
    t.headingRad = Math.atan2(this.forward.x, this.forward.z);
    t.isDrifting = this.isDrifting;
    t.absActive = this.absActive;
    t.tcsActive = this.tcsActive;
    t.shiftPopTrigger = this.shiftPopTrigger;
    t.turboSpool = this.turboSpool;
    t.totalSlip = this.totalSlip;

    for (let i = 0; i < 4; i++) {
      const src = this.wheels[i];
      const dst = t.wheels[i];
      dst.name = WHEEL_NAMES[i];
      dst.compression = src.compressionNorm;
      dst.loadNormalized = src.loadNormalized;
      dst.slipRatio = src.slipRatio;
      dst.slipAngleRad = src.slipAngleRad;
      dst.surface = src.surface;
      dst.skidIntensity = src.skidIntensity;
      dst.steerAngleRad = src.steerAngleRad;
      dst.spinAngleRad = src.spinAngleRad;
      dst.brakeTemp = src.brakeTemp;
      dst.worldPos[0] = src.worldPos.x;
      dst.worldPos[1] = src.worldPos.y;
      dst.worldPos[2] = src.worldPos.z;
    }
  }
}
