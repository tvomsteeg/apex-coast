export type RouteId =
  | 'highway-101'
  | 'big-sur'
  | 'pch-malibu'
  | 'amalfi-ss163'
  | 'stelvio-pass'
  | 'grand-pacific-tour';

export type SingleRouteId = Exclude<RouteId, 'grand-pacific-tour'>;

export type CarId = 'apex-gt' | 'pacifica-spider' | 'strada-rs';

export type TimeOfDayId =
  | 'golden-hour'
  | 'coastal-dawn'
  | 'high-noon'
  | 'pacific-sunset'
  | 'twilight-night';

export type AssistMode = 'touring' | 'sport' | 'pure';

export type ControlScheme = 'slider' | 'buttons' | 'gyro';

export type CameraMode = 'chase' | 'sport' | 'hood' | 'photo';

export type TrafficDensity = 'off' | 'light';

export type TransmissionMode = 'auto' | 'manual';

export type SurfaceType = 'asphalt' | 'damp' | 'paint' | 'gravel';

export interface CarSpec {
  id: CarId;
  name: string;
  subtitle: string;
  drivetrain: 'RWD' | 'AWD';
  engineLayout: 'RR' | 'FR' | 'F4';
  engineSoundType: 'flat6' | 'v8' | 'turbo4';
  massKg: number;
  weightDistributionFront: number; // 0..1
  wheelbaseM: number;
  trackWidthM: number;
  cgHeightM: number;
  dragCoeff: number;
  frontalAreaM2: number;
  downforceCoeff: number;
  peakPowerHp: number;
  peakTorqueNm: number;
  idleRpm: number;
  redlineRpm: number;
  maxRpm: number;
  gearRatios: number[]; // 6 forward gears
  finalDrive: number;
  reverseRatio: number;
  suspensionRestLength: number;
  springStiffnessFront: number;
  springStiffnessRear: number;
  damperBump: number;
  damperRebound: number;
  antiRollFront: number;
  antiRollRear: number;
  brakeForceMax: number;
  brakeBiasFront: number;
  tireGripFront: number;
  tireGripRear: number;
  paintHex: string;
  accentHex: string;
  interiorHex: string;
  caliperHex: string;
  openTop: boolean;
}

export interface RouteMetadata {
  id: RouteId;
  name: string;
  region: string;
  shortName: string;
  description: string;
  lengthKm: number;
  defaultTod: TimeOfDayId;
  hasOcean: boolean;
  oceanLevel: number;
  roadWidth: number;
  shoulderWidth: number;
  ambientType: 'coastal' | 'forest' | 'alpine';
  fogDensity: number;
  palette: {
    terrainLow: string;
    terrainMid: string;
    terrainHigh: string;
    cliffRock: string;
    foliagePrimary: string;
    foliageSecondary: string;
    oceanShallow: string;
    oceanDeep: string;
  };
}

export interface AtmospherePreset {
  id: TimeOfDayId;
  label: string;
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  sunColor: string;
  sunIntensity: number;
  ambientSkyColor: string;
  ambientGroundColor: string;
  ambientIntensity: number;
  fogColor: string;
  fogDensityScale: number;
  skyZenithColor: string;
  skyHorizonColor: string;
  sunHaloColor: string;
  turbidity: number;
  rayleigh: number;
  mieCoefficient: number;
  exposure: number;
  headlightsOn: boolean;
  bloomStrength: number;
  oceanSunGlint: number;
}

export interface ControlInput {
  steer: number; // -1 (left) .. +1 (right)
  throttle: number; // 0 .. 1
  brake: number; // 0 .. 1
  handbrake: boolean;
  shiftUp: boolean;
  shiftDown: boolean;
}

export interface WheelTelemetry {
  name: 'FL' | 'FR' | 'RL' | 'RR';
  compression: number; // 0..1 normalized travel
  loadNormalized: number; // 0..2
  slipRatio: number;
  slipAngleRad: number;
  surface: SurfaceType;
  skidIntensity: number; // 0..1
  steerAngleRad: number;
  spinAngleRad: number;
  brakeTemp: number; // 0..1
  worldPos: [number, number, number];
}

export interface VehicleTelemetry {
  speedMps: number;
  speedMph: number;
  rpm: number;
  redlineRpm: number;
  gear: number; // -1 reverse, 0 neutral, 1..6
  throttle: number;
  brake: number;
  steerAngle: number;
  lateralG: number;
  longitudinalG: number;
  pitchRad: number;
  rollRad: number;
  heaveM: number;
  surface: SurfaceType;
  inTunnel: boolean;
  tunnelFactor: number; // 0 open sky, 1 deep tunnel
  onBridge: boolean;
  progress01: number; // 0..1 along route
  distanceKm: number;
  headingRad: number;
  isDrifting: boolean;
  absActive: boolean;
  tcsActive: boolean;
  shiftPopTrigger: number; // increments on sport shift/lift-off
  turboSpool: number; // 0..1
  totalSlip: number; // 0..1
  wheels: [WheelTelemetry, WheelTelemetry, WheelTelemetry, WheelTelemetry];
}

export interface GameSettings {
  routeId: RouteId;
  carId: CarId;
  timeOfDay: TimeOfDayId;
  assistMode: AssistMode;
  controlScheme: ControlScheme;
  cameraMode: CameraMode;
  trafficDensity: TrafficDensity;
  transmission: TransmissionMode;
  muted: boolean;
  volume: number;
  fpsEstimate: number;
  qualityTier: 'high' | 'medium' | 'low';
}
