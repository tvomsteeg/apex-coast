import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';

import './ui/styles.css';

import type {
  AssistMode,
  CameraMode,
  CarId,
  ControlScheme,
  GameSettings,
  RouteId,
  SingleRouteId,
  TimeOfDayId,
  TrafficDensity,
  TransmissionMode,
  VehicleTelemetry,
} from './types';
import { CARS } from './config/cars';
import { GRAND_TOUR_STAGES, ROUTES } from './config/routes';
import { ATMOSPHERE_PRESETS } from './config/atmosphere';
import { getRouteSpline } from './world/RouteGenerators';
import type { RoadSpline } from './world/RoadSpline';
import { createProceduralTextures, type ProceduralTextureSet } from './world/ProceduralTextures';
import { createSkyMaterial, updateSkyMaterial } from './world/Shaders';
import { WorldBuilder } from './world/WorldBuilder';
import { TrafficManager } from './world/TrafficManager';
import { VehiclePhysics } from './physics/VehiclePhysics';
import { VehicleMesh } from './physics/VehicleMesh';
import { SoundEngine } from './audio/SoundEngine';
import { EffectsManager } from './fx/EffectsManager';
import { CameraController } from './fx/CameraController';
import { InputManager } from './ui/InputManager';
import { HUDManager } from './ui/HUDManager';

declare global {
  interface Window {
    __APEX_COAST__?: {
      getState: () => {
        routeId: RouteId;
        activeStage: SingleRouteId;
        carId: CarId;
        timeOfDay: TimeOfDayId;
        cameraMode: CameraMode;
        qualityTier: 'high' | 'medium' | 'low';
        fps: number;
        speedMph: number;
        gear: number;
        rpm: number;
        roadS: number;
        progress01: number;
        geometries: number;
        textures: number;
        drawCalls: number;
      };
      selectRoute: (id: RouteId) => void;
      selectCar: (id: CarId) => void;
      selectTod: (id: TimeOfDayId) => void;
      setCamera: (mode: CameraMode) => void;
      startDrive: () => void;
    };
  }
}

class ApexCoastApp {
  private readonly canvas: HTMLCanvasElement;
  private readonly hudRoot: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly fog: THREE.FogExp2;

  private readonly sunLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly pmremGenerator: THREE.PMREMGenerator;
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;
  private readonly pmremScene: THREE.Scene;
  private readonly pmremSkyMat: THREE.ShaderMaterial;

  private composer: EffectComposer | null = null;
  private bloomPass: UnrealBloomPass | null = null;
  private usePostProcessing = true;

  private readonly textures: ProceduralTextureSet;
  private world: WorldBuilder | null = null;
  private traffic: TrafficManager | null = null;
  private spline!: RoadSpline;

  private readonly physics: VehiclePhysics;
  private readonly vehicleMesh: VehicleMesh;
  private readonly sound: SoundEngine;
  private readonly fx: EffectsManager;
  private readonly camCtrl: CameraController;
  private readonly input: InputManager;
  private readonly hud: HUDManager;

  private settings: GameSettings;
  private activeStageId: SingleRouteId = 'big-sur';
  private tourStageIndex = 0;
  private tourStageDrivenMeters = 0;
  private tourTransitionTimer = 0;
  private tourTransitionOverlay: HTMLDivElement;

  private prePhotoCameraMode: CameraMode = 'chase';
  private isStarted = false;
  private rafId = 0;
  private lastTimeMs = 0;
  private elapsedSec = 0;
  private physicsAccumulator = 0;
  private readonly FIXED_DT = 1 / 120;

  // Adaptive quality scaler state
  private frameTimes: number[] = [];
  private qualityCooldown = 4.0;
  private readonly sunDirection = new THREE.Vector3(0.4, 0.4, 0.8);
  private readonly tmpVec = new THREE.Vector3();

  constructor() {
    this.canvas = document.getElementById('game-canvas') as HTMLCanvasElement;
    this.hudRoot = document.getElementById('hud-root') as HTMLElement;

    // Default hero experience: Big Sur at Golden Hour in the Apex GT
    this.settings = {
      routeId: 'big-sur',
      carId: 'apex-gt',
      timeOfDay: 'golden-hour',
      assistMode: 'sport',
      controlScheme: 'slider',
      cameraMode: 'chase',
      trafficDensity: 'light',
      transmission: 'auto',
      muted: false,
      volume: 0.72,
      fpsEstimate: 60,
      qualityTier: 'high',
    };

    // WebGL2 Renderer tuned for mobile Safari/Chrome & desktop
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: 'high-performance',
      stencil: false,
      depth: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.setSize(window.innerWidth, window.innerHeight, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = ATMOSPHERE_PRESETS[this.settings.timeOfDay].exposure;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    // Scene & Camera
    this.scene = new THREE.Scene();
    const initPreset = ATMOSPHERE_PRESETS[this.settings.timeOfDay];
    this.fog = new THREE.FogExp2(initPreset.fogColor, ROUTES['big-sur'].fogDensity);
    this.scene.fog = this.fog;

    this.camera = new THREE.PerspectiveCamera(
      58,
      window.innerWidth / Math.max(1, window.innerHeight),
      0.22,
      6800
    );

    // Physical lighting
    this.hemiLight = new THREE.HemisphereLight(
      initPreset.ambientSkyColor,
      initPreset.ambientGroundColor,
      initPreset.ambientIntensity
    );
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(initPreset.sunColor, initPreset.sunIntensity);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(1024, 1024);
    this.sunLight.shadow.camera.near = 2;
    this.sunLight.shadow.camera.far = 140;
    const shadowBound = 24;
    this.sunLight.shadow.camera.left = -shadowBound;
    this.sunLight.shadow.camera.right = shadowBound;
    this.sunLight.shadow.camera.top = shadowBound;
    this.sunLight.shadow.camera.bottom = -shadowBound;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.02;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    // Procedural PMREM environment setup (tiny sky sphere baked on TOD change)
    this.pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    this.pmremGenerator.compileEquirectangularShader();
    this.pmremScene = new THREE.Scene();
    this.pmremSkyMat = createSkyMaterial(initPreset);
    const pmremDome = new THREE.Mesh(new THREE.SphereGeometry(20, 24, 16), this.pmremSkyMat);
    this.pmremScene.add(pmremDome);

    // Selective Bloom Composer (safe fallback if WebGL context has limits)
    this.initPostProcessing();

    // Shared procedural PBR textures (< 20MB VRAM)
    this.textures = createProceduralTextures();

    // Initialize initial route spline & core engines
    this.spline = getRouteSpline(this.activeStageId);
    this.physics = new VehiclePhysics(CARS[this.settings.carId], this.spline);
    this.physics.setAssistMode(this.settings.assistMode);
    this.physics.setTransmission(this.settings.transmission);

    this.vehicleMesh = new VehicleMesh(CARS[this.settings.carId]);
    this.scene.add(this.vehicleMesh.root);

    this.sound = new SoundEngine();
    this.sound.setCarSoundType(CARS[this.settings.carId].engineSoundType);
    this.sound.setVolume(this.settings.volume);

    this.fx = new EffectsManager(this.scene, this.renderer, this.camera);
    this.scene.add(this.fx.group);

    this.camCtrl = new CameraController(this.camera, this.canvas);
    this.camCtrl.setMode(this.settings.cameraMode);

    this.input = new InputManager(
      () => {
        this.sound.unlock();
      },
      (action) => this.handleShortcut(action)
    );

    // Coastal mist overlay for seamless Grand Pacific Tour stage transitions
    this.tourTransitionOverlay = document.createElement('div');
    this.tourTransitionOverlay.className = 'tour-mist-overlay';
    document.getElementById('app')?.appendChild(this.tourTransitionOverlay);

    // Build initial world & atmosphere
    this.loadStage(this.activeStageId, true);
    this.applyTimeOfDay(this.settings.timeOfDay);

    // Create mobile-first glassmorphic HUD
    this.hud = new HUDManager(this.hudRoot, this.input, this.settings, {
      onStartDrive: () => {
        this.isStarted = true;
        this.sound.unlock();
      },
      onSelectRoute: (id) => this.selectRoute(id),
      onSelectCar: (id) => this.selectCar(id),
      onSelectTimeOfDay: (id) => this.applyTimeOfDay(id),
      onSelectAssistMode: (mode) => this.selectAssist(mode),
      onSelectControlScheme: (scheme) => {
        void this.selectControls(scheme);
      },
      onSelectTraffic: (density) => this.selectTraffic(density),
      onSelectTransmission: (mode) => this.selectTransmission(mode),
      onToggleMute: () => this.toggleMute(),
      onVolumeChange: (v) => this.setVolume(v),
      onCycleCamera: () => this.cycleCamera(),
      onTogglePhotoMode: () => this.togglePhotoMode(),
      onResetCar: () => this.resetToRoad(),
    });

    // Resize listener
    window.addEventListener('resize', this.handleResize);
    window.addEventListener('orientationchange', this.handleResize);

    // Expose safe diagnostic/test handle
    window.__APEX_COAST__ = {
      getState: () => {
        const t = this.physics.getTelemetry();
        return {
          routeId: this.settings.routeId,
          activeStage: this.activeStageId,
          carId: this.settings.carId,
          timeOfDay: this.settings.timeOfDay,
          cameraMode: this.settings.cameraMode,
          qualityTier: this.settings.qualityTier,
          fps: Math.round(this.settings.fpsEstimate),
          speedMph: Math.round(t.speedMph),
          gear: t.gear,
          rpm: Math.round(t.rpm),
          roadS: Math.round(this.physics.roadS),
          progress01: Number(t.progress01.toFixed(3)),
          geometries: this.renderer.info.memory.geometries,
          textures: this.renderer.info.memory.textures,
          drawCalls: this.renderer.info.render.calls,
        };
      },
      selectRoute: (id) => this.selectRoute(id),
      selectCar: (id) => this.selectCar(id),
      selectTod: (id) => this.applyTimeOfDay(id),
      setCamera: (mode) => {
        this.settings.cameraMode = mode;
        this.camCtrl.setMode(mode);
        this.hud.setPhotoMode(mode === 'photo');
        this.hud.syncSettings(this.settings);
      },
      startDrive: () => {
        this.isStarted = true;
        this.sound.unlock();
        const splash = document.getElementById('splash-overlay');
        if (splash) splash.classList.add('is-hidden');
      },
    };

    // Start render loop
    this.lastTimeMs = performance.now();
    this.rafId = requestAnimationFrame(this.loop);
  }

  private initPostProcessing(): void {
    try {
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      const composer = new EffectComposer(this.renderer);
      const renderPass = new RenderPass(this.scene, this.camera);
      const bloomPass = new UnrealBloomPass(
        new THREE.Vector2(Math.floor(w * 0.5), Math.floor(h * 0.5)),
        ATMOSPHERE_PRESETS[this.settings.timeOfDay].bloomStrength,
        0.45,
        0.86
      );
      const outputPass = new OutputPass();
      composer.addPass(renderPass);
      composer.addPass(bloomPass);
      composer.addPass(outputPass);
      this.composer = composer;
      this.bloomPass = bloomPass;
      this.usePostProcessing = true;
    } catch {
      this.composer = null;
      this.bloomPass = null;
      this.usePostProcessing = false;
    }
  }

  private computeSunDirection(presetId: TimeOfDayId): THREE.Vector3 {
    const preset = ATMOSPHERE_PRESETS[presetId];
    const elev = THREE.MathUtils.degToRad(preset.sunElevationDeg);
    const azim = THREE.MathUtils.degToRad(preset.sunAzimuthDeg);
    const cosE = Math.cos(elev);
    return this.sunDirection.set(
      Math.sin(azim) * cosE,
      Math.sin(elev),
      Math.cos(azim) * cosE
    ).normalize();
  }

  private bakeEnvironmentMap(presetId: TimeOfDayId): void {
    const preset = ATMOSPHERE_PRESETS[presetId];
    const sunDir = this.computeSunDirection(presetId);
    updateSkyMaterial(this.pmremSkyMat, preset, sunDir);

    const prevEnv = this.envRenderTarget;
    this.envRenderTarget = this.pmremGenerator.fromScene(this.pmremScene, 0.04);
    this.scene.environment = this.envRenderTarget.texture;
    if (prevEnv) {
      prevEnv.dispose();
    }
  }

  private applyTimeOfDay(tod: TimeOfDayId): void {
    this.settings.timeOfDay = tod;
    const preset = ATMOSPHERE_PRESETS[tod];
    const sunDir = this.computeSunDirection(tod);

    this.sunLight.color.set(preset.sunColor);
    this.sunLight.intensity = preset.sunIntensity;
    this.hemiLight.color.set(preset.ambientSkyColor);
    this.hemiLight.groundColor.set(preset.ambientGroundColor);
    this.hemiLight.intensity = preset.ambientIntensity;

    const routeMeta = ROUTES[this.activeStageId];
    this.fog.color.set(preset.fogColor);
    this.fog.density = routeMeta.fogDensity * preset.fogDensityScale;
    this.renderer.toneMappingExposure = preset.exposure;

    if (this.bloomPass) {
      this.bloomPass.strength = preset.bloomStrength;
    }

    if (this.world) {
      this.world.applyAtmosphere(preset, sunDir);
    }

    this.bakeEnvironmentMap(tod);
    this.hud?.syncSettings(this.settings);
  }

  private loadStage(stageId: SingleRouteId, resetCar = true, preserveSpeedMps = 0): void {
    this.activeStageId = stageId;

    // Clean GPU disposal of previous route & traffic
    if (this.world) {
      this.scene.remove(this.world.group);
      this.world.dispose();
      this.world = null;
    }
    if (this.traffic) {
      this.scene.remove(this.traffic.group);
      this.traffic.dispose();
      this.traffic = null;
    }
    this.fx.clearSkids();

    const spline = getRouteSpline(stageId);
    this.spline = spline;
    const preset = ATMOSPHERE_PRESETS[this.settings.timeOfDay];
    const sunDir = this.computeSunDirection(this.settings.timeOfDay);

    this.world = new WorldBuilder(stageId, spline, preset, this.textures);
    this.world.applyAtmosphere(preset, sunDir);
    this.scene.add(this.world.group);

    this.traffic = new TrafficManager(spline);
    this.traffic.setDensity(this.settings.trafficDensity);
    this.scene.add(this.traffic.group);

    // Update fog & ambient audio for this route
    const meta = ROUTES[stageId];
    this.fog.density = meta.fogDensity * preset.fogDensityScale;
    this.sound.setAmbientType(meta.ambientType);

    if (resetCar) {
      this.physics.setSpline(spline, 0, meta.roadWidth * 0.22);
      if (preserveSpeedMps > 5) {
        const pose = this.physics.getChassisPose();
        this.physics.velocity.copy(pose.forward).multiplyScalar(preserveSpeedMps);
      }
      const pose = this.physics.getChassisPose();
      this.camCtrl.snapToCar(pose.position, pose.quaternion);
    }
  }

  private selectRoute(routeId: RouteId): void {
    this.settings.routeId = routeId;
    this.tourStageDrivenMeters = 0;

    let targetStage: SingleRouteId;
    if (routeId === 'grand-pacific-tour') {
      this.tourStageIndex = 0;
      targetStage = GRAND_TOUR_STAGES[0];
    } else {
      targetStage = routeId;
    }

    const defaultTod = ROUTES[routeId].defaultTod;
    this.settings.timeOfDay = defaultTod;
    this.loadStage(targetStage, true);
    this.applyTimeOfDay(defaultTod);
    this.hud.syncSettings(this.settings);

    const routeMeta = ROUTES[routeId];
    this.hud.showToast(routeMeta.name, routeMeta.region);
  }

  private selectCar(carId: CarId): void {
    this.settings.carId = carId;
    const spec = CARS[carId];
    this.physics.setCar(spec);
    this.vehicleMesh.setCar(spec);
    this.sound.setCarSoundType(spec.engineSoundType);
    this.hud.syncSettings(this.settings);
    this.hud.showToast(spec.name, spec.subtitle);
  }

  private selectAssist(mode: AssistMode): void {
    this.settings.assistMode = mode;
    this.physics.setAssistMode(mode);
    this.hud.syncSettings(this.settings);
    const label = mode === 'touring' ? 'Touring Assist' : mode === 'sport' ? 'Sport Mode' : 'Pure / Drift';
    this.hud.showToast(label, 'Driving dynamics updated');
  }

  private async selectControls(scheme: ControlScheme): Promise<void> {
    if (scheme === 'gyro') {
      const ok = await this.input.requestGyroPermission();
      if (!ok) {
        this.hud.showToast('Gyroscope Unavailable', 'Using Analog Thumb Slider instead');
        this.settings.controlScheme = 'slider';
        this.input.setControlScheme('slider');
        this.hud.syncSettings(this.settings);
        return;
      }
    }
    this.settings.controlScheme = scheme;
    this.input.setControlScheme(scheme);
    this.hud.syncSettings(this.settings);
  }

  private selectTraffic(density: TrafficDensity): void {
    this.settings.trafficDensity = density;
    this.traffic?.setDensity(density);
    this.hud.syncSettings(this.settings);
  }

  private selectTransmission(mode: TransmissionMode): void {
    this.settings.transmission = mode;
    this.physics.setTransmission(mode);
    this.hud.syncSettings(this.settings);
  }

  private toggleMute(): void {
    this.settings.muted = !this.settings.muted;
    this.sound.setMuted(this.settings.muted);
    this.hud.syncSettings(this.settings);
  }

  private setVolume(v: number): void {
    this.settings.volume = v;
    this.sound.setVolume(v);
    this.hud.syncSettings(this.settings);
  }

  private cycleCamera(): void {
    if (this.settings.cameraMode === 'photo') {
      this.togglePhotoMode();
      return;
    }
    const order: CameraMode[] = ['chase', 'sport', 'hood'];
    const idx = order.indexOf(this.settings.cameraMode);
    const next = order[(idx + 1) % order.length];
    this.settings.cameraMode = next;
    this.camCtrl.setMode(next);
    this.hud.syncSettings(this.settings);
    const names: Record<CameraMode, string> = {
      chase: 'Dynamic Chase Cam',
      sport: 'Close Sport Cam',
      hood: 'Hood / Bonnet Cam',
      photo: 'Photo Mode',
    };
    this.hud.showToast(names[next]);
  }

  private togglePhotoMode(): void {
    if (this.settings.cameraMode === 'photo') {
      this.settings.cameraMode = this.prePhotoCameraMode;
      this.camCtrl.setMode(this.prePhotoCameraMode);
      this.hud.setPhotoMode(false);
    } else {
      this.prePhotoCameraMode = this.settings.cameraMode;
      this.settings.cameraMode = 'photo';
      this.camCtrl.setMode('photo');
      this.hud.setPhotoMode(true);
    }
    this.hud.syncSettings(this.settings);
  }

  private resetToRoad(): void {
    this.physics.resetToRoad(0);
    const pose = this.physics.getChassisPose();
    this.camCtrl.snapToCar(pose.position, pose.quaternion);
    this.hud.showToast('Reset to Road');
  }

  private handleShortcut(action: 'camera' | 'photo' | 'reset' | 'shiftUp' | 'shiftDown'): void {
    switch (action) {
      case 'camera':
        this.cycleCamera();
        break;
      case 'photo':
        this.togglePhotoMode();
        break;
      case 'reset':
        this.resetToRoad();
        break;
      case 'shiftUp':
        this.input.triggerShift(1);
        break;
      case 'shiftDown':
        this.input.triggerShift(-1);
        break;
    }
  }

  private handleResize = (): void => {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();

    const maxDpr =
      this.settings.qualityTier === 'high'
        ? 1.5
        : this.settings.qualityTier === 'medium'
          ? 1.25
          : 1.0;
    const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);

    if (this.composer) {
      this.composer.setPixelRatio(dpr);
      this.composer.setSize(w, h);
    }
    if (this.bloomPass) {
      this.bloomPass.resolution.set(Math.floor(w * 0.5), Math.floor(h * 0.5));
    }
  };

  private updateAdaptiveQuality(frameDt: number): void {
    if (frameDt <= 0.0005 || frameDt > 0.25) return;
    this.frameTimes.push(frameDt);
    if (this.frameTimes.length > 75) {
      this.frameTimes.shift();
    }

    let sum = 0;
    for (let i = 0; i < this.frameTimes.length; i++) sum += this.frameTimes[i];
    const avgDt = sum / this.frameTimes.length;
    this.settings.fpsEstimate = 1 / Math.max(0.008, avgDt);

    this.qualityCooldown -= frameDt;
    if (this.qualityCooldown > 0 || this.frameTimes.length < 45) return;

    const fps = this.settings.fpsEstimate;
    let nextTier = this.settings.qualityTier;
    if (fps < 44 && nextTier === 'high') {
      nextTier = 'medium';
    } else if (fps < 36 && nextTier === 'medium') {
      nextTier = 'low';
    } else if (fps > 57 && nextTier === 'low') {
      nextTier = 'medium';
    } else if (fps > 58 && nextTier === 'medium') {
      nextTier = 'high';
    }

    if (nextTier !== this.settings.qualityTier) {
      this.settings.qualityTier = nextTier;
      this.qualityCooldown = 5.0;
      this.applyQualityTier(nextTier);
    }
  }

  private applyQualityTier(tier: 'high' | 'medium' | 'low'): void {
    this.fx.setQualityTier(tier);
    const shadowSize = tier === 'high' ? 1024 : tier === 'medium' ? 512 : 512;
    this.sunLight.castShadow = tier !== 'low';
    if (this.sunLight.shadow.mapSize.x !== shadowSize) {
      this.sunLight.shadow.mapSize.set(shadowSize, shadowSize);
      this.sunLight.shadow.map?.dispose();
      this.sunLight.shadow.map = null;
    }
    this.usePostProcessing = tier !== 'low' && this.composer !== null;
    this.handleResize();
  }

  private checkGrandPacificTour(dt: number, telemetry: VehicleTelemetry): void {
    if (this.settings.routeId !== 'grand-pacific-tour') return;

    this.tourStageDrivenMeters += Math.abs(telemetry.speedMps) * dt;

    // Trigger mist tunnel transition after completing a scenic stage (~7.8 km or progress wrap)
    const readyToAdvance =
      this.tourTransitionTimer <= 0 &&
      this.tourStageDrivenMeters > 2600 &&
      telemetry.progress01 > 0.92;

    if (readyToAdvance) {
      this.tourTransitionTimer = 1.6;
      this.tourTransitionOverlay.classList.add('active');
    }

    if (this.tourTransitionTimer > 0) {
      const prevTimer = this.tourTransitionTimer;
      this.tourTransitionTimer -= dt;
      // Swap stage right at peak mist opacity (0.8s)
      if (prevTimer > 0.8 && this.tourTransitionTimer <= 0.8) {
        this.tourStageIndex = (this.tourStageIndex + 1) % GRAND_TOUR_STAGES.length;
        const nextStage = GRAND_TOUR_STAGES[this.tourStageIndex];
        this.tourStageDrivenMeters = 0;
        const carrySpeed = Math.max(24, Math.min(48, telemetry.speedMps));
        this.loadStage(nextStage, true, carrySpeed);
        const stageMeta = ROUTES[nextStage];
        this.hud.showToast(
          `Stage ${this.tourStageIndex + 1}/3 · ${stageMeta.shortName}`,
          stageMeta.region
        );
      }
      if (this.tourTransitionTimer <= 0) {
        this.tourTransitionOverlay.classList.remove('active');
      }
    }
  }

  private loop = (nowMs: number): void => {
    this.rafId = requestAnimationFrame(this.loop);

    const rawDt = (nowMs - this.lastTimeMs) / 1000;
    this.lastTimeMs = nowMs;
    const frameDt = Math.min(0.05, Math.max(0.001, rawDt));
    this.elapsedSec += frameDt;

    this.updateAdaptiveQuality(frameDt);

    const paused = this.settings.cameraMode === 'photo';
    const preset = ATMOSPHERE_PRESETS[this.settings.timeOfDay];

    // Fixed 120 Hz physics accumulator
    let telemetry: VehicleTelemetry = this.physics.getTelemetry();
    if (!paused) {
      const inputState = this.input.getInput(frameDt);
      // Keep car parked cleanly on the scenic overlook before player hits DRIVE
      const effectiveInput = this.isStarted
        ? inputState
        : { steer: 0, throttle: 0, brake: 0, handbrake: true, shiftUp: false, shiftDown: false };

      this.physicsAccumulator = Math.min(this.physicsAccumulator + frameDt, 0.06);
      while (this.physicsAccumulator >= this.FIXED_DT) {
        telemetry = this.physics.step(this.FIXED_DT, effectiveInput);
        this.physicsAccumulator -= this.FIXED_DT;
      }
    }

    const pose = this.physics.getChassisPose();
    const headlightsOn = preset.headlightsOn || telemetry.tunnelFactor > 0.22;

    // Update scenic AI traffic & handle gentle bump separation
    if (this.traffic && !paused) {
      const hitInfo = this.traffic.update(frameDt, this.physics.roadS, pose.position, headlightsOn);
      if (hitInfo && hitInfo.hit) {
        this.physics.position.addScaledVector(hitInfo.pushDir, 0.45);
        this.physics.velocity.multiplyScalar(0.74);
        this.physics.velocity.addScaledVector(hitInfo.pushDir, 5.5);
      }
    }

    // Update sculpted hero car mesh
    this.vehicleMesh.updateFromTelemetry(
      pose,
      telemetry,
      headlightsOn,
      this.envRenderTarget?.texture ?? null
    );

    // Update directional sun shadow frustum to tightly track the car
    this.tmpVec.copy(pose.position).addScaledVector(this.sunDirection, 58);
    this.sunLight.position.copy(this.tmpVec);
    this.sunLight.target.position.copy(pose.position);
    this.sunLight.target.updateMatrixWorld();

    // Update camera (chase / sport / hood / photo orbit)
    this.camCtrl.update(frameDt, pose.position, pose.quaternion, telemetry);

    // Update world shaders (ocean waves, sky dome, asphalt headlight cones & brake glow)
    if (this.world) {
      const brakeGlow = telemetry.brake > 0.05 ? Math.min(1, 0.35 + telemetry.brake * 0.65) : headlightsOn ? 0.28 : 0.0;
      this.world.update(
        this.elapsedSec,
        this.camera.position,
        pose.position,
        pose.forward,
        brakeGlow,
        headlightsOn,
        preset,
        this.sunDirection
      );
    }

    // Update visual FX (skids, dust/mist, wind streaks, sun lens flare, tunnel exposure adaptation)
    this.fx.update(frameDt, telemetry, pose.position, pose.forward, this.sunDirection, preset, paused);

    // Update procedural Web Audio engine
    this.sound.update(telemetry, frameDt, paused || !this.isStarted);

    // Check Grand Pacific Tour progression
    this.checkGrandPacificTour(frameDt, telemetry);

    // Update HUD telemetry
    const tourLabel =
      this.settings.routeId === 'grand-pacific-tour'
        ? `STAGE ${this.tourStageIndex + 1}/3 · ${ROUTES[this.activeStageId].shortName}`
        : undefined;
    this.hud.updateTelemetry(telemetry, this.settings, tourLabel);

    // Render frame (with selective bloom when active)
    if (this.usePostProcessing && this.composer) {
      this.composer.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
  };
}

// Bootstrap once DOM is ready
window.addEventListener('DOMContentLoaded', () => {
  new ApexCoastApp();
});
