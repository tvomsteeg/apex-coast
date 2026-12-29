import * as THREE from 'three';
import type { AtmospherePreset, SurfaceType, VehicleTelemetry } from '../types';

type QualityTier = 'high' | 'medium' | 'low';

interface ParticleState {
  active: boolean;
  age: number;
  life: number;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  sizeStart: number;
  sizeEnd: number;
  alphaMax: number;
  color: THREE.Color;
}

interface WindStreak {
  angle: number;
  radius: number;
  z: number;
  length: number;
  speedScale: number;
}

const MAX_SKID_SEGMENTS = 1200;
const SKID_VERTS_PER_SEG = 6;
const MAX_PARTICLES = 320;
const MAX_WIND_STREAKS = 48;

const SKID_VERTEX_SHADER = /* glsl */ `
  attribute float aBirthTime;
  attribute float aIntensity;
  attribute float aSurface;
  uniform float uTime;
  uniform float uFadeDuration;
  varying float vAlpha;
  varying float vSurface;

  void main() {
    float age = max(0.0, uTime - aBirthTime);
    float lifeFade = 1.0 - smoothstep(uFadeDuration * 0.55, uFadeDuration, age);
    vAlpha = aIntensity * lifeFade;
    vSurface = aSurface;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const SKID_FRAGMENT_SHADER = /* glsl */ `
  varying float vAlpha;
  varying float vSurface;

  void main() {
    if (vAlpha <= 0.008) discard;
    vec3 asphaltColor = vec3(0.05, 0.055, 0.065);
    vec3 gravelColor = vec3(0.36, 0.30, 0.22);
    vec3 dampColor = vec3(0.03, 0.04, 0.055);
    vec3 col = asphaltColor;
    if (vSurface > 1.5) {
      col = dampColor;
    } else if (vSurface > 0.5) {
      col = gravelColor;
    }
    gl_FragColor = vec4(col, clamp(vAlpha * 0.68, 0.0, 0.72));
  }
`;

const PARTICLE_VERTEX_SHADER = /* glsl */ `
  attribute float aSize;
  attribute float aAlpha;
  attribute vec3 aColor;
  varying float vAlpha;
  varying vec3 vColor;

  void main() {
    vAlpha = aAlpha;
    vColor = aColor;
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float dist = max(1.5, -mvPosition.z);
    gl_PointSize = clamp((aSize * 290.0) / dist, 1.0, 128.0);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const PARTICLE_FRAGMENT_SHADER = /* glsl */ `
  varying float vAlpha;
  varying vec3 vColor;

  void main() {
    if (vAlpha <= 0.005) discard;
    vec2 uv = gl_PointCoord - vec2(0.5);
    float r = length(uv) * 2.0;
    if (r > 1.0) discard;
    float soft = pow(1.0 - r, 1.85);
    gl_FragColor = vec4(vColor, soft * vAlpha);
  }
`;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function createRadialGlowTexture(innerStop: string, midStop: string, size = 256): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size * 0.5;
    const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0.0, innerStop);
    grad.addColorStop(0.24, midStop);
    grad.addColorStop(0.58, 'rgba(255, 220, 170, 0.14)');
    grad.addColorStop(1.0, 'rgba(255, 200, 140, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createAnamorphicStreakTexture(width = 256, height = 64): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, width, height);
    const cx = width * 0.5;
    const cy = height * 0.5;
    const hGrad = ctx.createLinearGradient(0, cy, width, cy);
    hGrad.addColorStop(0.0, 'rgba(255, 232, 196, 0.0)');
    hGrad.addColorStop(0.25, 'rgba(255, 228, 190, 0.22)');
    hGrad.addColorStop(0.5, 'rgba(255, 250, 238, 0.85)');
    hGrad.addColorStop(0.75, 'rgba(255, 228, 190, 0.22)');
    hGrad.addColorStop(1.0, 'rgba(255, 232, 196, 0.0)');

    ctx.save();
    ctx.scale(1, height / width);
    const rGrad = ctx.createRadialGradient(cx, cx, 0, cx, cx, cx);
    rGrad.addColorStop(0.0, 'rgba(255, 252, 244, 0.95)');
    rGrad.addColorStop(0.3, 'rgba(255, 220, 175, 0.35)');
    rGrad.addColorStop(1.0, 'rgba(255, 200, 140, 0.0)');
    ctx.fillStyle = rGrad;
    ctx.fillRect(0, 0, width, width);
    ctx.restore();

    ctx.globalCompositeOperation = 'source-in';
    ctx.fillStyle = hGrad;
    ctx.fillRect(0, 0, width, height);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createGhostRingTexture(size = 128): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const half = size * 0.5;
    const grad = ctx.createRadialGradient(half, half, half * 0.25, half, half, half);
    grad.addColorStop(0.0, 'rgba(255, 220, 175, 0.03)');
    grad.addColorStop(0.62, 'rgba(255, 205, 145, 0.24)');
    grad.addColorStop(0.84, 'rgba(175, 215, 255, 0.16)');
    grad.addColorStop(1.0, 'rgba(160, 200, 255, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export class EffectsManager {
  public readonly group: THREE.Group;

  private readonly scene: THREE.Scene;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly camera: THREE.PerspectiveCamera;

  private qualityTier: QualityTier = 'high';
  private elapsedTime = 0;

  // Dynamic skid mark ring buffer
  private readonly skidGeo: THREE.BufferGeometry;
  private readonly skidMat: THREE.ShaderMaterial;
  private readonly skidMesh: THREE.Mesh;
  private readonly skidPositions: Float32Array;
  private readonly skidBirthTimes: Float32Array;
  private readonly skidIntensities: Float32Array;
  private readonly skidSurfaces: Float32Array;
  private skidSegmentCursor = 0;
  private activeSkidCap = MAX_SKID_SEGMENTS;
  private readonly prevWheelPos: THREE.Vector3[] = [];
  private readonly prevWheelRight: THREE.Vector3[] = [];
  private readonly prevWheelAlpha: number[] = [0, 0, 0, 0];
  private readonly hasPrevWheel: boolean[] = [false, false, false, false];

  // Dust / mist / tire smoke particle pool
  private readonly particleGeo: THREE.BufferGeometry;
  private readonly particleMat: THREE.ShaderMaterial;
  private readonly particlePoints: THREE.Points;
  private readonly particlePositions: Float32Array;
  private readonly particleSizes: Float32Array;
  private readonly particleAlphas: Float32Array;
  private readonly particleColors: Float32Array;
  private readonly particles: ParticleState[] = [];
  private particleCursor = 0;
  private activeParticleCap = MAX_PARTICLES;
  private emitAccum: number[] = [0, 0, 0, 0];

  // High-speed peripheral wind streaks
  private readonly windGroup: THREE.Group;
  private readonly windGeo: THREE.BufferGeometry;
  private readonly windMat: THREE.LineBasicMaterial;
  private readonly windLines: THREE.LineSegments;
  private readonly windPositions: Float32Array;
  private readonly windStreaks: WindStreak[] = [];
  private activeWindCount = MAX_WIND_STREAKS;

  // Sun & anamorphic lens flare sprites
  private readonly flareGroup: THREE.Group;
  private readonly sunHaloTex: THREE.CanvasTexture;
  private readonly sunStreakTex: THREE.CanvasTexture;
  private readonly ghostRingTex: THREE.CanvasTexture;
  private readonly sunHaloSprite: THREE.Sprite;
  private readonly sunStreakSprite: THREE.Sprite;
  private readonly ghostSpriteA: THREE.Sprite;
  private readonly ghostSpriteB: THREE.Sprite;

  // Dynamic tunnel exposure adaptation
  private adaptedLight = 1.0;
  private currentExposure = 1.05;

  // Scratch vectors to avoid per-frame allocations
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();
  private readonly tmpVecD = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpSunDir = new THREE.Vector3();
  private readonly tmpCamForward = new THREE.Vector3();
  private readonly tmpColorA = new THREE.Color();
  private readonly tmpColorB = new THREE.Color();

  constructor(
    scene: THREE.Scene,
    renderer: THREE.WebGLRenderer,
    camera: THREE.PerspectiveCamera
  ) {
    this.scene = scene;
    this.renderer = renderer;
    this.camera = camera;
    this.group = new THREE.Group();
    this.group.name = 'apex-effects-group';

    for (let i = 0; i < 4; i++) {
      this.prevWheelPos.push(new THREE.Vector3());
      this.prevWheelRight.push(new THREE.Vector3(1, 0, 0));
    }

    // 1. Skid marks setup
    const totalSkidVerts = MAX_SKID_SEGMENTS * SKID_VERTS_PER_SEG;
    this.skidPositions = new Float32Array(totalSkidVerts * 3);
    this.skidBirthTimes = new Float32Array(totalSkidVerts);
    this.skidIntensities = new Float32Array(totalSkidVerts);
    this.skidSurfaces = new Float32Array(totalSkidVerts);

    this.skidGeo = new THREE.BufferGeometry();
    this.skidGeo.setAttribute('position', new THREE.BufferAttribute(this.skidPositions, 3));
    this.skidGeo.setAttribute('aBirthTime', new THREE.BufferAttribute(this.skidBirthTimes, 1));
    this.skidGeo.setAttribute('aIntensity', new THREE.BufferAttribute(this.skidIntensities, 1));
    this.skidGeo.setAttribute('aSurface', new THREE.BufferAttribute(this.skidSurfaces, 1));

    this.skidMat = new THREE.ShaderMaterial({
      vertexShader: SKID_VERTEX_SHADER,
      fragmentShader: SKID_FRAGMENT_SHADER,
      uniforms: {
        uTime: { value: 0 },
        uFadeDuration: { value: 24.0 },
      },
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
      side: THREE.DoubleSide,
    });

    this.skidMesh = new THREE.Mesh(this.skidGeo, this.skidMat);
    this.skidMesh.frustumCulled = false;
    this.skidMesh.renderOrder = 2;
    this.group.add(this.skidMesh);

    // 2. Shoulder dust / mist rooster-tails / smoke setup
    this.particlePositions = new Float32Array(MAX_PARTICLES * 3);
    this.particleSizes = new Float32Array(MAX_PARTICLES);
    this.particleAlphas = new Float32Array(MAX_PARTICLES);
    this.particleColors = new Float32Array(MAX_PARTICLES * 3);

    for (let i = 0; i < MAX_PARTICLES; i++) {
      this.particles.push({
        active: false,
        age: 0,
        life: 1,
        pos: new THREE.Vector3(),
        vel: new THREE.Vector3(),
        sizeStart: 0.4,
        sizeEnd: 1.8,
        alphaMax: 0.4,
        color: new THREE.Color('#c8b294'),
      });
    }

    this.particleGeo = new THREE.BufferGeometry();
    this.particleGeo.setAttribute('position', new THREE.BufferAttribute(this.particlePositions, 3));
    this.particleGeo.setAttribute('aSize', new THREE.BufferAttribute(this.particleSizes, 1));
    this.particleGeo.setAttribute('aAlpha', new THREE.BufferAttribute(this.particleAlphas, 1));
    this.particleGeo.setAttribute('aColor', new THREE.BufferAttribute(this.particleColors, 3));

    this.particleMat = new THREE.ShaderMaterial({
      vertexShader: PARTICLE_VERTEX_SHADER,
      fragmentShader: PARTICLE_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
    });

    this.particlePoints = new THREE.Points(this.particleGeo, this.particleMat);
    this.particlePoints.frustumCulled = false;
    this.particlePoints.renderOrder = 4;
    this.group.add(this.particlePoints);

    // 3. High-speed peripheral wind streaks
    this.windGroup = new THREE.Group();
    this.windPositions = new Float32Array(MAX_WIND_STREAKS * 2 * 3);
    const windColors = new Float32Array(MAX_WIND_STREAKS * 2 * 3);

    for (let i = 0; i < MAX_WIND_STREAKS; i++) {
      const angle = (i / MAX_WIND_STREAKS) * Math.PI * 2 + (Math.random() - 0.5) * 0.25;
      const radius = 2.25 + Math.random() * 2.4;
      const z = -1.5 - Math.random() * 14.0;
      const length = 0.9 + Math.random() * 1.4;
      this.windStreaks.push({
        angle,
        radius,
        z,
        length,
        speedScale: 0.8 + Math.random() * 0.55,
      });

      const baseC = i * 6;
      // Front vertex: dimmer tail; back vertex: brighter streak head
      windColors[baseC] = 0.92;
      windColors[baseC + 1] = 0.95;
      windColors[baseC + 2] = 1.0;
      windColors[baseC + 3] = 0.35;
      windColors[baseC + 4] = 0.38;
      windColors[baseC + 5] = 0.44;
    }

    this.windGeo = new THREE.BufferGeometry();
    this.windGeo.setAttribute('position', new THREE.BufferAttribute(this.windPositions, 3));
    this.windGeo.setAttribute('color', new THREE.BufferAttribute(windColors, 3));

    this.windMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });

    this.windLines = new THREE.LineSegments(this.windGeo, this.windMat);
    this.windLines.frustumCulled = false;
    this.windLines.renderOrder = 8;
    this.windGroup.add(this.windLines);
    this.group.add(this.windGroup);

    // 4. Sun & lens flare billboards
    this.flareGroup = new THREE.Group();
    this.sunHaloTex = createRadialGlowTexture(
      'rgba(255, 252, 240, 1.0)',
      'rgba(255, 218, 158, 0.58)'
    );
    this.sunStreakTex = createAnamorphicStreakTexture();
    this.ghostRingTex = createGhostRingTexture();

    const makeFlareSprite = (map: THREE.CanvasTexture): THREE.Sprite => {
      const mat = new THREE.SpriteMaterial({
        map,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        depthTest: false,
        blending: THREE.AdditiveBlending,
        fog: false,
      });
      const sprite = new THREE.Sprite(mat);
      sprite.frustumCulled = false;
      sprite.renderOrder = 10;
      return sprite;
    };

    this.sunHaloSprite = makeFlareSprite(this.sunHaloTex);
    this.sunStreakSprite = makeFlareSprite(this.sunStreakTex);
    this.ghostSpriteA = makeFlareSprite(this.ghostRingTex);
    this.ghostSpriteB = makeFlareSprite(this.ghostRingTex);

    this.flareGroup.add(
      this.sunHaloSprite,
      this.sunStreakSprite,
      this.ghostSpriteA,
      this.ghostSpriteB
    );
    this.group.add(this.flareGroup);

    this.scene.add(this.group);
    this.setQualityTier('high');
  }

  public setQualityTier(tier: QualityTier): void {
    this.qualityTier = tier;
    if (tier === 'high') {
      this.activeSkidCap = MAX_SKID_SEGMENTS;
      this.activeParticleCap = MAX_PARTICLES;
      this.activeWindCount = MAX_WIND_STREAKS;
    } else if (tier === 'medium') {
      this.activeSkidCap = 720;
      this.activeParticleCap = 180;
      this.activeWindCount = 28;
    } else {
      this.activeSkidCap = 360;
      this.activeParticleCap = 88;
      this.activeWindCount = 14;
    }
    this.windGeo.setDrawRange(0, this.activeWindCount * 2);
  }

  public clearSkids(): void {
    this.skidPositions.fill(0);
    this.skidBirthTimes.fill(0);
    this.skidIntensities.fill(0);
    this.skidSurfaces.fill(0);
    this.skidSegmentCursor = 0;

    for (let i = 0; i < 4; i++) {
      this.hasPrevWheel[i] = false;
      this.prevWheelAlpha[i] = 0;
    }

    (this.skidGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.skidGeo.getAttribute('aBirthTime') as THREE.BufferAttribute).needsUpdate = true;
    (this.skidGeo.getAttribute('aIntensity') as THREE.BufferAttribute).needsUpdate = true;
    (this.skidGeo.getAttribute('aSurface') as THREE.BufferAttribute).needsUpdate = true;
  }

  public update(
    dt: number,
    telemetry: VehicleTelemetry,
    carPos: THREE.Vector3,
    carForward: THREE.Vector3,
    sunDir: THREE.Vector3,
    preset: AtmospherePreset,
    paused: boolean
  ): void {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.1);

    if (!paused) {
      this.elapsedTime += safeDt;
      this.skidMat.uniforms.uTime.value = this.elapsedTime;
      this.updateSkids(telemetry);
      this.updateParticles(safeDt, telemetry, carForward);
      this.updateWindStreaks(safeDt, telemetry);
    } else {
      // Keep wind streaks synced to camera while paused (e.g., Photo Mode) and hidden
      this.windMat.opacity = 0;
    }

    this.updateSunFlare(sunDir, telemetry, preset);
    this.updateTunnelExposure(safeDt, telemetry, preset, carPos);
  }

  private surfaceToCode(surface: SurfaceType): number {
    if (surface === 'gravel') return 1.0;
    if (surface === 'damp') return 2.0;
    return 0.0;
  }

  private updateSkids(telemetry: VehicleTelemetry): void {
    let dirty = false;
    const halfWidth = 0.135;

    for (let w = 0; w < 4; w++) {
      const wheel = telemetry.wheels[w];
      const intensity = wheel.skidIntensity;

      if (intensity <= 0.28 || wheel.loadNormalized < 0.08) {
        this.hasPrevWheel[w] = false;
        this.prevWheelAlpha[w] = 0;
        continue;
      }

      const curPos = this.tmpVecA.set(
        wheel.worldPos[0],
        wheel.worldPos[1] + 0.025,
        wheel.worldPos[2]
      );

      if (!this.hasPrevWheel[w]) {
        this.prevWheelPos[w].copy(curPos);
        this.prevWheelAlpha[w] = clamp((intensity - 0.28) / 0.72, 0.05, 1.0);
        this.hasPrevWheel[w] = true;
        continue;
      }

      const delta = this.tmpVecB.subVectors(curPos, this.prevWheelPos[w]);
      const dist = delta.length();

      // Guard against car teleport / reset creating a giant ribbon across the map
      if (dist > 4.5) {
        this.prevWheelPos[w].copy(curPos);
        this.prevWheelAlpha[w] = 0;
        continue;
      }
      if (dist < 0.18) {
        continue;
      }

      delta.divideScalar(dist);
      const right = this.tmpVecC.crossVectors(delta, this.tmpUp);
      if (right.lengthSq() < 0.0001) {
        right.set(1, 0, 0);
      } else {
        right.normalize();
      }

      const prevP = this.prevWheelPos[w];
      const prevR = this.prevWheelRight[w];
      // First segment after contact uses current right vector cleanly
      if (this.prevWheelAlpha[w] <= 0.06 || prevR.lengthSq() < 0.1) {
        prevR.copy(right);
      }

      const curAlpha = clamp((intensity - 0.24) / 0.76, 0.08, 1.0);
      const prevAlpha = this.prevWheelAlpha[w];
      const surfaceCode = this.surfaceToCode(wheel.surface);

      const segIndex = this.skidSegmentCursor % this.activeSkidCap;
      this.skidSegmentCursor = (this.skidSegmentCursor + 1) % this.activeSkidCap;

      const vOffset = segIndex * SKID_VERTS_PER_SEG;
      const pOffset = vOffset * 3;

      const p0x = prevP.x - prevR.x * halfWidth;
      const p0y = prevP.y;
      const p0z = prevP.z - prevR.z * halfWidth;

      const p1x = prevP.x + prevR.x * halfWidth;
      const p1y = prevP.y;
      const p1z = prevP.z + prevR.z * halfWidth;

      const p2x = curPos.x - right.x * halfWidth;
      const p2y = curPos.y;
      const p2z = curPos.z - right.z * halfWidth;

      const p3x = curPos.x + right.x * halfWidth;
      const p3y = curPos.y;
      const p3z = curPos.z + right.z * halfWidth;

      // Triangle 1: p0, p1, p2
      this.skidPositions[pOffset] = p0x;
      this.skidPositions[pOffset + 1] = p0y;
      this.skidPositions[pOffset + 2] = p0z;

      this.skidPositions[pOffset + 3] = p1x;
      this.skidPositions[pOffset + 4] = p1y;
      this.skidPositions[pOffset + 5] = p1z;

      this.skidPositions[pOffset + 6] = p2x;
      this.skidPositions[pOffset + 7] = p2y;
      this.skidPositions[pOffset + 8] = p2z;

      // Triangle 2: p1, p3, p2
      this.skidPositions[pOffset + 9] = p1x;
      this.skidPositions[pOffset + 10] = p1y;
      this.skidPositions[pOffset + 11] = p1z;

      this.skidPositions[pOffset + 12] = p3x;
      this.skidPositions[pOffset + 13] = p3y;
      this.skidPositions[pOffset + 14] = p3z;

      this.skidPositions[pOffset + 15] = p2x;
      this.skidPositions[pOffset + 16] = p2y;
      this.skidPositions[pOffset + 17] = p2z;

      const now = this.elapsedTime;
      const alphas = [prevAlpha, prevAlpha, curAlpha, prevAlpha, curAlpha, curAlpha];
      for (let k = 0; k < 6; k++) {
        this.skidBirthTimes[vOffset + k] = now;
        this.skidIntensities[vOffset + k] = alphas[k];
        this.skidSurfaces[vOffset + k] = surfaceCode;
      }

      this.prevWheelPos[w].copy(curPos);
      this.prevWheelRight[w].copy(right);
      this.prevWheelAlpha[w] = curAlpha;
      dirty = true;
    }

    if (dirty) {
      (this.skidGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      (this.skidGeo.getAttribute('aBirthTime') as THREE.BufferAttribute).needsUpdate = true;
      (this.skidGeo.getAttribute('aIntensity') as THREE.BufferAttribute).needsUpdate = true;
      (this.skidGeo.getAttribute('aSurface') as THREE.BufferAttribute).needsUpdate = true;
    }
  }

  private spawnParticle(
    origin: THREE.Vector3,
    vel: THREE.Vector3,
    sizeStart: number,
    sizeEnd: number,
    life: number,
    alphaMax: number,
    hexColor: number
  ): void {
    const idx = this.particleCursor % this.activeParticleCap;
    this.particleCursor = (this.particleCursor + 1) % this.activeParticleCap;
    const p = this.particles[idx];
    p.active = true;
    p.age = 0;
    p.life = life;
    p.pos.copy(origin);
    p.vel.copy(vel);
    p.sizeStart = sizeStart;
    p.sizeEnd = sizeEnd;
    p.alphaMax = alphaMax;
    p.color.setHex(hexColor);
  }

  private updateParticles(
    dt: number,
    telemetry: VehicleTelemetry,
    carForward: THREE.Vector3
  ): void {
    const tierScale =
      this.qualityTier === 'high' ? 1.0 : this.qualityTier === 'medium' ? 0.65 : 0.35;
    const speedMps = Math.abs(telemetry.speedMps);

    for (let w = 0; w < 4; w++) {
      const wheel = telemetry.wheels[w];
      if (wheel.loadNormalized < 0.08) continue;

      let rate = 0;
      let kind: 'gravel' | 'damp' | 'smoke' | null = null;

      if (wheel.surface === 'gravel' && (speedMps > 3.2 || wheel.skidIntensity > 0.25)) {
        kind = 'gravel';
        rate = (8 + clamp(speedMps * 0.85, 0, 26) + wheel.skidIntensity * 14) * tierScale;
      } else if (wheel.surface === 'damp' && speedMps > 7.5) {
        kind = 'damp';
        // Rooster tails strongest from rear wheels at speed
        const rearBoost = w >= 2 ? 1.35 : 0.65;
        rate = (6 + clamp((speedMps - 7.5) * 0.75, 0, 24)) * rearBoost * tierScale;
      } else if (wheel.skidIntensity > 0.44 && speedMps > 2.5) {
        kind = 'smoke';
        rate = (10 + (wheel.skidIntensity - 0.44) * 32) * tierScale;
      }

      if (!kind || rate <= 0) continue;

      this.emitAccum[w] += rate * dt;
      const emitCount = Math.min(4, Math.floor(this.emitAccum[w]));
      if (emitCount <= 0) continue;
      this.emitAccum[w] -= emitCount;

      for (let e = 0; e < emitCount; e++) {
        const origin = this.tmpVecA.set(
          wheel.worldPos[0] + (Math.random() - 0.5) * 0.22,
          wheel.worldPos[1] + 0.08 + Math.random() * 0.06,
          wheel.worldPos[2] + (Math.random() - 0.5) * 0.22
        );

        const kickBack = clamp(speedMps * 0.28, 1.0, 9.5);
        const vel = this.tmpVecB.set(
          -carForward.x * kickBack + (Math.random() - 0.5) * 1.8,
          0.65 + Math.random() * (kind === 'damp' ? 2.2 : 1.35) + clamp(speedMps * 0.04, 0, 1.5),
          -carForward.z * kickBack + (Math.random() - 0.5) * 1.8
        );

        if (kind === 'gravel') {
          this.spawnParticle(
            origin,
            vel,
            0.38,
            2.15 + Math.random() * 0.9,
            0.75 + Math.random() * 0.55,
            0.46,
            Math.random() > 0.5 ? 0xc2a57c : 0xa88f6a
          );
        } else if (kind === 'damp') {
          this.spawnParticle(
            origin,
            vel,
            0.32,
            1.95 + Math.random() * 0.75,
            0.52 + Math.random() * 0.35,
            0.36,
            0xd4e6f2
          );
        } else {
          this.spawnParticle(
            origin,
            vel,
            0.35,
            2.25 + Math.random() * 0.85,
            0.85 + Math.random() * 0.55,
            0.34,
            0xdde1e8
          );
        }
      }
    }

    const drag = Math.exp(-2.1 * dt);
    for (let i = 0; i < MAX_PARTICLES; i++) {
      const p = this.particles[i];
      const idx3 = i * 3;
      if (!p.active) {
        this.particleAlphas[i] = 0;
        this.particleSizes[i] = 0;
        continue;
      }

      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        this.particleAlphas[i] = 0;
        this.particleSizes[i] = 0;
        continue;
      }

      p.vel.multiplyScalar(drag);
      p.vel.y += 0.35 * dt;
      p.pos.addScaledVector(p.vel, dt);

      const t = p.age / p.life;
      const fadeIn = smoothstep(0.0, 0.14, t);
      const fadeOut = 1.0 - smoothstep(0.28, 1.0, t);

      this.particlePositions[idx3] = p.pos.x;
      this.particlePositions[idx3 + 1] = p.pos.y;
      this.particlePositions[idx3 + 2] = p.pos.z;
      this.particleSizes[i] = p.sizeStart + (p.sizeEnd - p.sizeStart) * Math.pow(t, 0.75);
      this.particleAlphas[i] = p.alphaMax * fadeIn * fadeOut;
      this.particleColors[idx3] = p.color.r;
      this.particleColors[idx3 + 1] = p.color.g;
      this.particleColors[idx3 + 2] = p.color.b;
    }

    (this.particleGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    (this.particleGeo.getAttribute('aSize') as THREE.BufferAttribute).needsUpdate = true;
    (this.particleGeo.getAttribute('aAlpha') as THREE.BufferAttribute).needsUpdate = true;
    (this.particleGeo.getAttribute('aColor') as THREE.BufferAttribute).needsUpdate = true;
  }

  private updateWindStreaks(dt: number, telemetry: VehicleTelemetry): void {
    const intensity =
      smoothstep(85, 148, telemetry.speedMph) * (1.0 - telemetry.tunnelFactor * 0.45);

    this.windGroup.position.copy(this.camera.position);
    this.windGroup.quaternion.copy(this.camera.quaternion);

    if (intensity <= 0.005) {
      this.windMat.opacity = 0;
      this.windLines.visible = false;
      return;
    }

    this.windLines.visible = true;
    this.windMat.opacity = intensity * 0.24;

    const travelSpeed = Math.max(24, telemetry.speedMps * 1.45);
    const stretchScale = 0.65 + intensity * 1.35;

    for (let i = 0; i < this.activeWindCount; i++) {
      const s = this.windStreaks[i];
      s.z += travelSpeed * s.speedScale * dt;
      if (s.z > 0.6) {
        s.z = -12.0 - Math.random() * 6.0;
        s.angle = Math.random() * Math.PI * 2;
        s.radius = 2.15 + Math.random() * 2.6;
      }

      const x = Math.cos(s.angle) * s.radius;
      const y = Math.sin(s.angle) * s.radius * 0.68;
      const segLen = s.length * stretchScale;

      const base = i * 6;
      this.windPositions[base] = x;
      this.windPositions[base + 1] = y;
      this.windPositions[base + 2] = s.z;

      this.windPositions[base + 3] = x;
      this.windPositions[base + 4] = y;
      this.windPositions[base + 5] = s.z - segLen;
    }

    (this.windGeo.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  }

  private updateSunFlare(
    sunDir: THREE.Vector3,
    telemetry: VehicleTelemetry,
    preset: AtmospherePreset
  ): void {
    this.tmpSunDir.copy(sunDir);
    if (this.tmpSunDir.lengthSq() < 0.0001) {
      this.flareGroup.visible = false;
      return;
    }
    this.tmpSunDir.normalize();

    const horizonVis = smoothstep(-0.02, 0.09, this.tmpSunDir.y);
    const openSky = 1.0 - smoothstep(0.05, 0.72, telemetry.tunnelFactor);

    this.camera.getWorldDirection(this.tmpCamForward);
    const align = this.tmpCamForward.dot(this.tmpSunDir);

    const visibility = horizonVis * openSky * smoothstep(0.18, 0.94, align);
    if (visibility <= 0.004) {
      this.flareGroup.visible = false;
      return;
    }

    this.flareGroup.visible = true;
    const dist = 420;
    const sunWorld = this.tmpVecA
      .copy(this.camera.position)
      .addScaledVector(this.tmpSunDir, dist);

    const bloomBoost = clamp(0.65 + preset.bloomStrength * 1.15, 0.5, 1.45);
    const directGlare = smoothstep(0.55, 0.985, align);

    this.tmpColorA.set(preset.sunHaloColor);
    this.tmpColorB.set(preset.sunColor);

    // Primary sun halo billboard
    this.sunHaloSprite.position.copy(sunWorld);
    const haloScale = (88 + directGlare * 92) * bloomBoost;
    this.sunHaloSprite.scale.set(haloScale, haloScale, 1);
    const haloMat = this.sunHaloSprite.material as THREE.SpriteMaterial;
    haloMat.color.copy(this.tmpColorA);
    haloMat.opacity = clamp(visibility * (0.42 + directGlare * 0.42) * bloomBoost, 0, 0.85);

    // Anamorphic horizontal streak
    this.sunStreakSprite.position.copy(sunWorld);
    const streakW = (175 + directGlare * 220) * bloomBoost;
    const streakH = (18 + directGlare * 22) * bloomBoost;
    this.sunStreakSprite.scale.set(streakW, streakH, 1);
    const streakMat = this.sunStreakSprite.material as THREE.SpriteMaterial;
    streakMat.color.copy(this.tmpColorB);
    streakMat.opacity = clamp(visibility * directGlare * 0.58 * bloomBoost, 0, 0.72);

    // Secondary reflected lens ghosts along camera forward axis
    const centerPoint = this.tmpVecB
      .copy(this.camera.position)
      .addScaledVector(this.tmpCamForward, dist);
    const axis = this.tmpVecC.subVectors(centerPoint, sunWorld);

    this.ghostSpriteA.position.copy(sunWorld).addScaledVector(axis, 0.62);
    const ghostAScale = 36 + directGlare * 24;
    this.ghostSpriteA.scale.set(ghostAScale, ghostAScale, 1);
    const ghostAMat = this.ghostSpriteA.material as THREE.SpriteMaterial;
    ghostAMat.color.copy(this.tmpColorB);
    ghostAMat.opacity =
      this.qualityTier === 'low' ? 0 : clamp(visibility * directGlare * 0.24, 0, 0.28);

    this.ghostSpriteB.position.copy(sunWorld).addScaledVector(axis, 1.38);
    const ghostBScale = 58 + directGlare * 34;
    this.ghostSpriteB.scale.set(ghostBScale, ghostBScale, 1);
    const ghostBMat = this.ghostSpriteB.material as THREE.SpriteMaterial;
    ghostBMat.color.copy(this.tmpColorA);
    ghostBMat.opacity =
      this.qualityTier === 'low' ? 0 : clamp(visibility * directGlare * 0.18, 0, 0.22);
  }

  private updateTunnelExposure(
    dt: number,
    telemetry: VehicleTelemetry,
    preset: AtmospherePreset,
    _carPos: THREE.Vector3
  ): void {
    const tunnel = clamp(telemetry.tunnelFactor, 0, 1);
    const targetAmbientLight = 1.0 - tunnel * 0.74;

    // Asymmetric human eye adaptation: dark-adaptation slower than bright-adaptation
    const adaptRate = targetAmbientLight < this.adaptedLight ? 1.15 : 1.75;
    this.adaptedLight += (targetAmbientLight - this.adaptedLight) * (1 - Math.exp(-adaptRate * dt));

    // When entering tunnel: dark plunge; deep in tunnel: adapted warm tunnel tone;
    // when exiting tunnel: brief blinding sunlight pop before settling back to preset.exposure!
    const deltaAdapt = targetAmbientLight - this.adaptedLight;
    const exposureMult = clamp(1.0 + deltaAdapt * 0.62 - tunnel * 0.22, 0.56, 1.52);
    const targetExposure = preset.exposure * exposureMult;

    this.currentExposure +=
      (targetExposure - this.currentExposure) * (1 - Math.exp(-8.0 * dt));
    this.renderer.toneMappingExposure = this.currentExposure;
  }

  public dispose(): void {
    this.scene.remove(this.group);

    this.skidGeo.dispose();
    this.skidMat.dispose();

    this.particleGeo.dispose();
    this.particleMat.dispose();

    this.windGeo.dispose();
    this.windMat.dispose();

    this.sunHaloTex.dispose();
    this.sunStreakTex.dispose();
    this.ghostRingTex.dispose();

    (this.sunHaloSprite.material as THREE.SpriteMaterial).dispose();
    (this.sunStreakSprite.material as THREE.SpriteMaterial).dispose();
    (this.ghostSpriteA.material as THREE.SpriteMaterial).dispose();
    (this.ghostSpriteB.material as THREE.SpriteMaterial).dispose();
  }
}
