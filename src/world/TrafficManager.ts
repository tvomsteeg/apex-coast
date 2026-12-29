import * as THREE from 'three';
import type { TrafficDensity } from '../types';
import type { RoadSample, RoadSpline } from './RoadSpline';

interface TrafficCar {
  root: THREE.Group;
  s: number;
  direction: 1 | -1; // +1 right-lane cruising forward, -1 left-lane oncoming
  baseSpeed: number; // m/s
  currentSpeed: number;
  laneFactor: number; // fraction of roadWidth from center
  bumpCooldown: number;
  position: THREE.Vector3;
  forward: THREE.Vector3;
  right: THREE.Vector3;
  beamMesh: THREE.Mesh;
}

const CRUISER_PALETTE = [
  '#cfd6de', // Silver Birch
  '#1b2d48', // Midnight Navy
  '#1f4232', // British Racing Green
  '#9e2226', // Rosso Corsa / Guards Red
  '#d2c2a2', // Champagne Metallic
  '#e6e8ea', // Chalk White
  '#41546b', // Slate Blue
  '#5e1e2b', // Bordeaux Metallic
  '#383d45', // Graphite Grey
  '#c47a2c', // Sunset Copper
  '#234a59', // Deep Petrol
  '#dad2c4', // Ivory Pearl
];

const _sample: RoadSample = {
  s: 0,
  position: new THREE.Vector3(),
  tangent: new THREE.Vector3(),
  right: new THREE.Vector3(),
  normal: new THREE.Vector3(),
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
  cliffSide: 1,
};

const _basisX = new THREE.Vector3();
const _basisY = new THREE.Vector3();
const _basisZ = new THREE.Vector3();
const _rotMat = new THREE.Matrix4();
const _delta = new THREE.Vector3();

export class TrafficManager {
  public readonly group: THREE.Group;

  private readonly spline: RoadSpline;
  private readonly cars: TrafficCar[] = [];
  private density: TrafficDensity = 'light';

  // Shared GPU resources for zero-bloat disposal
  private readonly sharedGeos: THREE.BufferGeometry[] = [];
  private readonly sharedMats: THREE.Material[] = [];
  private readonly headlightMat: THREE.MeshStandardMaterial;
  private readonly taillightMat: THREE.MeshStandardMaterial;
  private readonly beamMat: THREE.MeshBasicMaterial;

  constructor(spline: RoadSpline) {
    this.spline = spline;
    this.group = new THREE.Group();
    this.group.name = 'scenic-traffic';

    // Shared sleek low-poly cruiser geometries
    const lowerBodyGeo = this.trackGeo(new THREE.BoxGeometry(1.88, 0.56, 4.32));
    const noseGeo = this.trackGeo(new THREE.BoxGeometry(1.78, 0.34, 1.05));
    const cabinGeo = this.trackGeo(new THREE.BoxGeometry(1.48, 0.46, 1.98));
    const wheelGeo = this.trackGeo(new THREE.CylinderGeometry(0.34, 0.34, 0.24, 10));
    wheelGeo.rotateZ(Math.PI * 0.5);
    const rimGeo = this.trackGeo(new THREE.CylinderGeometry(0.21, 0.21, 0.255, 8));
    rimGeo.rotateZ(Math.PI * 0.5);
    const headlightGeo = this.trackGeo(new THREE.BoxGeometry(0.36, 0.14, 0.08));
    const taillightGeo = this.trackGeo(new THREE.BoxGeometry(1.62, 0.11, 0.08));
    const shadowGeo = this.trackGeo(new THREE.PlaneGeometry(2.35, 4.85));
    shadowGeo.rotateX(-Math.PI * 0.5);
    const beamGeo = this.trackGeo(new THREE.PlaneGeometry(3.4, 14.0));
    beamGeo.rotateX(-Math.PI * 0.5);

    // Shared materials
    const glassMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#111822',
        roughness: 0.12,
        metalness: 0.85,
      })
    );
    const tireMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#181a1d',
        roughness: 0.88,
        metalness: 0.05,
      })
    );
    const rimMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#cfd4da',
        roughness: 0.28,
        metalness: 0.82,
      })
    );
    this.headlightMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#fffbf0',
        emissive: new THREE.Color('#fff4d6'),
        emissiveIntensity: 2.2,
        roughness: 0.1,
      })
    );
    this.taillightMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ff2222',
        emissive: new THREE.Color('#ff1414'),
        emissiveIntensity: 2.0,
        roughness: 0.15,
      })
    );
    const shadowMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        color: '#000000',
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      })
    );
    this.beamMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        color: '#fff2cc',
        transparent: true,
        opacity: 0.16,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );

    // Spawn 12 tasteful scenic cruisers (6 right-lane cruising, 6 left-lane oncoming)
    const carCount = 12;
    const totalLen = spline.totalLength;
    const spacing = totalLen / carCount;

    for (let i = 0; i < carCount; i++) {
      const direction: 1 | -1 = i % 2 === 0 ? 1 : -1;
      // Offset cleanly away from s = 0 start line so opening vista is cinematic
      const startS = spline.wrapS(190 + i * spacing + (direction === -1 ? 55 : 0));

      const paintMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: CRUISER_PALETTE[i % CRUISER_PALETTE.length],
          roughness: 0.26,
          metalness: 0.62,
        })
      );

      const root = new THREE.Group();

      // Main sculpted chassis
      const body = new THREE.Mesh(lowerBodyGeo, paintMat);
      body.position.set(0, 0.56, 0);
      root.add(body);

      // Sleek tapered front hood & grille overhang (+Z = front)
      const nose = new THREE.Mesh(noseGeo, paintMat);
      nose.position.set(0, 0.46, 1.88);
      nose.rotation.x = 0.08;
      root.add(nose);

      // Sloped dark GT greenhouse cabin
      const cabin = new THREE.Mesh(cabinGeo, glassMat);
      cabin.position.set(0, 1.02, -0.22);
      root.add(cabin);

      // 4 Wheels + alloy rims
      const wheelPositions: Array<[number, number, number]> = [
        [-0.92, 0.34, 1.32],
        [0.92, 0.34, 1.32],
        [-0.92, 0.34, -1.32],
        [0.92, 0.34, -1.32],
      ];
      for (const [wx, wy, wz] of wheelPositions) {
        const tire = new THREE.Mesh(wheelGeo, tireMat);
        tire.position.set(wx, wy, wz);
        root.add(tire);
        const rim = new THREE.Mesh(rimGeo, rimMat);
        rim.position.set(wx, wy, wz);
        root.add(rim);
      }

      // Twin glowing white headlights (+Z face)
      for (const hx of [-0.66, 0.66]) {
        const hl = new THREE.Mesh(headlightGeo, this.headlightMat);
        hl.position.set(hx, 0.56, 2.38);
        root.add(hl);
      }

      // Full-width ruby red taillight bar (-Z face)
      const tl = new THREE.Mesh(taillightGeo, this.taillightMat);
      tl.position.set(0, 0.62, -2.17);
      root.add(tl);

      // Grounded dark contact shadow card
      const shadow = new THREE.Mesh(shadowGeo, shadowMat);
      shadow.position.set(0, 0.045, 0);
      root.add(shadow);

      // Subtle projected headlight light-pool on road ahead (visible when headlightsOn)
      const beamMesh = new THREE.Mesh(beamGeo, this.beamMat);
      beamMesh.position.set(0, 0.09, 9.2);
      beamMesh.visible = false;
      root.add(beamMesh);

      this.group.add(root);

      const baseSpeed =
        direction === 1
          ? 15.5 + (i % 4) * 1.8 // ~35–48 mph scenic right-lane cruisers
          : 17.0 + (i % 3) * 2.1; // ~38–47 mph oncoming traffic

      const car: TrafficCar = {
        root,
        s: startS,
        direction,
        baseSpeed,
        currentSpeed: baseSpeed,
        laneFactor: direction === 1 ? 0.245 : -0.245,
        bumpCooldown: 0,
        position: new THREE.Vector3(),
        forward: new THREE.Vector3(),
        right: new THREE.Vector3(),
        beamMesh,
      };

      this.placeCarOnSpline(car);
      this.cars.push(car);
    }
  }

  private trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.sharedGeos.push(geo);
    return geo;
  }

  private trackMat<T extends THREE.Material>(mat: T): T {
    this.sharedMats.push(mat);
    return mat;
  }

  private placeCarOnSpline(car: TrafficCar): void {
    this.spline.sampleAtS(car.s, _sample);
    const latOffset = _sample.roadWidth * car.laneFactor;
    const crownRatio = Math.min(1, Math.abs(latOffset) / (_sample.roadWidth * 0.5));
    const crownY = (1 - crownRatio * crownRatio) * 0.035;

    car.position
      .copy(_sample.position)
      .addScaledVector(_sample.right, latOffset)
      .addScaledVector(_sample.normal, crownY);

    // Right-handed rotation basis (det = +1) so local +Z points along car travel direction
    if (car.direction === 1) {
      _basisX.copy(_sample.right).negate();
      _basisY.copy(_sample.normal);
      _basisZ.copy(_sample.tangent);
    } else {
      _basisX.copy(_sample.right);
      _basisY.copy(_sample.normal);
      _basisZ.copy(_sample.tangent).negate();
    }

    _rotMat.makeBasis(_basisX, _basisY, _basisZ);
    car.root.position.copy(car.position);
    car.root.quaternion.setFromRotationMatrix(_rotMat);

    car.forward.copy(_basisZ);
    car.right.copy(_sample.right).multiplyScalar(car.direction);
  }

  public setDensity(density: TrafficDensity): void {
    this.density = density;
    this.group.visible = density !== 'off';
  }

  public update(
    dt: number,
    playerS: number,
    playerPos: THREE.Vector3,
    headlightsOn: boolean
  ): { hit: boolean; pushDir: THREE.Vector3 } | null {
    if (this.density === 'off') {
      this.group.visible = false;
      return null;
    }
    this.group.visible = true;

    const clampedDt = Math.min(dt, 0.05);

    // Dynamically boost headlight & taillight glow at sunset/twilight
    this.headlightMat.emissiveIntensity = headlightsOn ? 4.4 : 1.5;
    this.taillightMat.emissiveIntensity = headlightsOn ? 3.8 : 1.4;
    this.beamMat.opacity = headlightsOn ? 0.16 : 0.0;

    let collisionResult: { hit: boolean; pushDir: THREE.Vector3 } | null = null;
    const totalLen = this.spline.totalLength;

    for (let i = 0; i < this.cars.length; i++) {
      const car = this.cars[i];

      if (car.bumpCooldown > 0) {
        car.bumpCooldown = Math.max(0, car.bumpCooldown - clampedDt);
      }

      // Smoothly recover cruising speed after any bump
      car.currentSpeed += (car.baseSpeed - car.currentSpeed) * Math.min(1, clampedDt * 1.8);

      // Slow gently through tighter curves (hairpins on Stelvio / Amalfi) for realistic driving
      this.spline.sampleAtS(car.s, _sample);
      const curveFactor = 1.0 / (1.0 + Math.abs(_sample.curvature) * 32.0);
      const effectiveSpeed = car.currentSpeed * Math.max(0.42, curveFactor);

      car.s = this.spline.wrapS(car.s + car.direction * effectiveSpeed * clampedDt);
      this.placeCarOnSpline(car);

      car.beamMesh.visible = headlightsOn;

      // Fast arc-length & vertical pre-cull before precise oriented collision check
      let ds = Math.abs(car.s - playerS);
      if (ds > totalLen * 0.5) ds = totalLen - ds;
      if (ds < 14 && Math.abs(playerPos.y - car.position.y) < 3.2) {
        _delta.subVectors(playerPos, car.position);
        const along = _delta.dot(car.forward);
        const lateral = _delta.dot(car.right);

        // Oriented bounding capsule check (~2.15m combined half-width, ~4.45m combined half-length)
        if (Math.abs(along) < 4.45 && Math.abs(lateral) < 2.18) {
          const pushDir = new THREE.Vector3();
          if (Math.abs(lateral) > 0.35) {
            pushDir.copy(car.right).multiplyScalar(lateral >= 0 ? 1 : -1);
          } else {
            pushDir.copy(_delta);
            pushDir.y = 0;
          }
          if (pushDir.lengthSq() < 0.0001) {
            pushDir.copy(car.right);
          } else {
            pushDir.normalize();
          }

          if (car.bumpCooldown <= 0) {
            car.currentSpeed *= 0.65;
            car.bumpCooldown = 0.35;
          }

          collisionResult = { hit: true, pushDir };
        }
      }
    }

    return collisionResult;
  }

  public dispose(): void {
    for (let i = 0; i < this.sharedGeos.length; i++) {
      this.sharedGeos[i].dispose();
    }
    this.sharedGeos.length = 0;

    for (let i = 0; i < this.sharedMats.length; i++) {
      this.sharedMats[i].dispose();
    }
    this.sharedMats.length = 0;

    this.cars.length = 0;
    this.group.clear();
  }
}
