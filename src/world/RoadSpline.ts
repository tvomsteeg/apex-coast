import * as THREE from 'three';
import type { SurfaceType } from '../types';

export type RoadBiome =
  | 'coast'
  | 'redwood'
  | 'bridge'
  | 'tunnel'
  | 'village'
  | 'alpine'
  | 'bluff'
  | 'palm';

export interface RoadFrame {
  s: number;
  position: THREE.Vector3;
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  normal: THREE.Vector3;
  bankRad: number;
  curvature: number;
  slope: number;
  roadWidth: number;
  shoulderWidth: number;
  isBridge: boolean;
  isTunnel: boolean;
  dampness: number;
  biome: RoadBiome;
  cliffSide: -1 | 0 | 1; // -1 cliff left / ocean right, +1 cliff right / ocean left, 0 neutral
}

export interface RoadSample {
  s: number;
  position: THREE.Vector3;
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  normal: THREE.Vector3;
  bankRad: number;
  curvature: number;
  slope: number;
  roadWidth: number;
  shoulderWidth: number;
  isBridge: boolean;
  isTunnel: boolean;
  tunnelFactor: number;
  dampness: number;
  biome: RoadBiome;
  cliffSide: -1 | 0 | 1;
}

export interface GroundQueryResult {
  s: number;
  lateralOffset: number;
  groundY: number;
  normal: THREE.Vector3;
  tangent: THREE.Vector3;
  right: THREE.Vector3;
  surface: SurfaceType;
  dampness: number;
  isBridge: boolean;
  isTunnel: boolean;
  tunnelFactor: number;
  roadHalfWidth: number;
  shoulderWidth: number;
  wallLimit: number;
  distanceFromCenter: number;
}

const _tmpDelta = new THREE.Vector3();
const _tmpPos = new THREE.Vector3();

export class RoadSpline {
  public readonly frames: RoadFrame[];
  public readonly totalLength: number;
  public readonly closed: boolean;
  private readonly stepLength: number;
  private readonly frameCount: number;

  // Spatial grid for fast global fallback lookup
  private readonly gridCellSize = 80;
  private readonly spatialGrid = new Map<string, number[]>();

  constructor(frames: RoadFrame[], totalLength: number, closed = true) {
    this.frames = frames;
    this.totalLength = totalLength;
    this.closed = closed;
    this.frameCount = frames.length;
    this.stepLength = totalLength / this.frameCount;

    for (let i = 0; i < this.frameCount; i += 2) {
      const p = frames[i].position;
      const gx = Math.floor(p.x / this.gridCellSize);
      const gz = Math.floor(p.z / this.gridCellSize);
      const key = `${gx},${gz}`;
      let list = this.spatialGrid.get(key);
      if (!list) {
        list = [];
        this.spatialGrid.set(key, list);
      }
      list.push(i);
    }
  }

  public wrapS(s: number): number {
    if (!this.closed) {
      return Math.max(0, Math.min(this.totalLength - 0.01, s));
    }
    const m = s % this.totalLength;
    return m < 0 ? m + this.totalLength : m;
  }

  public sampleAtS(sInput: number, out?: RoadSample): RoadSample {
    const s = this.wrapS(sInput);
    const fIdx = s / this.stepLength;
    const i0 = Math.floor(fIdx) % this.frameCount;
    const i1 = (i0 + 1) % this.frameCount;
    const t = fIdx - Math.floor(fIdx);

    const a = this.frames[i0];
    const b = this.frames[i1];

    const res: RoadSample = out ?? {
      s,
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
      cliffSide: -1,
    };

    res.s = s;
    res.position.lerpVectors(a.position, b.position, t);
    res.tangent.lerpVectors(a.tangent, b.tangent, t).normalize();
    res.right.lerpVectors(a.right, b.right, t).normalize();
    res.normal.lerpVectors(a.normal, b.normal, t).normalize();
    res.bankRad = a.bankRad + (b.bankRad - a.bankRad) * t;
    res.curvature = a.curvature + (b.curvature - a.curvature) * t;
    res.slope = a.slope + (b.slope - a.slope) * t;
    res.roadWidth = a.roadWidth + (b.roadWidth - a.roadWidth) * t;
    res.shoulderWidth = a.shoulderWidth + (b.shoulderWidth - a.shoulderWidth) * t;
    res.isBridge = t < 0.5 ? a.isBridge : b.isBridge;
    res.isTunnel = t < 0.5 ? a.isTunnel : b.isTunnel;
    res.dampness = a.dampness + (b.dampness - a.dampness) * t;
    res.biome = t < 0.5 ? a.biome : b.biome;
    res.cliffSide = t < 0.5 ? a.cliffSide : b.cliffSide;

    // Smooth tunnel transition factor (look +/- 3 frames)
    let tunnelAccum = 0;
    for (let k = -3; k <= 3; k++) {
      const idx = (i0 + k + this.frameCount) % this.frameCount;
      if (this.frames[idx].isTunnel) tunnelAccum += 1;
    }
    res.tunnelFactor = tunnelAccum / 7;

    return res;
  }

  /**
   * Projects a 3D world position onto the exact road spline with sub-millimeter precision.
   * Uses hintS for O(1) local search (critical for 120Hz physics on mobile), with
   * spatial-grid fallback if far from hintS.
   */
  public queryGroundAt(
    worldPos: THREE.Vector3,
    hintS?: number,
    outSample?: RoadSample
  ): GroundQueryResult {
    let bestIdx = 0;
    let bestDistSq = Infinity;

    if (hintS !== undefined && Number.isFinite(hintS)) {
      const centerIdx = Math.floor(this.wrapS(hintS) / this.stepLength) % this.frameCount;
      const windowSteps = 22; // ~ +/- 95 meters along spline
      for (let k = -windowSteps; k <= windowSteps; k++) {
        const idx = (centerIdx + k + this.frameCount) % this.frameCount;
        const p = this.frames[idx].position;
        const dx = worldPos.x - p.x;
        const dy = worldPos.y - p.y;
        const dz = worldPos.z - p.z;
        // Weight vertical slightly to handle stacked Stelvio switchbacks cleanly!
        const dSq = dx * dx + dz * dz + dy * dy * 2.5;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIdx = idx;
        }
      }
    }

    // Fallback global search if hint was missing or car jumped far
    if (bestDistSq > 1600) {
      const gx = Math.floor(worldPos.x / this.gridCellSize);
      const gz = Math.floor(worldPos.z / this.gridCellSize);
      let foundInGrid = false;
      for (let ox = -1; ox <= 1; ox++) {
        for (let oz = -1; oz <= 1; oz++) {
          const list = this.spatialGrid.get(`${gx + ox},${gz + oz}`);
          if (!list) continue;
          for (let j = 0; j < list.length; j++) {
            const idx = list[j];
            const p = this.frames[idx].position;
            const dx = worldPos.x - p.x;
            const dy = worldPos.y - p.y;
            const dz = worldPos.z - p.z;
            const dSq = dx * dx + dz * dz + dy * dy * 2.5;
            if (dSq < bestDistSq) {
              bestDistSq = dSq;
              bestIdx = idx;
              foundInGrid = true;
            }
          }
        }
      }
      if (!foundInGrid) {
        for (let i = 0; i < this.frameCount; i += 4) {
          const p = this.frames[i].position;
          const dx = worldPos.x - p.x;
          const dy = worldPos.y - p.y;
          const dz = worldPos.z - p.z;
          const dSq = dx * dx + dz * dz + dy * dy * 2.5;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestIdx = i;
          }
        }
      }
    }

    // Refine continuous arc-length s using 2 tangent projection steps
    let refinedS = this.frames[bestIdx].s;
    const sample = this.sampleAtS(refinedS, outSample);
    for (let iter = 0; iter < 2; iter++) {
      _tmpDelta.subVectors(worldPos, sample.position);
      const along = _tmpDelta.dot(sample.tangent);
      refinedS = this.wrapS(refinedS + along);
      this.sampleAtS(refinedS, sample);
    }

    _tmpDelta.subVectors(worldPos, sample.position);
    const lateralOffset = _tmpDelta.dot(sample.right);
    const absLat = Math.abs(lateralOffset);
    const roadHalfWidth = sample.roadWidth * 0.5;
    const shoulderWidth = sample.shoulderWidth;
    const wallLimit = roadHalfWidth + shoulderWidth + (sample.isBridge || sample.isTunnel ? -0.35 : 0.4);

    // Exact height on the banked road plane
    let groundY = sample.position.y + lateralOffset * sample.right.y;

    // Subtle micro-crown on asphalt (3cm center crown for realistic camber feel)
    if (absLat <= roadHalfWidth) {
      const crownRatio = absLat / roadHalfWidth;
      groundY += (1 - crownRatio * crownRatio) * 0.035;
    } else {
      // Slight dip onto gravel shoulder (with rumble texture)
      const shoulderExcess = absLat - roadHalfWidth;
      groundY -= Math.min(0.08, shoulderExcess * 0.03);
      // Subtle high-frequency gravel undulation on shoulder
      groundY += Math.sin(refinedS * 3.8 + lateralOffset * 5.2) * 0.012;
    }

    // Determine exact surface under wheel
    let surface: SurfaceType = 'asphalt';
    if (absLat > roadHalfWidth) {
      surface = 'gravel';
    } else if (absLat < 0.24 || Math.abs(absLat - (roadHalfWidth - 0.35)) < 0.16) {
      // Center double-yellow line or white fog line
      surface = 'paint';
    } else if (sample.dampness > 0.32) {
      // Damp mist patch check
      const patch = Math.sin(refinedS * 0.045) * 0.5 + 0.5;
      if (patch * sample.dampness > 0.28) {
        surface = 'damp';
      }
    }

    return {
      s: refinedS,
      lateralOffset,
      groundY,
      normal: sample.normal,
      tangent: sample.tangent,
      right: sample.right,
      surface,
      dampness: sample.dampness,
      isBridge: sample.isBridge,
      isTunnel: sample.isTunnel,
      tunnelFactor: sample.tunnelFactor,
      roadHalfWidth,
      shoulderWidth,
      wallLimit,
      distanceFromCenter: absLat,
    };
  }

  /**
   * Utility for world builder to compute a world position at (s, lateralOffset, verticalOffset).
   */
  public getPointOffset(
    s: number,
    lateralOffset: number,
    verticalOffset = 0,
    out = new THREE.Vector3()
  ): THREE.Vector3 {
    const sample = this.sampleAtS(s);
    out.copy(sample.position);
    out.addScaledVector(sample.right, lateralOffset);
    out.addScaledVector(sample.normal, verticalOffset);
    return out;
  }

  /**
   * Fast nearest road distance for terrain sculpting.
   */
  public getNearestFrameForTerrain(x: number, z: number): { frame: RoadFrame; distSq2D: number; signedLat: number } {
    const gx = Math.floor(x / this.gridCellSize);
    const gz = Math.floor(z / this.gridCellSize);
    let bestIdx = -1;
    let bestDistSq = Infinity;

    for (let ox = -2; ox <= 2; ox++) {
      for (let oz = -2; oz <= 2; oz++) {
        const list = this.spatialGrid.get(`${gx + ox},${gz + oz}`);
        if (!list) continue;
        for (let j = 0; j < list.length; j++) {
          const idx = list[j];
          const p = this.frames[idx].position;
          const dx = x - p.x;
          const dz = z - p.z;
          const dSq = dx * dx + dz * dz;
          if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestIdx = idx;
          }
        }
      }
    }

    if (bestIdx === -1) {
      // Wide fallback
      for (let i = 0; i < this.frameCount; i += 8) {
        const p = this.frames[i].position;
        const dx = x - p.x;
        const dz = z - p.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestIdx = i;
        }
      }
    }

    // Refine +/- 2 indices
    const baseIdx = bestIdx;
    for (let k = -2; k <= 2; k++) {
      const idx = (baseIdx + k + this.frameCount) % this.frameCount;
      const p = this.frames[idx].position;
      const dx = x - p.x;
      const dz = z - p.z;
      const dSq = dx * dx + dz * dz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestIdx = idx;
      }
    }

    const frame = this.frames[bestIdx];
    _tmpPos.set(x - frame.position.x, 0, z - frame.position.z);
    const signedLat = _tmpPos.x * frame.right.x + _tmpPos.z * frame.right.z;
    return { frame, distSq2D: bestDistSq, signedLat };
  }
}
