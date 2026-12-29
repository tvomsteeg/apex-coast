import * as THREE from 'three';
import type { SingleRouteId } from '../types';
import { ROUTES } from '../config/routes';
import { RoadSpline, type RoadBiome, type RoadFrame } from './RoadSpline';

interface ControlWaypoint {
  x: number;
  y: number;
  z: number;
  biome?: RoadBiome;
  isBridge?: boolean;
  isTunnel?: boolean;
  dampness?: number;
  cliffSide?: -1 | 0 | 1;
  widthScale?: number;
}

const UP = new THREE.Vector3(0, 1, 0);

/**
 * Generates a high-precision, arc-length-parameterized closed RoadSpline
 * from a curated sequence of 3D geographic waypoints with automatic smooth
 * camber/banking and curvature computation.
 */
function buildSplineFromWaypoints(
  routeId: SingleRouteId,
  waypoints: ControlWaypoint[],
  targetSampleSpacing = 4.2,
  maxBankRad = 0.115
): RoadSpline {
  const meta = ROUTES[routeId];
  const points = waypoints.map((w) => new THREE.Vector3(w.x, w.y, w.z));
  const curve = new THREE.CatmullRomCurve3(points, true, 'centripetal', 0.5);

  const rawLength = curve.getLength();
  const frameCount = Math.max(800, Math.round(rawLength / targetSampleSpacing));
  const nWp = waypoints.length;

  const rawPositions: THREE.Vector3[] = [];
  const rawTangents: THREE.Vector3[] = [];

  for (let i = 0; i < frameCount; i++) {
    const u = i / frameCount;
    rawPositions.push(curve.getPointAt(u));
    rawTangents.push(curve.getTangentAt(u).normalize());
  }

  // Compute signed horizontal curvature for natural banking
  const rawCurvature = new Float32Array(frameCount);
  const stepLen = rawLength / frameCount;
  for (let i = 0; i < frameCount; i++) {
    const prev = rawTangents[(i - 2 + frameCount) % frameCount];
    const next = rawTangents[(i + 2) % frameCount];
    // Horizontal cross product (prev.x * next.z - prev.z * next.x)
    const crossY = prev.x * next.z - prev.z * next.x;
    const dotXZ = prev.x * next.x + prev.z * next.z;
    const angle = Math.atan2(crossY, Math.max(-1, Math.min(1, dotXZ)));
    rawCurvature[i] = angle / (4 * stepLen);
  }

  // Smooth curvature heavily to produce velvety road camber transitions
  const smoothBank = new Float32Array(frameCount);
  const smoothWindow = 10;
  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let k = -smoothWindow; k <= smoothWindow; k++) {
      sum += rawCurvature[(i + k + frameCount) % frameCount];
    }
    const avgCurv = sum / (smoothWindow * 2 + 1);
    // Bank into the turn (positive curvature = turning right -> negative roll / left edge higher)
    smoothBank[i] = Math.max(-maxBankRad, Math.min(maxBankRad, avgCurv * 6.5));
  }

  const frames: RoadFrame[] = new Array(frameCount);

  for (let i = 0; i < frameCount; i++) {
    const u = i / frameCount;
    const wpFloat = u * nWp;
    const wpIdx = Math.floor(wpFloat) % nWp;
    const wpNext = (wpIdx + 1) % nWp;
    const wpFrac = wpFloat - Math.floor(wpFloat);

    const w0 = waypoints[wpIdx];
    const w1 = waypoints[wpNext];

    const pos = rawPositions[i];
    const tangent = rawTangents[i].clone();

    // Base unbanked right vector
    const flatRight = new THREE.Vector3().crossVectors(tangent, UP).normalize();
    const flatUp = new THREE.Vector3().crossVectors(flatRight, tangent).normalize();

    const isBridge = wpFrac < 0.5 ? !!w0.isBridge : !!w1.isBridge;
    const isTunnel = wpFrac < 0.5 ? !!w0.isTunnel : !!w1.isTunnel;
    // Bridges & tunnels stay flatter
    const bankRad = isBridge ? smoothBank[i] * 0.25 : isTunnel ? smoothBank[i] * 0.45 : smoothBank[i];

    // Rotate right & normal around tangent by bankRad
    const cosB = Math.cos(bankRad);
    const sinB = Math.sin(bankRad);
    const right = flatRight
      .clone()
      .multiplyScalar(cosB)
      .addScaledVector(flatUp, -sinB)
      .normalize();
    const normal = new THREE.Vector3().crossVectors(right, tangent).normalize();

    const damp0 = w0.dampness ?? 0;
    const damp1 = w1.dampness ?? 0;
    const dampness = damp0 + (damp1 - damp0) * wpFrac;

    const wScale0 = w0.widthScale ?? 1;
    const wScale1 = w1.widthScale ?? 1;
    const widthScale = wScale0 + (wScale1 - wScale0) * wpFrac;

    const biome = (wpFrac < 0.5 ? w0.biome : w1.biome) ?? 'coast';
    const cliffSide = (wpFrac < 0.5 ? w0.cliffSide : w1.cliffSide) ?? -1;

    frames[i] = {
      s: i * stepLen,
      position: pos,
      tangent,
      right,
      normal,
      bankRad,
      curvature: rawCurvature[i],
      slope: tangent.y,
      roadWidth: meta.roadWidth * widthScale,
      shoulderWidth: meta.shoulderWidth,
      isBridge,
      isTunnel,
      dampness,
      biome,
      cliffSide,
    };
  }

  return new RoadSpline(frames, rawLength, true);
}

/**
 * Route 1: Highway 101 — Marin Headlands & Redwood Coast (~9.2 km)
 * Starts at the iconic Golden Gate Bridge Marin Overlook, sweeps across
 * emerald coastal ridges, plunges into Avenue of the Giants redwoods with
 * damp mist patches, and returns along dramatic Pacific headlands.
 */
function createHighway101(): RoadSpline {
  const r = 1320;
  const pts: ControlWaypoint[] = [
    // Golden Gate Overlook start straight & scenic sweep (bay/bridge on right)
    { x: 0, y: 58, z: -r, biome: 'coast', cliffSide: 1, dampness: 0.15 },
    { x: 420, y: 64, z: -r + 60, biome: 'coast', cliffSide: 1, dampness: 0.15 },
    { x: 860, y: 76, z: -r + 240, biome: 'bluff', cliffSide: 1, dampness: 0.2 },
    { x: 1180, y: 86, z: -r + 580, biome: 'bluff', cliffSide: 1, dampness: 0.25 },
    { x: 1360, y: 72, z: -r + 980, biome: 'coast', cliffSide: 1, dampness: 0.3 },
    // Fast descent into misty redwood valley
    { x: 1460, y: 44, z: -120, biome: 'redwood', cliffSide: 0, dampness: 0.55 },
    { x: 1310, y: 26, z: 320, biome: 'redwood', cliffSide: 0, dampness: 0.72 },
    { x: 1020, y: 18, z: 680, biome: 'redwood', cliffSide: 0, dampness: 0.8 },
    // Avenue of the Giants sweeping redwood corridor
    { x: 640, y: 16, z: 980, biome: 'redwood', cliffSide: 0, dampness: 0.85 },
    { x: 220, y: 21, z: 1220, biome: 'redwood', cliffSide: 0, dampness: 0.78 },
    { x: -240, y: 19, z: 1340, biome: 'redwood', cliffSide: 0, dampness: 0.82 },
    { x: -690, y: 25, z: 1160, biome: 'redwood', cliffSide: 0, dampness: 0.72 },
    { x: -1060, y: 34, z: 860, biome: 'redwood', cliffSide: 0, dampness: 0.6 },
    // Climbing back out to northern Marin emerald headlands
    { x: -1320, y: 54, z: 420, biome: 'bluff', cliffSide: 1, dampness: 0.35 },
    { x: -1440, y: 74, z: -40, biome: 'bluff', cliffSide: 1, dampness: 0.25 },
    { x: -1280, y: 82, z: -520, biome: 'coast', cliffSide: 1, dampness: 0.2 },
    { x: -940, y: 70, z: -960, biome: 'coast', cliffSide: 1, dampness: 0.18 },
    { x: -480, y: 60, z: -r + 80, biome: 'coast', cliffSide: 1, dampness: 0.15 },
  ];
  return buildSplineFromWaypoints('highway-101', pts, 4.3, 0.11);
}

/**
 * Route 2: Big Sur — Highway 1 & Bixby Cliffs (~9.8 km)
 * Sheer granite bluffs above turquoise Pacific surf, hero Bixby Creek
 * open-spandrel concrete arch bridge early on, crests & plunges, cypress groves.
 */
function createBigSur(): RoadSpline {
  const pts: ControlWaypoint[] = [
    // Opening cliff approach heading straight toward Bixby Creek Arch Bridge!
    { x: 0, y: 54, z: -1420, biome: 'coast', cliffSide: 1, dampness: 0.12 },
    { x: 360, y: 52, z: -1400, biome: 'coast', cliffSide: 1, dampness: 0.12 },
    // Hero Bixby Creek Concrete Arch Bridge spanning deep coastal canyon
    { x: 740, y: 54, z: -1310, biome: 'bridge', isBridge: true, cliffSide: 0, dampness: 0.08, widthScale: 0.94 },
    { x: 1060, y: 56, z: -1150, biome: 'bridge', isBridge: true, cliffSide: 0, dampness: 0.08, widthScale: 0.94 },
    // Hurricane Point dramatic elevation climb & sweeping bluff curves
    { x: 1360, y: 78, z: -860, biome: 'bluff', cliffSide: 1, dampness: 0.16 },
    { x: 1580, y: 96, z: -440, biome: 'bluff', cliffSide: 1, dampness: 0.22 },
    { x: 1490, y: 84, z: 20, biome: 'coast', cliffSide: 1, dampness: 0.18 },
    // Plunging coastal S-bends above rocky sea stacks
    { x: 1220, y: 52, z: 420, biome: 'coast', cliffSide: 1, dampness: 0.2 },
    { x: 1340, y: 36, z: 860, biome: 'coast', cliffSide: 1, dampness: 0.25 },
    { x: 960, y: 44, z: 1240, biome: 'bluff', cliffSide: 1, dampness: 0.2 },
    { x: 480, y: 66, z: 1420, biome: 'bluff', cliffSide: 1, dampness: 0.18 },
    // Second canyon arch crossing
    { x: 20, y: 62, z: 1380, biome: 'bridge', isBridge: true, cliffSide: 0, dampness: 0.1, widthScale: 0.94 },
    // Point Sur rolling cypress bluffs & cliffside turnouts
    { x: -460, y: 54, z: 1440, biome: 'coast', cliffSide: 1, dampness: 0.22 },
    { x: -940, y: 72, z: 1180, biome: 'bluff', cliffSide: 1, dampness: 0.18 },
    { x: -1340, y: 88, z: 760, biome: 'bluff', cliffSide: 1, dampness: 0.16 },
    { x: -1520, y: 64, z: 240, biome: 'coast', cliffSide: 1, dampness: 0.18 },
    { x: -1380, y: 42, z: -320, biome: 'coast', cliffSide: 1, dampness: 0.22 },
    { x: -1160, y: 48, z: -840, biome: 'coast', cliffSide: 1, dampness: 0.15 },
    { x: -640, y: 56, z: -1280, biome: 'coast', cliffSide: 1, dampness: 0.12 },
  ];
  return buildSplineFromWaypoints('big-sur', pts, 4.3, 0.12);
}

/**
 * Route 3: Pacific Coast Highway — Malibu & Laguna Sunset (~10.4 km)
 * Fast, flowing oceanfront boulevard with sunlit sandstone bluffs, tall
 * California palms, hidden turquoise coves, and coastal hillside homes.
 */
function createPchMalibu(): RoadSpline {
  const pts: ControlWaypoint[] = [
    { x: 0, y: 9, z: -1560, biome: 'palm', cliffSide: 1, dampness: 0.05 },
    { x: 520, y: 11, z: -1540, biome: 'palm', cliffSide: 1, dampness: 0.05 },
    { x: 1020, y: 18, z: -1340, biome: 'coast', cliffSide: 1, dampness: 0.06 },
    { x: 1460, y: 28, z: -960, biome: 'bluff', cliffSide: 1, dampness: 0.06 },
    { x: 1720, y: 16, z: -440, biome: 'palm', cliffSide: 1, dampness: 0.08 },
    { x: 1680, y: 8, z: 120, biome: 'palm', cliffSide: 1, dampness: 0.08 },
    // Fast flowing Malibu cove sweepers
    { x: 1460, y: 12, z: 680, biome: 'palm', cliffSide: 1, dampness: 0.06 },
    { x: 1080, y: 24, z: 1180, biome: 'bluff', cliffSide: 1, dampness: 0.05 },
    { x: 560, y: 34, z: 1480, biome: 'bluff', cliffSide: 1, dampness: 0.04 },
    { x: -20, y: 22, z: 1580, biome: 'coast', cliffSide: 1, dampness: 0.06 },
    { x: -620, y: 10, z: 1460, biome: 'palm', cliffSide: 1, dampness: 0.08 },
    // Laguna Beach coastal hillside curves
    { x: -1160, y: 16, z: 1160, biome: 'palm', cliffSide: 1, dampness: 0.06 },
    { x: -1560, y: 30, z: 680, biome: 'bluff', cliffSide: 1, dampness: 0.05 },
    { x: -1720, y: 22, z: 80, biome: 'coast', cliffSide: 1, dampness: 0.06 },
    { x: -1580, y: 11, z: -520, biome: 'palm', cliffSide: 1, dampness: 0.07 },
    { x: -1240, y: 14, z: -1060, biome: 'palm', cliffSide: 1, dampness: 0.06 },
    { x: -640, y: 10, z: -1440, biome: 'palm', cliffSide: 1, dampness: 0.05 },
  ];
  return buildSplineFromWaypoints('pch-malibu', pts, 4.4, 0.105);
}

/**
 * Route 4: Amalfi Drive — SS163 (~8.6 km)
 * Technical narrow Mediterranean cliffside ribbon carved into limestone
 * cliffs above deep azure water, with arched stone rock-cut tunnels and
 * terraced pastel cliffside villages.
 */
function createAmalfiSS163(): RoadSpline {
  const pts: ControlWaypoint[] = [
    // Positano cliffside village opening vista
    { x: 0, y: 48, z: -1180, biome: 'village', cliffSide: 1, dampness: 0.05 },
    { x: 340, y: 52, z: -1160, biome: 'village', cliffSide: 1, dampness: 0.05 },
    { x: 640, y: 46, z: -1040, biome: 'coast', cliffSide: 1, dampness: 0.08 },
    // First arched stone rock-cut tunnel!
    { x: 880, y: 44, z: -840, biome: 'tunnel', isTunnel: true, cliffSide: 1, dampness: 0.18, widthScale: 0.92 },
    { x: 1040, y: 46, z: -600, biome: 'coast', cliffSide: 1, dampness: 0.08 },
    // Technical limestone cliff S-bends
    { x: 1180, y: 60, z: -260, biome: 'bluff', cliffSide: 1, dampness: 0.06 },
    { x: 1020, y: 72, z: 80, biome: 'bluff', cliffSide: 1, dampness: 0.06 },
    { x: 1140, y: 64, z: 420, biome: 'village', cliffSide: 1, dampness: 0.05 },
    { x: 880, y: 54, z: 780, biome: 'village', cliffSide: 1, dampness: 0.05 },
    // Second limestone rock-cut tunnel
    { x: 540, y: 48, z: 1020, biome: 'tunnel', isTunnel: true, cliffSide: 1, dampness: 0.2, widthScale: 0.92 },
    { x: 180, y: 42, z: 1160, biome: 'coast', cliffSide: 1, dampness: 0.08 },
    // Furore fjord bridge & dramatic gorge
    { x: -180, y: 40, z: 1180, biome: 'bridge', isBridge: true, cliffSide: 0, dampness: 0.08, widthScale: 0.9 },
    { x: -540, y: 52, z: 1040, biome: 'village', cliffSide: 1, dampness: 0.05 },
    { x: -880, y: 68, z: 820, biome: 'bluff', cliffSide: 1, dampness: 0.06 },
    { x: -1120, y: 80, z: 440, biome: 'bluff', cliffSide: 1, dampness: 0.06 },
    { x: -1020, y: 74, z: 60, biome: 'coast', cliffSide: 1, dampness: 0.07 },
    // Third stone tunnel emerging toward Ravello/Positano overlook
    { x: -1120, y: 62, z: -320, biome: 'tunnel', isTunnel: true, cliffSide: 1, dampness: 0.18, widthScale: 0.92 },
    { x: -940, y: 54, z: -720, biome: 'village', cliffSide: 1, dampness: 0.05 },
    { x: -540, y: 50, z: -1040, biome: 'village', cliffSide: 1, dampness: 0.05 },
  ];
  return buildSplineFromWaypoints('amalfi-ss163', pts, 4.0, 0.115);
}

/**
 * Route 5: Stelvio Pass (~8.8 km)
 * Iconic stacked switchback hairpins climbing a sheer alpine valley face so
 * you constantly look back down over the stacked switchbacks below, then
 * sweeping around a high-altitude snow-rimmed alpine ridge back to the valley.
 */
function createStelvioPass(): RoadSpline {
  const pts: ControlWaypoint[] = [
    // Valley floor approach looking straight up at the stacked switchbacks!
    { x: -180, y: 36, z: -960, biome: 'alpine', cliffSide: 0, dampness: 0.08 },
    { x: 160, y: 44, z: -940, biome: 'alpine', cliffSide: 0, dampness: 0.08 },

    // Tier 1 switchback (climbing East -> Hairpin Right -> climbing West)
    { x: 460, y: 60, z: -860, biome: 'alpine', cliffSide: -1, dampness: 0.08 },
    { x: 520, y: 72, z: -740, biome: 'alpine', cliffSide: -1, dampness: 0.1, widthScale: 1.08 }, // Hairpin 1
    { x: 200, y: 84, z: -690, biome: 'alpine', cliffSide: 1, dampness: 0.08 },
    { x: -180, y: 98, z: -640, biome: 'alpine', cliffSide: 1, dampness: 0.08 },

    // Tier 2 switchback (Hairpin Left -> climbing East, 40m above Tier 1!)
    { x: -290, y: 112, z: -530, biome: 'alpine', cliffSide: 1, dampness: 0.1, widthScale: 1.08 }, // Hairpin 2
    { x: 60, y: 126, z: -470, biome: 'alpine', cliffSide: -1, dampness: 0.08 },
    { x: 420, y: 142, z: -410, biome: 'alpine', cliffSide: -1, dampness: 0.08 },

    // Tier 3 switchback (Hairpin Right -> climbing West, panoramic view of Tiers 1 & 2!)
    { x: 510, y: 158, z: -290, biome: 'alpine', cliffSide: -1, dampness: 0.1, widthScale: 1.08 }, // Hairpin 3
    { x: 180, y: 174, z: -230, biome: 'alpine', cliffSide: 1, dampness: 0.08 },
    { x: -200, y: 190, z: -170, biome: 'alpine', cliffSide: 1, dampness: 0.08 },

    // Tier 4 switchback (Hairpin Left -> climbing East toward summit!)
    { x: -300, y: 206, z: -50, biome: 'alpine', cliffSide: 1, dampness: 0.1, widthScale: 1.08 }, // Hairpin 4
    { x: 80, y: 222, z: 20, biome: 'alpine', cliffSide: -1, dampness: 0.08 },
    { x: 440, y: 238, z: 90, biome: 'alpine', cliffSide: -1, dampness: 0.08 },

    // Tier 5 summit hairpin -> Alpine Summit Ridge Overlook (y = 264m!)
    { x: 510, y: 254, z: 220, biome: 'alpine', cliffSide: -1, dampness: 0.1, widthScale: 1.08 }, // Hairpin 5
    { x: 240, y: 266, z: 360, biome: 'alpine', cliffSide: 0, dampness: 0.12 },
    { x: -160, y: 268, z: 460, biome: 'alpine', cliffSide: 0, dampness: 0.14 },
    { x: -580, y: 252, z: 420, biome: 'alpine', cliffSide: 1, dampness: 0.12 },

    // Sweeping high-speed alpine ridge descent along the far valley wall back to base
    { x: -940, y: 218, z: 220, biome: 'alpine', cliffSide: 1, dampness: 0.1 },
    { x: -1120, y: 174, z: -120, biome: 'alpine', cliffSide: 1, dampness: 0.08 },
    { x: -1040, y: 130, z: -480, biome: 'alpine', cliffSide: 1, dampness: 0.08 },
    { x: -820, y: 88, z: -780, biome: 'alpine', cliffSide: 1, dampness: 0.08 },
    { x: -520, y: 52, z: -930, biome: 'alpine', cliffSide: 0, dampness: 0.08 },
  ];
  return buildSplineFromWaypoints('stelvio-pass', pts, 4.0, 0.12);
}

const splineCache = new Map<SingleRouteId, RoadSpline>();

export function getRouteSpline(routeId: SingleRouteId): RoadSpline {
  const existing = splineCache.get(routeId);
  if (existing) return existing;

  let spline: RoadSpline;
  switch (routeId) {
    case 'highway-101':
      spline = createHighway101();
      break;
    case 'big-sur':
      spline = createBigSur();
      break;
    case 'pch-malibu':
      spline = createPchMalibu();
      break;
    case 'amalfi-ss163':
      spline = createAmalfiSS163();
      break;
    case 'stelvio-pass':
      spline = createStelvioPass();
      break;
  }
  splineCache.set(routeId, spline);
  return spline;
}
