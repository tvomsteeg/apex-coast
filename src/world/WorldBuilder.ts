import * as THREE from 'three';
import type { AtmospherePreset, RouteMetadata, SingleRouteId } from '../types';
import { ROUTES } from '../config/routes';
import type { RoadFrame, RoadSpline } from './RoadSpline';
import type { ProceduralTextureSet } from './ProceduralTextures';
import {
  createAsphaltMaterial,
  createGodRayMaterial,
  createOceanMaterial,
  createSkyMaterial,
  updateSkyMaterial,
} from './Shaders';

interface SpanRange {
  startIdx: number;
  endIdx: number;
}

interface SeaStackInfo {
  x: number;
  z: number;
  radius: number;
  height: number;
}

// ============================================================================
// DETERMINISTIC NOISE HELPERS (FOR TERRAIN & PROP SCATTERING)
// ============================================================================

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2D(ix: number, iz: number): number {
  let h = (ix * 374761393 + iz * 668265263) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2D(ix, iz);
  const b = hash2D(ix + 1, iz);
  const c = hash2D(ix, iz + 1);
  const d = hash2D(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm2D(x: number, z: number, octaves = 4): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    val += valueNoise2D(x * freq, z * freq) * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.03;
  }
  return val / norm;
}

function ridged2D(x: number, z: number, octaves = 4): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    const n = 1.0 - Math.abs(valueNoise2D(x * freq, z * freq) * 2.0 - 1.0);
    val += n * n * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.07;
  }
  return val / norm;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function findContiguousSpans(
  frames: RoadFrame[],
  predicate: (f: RoadFrame) => boolean
): SpanRange[] {
  const n = frames.length;
  const spans: SpanRange[] = [];
  let inSpan = false;
  let start = 0;

  for (let i = 0; i < n; i++) {
    const active = predicate(frames[i]);
    if (active && !inSpan) {
      inSpan = true;
      start = i;
    } else if (!active && inSpan) {
      inSpan = false;
      spans.push({ startIdx: start, endIdx: i - 1 });
    }
  }
  if (inSpan) {
    if (spans.length > 0 && spans[0].startIdx === 0) {
      spans[0].startIdx = start;
    } else {
      spans.push({ startIdx: start, endIdx: n - 1 });
    }
  }
  return spans;
}

/**
 * Computes the physical uphill/cliff direction (+1 = +right, -1 = -right, 0 = valley)
 * accounting for Stelvio's stacked alpine switchback geometry.
 */
function getEffectiveCliffSide(routeId: SingleRouteId, frame: RoadFrame): -1 | 0 | 1 {
  if (routeId !== 'stelvio-pass') {
    return frame.cliffSide;
  }
  // On Stelvio Pass, the switchback mountain face rises cleanly toward +Z,
  // while the far west ridge descent has its mountain wall toward -X.
  if (frame.position.z < -895 && frame.position.x > -620 && frame.position.x < 340) {
    return 0; // Valley approach floor
  }
  if (frame.position.x < -560) {
    // West ridge descent: outward (-X) is mountain wall, inward (+X) is open valley
    return frame.right.x < 0 ? 1 : -1;
  }
  if (frame.position.z > 320 && frame.position.y > 245) {
    return 0; // High alpine summit ridge
  }
  // Stacked switchbacks: +Z is uphill mountain face, -Z is panoramic downhill view!
  return frame.right.z >= 0 ? 1 : -1;
}

// Reusable scratch vectors/matrices to avoid per-frame GC allocations
const _tmpObj = new THREE.Object3D();
const _tmpVecA = new THREE.Vector3();
const _tmpVecB = new THREE.Vector3();
const _tmpColor = new THREE.Color();
const _tmpMat4 = new THREE.Matrix4();
const _tmpQuat = new THREE.Quaternion();
const _upVec = new THREE.Vector3(0, 1, 0);

/**
 * Sets obj.quaternion to a proper right-handed basis (det = +1) where
 * local +X = -right, local +Y = normal (road up), local +Z = tangent (road forward).
 */
function setFrameBasis(f: RoadFrame, obj: THREE.Object3D): void {
  _tmpVecB.copy(f.right).negate();
  _tmpMat4.makeBasis(_tmpVecB, f.normal, f.tangent);
  obj.quaternion.setFromRotationMatrix(_tmpMat4);
}

export class WorldBuilder {
  public readonly group: THREE.Group;
  public readonly skyMesh: THREE.Mesh;
  public readonly oceanMesh: THREE.Mesh | null;
  public readonly asphaltMaterial: THREE.ShaderMaterial;
  public readonly skyMaterial: THREE.ShaderMaterial;
  public readonly oceanMaterial: THREE.ShaderMaterial | null;

  private readonly routeId: SingleRouteId;
  private readonly meta: RouteMetadata;
  private readonly spline: RoadSpline;
  private readonly textures: ProceduralTextureSet;

  // Strictly track route-owned GPU resources for zero-leak dispose()
  private readonly ownedGeometries: THREE.BufferGeometry[] = [];
  private readonly ownedMaterials: THREE.Material[] = [];
  private readonly ownedTextures: THREE.Texture[] = [];

  // Dynamic atmosphere-responsive materials
  private readonly godRayMaterials: THREE.ShaderMaterial[] = [];
  private readonly studAmberMaterials: THREE.MeshStandardMaterial[] = [];
  private readonly studWhiteMaterials: THREE.MeshStandardMaterial[] = [];
  private readonly nightWindowMaterials: THREE.MeshStandardMaterial[] = [];
  private readonly tunnelLightMaterials: THREE.MeshStandardMaterial[] = [];
  private readonly beaconMaterials: THREE.MeshStandardMaterial[] = [];

  constructor(
    routeId: SingleRouteId,
    spline: RoadSpline,
    preset: AtmospherePreset,
    textures: ProceduralTextureSet
  ) {
    this.routeId = routeId;
    this.meta = ROUTES[routeId];
    this.spline = spline;
    this.textures = textures;
    this.group = new THREE.Group();
    this.group.name = `world-${routeId}`;

    // 1. Atmospheric Sky Dome
    this.skyMaterial = this.trackMat(createSkyMaterial(preset));
    const skyGeo = this.trackGeo(new THREE.SphereGeometry(4200, 32, 20));
    this.skyMesh = new THREE.Mesh(skyGeo, this.skyMaterial);
    this.skyMesh.frustumCulled = false;
    this.skyMesh.renderOrder = -100;
    this.group.add(this.skyMesh);

    // 2. Asphalt Road Ribbon + Shoulders + Retaining Wall / Embankment Skirts
    this.asphaltMaterial = this.trackMat(createAsphaltMaterial(textures, preset));
    this.asphaltMaterial.uniforms.uEuroMarkings.value =
      routeId === 'amalfi-ss163' || routeId === 'stelvio-pass' ? 1.0 : 0.0;
    this.asphaltMaterial.uniforms.uFogDensity.value =
      this.meta.fogDensity * preset.fogDensityScale;

    this.buildRoadRibbon();
    this.buildShouldersAndSkirts();

    // 3. Sculpted Continuous Terrain (Corridor Strips + Macro Heightfield + Distant Peaks)
    const seaStacks = this.computeSeaStackLocations();
    this.buildCorridorTerrainStrips();
    this.buildMacroTerrain();
    if (routeId === 'stelvio-pass') {
      this.buildStelvioPeakRing();
    }

    // 4. Animated Ocean + Shore Distance Map + Sea Stacks
    if (this.meta.hasOcean) {
      this.oceanMaterial = this.trackMat(createOceanMaterial(preset, this.meta.palette));
      this.oceanMaterial.uniforms.uFogDensity.value =
        this.meta.fogDensity * preset.fogDensityScale;

      const { shoreTex, bounds } = this.buildShoreDistanceTexture(seaStacks);
      this.oceanMaterial.uniforms.uShoreMap.value = shoreTex;
      this.oceanMaterial.uniforms.uShoreBounds.value.copy(bounds);

      const oceanGeo = this.trackGeo(new THREE.PlaneGeometry(9200, 9200, 92, 92));
      oceanGeo.rotateX(-Math.PI * 0.5);
      this.oceanMesh = new THREE.Mesh(oceanGeo, this.oceanMaterial);
      this.oceanMesh.position.y = this.meta.oceanLevel;
      this.oceanMesh.frustumCulled = false;
      this.group.add(this.oceanMesh);

      this.buildSeaStacks(seaStacks);
    } else {
      this.oceanMaterial = null;
      this.oceanMesh = null;
    }

    // 5. Bridges & Tunnels (Detected directly from spline spans)
    this.buildBridges();
    this.buildTunnels();

    // 6. Iconic Route-Specific Hero Landmarks & Instanced Foliage / Architecture
    this.buildRouteLandmarksAndProps();

    // 7. Universal High-Craft Roadside Furniture (Guardrails + Cat's-Eye Road Studs)
    this.buildGuardrailsAndParapets();
    this.buildCatsEyeRoadStuds();

    // Apply initial atmosphere state
    const initSunDir = this.computeSunDirFromPreset(preset);
    this.applyAtmosphere(preset, initSunDir);
  }

  private trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.ownedGeometries.push(geo);
    return geo;
  }

  private trackMat<T extends THREE.Material>(mat: T): T {
    this.ownedMaterials.push(mat);
    return mat;
  }

  private trackTex<T extends THREE.Texture>(tex: T): T {
    this.ownedTextures.push(tex);
    return tex;
  }

  private computeSunDirFromPreset(preset: AtmospherePreset): THREE.Vector3 {
    const elev = THREE.MathUtils.degToRad(preset.sunElevationDeg);
    const azim = THREE.MathUtils.degToRad(preset.sunAzimuthDeg);
    const cosE = Math.cos(elev);
    return new THREE.Vector3(Math.sin(azim) * cosE, Math.sin(elev), Math.cos(azim) * cosE).normalize();
  }

  // ==========================================================================
  // ROAD RIBBON, GRAVEL SHOULDERS, CURBS & RETAINING SKIRTS
  // ==========================================================================

  private buildRoadRibbon(): void {
    const frames = this.spline.frames;
    const n = frames.length;
    const cols = 7;
    const uCoords = [0, 0.16, 0.35, 0.5, 0.65, 0.84, 1.0];
    const rowCount = n + 1;
    const vertCount = rowCount * cols;

    const positions = new Float32Array(vertCount * 3);
    const normals = new Float32Array(vertCount * 3);
    const tangents = new Float32Array(vertCount * 3);
    const uvs = new Float32Array(vertCount * 2);
    const dampness = new Float32Array(vertCount);
    const indices: number[] = [];

    for (let i = 0; i <= n; i++) {
      const f = frames[i % n];
      const sDist = i === n ? this.spline.totalLength : f.s;
      const halfW = f.roadWidth * 0.5;

      for (let c = 0; c < cols; c++) {
        const u = uCoords[c];
        const lat = (u * 2 - 1) * halfW;
        const crownRatio = Math.abs(u * 2 - 1);
        // Match exact 3.5cm micro-crown from RoadSpline.queryGroundAt
        const crownY = (1 - crownRatio * crownRatio) * 0.035;

        const vIdx = i * cols + c;
        positions[vIdx * 3] = f.position.x + f.right.x * lat + f.normal.x * crownY;
        positions[vIdx * 3 + 1] = f.position.y + f.right.y * lat + f.normal.y * crownY;
        positions[vIdx * 3 + 2] = f.position.z + f.right.z * lat + f.normal.z * crownY;

        normals[vIdx * 3] = f.normal.x;
        normals[vIdx * 3 + 1] = f.normal.y;
        normals[vIdx * 3 + 2] = f.normal.z;

        tangents[vIdx * 3] = f.tangent.x;
        tangents[vIdx * 3 + 1] = f.tangent.y;
        tangents[vIdx * 3 + 2] = f.tangent.z;

        uvs[vIdx * 2] = u;
        uvs[vIdx * 2 + 1] = sDist;

        dampness[vIdx] = f.dampness;
      }

      if (i < n) {
        for (let c = 0; c < cols - 1; c++) {
          const p00 = i * cols + c;
          const p01 = p00 + 1;
          const p10 = (i + 1) * cols + c;
          const p11 = p10 + 1;
          // Verified UP-facing winding: (p01-p00) x (p10-p00) = (+right) x (+tangent) = +normal
          indices.push(p00, p01, p10);
          indices.push(p01, p11, p10);
        }
      }
    }

    const geo = this.trackGeo(new THREE.BufferGeometry());
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geo.setAttribute('aTangent', new THREE.BufferAttribute(tangents, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute('aDampness', new THREE.BufferAttribute(dampness, 1));
    geo.setIndex(indices);

    const mesh = new THREE.Mesh(geo, this.asphaltMaterial);
    mesh.receiveShadow = true;
    this.group.add(mesh);
  }

  private buildShouldersAndSkirts(): void {
    const frames = this.spline.frames;
    const n = frames.length;
    const isStoneRoute = this.routeId === 'amalfi-ss163' || this.routeId === 'stelvio-pass';

    const gravelColor = new THREE.Color(
      this.routeId === 'pch-malibu'
        ? '#9d896c'
        : this.routeId === 'amalfi-ss163'
        ? '#a7a093'
        : this.routeId === 'stelvio-pass'
        ? '#86888d'
        : '#6e685c'
    );
    const wallColor = new THREE.Color(
      isStoneRoute ? '#9c968a' : this.meta.palette.cliffRock
    ).multiplyScalar(0.86);
    const bridgeDeckColor = new THREE.Color('#b8b3a8');

    // Build left (-1) and right (+1) shoulder + retaining wall / embankment skirt ribbons
    const positions: number[] = [];
    const colors: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];

    for (const side of [-1, 1] as const) {
      const baseVertexOffset = positions.length / 3;
      // 4 stations per side:
      // 0: asphalt outer edge
      // 1: outer gravel shoulder / bridge curb top
      // 2: shoulder lip / bridge parapet outer top
      // 3: retaining skirt bottom (18m down on drop-off, 4.5m under bridge box girder, 5m on cliff)
      const stations = 4;

      for (let i = 0; i <= n; i++) {
        const f = frames[i % n];
        const sDist = i === n ? this.spline.totalLength : f.s;
        const halfW = f.roadWidth * 0.5;
        const sh = f.shoulderWidth;
        const cliffSide = getEffectiveCliffSide(this.routeId, f);
        const isDropSide = cliffSide !== 0 && side !== cliffSide;

        const pts: Array<{ lat: number; dy: number; col: THREE.Color; vOff: number }> = [];

        if (f.isBridge) {
          // Raised concrete sidewalk curb + bridge box-girder skirt
          pts.push({ lat: side * halfW, dy: -0.01, col: bridgeDeckColor, vOff: 0 });
          pts.push({ lat: side * (halfW + sh * 0.55), dy: 0.28, col: bridgeDeckColor, vOff: 0.3 });
          pts.push({ lat: side * (halfW + sh * 0.82), dy: 0.24, col: bridgeDeckColor, vOff: 0.55 });
          pts.push({ lat: side * (halfW + sh * 0.65), dy: -3.4, col: wallColor, vOff: 1.5 });
        } else {
          const skirtDrop = isDropSide ? (this.routeId === 'stelvio-pass' ? -16.5 : -24.0) : -5.5;
          const skirtOut = isDropSide ? sh + (isStoneRoute ? 2.2 : 5.5) : sh + 1.8;

          pts.push({ lat: side * halfW, dy: -0.008, col: gravelColor, vOff: 0 });
          pts.push({
            lat: side * (halfW + sh),
            dy: -Math.min(0.08, sh * 0.03),
            col: gravelColor,
            vOff: 0.35,
          });
          pts.push({
            lat: side * (halfW + sh + 0.55),
            dy: -0.26,
            col: wallColor,
            vOff: 0.55,
          });
          pts.push({
            lat: side * (halfW + skirtOut),
            dy: skirtDrop,
            col: wallColor,
            vOff: 1.8,
          });
        }

        for (let k = 0; k < stations; k++) {
          const p = pts[k];
          const wx = f.position.x + f.right.x * p.lat;
          const wy = f.position.y + f.right.y * p.lat + p.dy;
          const wz = f.position.z + f.right.z * p.lat;
          positions.push(wx, wy, wz);

          // Slight vertex shading gradient down the embankment skirt
          const shade = k === 3 ? 0.72 : k === 2 ? 0.9 : 1.0;
          colors.push(p.col.r * shade, p.col.g * shade, p.col.b * shade);
          uvs.push(p.vOff, sDist * 0.08);
        }

        if (i < n) {
          for (let k = 0; k < stations - 1; k++) {
            const p00 = baseVertexOffset + i * stations + k;
            const p01 = p00 + 1;
            const p10 = baseVertexOffset + (i + 1) * stations + k;
            const p11 = p10 + 1;
            if (side === 1) {
              // Moving outward along +right
              indices.push(p00, p01, p10);
              indices.push(p01, p11, p10);
            } else {
              // Moving outward along -right -> reverse winding to face UP/OUT
              indices.push(p00, p10, p01);
              indices.push(p01, p10, p11);
            }
          }
        }
      }
    }

    const geo = this.trackGeo(new THREE.BufferGeometry());
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();

    const mat = this.trackMat(
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        map: this.textures.cliffColor,
        normalMap: this.textures.cliffNormal,
        normalScale: new THREE.Vector2(0.55, 0.55),
        roughness: 0.92,
        metalness: 0.02,
      })
    );
    const mesh = new THREE.Mesh(geo, mat);
    mesh.receiveShadow = true;
    this.group.add(mesh);
  }

  // ==========================================================================
  // SCULPTED CONTINUOUS TERRAIN (CORRIDOR STRIPS + MACRO HEIGHTFIELD)
  // ==========================================================================

  /**
   * High-resolution terrain ribbons attached directly to the spline's outer shoulder edge
   * (skipping bridges) so the road-to-cliff and road-to-bluff seams are razor-sharp with zero clipping.
   */
  private buildCorridorTerrainStrips(): void {
    const frames = this.spline.frames;
    const n = frames.length;
    const pal = this.meta.palette;
    const cLow = new THREE.Color(pal.terrainLow);
    const cMid = new THREE.Color(pal.terrainMid);
    const cHigh = new THREE.Color(pal.terrainHigh);
    const cCliff = new THREE.Color(pal.cliffRock);

    const positions: number[] = [];
    const colors: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];

    // Sample every 2nd frame (~8.4m spacing) for smooth high-detail cliffs without bloat
    const step = 2;
    const rowIndices: number[] = [];
    for (let i = 0; i < n; i += step) {
      rowIndices.push(i);
    }
    rowIndices.push(0); // Close loop seamlessly
    const rows = rowIndices.length;

    const lateralOffsets =
      this.routeId === 'stelvio-pass'
        ? [0.2, 4.0, 11.0, 21.0, 32.0, 42.0]
        : [0.2, 5.0, 14.0, 28.0, 46.0, 66.0];
    const cols = lateralOffsets.length;

    for (const side of [-1, 1] as const) {
      const baseV = positions.length / 3;

      for (let r = 0; r < rows; r++) {
        const fi = rowIndices[r];
        const f = frames[fi];
        const halfW = f.roadWidth * 0.5;
        const sh = f.shoulderWidth;
        const cliffSide = getEffectiveCliffSide(this.routeId, f);
        const isCliff = cliffSide !== 0 && side === cliffSide;
        const isDrop = cliffSide !== 0 && side !== cliffSide;

        // Flat horizontal right vector so steep banking doesn't distort cliffs
        const flatRx = f.right.x;
        const flatRz = f.right.z;
        const rLen = Math.hypot(flatRx, flatRz) || 1;
        const rx = (flatRx / rLen) * side;
        const rz = (flatRz / rLen) * side;

        const baseX = f.position.x + f.right.x * (side * (halfW + sh));
        const baseY = f.position.y + f.right.y * (side * (halfW + sh)) - 0.14;
        const baseZ = f.position.z + f.right.z * (side * (halfW + sh));

        for (let c = 0; c < cols; c++) {
          const d = lateralOffsets[c];
          const wx = baseX + rx * d;
          const wz = baseZ + rz * d;

          const nRock = fbm2D(wx * 0.022, wz * 0.022, 3);
          const nRidge = ridged2D(wx * 0.014, wz * 0.014, 3);

          let wy = baseY;
          let rockBlend = 0.25;

          if (f.isBridge) {
            // Plunge steeply underneath bridge abutments so canyon stays wide open
            wy = this.meta.oceanLevel - 16;
            rockBlend = 0.9;
          } else if (f.isTunnel && isCliff) {
            // Limestone mountain headland rises steeply right beside/over tunnel
            const t = c / (cols - 1);
            wy = baseY + Math.pow(t, 0.72) * (36 + nRidge * 28);
            rockBlend = 0.95;
          } else if (isCliff) {
            const t = c / (cols - 1);
            const cliffScale =
              this.routeId === 'amalfi-ss163'
                ? 44
                : this.routeId === 'big-sur'
                ? 38
                : this.routeId === 'stelvio-pass'
                ? 24
                : this.routeId === 'pch-malibu'
                ? 26
                : 32;
            const rise = Math.pow(t, 1.28) * (cliffScale + nRidge * 24) + (nRock - 0.5) * 11 * t;
            // Outer edge tucks smoothly toward macro terrain height
            const tuck = c === cols - 1 ? -4.5 : 0;
            wy = baseY + rise + tuck;
            rockBlend = smoothstep(0.08, 0.55, t) * (this.routeId === 'amalfi-ss163' ? 0.92 : 0.78);
          } else if (isDrop) {
            const t = c / (cols - 1);
            const dropDepth =
              this.routeId === 'stelvio-pass'
                ? 26
                : Math.max(24, baseY - this.meta.oceanLevel + 16);
            const drop = Math.pow(t, 1.12) * dropDepth;
            wy = baseY - 0.35 - drop + (nRock - 0.5) * 7.5 * t * (1 - t * 0.4);
            rockBlend = smoothstep(0.1, 0.7, t) * 0.72;
          } else {
            // Valley floor (Highway 101 redwoods, Stelvio base/summit)
            const t = c / (cols - 1);
            const valleyRise =
              this.routeId === 'highway-101'
                ? Math.pow(t, 1.25) * (16 + nRock * 14) - 0.6
                : Math.pow(t, 1.3) * (12 + nRidge * 14) - 0.8;
            wy = baseY + valleyRise + (c === cols - 1 ? -3.0 : 0);
            rockBlend = 0.22 + (nRidge - 0.4) * 0.3;
          }

          positions.push(wx, wy, wz);
          uvs.push(wx * 0.032, wz * 0.032);

          // Elevation + slope color blend
          const elevT = smoothstep(this.meta.oceanLevel + 10, 140, wy);
          _tmpColor.copy(cLow).lerp(cMid, smoothstep(0.0, 0.55, elevT));
          if (elevT > 0.55) {
            _tmpColor.lerp(cHigh, smoothstep(0.55, 1.0, elevT));
          }
          _tmpColor.lerp(cCliff, Math.max(0, Math.min(1, rockBlend)));
          // Darken tide-line wet rock near ocean
          if (this.meta.hasOcean && wy < this.meta.oceanLevel + 4.5) {
            const wetT = 1.0 - smoothstep(this.meta.oceanLevel - 1.5, this.meta.oceanLevel + 4.5, wy);
            _tmpColor.multiplyScalar(1.0 - wetT * 0.38);
          }
          // Subtle noise mottling
          const mottle = 0.88 + nRock * 0.24;
          colors.push(_tmpColor.r * mottle, _tmpColor.g * mottle, _tmpColor.b * mottle);
        }

        if (r < rows - 1) {
          const fNext = frames[rowIndices[r + 1]];
          // Skip bridge spans completely so canyons remain open
          if (!f.isBridge && !fNext.isBridge) {
            for (let c = 0; c < cols - 1; c++) {
              const p00 = baseV + r * cols + c;
              const p01 = p00 + 1;
              const p10 = baseV + (r + 1) * cols + c;
              const p11 = p10 + 1;
              if (side === 1) {
                indices.push(p00, p01, p10);
                indices.push(p01, p11, p10);
              } else {
                indices.push(p00, p10, p01);
                indices.push(p01, p10, p11);
              }
            }
          }
        }
      }
    }

    const geo = this.trackGeo(new THREE.BufferGeometry());
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();

    const mat = this.trackMat(
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        map: this.textures.cliffColor,
        normalMap: this.textures.cliffNormal,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughness: 0.9,
        metalness: 0.02,
      })
    );
    const mesh = new THREE.Mesh(geo, mat);
    mesh.receiveShadow = true;
    this.group.add(mesh);
  }

  /**
   * Computes continuous world terrain elevation at any (x, z) anchored seamlessly
   * to RoadSpline with zero road clipping, open bridge canyons, and mountain headlands over tunnels.
   */
  private evaluateMacroTerrainHeight(x: number, z: number): number {
    const nearest = this.spline.getNearestFrameForTerrain(x, z);
    const f = nearest.frame;
    const dist = Math.sqrt(nearest.distSq2D);
    const signedLat = nearest.signedLat;
    const roadClearance = f.roadWidth * 0.5 + f.shoulderWidth + 3.5;

    const macroNoise = fbm2D(x * 0.0018, z * 0.0018, 4);
    const ridgeNoise = ridged2D(x * 0.0024 + 4.3, z * 0.0024 - 2.1, 4);
    const detailNoise = fbm2D(x * 0.009, z * 0.009, 3);

    if (this.routeId === 'stelvio-pass') {
      // Sweeping alpine mountainside rising smoothly with Z + flanking valley walls
      const zProgress = smoothstep(-1080, 480, z);
      let alpineBase = 24 + zProgress * 255;

      // Valley bowl dips lower in the middle-west valley between switchbacks & west ridge
      const valleyDip =
        Math.exp(-Math.pow((x + 620) / 360, 2)) *
        Math.exp(-Math.pow((z + 320) / 540, 2)) *
        72;
      alpineBase -= valleyDip;

      // Towering valley side walls outside east & west edges and behind summit (+Z)
      const westWall = smoothstep(-1050, -1750, x) * (240 + ridgeNoise * 190);
      const eastWall = smoothstep(540, 1300, x) * (230 + ridgeNoise * 200);
      const northSummitWall = smoothstep(460, 1280, z) * (280 + ridgeNoise * 240);
      const southDrop = smoothstep(-980, -1750, z) * 55;

      let rawY =
        alpineBase +
        westWall +
        eastWall +
        northSummitWall -
        southDrop +
        (ridgeNoise - 0.35) * 68 +
        (detailNoise - 0.5) * 18;

      // Anchor cleanly below nearest switchback road within 72m so zero tiers ever get buried
      const roadBlend = 1.0 - smoothstep(roadClearance + 4, 78, dist);
      const effCliff = getEffectiveCliffSide(this.routeId, f);
      const uphillSign = effCliff === 0 ? 0 : signedLat * effCliff;
      const roadAnchoredY =
        f.position.y -
        2.5 +
        (uphillSign > 0
          ? smoothstep(roadClearance, 72, Math.abs(signedLat)) * 22
          : -smoothstep(roadClearance, 72, Math.abs(signedLat)) * 24);

      rawY = rawY * (1.0 - roadBlend) + roadAnchoredY * roadBlend;
      // Absolute hard safety clamp directly beneath any road asphalt
      if (dist < roadClearance + 6) {
        rawY = Math.min(rawY, f.position.y - 2.2);
      }
      return rawY;
    }

    // Coastal routes: highway-101, big-sur, pch-malibu, amalfi-ss163
    const radialDist = Math.hypot(x, z);
    const loopAvgR =
      this.routeId === 'pch-malibu'
        ? 1600
        : this.routeId === 'big-sur'
        ? 1420
        : this.routeId === 'highway-101'
        ? 1350
        : 1150;

    // Under bridge spans: carve dramatic coastal canyon gorge down to sea level!
    if (f.isBridge && dist < 115) {
      const canyonFactor = 1.0 - smoothstep(26, 115, dist);
      const canyonFloor = this.meta.oceanLevel - 10 + detailNoise * 4;
      const wallY = f.position.y + 15 + ridgeNoise * 45;
      return wallY * (1 - canyonFactor) + canyonFloor * canyonFactor;
    }

    // Over rock-cut tunnel spans (Amalfi): soar solid limestone headland directly OVER the tunnel!
    if (f.isTunnel && dist < 95) {
      const overFactor = 1.0 - smoothstep(32, 95, dist);
      const tunnelRoofY = f.position.y + 14 + ridgeNoise * 38 + (1 - smoothstep(0, 48, dist)) * 14;
      // Wait: keep ocean side dropping sharply outside the tunnel cliff face
      const sideSign = signedLat * f.cliffSide;
      if (sideSign < -(f.roadWidth * 0.5 + f.shoulderWidth + 8)) {
        const dropT = smoothstep(f.roadWidth * 0.5 + 8, 85, -sideSign);
        return tunnelRoofY * (1 - dropT) + (this.meta.oceanLevel - 14) * dropT;
      }
      return f.position.y + 13.5 + (tunnelRoofY - (f.position.y + 13.5)) * overFactor;
    }

    // Highway 101 sheltered Redwood valley (cliffSide === 0): lush forested valley on both sides
    if (this.routeId === 'highway-101' && f.cliffSide === 0 && dist < 520) {
      const valleyRise =
        smoothstep(roadClearance + 8, 340, dist) * (58 + ridgeNoise * 64 + macroNoise * 24);
      const outerOceanRoll = smoothstep(loopAvgR + 260, loopAvgR + 680, radialDist);
      let y = f.position.y - 2.4 + valleyRise + (detailNoise - 0.5) * 8;
      y = y * (1 - outerOceanRoll) + (this.meta.oceanLevel - 16) * outerOceanRoll;
      if (dist < roadClearance + 6) {
        y = Math.min(y, f.position.y - 2.3);
      }
      return y;
    }

    // Determine whether this (x, z) is inland (mountain massif) or seaward (Pacific / Mediterranean)
    const sideSign = signedLat * (f.cliffSide || 1);
    const inlandMask = smoothstep(-28, 75, sideSign);

    // Towering sculpted coastal mountain range inside the loop
    const peakHeightScale =
      this.routeId === 'amalfi-ss163'
        ? 310
        : this.routeId === 'big-sur'
        ? 295
        : this.routeId === 'highway-101'
        ? 235
        : 185; // PCH sandstone hills

    const centerMassif = Math.max(0, 1.0 - radialDist / (loopAvgR * 1.08));
    const inlandPeak =
      f.position.y +
      16 +
      smoothstep(roadClearance + 4, 420, Math.max(0, sideSign)) *
        (peakHeightScale * (0.42 + 0.58 * centerMassif) * (0.45 + 0.75 * ridgeNoise)) +
      (macroNoise - 0.4) * 52 +
      (detailNoise - 0.5) * 14;

    // Steep coastal drop-off down below ocean level on seaward side
    const seawardDropDist = smoothstep(roadClearance + 2, 105, Math.max(0, -sideSign));
    const oceanFloor = this.meta.oceanLevel - 15 + (detailNoise - 0.5) * 5;
    const seawardY = (f.position.y - 2.5) * (1 - seawardDropDist) + oceanFloor * seawardDropDist;

    let h = seawardY * (1 - inlandMask) + inlandPeak * inlandMask;

    // Far beyond outer ocean perimeter: always deep ocean floor
    const farSeaMask = smoothstep(loopAvgR + 240, loopAvgR + 540, radialDist);
    h = h * (1 - farSeaMask) + (this.meta.oceanLevel - 18) * farSeaMask;

    // Strict non-clipping road envelope directly under asphalt & shoulders
    if (dist < roadClearance + 8) {
      const roadClampT = 1.0 - smoothstep(roadClearance - 2, roadClearance + 8, dist);
      const maxAllowed = f.position.y - 2.35;
      h = Math.min(h, h * (1 - roadClampT) + maxAllowed * roadClampT);
    }

    return h;
  }

  private buildMacroTerrain(): void {
    const frames = this.spline.frames;
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < frames.length; i += 4) {
      const p = frames[i].position;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.z < minZ) minZ = p.z;
      if (p.z > maxZ) maxZ = p.z;
    }

    const margin = this.routeId === 'stelvio-pass' ? 980 : 620;
    minX -= margin;
    maxX += margin;
    minZ -= margin;
    maxZ += margin;

    const segs = 124;
    const sizeX = maxX - minX;
    const sizeZ = maxZ - minZ;

    const geo = this.trackGeo(new THREE.PlaneGeometry(sizeX, sizeZ, segs, segs));
    geo.rotateX(-Math.PI * 0.5);

    const posAttr = geo.attributes.position as THREE.BufferAttribute;
    const uvAttr = geo.attributes.uv as THREE.BufferAttribute;
    const cx = (minX + maxX) * 0.5;
    const cz = (minZ + maxZ) * 0.5;

    for (let i = 0; i < posAttr.count; i++) {
      const wx = posAttr.getX(i) + cx;
      const wz = posAttr.getZ(i) + cz;
      const wy = this.evaluateMacroTerrainHeight(wx, wz);
      posAttr.setXYZ(i, wx, wy, wz);
      uvAttr.setXY(i, wx * 0.014, wz * 0.014);
    }

    geo.computeVertexNormals();
    const normAttr = geo.attributes.normal as THREE.BufferAttribute;

    // Color terrain by elevation, surface slope (revealing cliff rock!), snow line, & shoreline
    const pal = this.meta.palette;
    const cLow = new THREE.Color(pal.terrainLow);
    const cMid = new THREE.Color(pal.terrainMid);
    const cHigh = new THREE.Color(pal.terrainHigh);
    const cCliff = new THREE.Color(pal.cliffRock);
    const cSnow = new THREE.Color('#e6edf5');
    const cSand = new THREE.Color('#c8b08a');

    const colors = new Float32Array(posAttr.count * 3);
    for (let i = 0; i < posAttr.count; i++) {
      const wx = posAttr.getX(i);
      const wy = posAttr.getY(i);
      const wz = posAttr.getZ(i);
      const ny = normAttr.getY(i);
      const slope = 1.0 - Math.max(0, Math.min(1, ny));
      const mottle = fbm2D(wx * 0.008, wz * 0.008, 3);

      const elevNorm =
        this.routeId === 'stelvio-pass'
          ? smoothstep(35, 310, wy)
          : smoothstep(this.meta.oceanLevel + 8, 220, wy);

      _tmpColor.copy(cLow);
      _tmpColor.lerp(cMid, smoothstep(0.05, 0.52, elevNorm));
      _tmpColor.lerp(cHigh, smoothstep(0.52, 0.92, elevNorm));

      // Steep slopes expose stratified cliff granite / limestone
      const rockMask = smoothstep(0.16, 0.44, slope + (mottle - 0.5) * 0.14);
      _tmpColor.lerp(cCliff, rockMask * 0.92);

      // Stelvio Pass crisp alpine snow caps at high elevations
      if (this.routeId === 'stelvio-pass') {
        const snowLine = 215 + (mottle - 0.5) * 42;
        const snowMask =
          smoothstep(snowLine, snowLine + 58, wy) * smoothstep(0.56, 0.22, slope);
        _tmpColor.lerp(cSnow, snowMask * 0.95);
      }

      // PCH Malibu warm sandy beach coves near ocean level
      if (this.routeId === 'pch-malibu' && wy < this.meta.oceanLevel + 9) {
        const beachMask =
          (1.0 - smoothstep(this.meta.oceanLevel + 1, this.meta.oceanLevel + 9, wy)) *
          smoothstep(0.38, 0.1, slope);
        _tmpColor.lerp(cSand, beachMask * 0.85);
      }

      // Coastal wet dark shoreline rock band
      if (this.meta.hasOcean && wy < this.meta.oceanLevel + 4.0) {
        const wet = 1.0 - smoothstep(this.meta.oceanLevel - 2.0, this.meta.oceanLevel + 4.0, wy);
        _tmpColor.multiplyScalar(1.0 - wet * 0.42);
      }

      const shade = 0.88 + mottle * 0.24;
      colors[i * 3] = _tmpColor.r * shade;
      colors[i * 3 + 1] = _tmpColor.g * shade;
      colors[i * 3 + 2] = _tmpColor.b * shade;
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const mat = this.trackMat(
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        map: this.textures.cliffColor,
        normalMap: this.textures.cliffNormal,
        normalScale: new THREE.Vector2(0.7, 0.7),
        roughness: 0.92,
        metalness: 0.02,
      })
    );

    const mesh = new THREE.Mesh(geo, mat);
    mesh.receiveShadow = true;
    this.group.add(mesh);
  }

  /**
   * Monumental snow-capped jagged alpine mountain peak ring encircling Stelvio Pass!
   */
  private buildStelvioPeakRing(): void {
    const rng = mulberry32(9051);
    const peakGroup = new THREE.Group();
    const peakMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        map: this.textures.cliffColor,
        roughness: 0.88,
        metalness: 0.03,
        flatShading: true,
      })
    );

    const cRock = new THREE.Color('#5f6570');
    const cSlate = new THREE.Color('#474d58');
    const cSnow = new THREE.Color('#edf3fa');

    const peakCount = 22;
    for (let i = 0; i < peakCount; i++) {
      const angle = (i / peakCount) * Math.PI * 2 + (rng() - 0.5) * 0.16;
      const dist = 1850 + rng() * 950;
      const px = -220 + Math.cos(angle) * dist;
      const pz = -240 + Math.sin(angle) * dist;
      const radius = 460 + rng() * 340;
      const height = 580 + rng() * 440;

      const geo = this.trackGeo(new THREE.ConeGeometry(radius, height, 9, 5));
      const pos = geo.attributes.position as THREE.BufferAttribute;
      const colArr = new Float32Array(pos.count * 3);

      for (let v = 0; v < pos.count; v++) {
        let vx = pos.getX(v);
        let vy = pos.getY(v);
        let vz = pos.getZ(v);
        const hNorm = (vy + height * 0.5) / height; // 0 base .. 1 summit

        // Sculpt jagged Dolomite arêtes & glacial ridges
        const ridge = ridged2D((vx + px) * 0.0045, (vz + pz) * 0.0045, 3);
        const jitter = (0.72 + ridge * 0.52) * (1.0 - hNorm * 0.35);
        vx *= jitter;
        vz *= jitter;
        vy += (ridge - 0.45) * 65 * hNorm * (1.0 - hNorm * 0.5);
        pos.setXYZ(v, vx, vy, vz);

        const snowT = smoothstep(0.42, 0.72, hNorm + (ridge - 0.5) * 0.24);
        _tmpColor.copy(cSlate).lerp(cRock, ridge).lerp(cSnow, snowT);
        colArr[v * 3] = _tmpColor.r;
        colArr[v * 3 + 1] = _tmpColor.g;
        colArr[v * 3 + 2] = _tmpColor.b;
      }

      geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
      geo.computeVertexNormals();

      const peak = new THREE.Mesh(geo, peakMat);
      peak.position.set(px, height * 0.42 - 40, pz);
      peak.rotation.y = rng() * Math.PI * 2;
      peakGroup.add(peak);
    }

    this.group.add(peakGroup);
  }

  // ==========================================================================
  // SHORE DISTANCE TEXTURE + OFFSHORE GRANITE / LIMESTONE SEA STACKS
  // ==========================================================================

  private computeSeaStackLocations(): SeaStackInfo[] {
    if (!this.meta.hasOcean) return [];
    const stacks: SeaStackInfo[] = [];
    const frames = this.spline.frames;
    const rng = mulberry32(
      this.routeId === 'big-sur' ? 202 : this.routeId === 'pch-malibu' ? 303 : this.routeId === 'amalfi-ss163' ? 404 : 101
    );

    const desiredCount =
      this.routeId === 'big-sur'
        ? 16
        : this.routeId === 'pch-malibu'
        ? 9
        : this.routeId === 'amalfi-ss163'
        ? 8
        : 7;

    const stride = Math.floor(frames.length / desiredCount);
    for (let k = 0; k < desiredCount; k++) {
      const fi = (k * stride + Math.floor(rng() * (stride * 0.45))) % frames.length;
      const f = frames[fi];
      if (f.cliffSide === 0 && !f.isBridge) continue;

      const seaDir = -(f.cliffSide || 1);
      const flatRx = f.right.x;
      const flatRz = f.right.z;
      const rLen = Math.hypot(flatRx, flatRz) || 1;
      const offshoreDist = (f.isBridge ? 140 : 125) + rng() * 190;
      const sx = f.position.x + (flatRx / rLen) * seaDir * offshoreDist;
      const sz = f.position.z + (flatRz / rLen) * seaDir * offshoreDist;

      // Keep Highway 101 Golden Gate strait clear around bridge piers
      if (this.routeId === 'highway-101' && sz < -1350 && sx > 350 && sx < 1650) {
        continue;
      }

      stacks.push({
        x: sx,
        z: sz,
        radius: 14 + rng() * 24,
        height: 18 + rng() * 38,
      });
    }

    return stacks;
  }

  private buildShoreDistanceTexture(seaStacks: SeaStackInfo[]): {
    shoreTex: THREE.DataTexture;
    bounds: THREE.Vector4;
  } {
    const frames = this.spline.frames;
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < frames.length; i += 6) {
      const p = frames[i].position;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.z < minZ) minZ = p.z;
      if (p.z > maxZ) maxZ = p.z;
    }

    const pad = 520;
    minX -= pad;
    maxX += pad;
    minZ -= pad;
    maxZ += pad;

    const texSize = 64;
    const data = new Uint8Array(texSize * texSize * 4);
    const oceanY = this.meta.oceanLevel;

    // First sample land elevation grid
    const heights = new Float32Array(texSize * texSize);
    for (let iy = 0; iy < texSize; iy++) {
      const wz = minZ + ((iy + 0.5) / texSize) * (maxZ - minZ);
      for (let ix = 0; ix < texSize; ix++) {
        const wx = minX + ((ix + 0.5) / texSize) * (maxX - minX);
        let h = this.evaluateMacroTerrainHeight(wx, wz);

        // Stamp offshore sea stacks so whitewater surf foam rings crash around them!
        for (let s = 0; s < seaStacks.length; s++) {
          const st = seaStacks[s];
          const d = Math.hypot(wx - st.x, wz - st.z);
          if (d < st.radius * 2.8) {
            const stackH = oceanY + st.height * Math.max(0, 1.0 - d / (st.radius * 2.2)) - 8;
            if (stackH > h) h = stackH;
          }
        }
        heights[iy * texSize + ix] = h;
      }
    }

    // Compute approximate signed distance from shoreline (0 = land/rock, 1 = deep open water)
    const cellW = (maxX - minX) / texSize;
    for (let iy = 0; iy < texSize; iy++) {
      for (let ix = 0; ix < texSize; ix++) {
        const h = heights[iy * texSize + ix];
        let shoreNorm = 0;
        if (h < oceanY + 0.8) {
          // Search small radius for nearest land cell
          let minCellDist = 9;
          for (let oy = -5; oy <= 5; oy++) {
            const ny = iy + oy;
            if (ny < 0 || ny >= texSize) continue;
            for (let ox = -5; ox <= 5; ox++) {
              const nx = ix + ox;
              if (nx < 0 || nx >= texSize) continue;
              if (heights[ny * texSize + nx] >= oceanY + 0.5) {
                const cd = Math.hypot(ox, oy);
                if (cd < minCellDist) minCellDist = cd;
              }
            }
          }
          const worldDist = minCellDist * cellW;
          shoreNorm = Math.min(1, worldDist / 260);
        }
        const byte = Math.max(0, Math.min(255, Math.round(shoreNorm * 255)));
        const idx = (iy * texSize + ix) * 4;
        data[idx] = byte;
        data[idx + 1] = byte;
        data[idx + 2] = byte;
        data[idx + 3] = 255;
      }
    }

    const shoreTex = this.trackTex(new THREE.DataTexture(data, texSize, texSize, THREE.RGBAFormat));
    shoreTex.minFilter = THREE.LinearFilter;
    shoreTex.magFilter = THREE.LinearFilter;
    shoreTex.wrapS = THREE.ClampToEdgeWrapping;
    shoreTex.wrapT = THREE.ClampToEdgeWrapping;
    shoreTex.needsUpdate = true;

    const bounds = new THREE.Vector4(minX, minZ, 1 / (maxX - minX), 1 / (maxZ - minZ));
    return { shoreTex, bounds };
  }

  private buildSeaStacks(seaStacks: SeaStackInfo[]): void {
    if (seaStacks.length === 0) return;

    const baseGeo = this.trackGeo(new THREE.DodecahedronGeometry(1, 2));
    const pos = baseGeo.attributes.position as THREE.BufferAttribute;
    const colArr = new Float32Array(pos.count * 3);
    const cRock = new THREE.Color(this.meta.palette.cliffRock);
    const cDark = cRock.clone().multiplyScalar(0.45);
    const cCap = new THREE.Color(this.meta.palette.terrainLow).lerp(cRock, 0.55);

    for (let i = 0; i < pos.count; i++) {
      let x = pos.getX(i);
      let y = pos.getY(i);
      let z = pos.getZ(i);
      const n = ridged2D(x * 2.1 + 3.1, z * 2.1 - 1.7, 3);
      // Taper gently upward like jagged Pacific granite sea stacks
      const taper = y > 0 ? 1.0 - y * 0.42 : 1.18;
      x *= taper * (0.72 + n * 0.52);
      z *= taper * (0.72 + n * 0.52);
      y = y * (y > 0 ? 1.25 : 0.75);
      pos.setXYZ(i, x, y, z);

      const wetT = smoothstep(-0.2, 0.35, y);
      const capT = smoothstep(0.55, 0.95, y);
      _tmpColor.copy(cDark).lerp(cRock, wetT).lerp(cCap, capT * 0.55);
      colArr[i * 3] = _tmpColor.r;
      colArr[i * 3 + 1] = _tmpColor.g;
      colArr[i * 3 + 2] = _tmpColor.b;
    }
    baseGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
    baseGeo.computeVertexNormals();

    const mat = this.trackMat(
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        map: this.textures.cliffColor,
        normalMap: this.textures.cliffNormal,
        normalScale: new THREE.Vector2(0.9, 0.9),
        roughness: 0.86,
        metalness: 0.04,
      })
    );

    const inst = new THREE.InstancedMesh(baseGeo, mat, seaStacks.length);
    const rng = mulberry32(771);
    for (let i = 0; i < seaStacks.length; i++) {
      const s = seaStacks[i];
      _tmpObj.position.set(s.x, this.meta.oceanLevel + s.height * 0.24, s.z);
      _tmpObj.rotation.set(0, rng() * Math.PI * 2, (rng() - 0.5) * 0.12);
      _tmpObj.scale.set(s.radius, s.height * 0.72, s.radius * (0.75 + rng() * 0.45));
      _tmpObj.updateMatrix();
      inst.setMatrixAt(i, _tmpObj.matrix);
    }
    inst.instanceMatrix.needsUpdate = true;
    this.group.add(inst);
  }

  // ==========================================================================
  // HERO BRIDGES (BIXBY CREEK OPEN-SPANDREL CONCRETE ARCH + FURORE FJORD)
  // ==========================================================================

  private buildBridges(): void {
    const frames = this.spline.frames;
    const bridgeSpans = findContiguousSpans(frames, (f) => f.isBridge);
    if (bridgeSpans.length === 0) return;

    const concreteMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#cec8bc',
        map: this.textures.stuccoColor,
        roughness: 0.84,
        metalness: 0.03,
      })
    );
    const darkConcreteMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#9e978b',
        map: this.textures.cliffColor,
        roughness: 0.9,
        metalness: 0.03,
      })
    );

    const spandrelMatrices: THREE.Matrix4[] = [];
    const parapetMatrices: THREE.Matrix4[] = [];
    const pylonMatrices: THREE.Matrix4[] = [];

    for (const span of bridgeSpans) {
      // Collect ordered frame indices along this bridge span
      const spanFrames: RoadFrame[] = [];
      const n = frames.length;
      let idx = span.startIdx;
      for (let guard = 0; guard < n; guard++) {
        spanFrames.push(frames[idx]);
        if (idx === span.endIdx) break;
        idx = (idx + 1) % n;
      }
      if (spanFrames.length < 6) continue;

      const count = spanFrames.length;
      const archRise = Math.min(62, Math.max(34, spanFrames[Math.floor(count * 0.5)].position.y - this.meta.oceanLevel - 16));

      // 1. Twin Parallel Parabolic Concrete Arch Ribs (Bixby Creek iconic silhouette!)
      for (const ribSide of [-1, 1] as const) {
        const archPts: THREE.Vector3[] = [];
        for (let k = 0; k < count; k++) {
          const u = k / (count - 1); // 0..1
          const parabola = 4 * u * (1 - u); // 0 at ends, 1 at center crown
          const f = spanFrames[k];
          const ribLat = ribSide * (f.roadWidth * 0.42);
          // Springing deep down on canyon walls at ends, kissing deck underside at crown
          const drop = (1.0 - parabola) * archRise + 3.2;
          archPts.push(
            new THREE.Vector3(
              f.position.x + f.right.x * ribLat,
              f.position.y - drop,
              f.position.z + f.right.z * ribLat
            )
          );
        }

        const curve = new THREE.CatmullRomCurve3(archPts);
        const tubeGeo = this.trackGeo(new THREE.TubeGeometry(curve, Math.max(24, count), 1.85, 8, false));
        const archMesh = new THREE.Mesh(tubeGeo, concreteMat);
        archMesh.castShadow = false;
        archMesh.receiveShadow = true;
        this.group.add(archMesh);
      }

      // 2. Vertical Spandrel Columns rising from arch ribs to bridge deck + cross-bracing
      const colStep = Math.max(2, Math.floor(count / 16));
      for (let k = 1; k < count - 1; k += colStep) {
        const u = k / (count - 1);
        const parabola = 4 * u * (1 - u);
        const f = spanFrames[k];
        const drop = (1.0 - parabola) * archRise + 3.2;
        const colHeight = Math.max(2.5, drop - 1.2);

        for (const ribSide of [-1, 1] as const) {
          const ribLat = ribSide * (f.roadWidth * 0.42);
          _tmpObj.position.set(
            f.position.x + f.right.x * ribLat,
            f.position.y - 1.5 - colHeight * 0.5,
            f.position.z + f.right.z * ribLat
          );
          _tmpObj.rotation.set(0, Math.atan2(f.tangent.x, f.tangent.z), 0);
          _tmpObj.scale.set(1.15, colHeight, 1.35);
          _tmpObj.updateMatrix();
          spandrelMatrices.push(_tmpObj.matrix.clone());
        }
      }

      // 3. Art Deco Monumental Concrete Bridge End Towers / Piers
      for (const endFrame of [spanFrames[0], spanFrames[count - 1]]) {
        const yaw = Math.atan2(endFrame.tangent.x, endFrame.tangent.z);
        for (const side of [-1, 1] as const) {
          const lat = side * (endFrame.roadWidth * 0.5 + endFrame.shoulderWidth * 0.72);
          const towerH = archRise + 9.5;
          _tmpObj.position.set(
            endFrame.position.x + endFrame.right.x * lat,
            endFrame.position.y + 4.2 - towerH * 0.5,
            endFrame.position.z + endFrame.right.z * lat
          );
          _tmpObj.rotation.set(0, yaw, 0);
          _tmpObj.scale.set(2.4, towerH, 3.2);
          _tmpObj.updateMatrix();
          pylonMatrices.push(_tmpObj.matrix.clone());
        }
      }

      // 4. Sculpted Concrete Parapet Railings along both sides of the bridge deck
      for (let k = 0; k < count; k++) {
        const f = spanFrames[k];
        setFrameBasis(f, _tmpObj);
        for (const side of [-1, 1] as const) {
          const lat = side * (f.roadWidth * 0.5 + f.shoulderWidth * 0.74);
          _tmpObj.position.set(
            f.position.x + f.right.x * lat + f.normal.x * 0.85,
            f.position.y + f.right.y * lat + f.normal.y * 0.85,
            f.position.z + f.right.z * lat + f.normal.z * 0.85
          );
          _tmpObj.scale.set(0.45, 1.15, 4.45);
          _tmpObj.updateMatrix();
          parapetMatrices.push(_tmpObj.matrix.clone());
        }
      }
    }

    const boxGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    if (spandrelMatrices.length > 0) {
      const inst = new THREE.InstancedMesh(boxGeo, concreteMat, spandrelMatrices.length);
      for (let i = 0; i < spandrelMatrices.length; i++) inst.setMatrixAt(i, spandrelMatrices[i]);
      inst.instanceMatrix.needsUpdate = true;
      this.group.add(inst);
    }
    if (pylonMatrices.length > 0) {
      const inst = new THREE.InstancedMesh(boxGeo, darkConcreteMat, pylonMatrices.length);
      for (let i = 0; i < pylonMatrices.length; i++) inst.setMatrixAt(i, pylonMatrices[i]);
      inst.instanceMatrix.needsUpdate = true;
      this.group.add(inst);
    }
    if (parapetMatrices.length > 0) {
      const inst = new THREE.InstancedMesh(boxGeo, concreteMat, parapetMatrices.length);
      for (let i = 0; i < parapetMatrices.length; i++) inst.setMatrixAt(i, parapetMatrices[i]);
      inst.instanceMatrix.needsUpdate = true;
      this.group.add(inst);
    }
  }

  // ==========================================================================
  // AMALFI ARCHED STONE ROCK-CUT TUNNELS WITH SODIUM CEILING LIGHTS
  // ==========================================================================

  private buildTunnels(): void {
    const frames = this.spline.frames;
    const tunnelSpans = findContiguousSpans(frames, (f) => f.isTunnel);
    if (tunnelSpans.length === 0) return;

    const stoneMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#6b645a',
        map: this.textures.cliffColor,
        normalMap: this.textures.cliffNormal,
        normalScale: new THREE.Vector2(1.1, 1.1),
        roughness: 0.92,
        metalness: 0.02,
        side: THREE.DoubleSide,
      })
    );

    const portalMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#b6ad9d',
        map: this.textures.cliffColor,
        normalMap: this.textures.cliffNormal,
        roughness: 0.85,
        metalness: 0.03,
      })
    );

    const lightFixtureMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffcf7d',
        emissive: new THREE.Color('#ff9d2e'),
        emissiveIntensity: 3.2,
        roughness: 0.25,
      })
    );
    this.tunnelLightMaterials.push(lightFixtureMat);

    const lightMatrices: THREE.Matrix4[] = [];
    const arcSegs = 12;

    for (const span of tunnelSpans) {
      const spanFrames: RoadFrame[] = [];
      const n = frames.length;
      let idx = span.startIdx;
      for (let guard = 0; guard < n; guard++) {
        spanFrames.push(frames[idx]);
        if (idx === span.endIdx) break;
        idx = (idx + 1) % n;
      }
      if (spanFrames.length < 4) continue;

      const count = spanFrames.length;
      const positions: number[] = [];
      const uvs: number[] = [];
      const indices: number[] = [];

      // Continuous semicircular limestone arch barrel vault
      for (let k = 0; k < count; k++) {
        const f = spanFrames[k];
        const radius = f.roadWidth * 0.5 + f.shoulderWidth + 0.65;
        const wallH = 2.6;

        for (let a = 0; a <= arcSegs; a++) {
          const t = a / arcSegs;
          const angle = Math.PI * (1 - t); // PI (left) -> 0 (right)
          const lat = Math.cos(angle) * radius;
          const up = Math.sin(angle) * (radius * 0.82) + wallH;
          // Anchor bottom skirt slightly below road level
          const finalUp = a === 0 || a === arcSegs ? -0.6 : up;

          positions.push(
            f.position.x + f.right.x * lat + f.normal.x * finalUp,
            f.position.y + f.right.y * lat + f.normal.y * finalUp,
            f.position.z + f.right.z * lat + f.normal.z * finalUp
          );
          uvs.push(t * 2.5, k * 0.35);
        }

        if (k < count - 1) {
          const stride = arcSegs + 1;
          for (let a = 0; a < arcSegs; a++) {
            const p00 = k * stride + a;
            const p01 = p00 + 1;
            const p10 = (k + 1) * stride + a;
            const p11 = p10 + 1;
            indices.push(p00, p10, p01);
            indices.push(p01, p10, p11);
          }
        }

        // Warm amber sodium ceiling lights every 5 frames (~20m)
        if (k > 1 && k < count - 2 && k % 5 === 0) {
          const crownY = radius * 0.82 + wallH - 0.35;
          _tmpObj.position.set(
            f.position.x + f.normal.x * crownY,
            f.position.y + f.normal.y * crownY,
            f.position.z + f.normal.z * crownY
          );
          setFrameBasis(f, _tmpObj);
          _tmpObj.scale.set(1.25, 0.24, 2.2);
          _tmpObj.updateMatrix();
          lightMatrices.push(_tmpObj.matrix.clone());
        }
      }

      const geo = this.trackGeo(new THREE.BufferGeometry());
      geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
      geo.setIndex(indices);
      geo.computeVertexNormals();
      this.group.add(new THREE.Mesh(geo, stoneMat));

      // Dressed-stone arched entrance & exit portals
      for (const endFrame of [spanFrames[0], spanFrames[count - 1]]) {
        const radius = endFrame.roadWidth * 0.5 + endFrame.shoulderWidth + 0.8;
        const archGeo = this.trackGeo(new THREE.TorusGeometry(radius, 1.15, 8, 18, Math.PI));
        const portal = new THREE.Mesh(archGeo, portalMat);
        portal.position.copy(endFrame.position).addScaledVector(endFrame.normal, 2.2);
        // Orient torus ring cleanly perpendicular to road tangent with right-handed basis
        setFrameBasis(endFrame, portal);
        this.group.add(portal);
      }
    }

    if (lightMatrices.length > 0) {
      const boxGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
      const inst = new THREE.InstancedMesh(boxGeo, lightFixtureMat, lightMatrices.length);
      for (let i = 0; i < lightMatrices.length; i++) inst.setMatrixAt(i, lightMatrices[i]);
      inst.instanceMatrix.needsUpdate = true;
      this.group.add(inst);
    }
  }

  // ==========================================================================
  // ICONIC ROUTE-SPECIFIC HERO LANDMARKS & INSTANCED PROPS
  // ==========================================================================

  private buildRouteLandmarksAndProps(): void {
    switch (this.routeId) {
      case 'highway-101':
        this.buildGoldenGateBridge();
        this.buildRedwoodForestAndGodRays();
        break;
      case 'big-sur':
        this.buildMontereyCypressGroves();
        break;
      case 'pch-malibu':
        this.buildCaliforniaPalmsAndMalibuHomes();
        break;
      case 'amalfi-ss163':
        this.buildAmalfiVillagesAndCypress();
        break;
      case 'stelvio-pass':
        this.buildStelvioAlpineFloraAndScree();
        break;
    }
  }

  /**
   * Iconic Golden Gate Bridge visible across the bay strait right from the Marin Overlook start!
   * Positioned ahead-left of s=0 so both desktop and mobile portrait viewports frame both towers!
   */
  private buildGoldenGateBridge(): void {
    const bridgeGroup = new THREE.Group();
    const startPt = new THREE.Vector3(460, this.meta.oceanLevel, -1560);
    const endPt = new THREE.Vector3(1580, this.meta.oceanLevel, -1280);
    const spanVec = new THREE.Vector3().subVectors(endPt, startPt);
    const totalLen = spanVec.length();
    const dir = spanVec.clone().normalize();
    const right = new THREE.Vector3().crossVectors(dir, _upVec).normalize();

    const deckElev = 58; // height above oceanLevel (so deck sits at y = 32m, visible below overlook y=58)
    const towerHeight = 205; // tower tops soar to y = 179m!
    const deckWidth = 22;

    const orangeMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#c0362c', // Iconic International Orange
        roughness: 0.52,
        metalness: 0.25,
      })
    );
    const cableMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#a82c24',
        roughness: 0.45,
        metalness: 0.35,
      })
    );
    const pierMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#9c968b',
        roughness: 0.9,
      })
    );
    const beaconMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ff3020',
        emissive: new THREE.Color('#ff2211'),
        emissiveIntensity: 3.5,
      })
    );
    this.beaconMaterials.push(beaconMat);

    const yaw = Math.atan2(dir.x, dir.z);

    // Bridge Roadway Deck & Steel Truss
    const deckGeo = this.trackGeo(new THREE.BoxGeometry(deckWidth, 5.5, totalLen));
    const deckMesh = new THREE.Mesh(deckGeo, orangeMat);
    const midPt = new THREE.Vector3().addVectors(startPt, endPt).multiplyScalar(0.5);
    deckMesh.position.set(midPt.x, this.meta.oceanLevel + deckElev, midPt.z);
    deckMesh.rotation.y = yaw;
    bridgeGroup.add(deckMesh);

    // Twin Art Deco Stepped Steel Towers (at 28% and 72% of span)
    const towerUs = [0.28, 0.72];
    const towerTopsLeft: THREE.Vector3[] = [];
    const towerTopsRight: THREE.Vector3[] = [];

    const legGeo = this.trackGeo(new THREE.BoxGeometry(5.6, towerHeight, 6.2));
    const strutGeo = this.trackGeo(new THREE.BoxGeometry(deckWidth + 4, 6.5, 4.4));
    const pierGeo = this.trackGeo(new THREE.BoxGeometry(deckWidth + 14, 18, 18));
    const beaconGeo = this.trackGeo(new THREE.SphereGeometry(2.2, 8, 8));

    for (const u of towerUs) {
      const base = new THREE.Vector3().lerpVectors(startPt, endPt, u);

      // Concrete bay pier footing
      const pier = new THREE.Mesh(pierGeo, pierMat);
      pier.position.set(base.x, this.meta.oceanLevel + 5, base.z);
      pier.rotation.y = yaw;
      bridgeGroup.add(pier);

      // Two towering Art Deco vertical legs
      for (const s of [-1, 1] as const) {
        const legPos = base.clone().addScaledVector(right, s * (deckWidth * 0.54));
        const leg = new THREE.Mesh(legGeo, orangeMat);
        leg.position.set(legPos.x, this.meta.oceanLevel + towerHeight * 0.5, legPos.z);
        leg.rotation.y = yaw;
        bridgeGroup.add(leg);

        const topPos = new THREE.Vector3(legPos.x, this.meta.oceanLevel + towerHeight, legPos.z);
        if (s === -1) towerTopsLeft.push(topPos);
        else towerTopsRight.push(topPos);

        // Glowing aviation warning beacon at tower crown
        const beacon = new THREE.Mesh(beaconGeo, beaconMat);
        beacon.position.copy(topPos).add(new THREE.Vector3(0, 2.5, 0));
        bridgeGroup.add(beacon);
      }

      // 4 Iconic Horizontal Art Deco Cross-Struts between tower legs
      const strutHeights = [deckElev + 28, deckElev + 64, deckElev + 102, towerHeight - 8];
      for (const sh of strutHeights) {
        const strut = new THREE.Mesh(strutGeo, orangeMat);
        strut.position.set(base.x, this.meta.oceanLevel + sh, base.z);
        strut.rotation.y = yaw;
        bridgeGroup.add(strut);
      }
    }

    // Main Parabolic Catenary Suspension Cables (left & right sides) + Instanced Vertical Suspenders
    const suspenderMatrices: THREE.Matrix4[] = [];
    const cableSag = 132;
    const deckY = this.meta.oceanLevel + deckElev;

    for (const sideIdx of [0, 1]) {
      const s = sideIdx === 0 ? -1 : 1;
      const t1 = sideIdx === 0 ? towerTopsLeft[0] : towerTopsRight[0];
      const t2 = sideIdx === 0 ? towerTopsLeft[1] : towerTopsRight[1];
      const anc1 = startPt.clone().addScaledVector(right, s * (deckWidth * 0.54));
      anc1.y = deckY + 2;
      const anc2 = endPt.clone().addScaledVector(right, s * (deckWidth * 0.54));
      anc2.y = deckY + 2;

      const cablePts: THREE.Vector3[] = [];
      const evalCableY = (u: number): number => {
        if (u <= towerUs[0]) {
          const lt = u / towerUs[0];
          return THREE.MathUtils.lerp(anc1.y, t1.y, lt * lt * 0.72 + lt * 0.28);
        }
        if (u >= towerUs[1]) {
          const rt = (1 - u) / (1 - towerUs[1]);
          return THREE.MathUtils.lerp(anc2.y, t2.y, rt * rt * 0.72 + rt * 0.28);
        }
        // Main center span parabolic catenary
        const mt = (u - towerUs[0]) / (towerUs[1] - towerUs[0]);
        const sag = 4 * mt * (1 - mt) * cableSag;
        return t1.y - sag;
      };

      const cableSamples = 48;
      for (let i = 0; i <= cableSamples; i++) {
        const u = i / cableSamples;
        const p = new THREE.Vector3().lerpVectors(startPt, endPt, u).addScaledVector(right, s * (deckWidth * 0.54));
        p.y = evalCableY(u);
        cablePts.push(p);

        // Vertical suspender cables every sample (skipping anchorages & towers)
        if (i > 1 && i < cableSamples - 1 && Math.abs(u - towerUs[0]) > 0.02 && Math.abs(u - towerUs[1]) > 0.02) {
          const suspH = Math.max(2, p.y - deckY);
          _tmpObj.position.set(p.x, deckY + suspH * 0.5, p.z);
          _tmpObj.rotation.set(0, 0, 0);
          _tmpObj.scale.set(0.45, suspH, 0.45);
          _tmpObj.updateMatrix();
          suspenderMatrices.push(_tmpObj.matrix.clone());
        }
      }

      const cableCurve = new THREE.CatmullRomCurve3(cablePts);
      const cableGeo = this.trackGeo(new THREE.TubeGeometry(cableCurve, 44, 1.35, 6, false));
      bridgeGroup.add(new THREE.Mesh(cableGeo, cableMat));
    }

    if (suspenderMatrices.length > 0) {
      const suspGeo = this.trackGeo(new THREE.CylinderGeometry(0.5, 0.5, 1, 4));
      const suspInst = new THREE.InstancedMesh(suspGeo, cableMat, suspenderMatrices.length);
      for (let i = 0; i < suspenderMatrices.length; i++) suspInst.setMatrixAt(i, suspenderMatrices[i]);
      suspInst.instanceMatrix.needsUpdate = true;
      bridgeGroup.add(suspInst);
    }

    this.group.add(bridgeGroup);
  }

  /**
   * Towering Avenue of the Giants Redwood Forest + Dappled Volumetric God-Ray Sunbeams
   */
  private buildRedwoodForestAndGodRays(): void {
    const frames = this.spline.frames;
    const rng = mulberry32(10101);

    const trunkMatrices: THREE.Matrix4[] = [];
    const canopyMatrices: THREE.Matrix4[] = [];
    const canopyColors: THREE.Color[] = [];
    const fernMatrices: THREE.Matrix4[] = [];

    const cPrimary = new THREE.Color(this.meta.palette.foliagePrimary);
    const cSecondary = new THREE.Color(this.meta.palette.foliageSecondary);

    const godRayMat = this.trackMat(createGodRayMaterial());
    this.godRayMaterials.push(godRayMat);
    const godRayGeo = this.trackGeo(new THREE.PlaneGeometry(14, 56));
    let godRayCount = 0;

    for (let i = 0; i < frames.length; i += 3) {
      const f = frames[i];
      const isRedwood = f.biome === 'redwood';

      // Sparse coastal pines on headlands, dense cathedral redwoods in Avenue of the Giants
      if (!isRedwood && rng() > 0.28) continue;

      const sidesToPlace = isRedwood ? [-1, 1] : [f.cliffSide || 1];
      for (const side of sidesToPlace) {
        const tiers = isRedwood ? 2 : 1;
        for (let t = 0; t < tiers; t++) {
          const offset =
            f.roadWidth * 0.5 +
            f.shoulderWidth +
            (t === 0 ? 4.5 + rng() * 11.5 : 17.0 + rng() * 34.0);
          const wx = f.position.x + f.right.x * (side * offset) + (rng() - 0.5) * 4;
          const wz = f.position.z + f.right.z * (side * offset) + (rng() - 0.5) * 4;
          const wy =
            t === 0
              ? f.position.y - 0.8 + (isRedwood ? 0.5 : 2.5)
              : this.evaluateMacroTerrainHeight(wx, wz) - 1.5;

          const height = isRedwood ? 36 + rng() * 30 : 12 + rng() * 12;
          const radius = isRedwood ? 1.15 + rng() * 1.15 : 0.45 + rng() * 0.35;

          _tmpObj.position.set(wx, wy + height * 0.5, wz);
          _tmpObj.rotation.set((rng() - 0.5) * 0.04, rng() * Math.PI * 2, (rng() - 0.5) * 0.04);
          _tmpObj.scale.set(radius, height, radius);
          _tmpObj.updateMatrix();
          trunkMatrices.push(_tmpObj.matrix.clone());

          // Layered redwood conifer crown tiers (3 stacked irregular cones)
          const crownLevels = isRedwood ? 3 : 2;
          for (let cl = 0; cl < crownLevels; cl++) {
            const frac = 0.52 + cl * 0.21;
            const cRadius = (isRedwood ? 7.2 : 4.2) * (1.15 - cl * 0.24) * (0.85 + rng() * 0.35);
            const cHeight = (isRedwood ? 14.5 : 7.5) * (1.0 - cl * 0.14);
            _tmpObj.position.set(wx, wy + height * frac + cHeight * 0.25, wz);
            _tmpObj.rotation.set(0, rng() * Math.PI * 2, 0);
            _tmpObj.scale.set(cRadius, cHeight, cRadius);
            _tmpObj.updateMatrix();
            canopyMatrices.push(_tmpObj.matrix.clone());
            canopyColors.push(
              cPrimary.clone().lerp(cSecondary, rng()).multiplyScalar(0.82 + rng() * 0.34)
            );
          }

          // Lush forest floor ferns flanking the redwood corridor
          if (isRedwood && t === 0 && rng() < 0.72) {
            const fx = f.position.x + f.right.x * (side * (f.roadWidth * 0.5 + f.shoulderWidth + 2.2 + rng() * 6));
            const fz = f.position.z + f.right.z * (side * (f.roadWidth * 0.5 + f.shoulderWidth + 2.2 + rng() * 6));
            _tmpObj.position.set(fx, f.position.y + 0.5, fz);
            _tmpObj.rotation.set(0, rng() * Math.PI * 2, 0);
            const fs = 1.4 + rng() * 1.6;
            _tmpObj.scale.set(fs * 1.4, fs * 0.65, fs * 1.4);
            _tmpObj.updateMatrix();
            fernMatrices.push(_tmpObj.matrix.clone());
          }
        }
      }

      // Dappled volumetric sunbeam god-rays angling down into the redwood mist
      if (isRedwood && i % 15 === 0 && godRayCount < 34) {
        const side = rng() > 0.5 ? 1 : -1;
        const gx = f.position.x + f.right.x * (side * (3 + rng() * 9));
        const gz = f.position.z + f.right.z * (side * (3 + rng() * 9));
        const gy = f.position.y + 22;

        // Crossed twin planes for rich 3D sunbeam volume from any viewing angle
        for (let p = 0; p < 2; p++) {
          const ray = new THREE.Mesh(godRayGeo, godRayMat);
          ray.position.set(gx, gy, gz);
          ray.rotation.set(0.26, Math.atan2(f.tangent.x, f.tangent.z) + p * (Math.PI * 0.5) + 0.3, 0.22);
          this.group.add(ray);
        }
        godRayCount++;
      }
    }

    const trunkGeo = this.trackGeo(new THREE.CylinderGeometry(0.45, 1.32, 1, 7));
    const trunkMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#a86948',
        map: this.textures.barkColor,
        roughness: 0.94,
      })
    );
    this.addInstanced(trunkGeo, trunkMat, trunkMatrices);

    const canopyGeo = this.trackGeo(new THREE.ConeGeometry(1, 1, 7));
    const canopyMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        roughness: 0.88,
      })
    );
    this.addInstanced(canopyGeo, canopyMat, canopyMatrices, canopyColors);

    if (fernMatrices.length > 0) {
      const fernGeo = this.trackGeo(new THREE.DodecahedronGeometry(1, 0));
      const fernMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: '#34612d',
          roughness: 0.9,
        })
      );
      this.addInstanced(fernGeo, fernMat, fernMatrices);
    }
  }

  /**
   * Big Sur Wind-Sculpted Monterey Cypress Groves & Coastal Bluff Scrub
   */
  private buildMontereyCypressGroves(): void {
    const frames = this.spline.frames;
    const rng = mulberry32(20202);

    const trunkMatrices: THREE.Matrix4[] = [];
    const canopyMatrices: THREE.Matrix4[] = [];
    const canopyColors: THREE.Color[] = [];
    const c1 = new THREE.Color(this.meta.palette.foliagePrimary);
    const c2 = new THREE.Color(this.meta.palette.foliageSecondary);

    for (let i = 0; i < frames.length; i += 6) {
      const f = frames[i];
      if (f.isBridge || rng() > 0.62) continue;

      // Place cypress clinging to inland bluff & occasional dramatic seaward headland edge
      const onCliff = rng() < 0.72;
      const side = onCliff ? f.cliffSide || 1 : -(f.cliffSide || 1);
      const offset = f.roadWidth * 0.5 + f.shoulderWidth + (onCliff ? 5 + rng() * 24 : 3.5 + rng() * 6);
      const wx = f.position.x + f.right.x * (side * offset);
      const wz = f.position.z + f.right.z * (side * offset);
      const wy = onCliff
        ? Math.max(f.position.y, this.evaluateMacroTerrainHeight(wx, wz)) - 1.0
        : f.position.y - 1.8;

      const h = 7.5 + rng() * 7.5;
      const lean = (onCliff ? 0.14 : 0.22) * (rng() > 0.3 ? 1 : -1);

      _tmpObj.position.set(wx, wy + h * 0.45, wz);
      _tmpObj.rotation.set(lean, rng() * Math.PI * 2, lean * 0.7);
      _tmpObj.scale.set(0.55 + rng() * 0.35, h, 0.55 + rng() * 0.35);
      _tmpObj.updateMatrix();
      trunkMatrices.push(_tmpObj.matrix.clone());

      // Flat windswept umbrella Monterey cypress crown pads (2 overlapping flattened domes)
      for (let p = 0; p < 2; p++) {
        const spread = (4.8 + rng() * 4.2) * (p === 0 ? 1.0 : 0.72);
        _tmpObj.position.set(
          wx + (rng() - 0.5) * 2.2,
          wy + h * (0.78 + p * 0.14),
          wz + (rng() - 0.5) * 2.2
        );
        _tmpObj.rotation.set(0, rng() * Math.PI * 2, lean * 0.35);
        _tmpObj.scale.set(spread, 2.0 + rng() * 1.2, spread * (0.75 + rng() * 0.3));
        _tmpObj.updateMatrix();
        canopyMatrices.push(_tmpObj.matrix.clone());
        canopyColors.push(c1.clone().lerp(c2, rng()).multiplyScalar(0.84 + rng() * 0.3));
      }
    }

    const trunkGeo = this.trackGeo(new THREE.CylinderGeometry(0.42, 0.95, 1, 6));
    const trunkMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#8f8476',
        map: this.textures.barkColor,
        roughness: 0.94,
      })
    );
    this.addInstanced(trunkGeo, trunkMat, trunkMatrices);

    const crownGeo = this.trackGeo(new THREE.DodecahedronGeometry(1, 1));
    const crownMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        roughness: 0.88,
      })
    );
    this.addInstanced(crownGeo, crownMat, canopyMatrices, canopyColors);
  }

  /**
   * PCH Malibu & Laguna: California Fan Palms + Modern Cantilevered Hillside Coastal Villas
   */
  private buildCaliforniaPalmsAndMalibuHomes(): void {
    const frames = this.spline.frames;
    const rng = mulberry32(30303);

    const trunkMatrices: THREE.Matrix4[] = [];
    const frondMatrices: THREE.Matrix4[] = [];
    const villaBodyMatrices: THREE.Matrix4[] = [];
    const villaBodyColors: THREE.Color[] = [];
    const villaGlassMatrices: THREE.Matrix4[] = [];

    const villaPalette = [
      new THREE.Color('#f0ece3'),
      new THREE.Color('#e6dfd3'),
      new THREE.Color('#d8ccb9'),
      new THREE.Color('#c9beb0'),
    ];

    // 1. Tall California Fan Palms lining oceanfront boulevard
    for (let i = 0; i < frames.length; i += 5) {
      const f = frames[i];
      const isPalmZone = f.biome === 'palm' || f.biome === 'coast';
      if (!isPalmZone && rng() > 0.35) continue;

      const sides = f.biome === 'palm' ? [-1, 1] : [1];
      for (const side of sides) {
        if (side === -1 && rng() > 0.65) continue;
        const offset = f.roadWidth * 0.5 + f.shoulderWidth + 2.4 + rng() * 5.2;
        const wx = f.position.x + f.right.x * (side * offset);
        const wz = f.position.z + f.right.z * (side * offset);
        const wy = f.position.y - 0.5;
        const h = 14 + rng() * 10;
        const tilt = (rng() - 0.35) * 0.14 * -side;
        const yaw = rng() * Math.PI * 2;

        _tmpObj.position.set(wx, wy + h * 0.5, wz);
        _tmpObj.rotation.set(tilt, yaw, tilt * 0.6);
        _tmpObj.scale.set(0.32, h, 0.32);
        _tmpObj.updateMatrix();
        trunkMatrices.push(_tmpObj.matrix.clone());

        // Top of tilted palm trunk
        const topX = wx + Math.sin(tilt * 0.6) * h * 0.45;
        const topY = wy + h - 0.4;
        const topZ = wz + Math.sin(tilt) * h * 0.45;

        // Radiating starburst crown of 6 drooping palm fronds
        for (let fr = 0; fr < 6; fr++) {
          const fa = yaw + (fr / 6) * Math.PI * 2 + (rng() - 0.5) * 0.2;
          _tmpObj.position.set(
            topX + Math.sin(fa) * 2.4,
            topY + (fr % 2 === 0 ? 0.35 : -0.35),
            topZ + Math.cos(fa) * 2.4
          );
          _tmpObj.rotation.set(0.45 + (fr % 2) * 0.22, fa, 0);
          _tmpObj.scale.set(1.05, 0.16, 4.8);
          _tmpObj.updateMatrix();
          frondMatrices.push(_tmpObj.matrix.clone());
        }
      }
    }

    // 2. Modern Cantilevered Architectural Hillside Beach Homes perched on inland bluffs
    for (let i = 10; i < frames.length; i += 24) {
      const f = frames[i];
      const cliffSide = f.cliffSide || 1;
      const distInland = f.roadWidth * 0.5 + f.shoulderWidth + 24 + rng() * 44;
      const wx = f.position.x + f.right.x * (cliffSide * distInland);
      const wz = f.position.z + f.right.z * (cliffSide * distInland);
      const wy = Math.max(f.position.y + 8, this.evaluateMacroTerrainHeight(wx, wz)) + 2.5;
      const yaw = Math.atan2(-f.right.x * cliffSide, -f.right.z * cliffSide);

      const vw = 12 + rng() * 10;
      const vh = 5.5 + rng() * 3.5;
      const vd = 9 + rng() * 6;

      // Main cantilevered architectural volume
      _tmpObj.position.set(wx, wy, wz);
      _tmpObj.rotation.set(0, yaw, 0);
      _tmpObj.scale.set(vw, vh, vd);
      _tmpObj.updateMatrix();
      villaBodyMatrices.push(_tmpObj.matrix.clone());
      villaBodyColors.push(villaPalette[Math.floor(rng() * villaPalette.length)]);

      // Panoramic ocean-facing glass facade (glows warm amber at sunset/twilight!)
      _tmpObj.position.set(
        wx - f.right.x * cliffSide * (vd * 0.51),
        wy + vh * 0.08,
        wz - f.right.z * cliffSide * (vd * 0.51)
      );
      _tmpObj.rotation.set(0, yaw, 0);
      _tmpObj.scale.set(vw * 0.84, vh * 0.56, 0.35);
      _tmpObj.updateMatrix();
      villaGlassMatrices.push(_tmpObj.matrix.clone());
    }

    const trunkGeo = this.trackGeo(new THREE.CylinderGeometry(0.62, 1.15, 1, 6));
    const trunkMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#9c8369',
        map: this.textures.barkColor,
        roughness: 0.92,
      })
    );
    this.addInstanced(trunkGeo, trunkMat, trunkMatrices);

    const frondGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    const frondMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#426b36',
        roughness: 0.82,
      })
    );
    this.addInstanced(frondGeo, frondMat, frondMatrices);

    const boxGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    const villaMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        map: this.textures.stuccoColor,
        roughness: 0.78,
      })
    );
    this.addInstanced(boxGeo, villaMat, villaBodyMatrices, villaBodyColors);

    const glassMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#1e2c3a',
        emissive: new THREE.Color('#ffb866'),
        emissiveIntensity: 0.25,
        roughness: 0.15,
        metalness: 0.65,
      })
    );
    this.nightWindowMaterials.push(glassMat);
    this.addInstanced(boxGeo, glassMat, villaGlassMatrices);
  }

  /**
   * Amalfi Drive SS163: Terraced Pastel Positano Cliffside Villages + Slender Italian Cypress Spires
   */
  private buildAmalfiVillagesAndCypress(): void {
    const frames = this.spline.frames;
    const rng = mulberry32(40404);

    const houseWallMatrices: THREE.Matrix4[] = [];
    const houseWallColors: THREE.Color[] = [];
    const roofMatrices: THREE.Matrix4[] = [];
    const windowMatrices: THREE.Matrix4[] = [];
    const cypressMatrices: THREE.Matrix4[] = [];

    // Authentic Positano & Amalfi pastel plaster palette
    const pastelColors = [
      new THREE.Color('#e08e6d'), // Terracotta
      new THREE.Color('#ebd27e'), // Amalfi Lemon
      new THREE.Color('#e8b08d'), // Peach
      new THREE.Color('#f0e5d1'), // Warm Cream
      new THREE.Color('#d99b96'), // Dusty Rose
      new THREE.Color('#e4c09b'), // Ochre Sand
    ];

    for (let i = 0; i < frames.length; i += 4) {
      const f = frames[i];
      if (f.isBridge || f.isTunnel) continue;

      const cliffSide = f.cliffSide || 1;
      const isVillage = f.biome === 'village';

      // Cascading pastel Mediterranean villas terraced up & down the limestone cliff
      if (isVillage && i % 4 === 0) {
        const clusterCount = 2 + Math.floor(rng() * 3);
        for (let c = 0; c < clusterCount; c++) {
          const isUpSlope = rng() < 0.72;
          const side = isUpSlope ? cliffSide : -cliffSide;
          const latDist =
            f.roadWidth * 0.5 +
            f.shoulderWidth +
            (isUpSlope ? 11 + rng() * 48 : 9 + rng() * 24);
          const wx = f.position.x + f.right.x * (side * latDist) + (rng() - 0.5) * 9;
          const wz = f.position.z + f.right.z * (side * latDist) + (rng() - 0.5) * 9;
          const groundY = this.evaluateMacroTerrainHeight(wx, wz);
          const wy = isUpSlope
            ? Math.max(f.position.y + 4, groundY) + 1.5
            : Math.max(this.meta.oceanLevel + 10, f.position.y - 8 - rng() * 24);

          const hw = 6.5 + rng() * 5.5;
          const hh = 6.0 + rng() * 7.5;
          const hd = 6.5 + rng() * 5.0;
          const yaw = Math.atan2(-f.right.x * cliffSide, -f.right.z * cliffSide) + (rng() - 0.5) * 0.25;

          // Stucco villa body
          _tmpObj.position.set(wx, wy + hh * 0.35, wz);
          _tmpObj.rotation.set(0, yaw, 0);
          _tmpObj.scale.set(hw, hh, hd);
          _tmpObj.updateMatrix();
          houseWallMatrices.push(_tmpObj.matrix.clone());
          houseWallColors.push(pastelColors[Math.floor(rng() * pastelColors.length)]);

          // Terracotta pitched tiled roof
          _tmpObj.position.set(wx, wy + hh * 0.85 + 1.35, wz);
          _tmpObj.rotation.set(0, yaw + Math.PI * 0.25, 0);
          _tmpObj.scale.set(hw * 0.78, 2.8, hd * 0.78);
          _tmpObj.updateMatrix();
          roofMatrices.push(_tmpObj.matrix.clone());

          // Sea-facing arched/shuttered windows (glowing warm Mediterranean amber at dusk/night)
          _tmpObj.position.set(
            wx - f.right.x * cliffSide * (hd * 0.51),
            wy + hh * 0.45,
            wz - f.right.z * cliffSide * (hd * 0.51)
          );
          _tmpObj.rotation.set(0, yaw, 0);
          _tmpObj.scale.set(hw * 0.55, hh * 0.35, 0.3);
          _tmpObj.updateMatrix();
          windowMatrices.push(_tmpObj.matrix.clone());
        }
      }

      // Tall slender dark-green Italian cypress spires
      if (rng() < (isVillage ? 0.65 : 0.4)) {
        const latDist = f.roadWidth * 0.5 + f.shoulderWidth + 4.5 + rng() * 22;
        const wx = f.position.x + f.right.x * (cliffSide * latDist);
        const wz = f.position.z + f.right.z * (cliffSide * latDist);
        const wy = Math.max(f.position.y, this.evaluateMacroTerrainHeight(wx, wz)) - 1.0;
        const ch = 10 + rng() * 8;
        _tmpObj.position.set(wx, wy + ch * 0.5, wz);
        _tmpObj.rotation.set(0, rng() * Math.PI * 2, 0);
        _tmpObj.scale.set(1.2 + rng() * 0.55, ch, 1.2 + rng() * 0.55);
        _tmpObj.updateMatrix();
        cypressMatrices.push(_tmpObj.matrix.clone());
      }
    }

    const boxGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    const wallMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        map: this.textures.stuccoColor,
        roughness: 0.84,
      })
    );
    this.addInstanced(boxGeo, wallMat, houseWallMatrices, houseWallColors);

    const roofGeo = this.trackGeo(new THREE.ConeGeometry(1, 1, 4));
    const roofMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#a84f34',
        roughness: 0.88,
      })
    );
    this.addInstanced(roofGeo, roofMat, roofMatrices);

    const winMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#23201e',
        emissive: new THREE.Color('#ffaa44'),
        emissiveIntensity: 0.25,
        roughness: 0.35,
      })
    );
    this.nightWindowMaterials.push(winMat);
    this.addInstanced(boxGeo, winMat, windowMatrices);

    const cypressGeo = this.trackGeo(new THREE.ConeGeometry(1, 1, 6));
    const cypressMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#254224',
        roughness: 0.9,
      })
    );
    this.addInstanced(cypressGeo, cypressMat, cypressMatrices);
  }

  /**
   * Stelvio Pass: Dark Alpine Spruce Pines (below treeline) & Rugged Alpine Scree Boulders
   */
  private buildStelvioAlpineFloraAndScree(): void {
    const frames = this.spline.frames;
    const rng = mulberry32(50505);

    const spruceMatrices: THREE.Matrix4[] = [];
    const spruceColors: THREE.Color[] = [];
    const boulderMatrices: THREE.Matrix4[] = [];

    const c1 = new THREE.Color(this.meta.palette.foliagePrimary);
    const c2 = new THREE.Color(this.meta.palette.foliageSecondary);

    for (let i = 0; i < frames.length; i += 4) {
      const f = frames[i];
      const effCliff = getEffectiveCliffSide(this.routeId, f);

      // Dark alpine spruce pines thriving below treeline (y < 168m)
      if (f.position.y < 168 && rng() < 0.72) {
        const sides = effCliff === 0 ? [-1, 1] : [effCliff];
        for (const side of sides) {
          const offset = f.roadWidth * 0.5 + f.shoulderWidth + 7 + rng() * 28;
          const wx = f.position.x + f.right.x * (side * offset);
          const wz = f.position.z + f.right.z * (side * offset);
          const wy = this.evaluateMacroTerrainHeight(wx, wz) - 0.8;
          const h = (11 + rng() * 9) * (1.0 - smoothstep(115, 170, f.position.y) * 0.45);
          const r = 2.4 + rng() * 1.4;
          _tmpObj.position.set(wx, wy + h * 0.5, wz);
          _tmpObj.rotation.set(0, rng() * Math.PI * 2, 0);
          _tmpObj.scale.set(r, h, r);
          _tmpObj.updateMatrix();
          spruceMatrices.push(_tmpObj.matrix.clone());
          spruceColors.push(c1.clone().lerp(c2, rng()).multiplyScalar(0.8 + rng() * 0.3));
        }
      }

      // Rugged alpine granite scree boulders along upper mountain cuts
      if (f.position.y > 110 && rng() < 0.55) {
        const side = effCliff || (rng() > 0.5 ? 1 : -1);
        const offset = f.roadWidth * 0.5 + f.shoulderWidth + 4.5 + rng() * 18;
        const wx = f.position.x + f.right.x * (side * offset);
        const wz = f.position.z + f.right.z * (side * offset);
        const wy = Math.max(f.position.y - 1.5, this.evaluateMacroTerrainHeight(wx, wz));
        const s = 1.6 + rng() * 2.8;
        _tmpObj.position.set(wx, wy + s * 0.25, wz);
        _tmpObj.rotation.set(rng() * 3, rng() * 3, rng() * 3);
        _tmpObj.scale.set(s * 1.2, s * 0.78, s);
        _tmpObj.updateMatrix();
        boulderMatrices.push(_tmpObj.matrix.clone());
      }
    }

    const spruceGeo = this.trackGeo(new THREE.ConeGeometry(1, 1, 6));
    const spruceMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffffff',
        roughness: 0.9,
      })
    );
    this.addInstanced(spruceGeo, spruceMat, spruceMatrices, spruceColors);

    const rockGeo = this.trackGeo(new THREE.DodecahedronGeometry(1, 0));
    const rockMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#73767d',
        map: this.textures.cliffColor,
        roughness: 0.92,
      })
    );
    this.addInstanced(rockGeo, rockMat, boulderMatrices);
  }

  // ==========================================================================
  // UNIVERSAL GUARDRAILS, STONE PARAPETS & REFLECTIVE CAT'S-EYE ROAD STUDS
  // ==========================================================================

  private buildGuardrailsAndParapets(): void {
    const frames = this.spline.frames;
    const isStoneParapet = this.routeId === 'amalfi-ss163' || this.routeId === 'stelvio-pass';
    const isBigSur = this.routeId === 'big-sur';

    const railMatrices: THREE.Matrix4[] = [];
    const postMatrices: THREE.Matrix4[] = [];
    const milepostWhiteMatrices: THREE.Matrix4[] = [];
    const milepostRedMatrices: THREE.Matrix4[] = [];

    for (let i = 0; i < frames.length; i += 2) {
      const f = frames[i];
      if (f.isBridge || f.isTunnel) continue;

      const cliffSide = getEffectiveCliffSide(this.routeId, f);
      // Place guardrails/parapets on the exposed ocean/valley drop-off side
      if (cliffSide === 0) continue;
      const dropSide = -cliffSide;
      const lat = dropSide * (f.roadWidth * 0.5 + f.shoulderWidth * 0.85);
      const wx = f.position.x + f.right.x * lat;
      const wy = f.position.y + f.right.y * lat;
      const wz = f.position.z + f.right.z * lat;

      if (isStoneParapet) {
        // Iconic white-grey stone parapet wall blocks (vividly outlines Stelvio hairpins & Amalfi!)
        setFrameBasis(f, _tmpObj);
        _tmpObj.position.set(wx + f.normal.x * 0.52, wy + f.normal.y * 0.52, wz + f.normal.z * 0.52);
        _tmpObj.scale.set(0.55, 0.92, 8.6);
        _tmpObj.updateMatrix();
        railMatrices.push(_tmpObj.matrix.clone());

        // Stelvio iconic red-and-white alpine mileposts standing crisp above stone parapets!
        if (this.routeId === 'stelvio-pass' && i % 6 === 0) {
          const yaw = Math.atan2(f.tangent.x, f.tangent.z);
          _tmpObj.position.set(wx, wy + 1.32, wz);
          _tmpObj.rotation.set(0, yaw, 0);
          _tmpObj.scale.set(0.24, 0.95, 0.24);
          _tmpObj.updateMatrix();
          milepostWhiteMatrices.push(_tmpObj.matrix.clone());

          _tmpObj.position.set(wx, wy + 1.88, wz);
          _tmpObj.scale.set(0.26, 0.28, 0.26);
          _tmpObj.updateMatrix();
          milepostRedMatrices.push(_tmpObj.matrix.clone());
        }
      } else {
        // W-beam steel coastal guardrail (PCH / Hwy 101) or timber scenic turnout rail (Big Sur)
        setFrameBasis(f, _tmpObj);
        _tmpObj.position.set(wx + f.normal.x * 0.68, wy + f.normal.y * 0.68, wz + f.normal.z * 0.68);
        _tmpObj.scale.set(isBigSur ? 0.24 : 0.16, isBigSur ? 0.34 : 0.32, 8.6);
        _tmpObj.updateMatrix();
        railMatrices.push(_tmpObj.matrix.clone());

        // Guardrail vertical support posts
        const yaw = Math.atan2(f.tangent.x, f.tangent.z);
        _tmpObj.position.set(wx, wy + 0.42, wz);
        _tmpObj.rotation.set(0, yaw, 0);
        _tmpObj.scale.set(0.18, 0.88, 0.18);
        _tmpObj.updateMatrix();
        postMatrices.push(_tmpObj.matrix.clone());
      }
    }

    const boxGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    if (railMatrices.length > 0) {
      const railMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: isStoneParapet
            ? this.routeId === 'stelvio-pass'
              ? '#d4d4d0'
              : '#cfc7b8'
            : isBigSur
            ? '#7c6248'
            : '#b5bcc2',
          map: isStoneParapet ? this.textures.stuccoColor : null,
          roughness: isStoneParapet ? 0.86 : isBigSur ? 0.9 : 0.38,
          metalness: isStoneParapet || isBigSur ? 0.04 : 0.68,
        })
      );
      this.addInstanced(boxGeo, railMat, railMatrices);
    }

    if (postMatrices.length > 0) {
      const postMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: isBigSur ? '#5e4934' : '#6c7278',
          roughness: 0.85,
          metalness: isBigSur ? 0.05 : 0.45,
        })
      );
      this.addInstanced(boxGeo, postMat, postMatrices);
    }

    if (milepostWhiteMatrices.length > 0) {
      const wMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: '#f2f3f5',
          roughness: 0.45,
        })
      );
      const rMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: '#d92b24',
          emissive: new THREE.Color('#66110e'),
          emissiveIntensity: 0.35,
          roughness: 0.35,
        })
      );
      this.addInstanced(boxGeo, wMat, milepostWhiteMatrices);
      this.addInstanced(boxGeo, rMat, milepostRedMatrices);
    }
  }

  /**
   * Reflective Cat's-Eye Road Studs along centerlines & road edges (vivid at sunset & twilight/night!)
   */
  private buildCatsEyeRoadStuds(): void {
    const frames = this.spline.frames;
    const amberMatrices: THREE.Matrix4[] = [];
    const whiteMatrices: THREE.Matrix4[] = [];

    for (let i = 0; i < frames.length; i += 6) {
      const f = frames[i];
      setFrameBasis(f, _tmpObj);

      // Centerline amber cat's-eye stud
      _tmpObj.position.set(
        f.position.x + f.normal.x * 0.06,
        f.position.y + f.normal.y * 0.06,
        f.position.z + f.normal.z * 0.06
      );
      _tmpObj.scale.set(0.22, 0.065, 0.28);
      _tmpObj.updateMatrix();
      amberMatrices.push(_tmpObj.matrix.clone());

      // Road edge white reflective studs every 12 frames (~50m)
      if (i % 12 === 0) {
        const edgeLat = f.roadWidth * 0.455;
        for (const side of [-1, 1] as const) {
          _tmpObj.position.set(
            f.position.x + f.right.x * (side * edgeLat) + f.normal.x * 0.05,
            f.position.y + f.right.y * (side * edgeLat) + f.normal.y * 0.05,
            f.position.z + f.right.z * (side * edgeLat) + f.normal.z * 0.05
          );
          _tmpObj.scale.set(0.18, 0.055, 0.24);
          _tmpObj.updateMatrix();
          whiteMatrices.push(_tmpObj.matrix.clone());
        }
      }
    }

    const studGeo = this.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    const amberMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#ffb733',
        emissive: new THREE.Color('#ff9a14'),
        emissiveIntensity: 0.65,
        roughness: 0.25,
      })
    );
    const whiteMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: '#eef6ff',
        emissive: new THREE.Color('#d6ebff'),
        emissiveIntensity: 0.55,
        roughness: 0.25,
      })
    );
    this.studAmberMaterials.push(amberMat);
    this.studWhiteMaterials.push(whiteMat);

    this.addInstanced(studGeo, amberMat, amberMatrices);
    this.addInstanced(studGeo, whiteMat, whiteMatrices);
  }

  private addInstanced(
    geo: THREE.BufferGeometry,
    mat: THREE.Material,
    matrices: THREE.Matrix4[],
    colors?: THREE.Color[]
  ): THREE.InstancedMesh | null {
    if (matrices.length === 0) return null;
    const inst = new THREE.InstancedMesh(geo, mat, matrices.length);
    for (let i = 0; i < matrices.length; i++) {
      inst.setMatrixAt(i, matrices[i]);
      if (colors && colors[i]) {
        inst.setColorAt(i, colors[i]);
      }
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    this.group.add(inst);
    return inst;
  }

  // ==========================================================================
  // RUNTIME UPDATES & ATMOSPHERE SYNCHRONIZATION
  // ==========================================================================

  public applyAtmosphere(preset: AtmospherePreset, sunDir: THREE.Vector3): void {
    updateSkyMaterial(this.skyMaterial, preset, sunDir);

    const fogDensity = this.meta.fogDensity * preset.fogDensityScale;

    // Update Ocean shader uniforms
    if (this.oceanMaterial) {
      const ou = this.oceanMaterial.uniforms;
      ou.uSunDir.value.copy(sunDir).normalize();
      ou.uSunColor.value.set(preset.sunColor);
      ou.uSunHaloColor.value.set(preset.sunHaloColor);
      ou.uSkyZenith.value.set(preset.skyZenithColor);
      ou.uSkyHorizon.value.set(preset.skyHorizonColor);
      ou.uFogColor.value.set(preset.fogColor);
      ou.uFogDensity.value = fogDensity;
      ou.uSunGlint.value = preset.oceanSunGlint;
    }

    // Update Asphalt shader uniforms
    const au = this.asphaltMaterial.uniforms;
    au.uSunDir.value.copy(sunDir).normalize();
    au.uSunColor.value.set(preset.sunColor);
    au.uSunIntensity.value = preset.sunIntensity;
    au.uAmbientSky.value.set(preset.ambientSkyColor);
    au.uAmbientGround.value.set(preset.ambientGroundColor);
    au.uAmbientIntensity.value = preset.ambientIntensity;
    au.uSkyZenith.value.set(preset.skyZenithColor);
    au.uSkyHorizon.value.set(preset.skyHorizonColor);
    au.uFogColor.value.set(preset.fogColor);
    au.uFogDensity.value = fogDensity;

    // Update God-Ray sunbeam glow (radiant at dawn/golden-hour, subtle at noon, off at night)
    const sunUp = smoothstep(-0.02, 0.25, sunDir.y);
    const rayIntensity =
      preset.id === 'coastal-dawn'
        ? 0.24
        : preset.id === 'golden-hour'
        ? 0.22
        : preset.id === 'pacific-sunset'
        ? 0.16
        : preset.id === 'high-noon'
        ? 0.12
        : 0.0;
    for (const gm of this.godRayMaterials) {
      gm.uniforms.uColor.value.set(preset.sunHaloColor);
      gm.uniforms.uIntensity.value = rayIntensity * sunUp;
    }

    // Boost reflective cat's-eye studs, glowing villa windows & Golden Gate beacons at dusk/night!
    const isNight = preset.id === 'twilight-night';
    const isSunset = preset.id === 'pacific-sunset';
    const studBoost = isNight ? 3.8 : isSunset ? 2.1 : 0.45;
    for (const m of this.studAmberMaterials) m.emissiveIntensity = studBoost;
    for (const m of this.studWhiteMaterials) m.emissiveIntensity = studBoost * 0.85;

    const winBoost = isNight ? 2.6 : isSunset ? 1.25 : 0.08;
    for (const m of this.nightWindowMaterials) m.emissiveIntensity = winBoost;

    const beaconBoost = isNight ? 5.5 : isSunset ? 3.2 : 1.2;
    for (const m of this.beaconMaterials) m.emissiveIntensity = beaconBoost;
  }

  public update(
    timeSec: number,
    cameraPos: THREE.Vector3,
    carPos: THREE.Vector3,
    carForward: THREE.Vector3,
    brakeIntensity: number,
    headlightsOn: boolean,
    preset: AtmospherePreset,
    sunDir: THREE.Vector3
  ): void {
    // Keep sky dome seamlessly centered on camera
    this.skyMesh.position.copy(cameraPos);
    this.skyMaterial.uniforms.uTime.value = timeSec;

    // Follow camera XZ smoothly (snapped to vertex spacing to prevent wave vertex swim)
    if (this.oceanMesh && this.oceanMaterial) {
      const snap = 100;
      this.oceanMesh.position.x = Math.round(cameraPos.x / snap) * snap;
      this.oceanMesh.position.z = Math.round(cameraPos.z / snap) * snap;
      this.oceanMaterial.uniforms.uTime.value = timeSec;
    }

    // Animate redwood god-rays
    for (let i = 0; i < this.godRayMaterials.length; i++) {
      this.godRayMaterials[i].uniforms.uTime.value = timeSec;
    }

    // Update dynamic car headlights & glowing red brake-light reflections on asphalt
    const au = this.asphaltMaterial.uniforms;
    _tmpVecA.copy(carForward).normalize();

    // Front headlight origin slightly ahead and above road
    au.uHeadlightPos.value.copy(carPos).addScaledVector(_tmpVecA, 2.05);
    au.uHeadlightPos.value.y += 0.68;
    au.uHeadlightDir.value.copy(_tmpVecA);
    au.uHeadlightDir.value.y -= 0.065; // Slight downward dip onto pavement
    au.uHeadlightDir.value.normalize();

    const hlGain = headlightsOn
      ? preset.id === 'twilight-night'
        ? 1.55
        : preset.id === 'pacific-sunset'
        ? 1.1
        : 0.55
      : 0.0;
    au.uHeadlightIntensity.value = hlGain;

    // Rear brake-light origin slightly behind the car
    au.uBrakeLightPos.value.copy(carPos).addScaledVector(_tmpVecA, -2.15);
    au.uBrakeLightPos.value.y += 0.65;
    const nightBrakeBoost = preset.id === 'twilight-night' ? 1.45 : preset.id === 'pacific-sunset' ? 1.15 : 0.7;
    au.uBrakeIntensity.value = Math.max(0, Math.min(1, brakeIntensity)) * nightBrakeBoost;

    // Keep sun direction synced in case of smooth time-of-day transitions
    this.skyMaterial.uniforms.uSunDir.value.copy(sunDir).normalize();
    au.uSunDir.value.copy(sunDir).normalize();
    if (this.oceanMaterial) {
      this.oceanMaterial.uniforms.uSunDir.value.copy(sunDir).normalize();
    }

    // Suppress unused helper warnings
    void _tmpVecB;
    void _tmpQuat;
  }

  public dispose(): void {
    // Strictly dispose ONLY route-owned GPU resources — never dispose shared ProceduralTextureSet!
    for (let i = 0; i < this.ownedGeometries.length; i++) {
      this.ownedGeometries[i].dispose();
    }
    this.ownedGeometries.length = 0;

    for (let i = 0; i < this.ownedMaterials.length; i++) {
      this.ownedMaterials[i].dispose();
    }
    this.ownedMaterials.length = 0;

    for (let i = 0; i < this.ownedTextures.length; i++) {
      this.ownedTextures[i].dispose();
    }
    this.ownedTextures.length = 0;

    this.group.clear();
  }
}
