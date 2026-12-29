import * as THREE from 'three';

export interface ProceduralTextureSet {
  asphaltColor: THREE.CanvasTexture;
  asphaltNormal: THREE.CanvasTexture;
  asphaltRoughness: THREE.CanvasTexture;
  cliffColor: THREE.CanvasTexture;
  cliffNormal: THREE.CanvasTexture;
  barkColor: THREE.CanvasTexture;
  stuccoColor: THREE.CanvasTexture;
  dispose(): void;
}

const TEX_SIZE = 512;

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

function hash2Periodic(ix: number, iy: number, periodX: number, periodY: number, seed: number): number {
  const px = ((ix % periodX) + periodX) % periodX;
  const py = ((iy % periodY) + periodY) % periodY;
  let h = (px * 374761393 + py * 668265263 + seed * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function tileValueNoise(
  u: number,
  v: number,
  periodX: number,
  periodY: number,
  seed: number
): number {
  const x = u * periodX;
  const y = v * periodY;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const sx = fx * fx * (3 - 2 * fx);
  const sy = fy * fy * (3 - 2 * fy);

  const n00 = hash2Periodic(x0, y0, periodX, periodY, seed);
  const n10 = hash2Periodic(x0 + 1, y0, periodX, periodY, seed);
  const n01 = hash2Periodic(x0, y0 + 1, periodX, periodY, seed);
  const n11 = hash2Periodic(x0 + 1, y0 + 1, periodX, periodY, seed);

  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

function tileFbm(
  u: number,
  v: number,
  basePeriodX: number,
  basePeriodY: number,
  octaves: number,
  seed: number
): number {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let px = basePeriodX;
  let py = basePeriodY;
  for (let o = 0; o < octaves; o++) {
    sum += tileValueNoise(u, v, px, py, seed + o * 97) * amp;
    norm += amp;
    amp *= 0.5;
    px *= 2;
    py *= 2;
  }
  return sum / norm;
}

function createCanvas(size: number): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Failed to acquire 2D context for procedural texture generation');
  }
  return { canvas, ctx };
}

function finalizeTexture(canvas: HTMLCanvasElement, isColor: boolean): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 4;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function buildNormalCanvas(heights: Float32Array, size: number, strength: number): HTMLCanvasElement {
  const { canvas, ctx } = createCanvas(size);
  const img = ctx.createImageData(size, size);
  const data = img.data;
  const mask = size - 1;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1) & mask;
    const yp = (y + 1) & mask;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1) & mask;
      const xp = (x + 1) & mask;

      // 3x3 Sobel filter with seamless wrapping
      const tl = heights[ym * size + xm];
      const t = heights[ym * size + x];
      const tr = heights[ym * size + xp];
      const l = heights[y * size + xm];
      const r = heights[y * size + xp];
      const bl = heights[yp * size + xm];
      const b = heights[yp * size + x];
      const br = heights[yp * size + xp];

      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.sqrt(dx * dx + dy * dy + dz * dz);

      const idx = (y * size + x) * 4;
      data[idx] = Math.max(0, Math.min(255, Math.round((-dx * invLen * 0.5 + 0.5) * 255)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round((-dy * invLen * 0.5 + 0.5) * 255)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round((dz * invLen * 0.5 + 0.5) * 255)));
      data[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

function generateAsphaltTextures(): {
  color: THREE.CanvasTexture;
  normal: THREE.CanvasTexture;
  roughness: THREE.CanvasTexture;
} {
  const size = TEX_SIZE;
  const colorObj = createCanvas(size);
  const roughObj = createCanvas(size);

  const colorImg = colorObj.ctx.createImageData(size, size);
  const roughImg = roughObj.ctx.createImageData(size, size);
  const cData = colorImg.data;
  const rData = roughImg.data;
  const heights = new Float32Array(size * size);

  const rng = mulberry32(4101);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x;
      const pIdx = idx * 4;

      // Multi-scale mineral aggregate & weathered binder variation
      const macro = tileFbm(u, v, 4, 4, 3, 101);
      const med = tileFbm(u, v, 16, 16, 3, 211);
      const grain = tileValueNoise(u, v, 96, 96, 307);
      const micro = rng();

      // Crushed aggregate stone flecks (bright quartz/granite & dark basalt chips)
      const stoneMask = grain > 0.72 ? (grain - 0.72) / 0.28 : 0;
      const darkChip = grain < 0.18 ? (0.18 - grain) / 0.18 : 0;
      const sparkle = micro > 0.965 ? (micro - 0.965) * 18.0 : 0;

      // Subtle tileable tar-filled crack seams
      const crackWarpU = u + (tileFbm(u, v, 6, 6, 2, 419) - 0.5) * 0.14;
      const crackWarpV = v + (tileFbm(u, v, 6, 6, 2, 523) - 0.5) * 0.14;
      const c1 = Math.abs(tileFbm(crackWarpU, crackWarpV, 4, 4, 3, 617) - 0.5);
      const crack = c1 < 0.011 ? 1.0 - c1 / 0.011 : 0.0;
      const crackStrength = crack * crack * 0.85;

      // Height for crisp normal map
      const h =
        macro * 0.18 +
        med * 0.24 +
        grain * 0.36 +
        micro * 0.22 +
        stoneMask * 0.28 -
        darkChip * 0.15 -
        crackStrength * 0.55;
      heights[idx] = h;

      // Rich charcoal mineral aggregate color
      const base = 36 + macro * 18 + med * 12 + (grain - 0.5) * 20 + (micro - 0.5) * 14;
      const fleckBoost = stoneMask * 34 + sparkle * 26 - darkChip * 14;
      const warmTint = (med - 0.5) * 6;
      const tarDarken = 1.0 - crackStrength * 0.62;

      const r = Math.max(12, Math.min(255, Math.round((base + fleckBoost + warmTint) * tarDarken)));
      const g = Math.max(12, Math.min(255, Math.round((base + fleckBoost + warmTint * 0.4) * tarDarken)));
      const b = Math.max(14, Math.min(255, Math.round((base + fleckBoost + 4 - warmTint * 0.3) * tarDarken)));

      cData[pIdx] = r;
      cData[pIdx + 1] = g;
      cData[pIdx + 2] = b;
      cData[pIdx + 3] = 255;

      // Roughness: porous asphalt is 0.68..0.88, stone chips ~0.52, tar cracks glossy ~0.26
      let rough = 0.72 + (1.0 - macro) * 0.14 - stoneMask * 0.18 - sparkle * 0.15 + (micro - 0.5) * 0.08;
      rough = rough * (1.0 - crackStrength) + 0.24 * crackStrength;
      const rByte = Math.max(30, Math.min(248, Math.round(rough * 255)));
      rData[pIdx] = rByte;
      rData[pIdx + 1] = rByte;
      rData[pIdx + 2] = rByte;
      rData[pIdx + 3] = 255;
    }
  }

  colorObj.ctx.putImageData(colorImg, 0, 0);
  roughObj.ctx.putImageData(roughImg, 0, 0);

  const normalCanvas = buildNormalCanvas(heights, size, 2.35);

  return {
    color: finalizeTexture(colorObj.canvas, true),
    normal: finalizeTexture(normalCanvas, false),
    roughness: finalizeTexture(roughObj.canvas, false),
  };
}

function generateCliffTextures(): {
  color: THREE.CanvasTexture;
  normal: THREE.CanvasTexture;
} {
  const size = TEX_SIZE;
  const colorObj = createCanvas(size);
  const colorImg = colorObj.ctx.createImageData(size, size);
  const cData = colorImg.data;
  const heights = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x;
      const pIdx = idx * 4;

      // Sedimentary / granite rock strata with geological tilt & warp
      const warp = (tileFbm(u, v, 4, 4, 3, 701) - 0.5) * 0.16;
      const strataCoord = (v + u * 0.125 + warp) * 14.0;
      const strataWave = Math.sin(strataCoord * Math.PI * 2.0) * 0.5 + 0.5;
      const fineStrata = Math.sin(strataCoord * Math.PI * 6.0 + warp * 8.0) * 0.5 + 0.5;

      // Horizontal bedding planes & vertical jointing fractures
      const jointNoise = tileFbm(u, v, 8, 4, 3, 811);
      const vertCrack = Math.abs(jointNoise - 0.5) < 0.022 ? 1.0 - Math.abs(jointNoise - 0.5) / 0.022 : 0.0;
      const rockDetail = tileFbm(u, v, 16, 16, 4, 907);
      const microGrain = tileValueNoise(u, v, 96, 96, 991);

      // Sharp terraced cliff ledges
      const ledge = Math.pow(strataWave, 1.4) * 0.52 + fineStrata * 0.16;
      const h = ledge + rockDetail * 0.34 + microGrain * 0.1 - vertCrack * 0.42;
      heights[idx] = h;

      // Neutral-warm coastal rock albedo (designed to multiply cleanly with route vertex colors!)
      const shade = 148 + (ledge - 0.35) * 62 + (rockDetail - 0.5) * 58 + (microGrain - 0.5) * 24 - vertCrack * 68;
      const mineralWarm = (fineStrata - 0.5) * 16;
      const lichenHint = rockDetail > 0.68 && vertCrack < 0.2 ? (rockDetail - 0.68) * 32 : 0;

      cData[pIdx] = Math.max(45, Math.min(242, Math.round(shade + mineralWarm - lichenHint * 0.3)));
      cData[pIdx + 1] = Math.max(45, Math.min(240, Math.round(shade + mineralWarm * 0.45 + lichenHint * 0.35)));
      cData[pIdx + 2] = Math.max(45, Math.min(238, Math.round(shade - mineralWarm * 0.5 - lichenHint * 0.2)));
      cData[pIdx + 3] = 255;
    }
  }

  colorObj.ctx.putImageData(colorImg, 0, 0);
  const normalCanvas = buildNormalCanvas(heights, size, 3.2);

  return {
    color: finalizeTexture(colorObj.canvas, true),
    normal: finalizeTexture(normalCanvas, false),
  };
}

function generateBarkTexture(): THREE.CanvasTexture {
  const size = TEX_SIZE;
  const { canvas, ctx } = createCanvas(size);
  const img = ctx.createImageData(size, size);
  const data = img.data;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = (y * size + x) * 4;

      // Deep vertical fibrous redwood / cypress bark furrows
      const warpU = u + (tileFbm(u, v, 4, 8, 2, 1103) - 0.5) * 0.045;
      const ridge = tileFbm(warpU, v, 24, 4, 4, 1217);
      const deepFurrow = Math.pow(ridge, 1.55);
      const fiber = tileFbm(u, v, 64, 12, 3, 1327);
      const ring = Math.sin(v * Math.PI * 16.0 + ridge * 3.0) * 0.06;

      const val = Math.max(0, Math.min(1, deepFurrow * 0.72 + fiber * 0.28 + ring));

      // Warm cinnamon-sienna redwood bark tones
      const r = Math.max(24, Math.min(210, Math.round(42 + val * 108)));
      const g = Math.max(16, Math.min(165, Math.round(25 + val * 68)));
      const b = Math.max(12, Math.min(140, Math.round(18 + val * 44)));

      data[pIdx] = r;
      data[pIdx + 1] = g;
      data[pIdx + 2] = b;
      data[pIdx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return finalizeTexture(canvas, true);
}

function generateStuccoTexture(): THREE.CanvasTexture {
  const size = TEX_SIZE;
  const { canvas, ctx } = createCanvas(size);
  const img = ctx.createImageData(size, size);
  const data = img.data;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const pIdx = (y * size + x) * 4;

      // Warm hand-troweled Mediterranean plaster with soft mottling
      const plaster = tileFbm(u, v, 6, 6, 4, 1511);
      const trowel = tileFbm(u * 1.0, v * 0.5, 16, 8, 3, 1609);
      const grit = tileValueNoise(u, v, 96, 96, 1723);

      const shade = 216 + (plaster - 0.5) * 28 + (trowel - 0.5) * 18 + (grit - 0.5) * 12;

      data[pIdx] = Math.max(160, Math.min(252, Math.round(shade + 6)));
      data[pIdx + 1] = Math.max(155, Math.min(248, Math.round(shade + 1)));
      data[pIdx + 2] = Math.max(145, Math.min(240, Math.round(shade - 9)));
      data[pIdx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return finalizeTexture(canvas, true);
}

export function createProceduralTextures(): ProceduralTextureSet {
  const asphalt = generateAsphaltTextures();
  const cliff = generateCliffTextures();
  const barkColor = generateBarkTexture();
  const stuccoColor = generateStuccoTexture();

  return {
    asphaltColor: asphalt.color,
    asphaltNormal: asphalt.normal,
    asphaltRoughness: asphalt.roughness,
    cliffColor: cliff.color,
    cliffNormal: cliff.normal,
    barkColor,
    stuccoColor,
    dispose() {
      asphalt.color.dispose();
      asphalt.normal.dispose();
      asphalt.roughness.dispose();
      cliff.color.dispose();
      cliff.normal.dispose();
      barkColor.dispose();
      stuccoColor.dispose();
    },
  };
}
