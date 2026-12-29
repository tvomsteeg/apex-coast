import * as THREE from 'three';
import type { AtmospherePreset, RouteMetadata } from '../types';
import type { ProceduralTextureSet } from './ProceduralTextures';

function sunDirFromPreset(preset: AtmospherePreset): THREE.Vector3 {
  const elev = THREE.MathUtils.degToRad(preset.sunElevationDeg);
  const azim = THREE.MathUtils.degToRad(preset.sunAzimuthDeg);
  const cosE = Math.cos(elev);
  return new THREE.Vector3(Math.sin(azim) * cosE, Math.sin(elev), Math.cos(azim) * cosE).normalize();
}

// Shared 1x1 deep-water fallback texture so createOceanMaterial works standalone
let _fallbackShoreTex: THREE.DataTexture | null = null;
function getFallbackShoreTexture(): THREE.DataTexture {
  if (!_fallbackShoreTex) {
    const data = new Uint8Array([255, 255, 255, 255]);
    _fallbackShoreTex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    _fallbackShoreTex.minFilter = THREE.LinearFilter;
    _fallbackShoreTex.magFilter = THREE.LinearFilter;
    _fallbackShoreTex.needsUpdate = true;
  }
  return _fallbackShoreTex;
}

// ============================================================================
// 1. PHYSICAL RAYLEIGH + MIE ATMOSPHERIC SKY DOME SHADER
// ============================================================================

const SKY_VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldDir;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldDir = normalize(position);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uSunDir;
  uniform vec3 uZenithColor;
  uniform vec3 uHorizonColor;
  uniform vec3 uSunHaloColor;
  uniform vec3 uSunColor;
  uniform vec3 uFogColor;
  uniform float uTurbidity;
  uniform float uRayleigh;
  uniform float uMieCoefficient;
  uniform float uTime;

  varying vec3 vWorldDir;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float hash31(vec3 p) {
    p = fract(p * vec3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  float noise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float fbmCirrus(vec2 p) {
    float val = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.82, 0.57, -0.57, 0.82);
    for (int i = 0; i < 4; i++) {
      val += amp * noise2D(p);
      p = rot * p * 2.15 + vec2(3.7, 1.9);
      amp *= 0.5;
    }
    return val;
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    vec3 sunDir = normalize(uSunDir);
    float y = dir.y;
    float elev = max(y, 0.0);

    // Physical Rayleigh optical air-mass falloff from zenith to horizon
    float rayleighCurve = pow(max(1.0 - elev, 0.0001), clamp(1.35 + uRayleigh * 0.65, 1.2, 4.5));
    vec3 sky = mix(uZenithColor, uHorizonColor, rayleighCurve);

    // Warm horizon atmospheric scattering band intensified toward solar azimuth
    float sunDot = dot(dir, sunDir);
    float sunAzimuthFocus = pow(max(sunDot, 0.0001), 2.4);
    float horizonBand = exp(-abs(y) * (8.5 / max(0.6, uTurbidity * 0.28)));
    float sunAbove = smoothstep(-0.16, 0.12, sunDir.y);

    sky = mix(sky, uHorizonColor * 1.12, horizonBand * 0.55);
    sky += uSunHaloColor * horizonBand * sunAzimuthFocus * (0.35 + 0.05 * uTurbidity) * sunAbove;

    // Henyey-Greenstein Mie forward-scattering solar aureole
    float g = 0.78;
    float g2 = g * g;
    float denom = pow(max(0.001, 1.0 + g2 - 2.0 * g * sunDot), 1.5);
    float miePhase = (1.0 - g2) / (4.0 * 3.14159265 * denom);
    float mieGlow = clamp(miePhase * uMieCoefficient * 26.0, 0.0, 2.2) * sunAbove;
    sky += uSunHaloColor * mieGlow * (0.7 + 0.5 * horizonBand);

    // Soft outer corona + crisp glowing solar disk
    float corona = pow(max(sunDot, 0.0001), 48.0) * 0.55 * sunAbove;
    float sunDisk = smoothstep(0.99915, 0.99968, sunDot) * smoothstep(-0.025, 0.02, y) * sunAbove;
    sky += uSunColor * (corona + sunDisk * 5.5);

    // High-altitude windswept cirrus cloud wisps
    if (y > 0.02) {
      vec2 cloudUv = dir.xz / (y + 0.19) * 1.15;
      vec2 drift = vec2(uTime * 0.0045, uTime * 0.0018);
      float warp = fbmCirrus(cloudUv * 0.65 + drift);
      float wisps = fbmCirrus(cloudUv * vec2(1.4, 2.8) + vec2(warp * 1.35, -warp * 0.75) + drift * 1.6);
      float cloudMask = smoothstep(0.50, 0.80, wisps) * smoothstep(0.02, 0.22, y) * smoothstep(0.98, 0.35, y);

      vec3 cloudBase = mix(uHorizonColor * 0.85, vec3(0.98, 0.97, 0.95), smoothstep(0.05, 0.45, sunDir.y));
      vec3 cloudLit = mix(cloudBase, uSunHaloColor * 1.25, pow(max(sunDot, 0.0001), 3.0) * 0.75 + 0.15);
      // Darken clouds naturally at night
      float dayFactor = smoothstep(-0.08, 0.18, sunDir.y);
      cloudLit = mix(uHorizonColor * 0.42, cloudLit, dayFactor);
      sky = mix(sky, cloudLit, cloudMask * (0.28 + 0.22 * dayFactor));
    }

    // Twinkling stars emerging automatically during twilight / night (sunDir.y < 0.05)
    float nightVisibility = smoothstep(0.05, -0.06, sunDir.y) * smoothstep(0.03, 0.32, y);
    if (nightVisibility > 0.001) {
      vec3 starGrid = dir * 240.0;
      vec3 cell = floor(starGrid);
      vec3 f = fract(starGrid) - 0.5;
      float rnd = hash31(cell);
      if (rnd > 0.972) {
        vec3 offset = vec3(
          hash31(cell + 17.3) - 0.5,
          hash31(cell + 31.7) - 0.5,
          hash31(cell + 47.1) - 0.5
        ) * 0.58;
        float dist = length(f - offset);
        float core = smoothstep(0.16, 0.02, dist);
        float twinkle = 0.65 + 0.35 * sin(uTime * (2.2 + rnd * 5.0) + rnd * 120.0);
        float bright = pow(max((rnd - 0.972) / 0.028, 0.0001), 1.5);
        vec3 starColor = mix(vec3(0.78, 0.87, 1.0), vec3(1.0, 0.93, 0.80), hash31(cell + 73.1));
        sky += starColor * core * twinkle * (0.45 + 1.35 * bright) * nightVisibility;
      }
    }

    // Seamless blend into fog color at and below horizon
    float belowBlend = smoothstep(0.045, -0.06, y);
    sky = mix(sky, uFogColor, belowBlend * 0.94);

    gl_FragColor = vec4(sky, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createSkyMaterial(preset: AtmospherePreset): THREE.ShaderMaterial {
  const sunDir = sunDirFromPreset(preset);
  return new THREE.ShaderMaterial({
    vertexShader: SKY_VERTEX_SHADER,
    fragmentShader: SKY_FRAGMENT_SHADER,
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      uSunDir: { value: sunDir },
      uZenithColor: { value: new THREE.Color(preset.skyZenithColor) },
      uHorizonColor: { value: new THREE.Color(preset.skyHorizonColor) },
      uSunHaloColor: { value: new THREE.Color(preset.sunHaloColor) },
      uSunColor: { value: new THREE.Color(preset.sunColor) },
      uFogColor: { value: new THREE.Color(preset.fogColor) },
      uTurbidity: { value: preset.turbidity },
      uRayleigh: { value: preset.rayleigh },
      uMieCoefficient: { value: preset.mieCoefficient },
      uTime: { value: 0 },
    },
  });
}

export function updateSkyMaterial(
  mat: THREE.ShaderMaterial,
  preset: AtmospherePreset,
  sunDir: THREE.Vector3
): void {
  const u = mat.uniforms;
  u.uSunDir.value.copy(sunDir).normalize();
  u.uZenithColor.value.set(preset.skyZenithColor);
  u.uHorizonColor.value.set(preset.skyHorizonColor);
  u.uSunHaloColor.value.set(preset.sunHaloColor);
  u.uSunColor.value.set(preset.sunColor);
  u.uFogColor.value.set(preset.fogColor);
  u.uTurbidity.value = preset.turbidity;
  u.uRayleigh.value = preset.rayleigh;
  u.uMieCoefficient.value = preset.mieCoefficient;
}

// ============================================================================
// 2. ANIMATED PACIFIC / MEDITERRANEAN OCEAN GLSL SHADER
// ============================================================================

const OCEAN_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  varying vec3 vWorldPos;
  varying float vWaveHeight;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);

    // Distance fade so distant ocean horizon remains flat and clean
    float camDist = length(worldPos.xz - cameraPosition.xz);
    float dispAtten = smoothstep(2600.0, 220.0, camDist);

    // Multi-directional Gerstner-inspired coastal swells
    float w1 = sin(worldPos.x * 0.032 + worldPos.z * 0.018 + uTime * 1.15);
    float w2 = sin(worldPos.x * -0.021 + worldPos.z * 0.041 + uTime * 0.88);
    float w3 = sin((worldPos.x + worldPos.z) * 0.068 - uTime * 1.55) * 0.45;
    float swell = (w1 * 0.42 + w2 * 0.34 + w3 * 0.24) * dispAtten;

    worldPos.y += swell * 0.65;
    vWorldPos = worldPos.xyz;
    vWaveHeight = swell;

    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const OCEAN_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform vec3 uSunHaloColor;
  uniform vec3 uSkyZenith;
  uniform vec3 uSkyHorizon;
  uniform vec3 uFogColor;
  uniform float uFogDensity;
  uniform vec3 uShallowColor;
  uniform vec3 uDeepColor;
  uniform float uSunGlint;
  uniform sampler2D uShoreMap;
  uniform vec4 uShoreBounds; // (minX, minZ, invWidth, invDepth)

  varying vec3 vWorldPos;
  varying float vWaveHeight;

  float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
  }

  float vNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  // Analytical 4-octave scrolling Gerstner/FBM wave normal
  vec3 computeOceanNormal(vec2 p, float distAtten) {
    vec2 grad = vec2(0.0);

    // Primary coastal swell
    vec2 d1 = vec2(0.86, 0.51);
    float ph1 = dot(p, d1) * 0.055 + uTime * 1.15;
    grad += d1 * cos(ph1) * 0.105;

    // Cross swell
    vec2 d2 = vec2(-0.48, 0.88);
    float ph2 = dot(p, d2) * 0.092 + uTime * 0.92;
    grad += d2 * cos(ph2) * 0.085;

    // Medium wind chop
    vec2 d3 = vec2(0.32, -0.95);
    float ph3 = dot(p, d3) * 0.21 - uTime * 1.68;
    grad += d3 * cos(ph3) * 0.062;

    // Fine capillary wavelets (filtered with distance to avoid moire)
    float fineFade = smoothstep(1400.0, 120.0, distAtten);
    if (fineFade > 0.01) {
      vec2 uvA = p * 0.19 + vec2(uTime * 0.34, -uTime * 0.21);
      vec2 uvB = p * 0.37 + vec2(-uTime * 0.27, uTime * 0.42);
      float nA = vNoise(uvA);
      float nAx = vNoise(uvA + vec2(0.25, 0.0));
      float nAz = vNoise(uvA + vec2(0.0, 0.25));
      float nB = vNoise(uvB);
      float nBx = vNoise(uvB + vec2(0.2, 0.0));
      float nBz = vNoise(uvB + vec2(0.0, 0.2));
      grad += (vec2(nAx - nA, nAz - nA) * 0.55 + vec2(nBx - nB, nBz - nB) * 0.45) * fineFade;
    }

    float horizonCalm = mix(0.28, 1.0, smoothstep(3200.0, 180.0, distAtten));
    grad *= horizonCalm;

    return normalize(vec3(-grad.x, 1.0, -grad.y));
  }

  void main() {
    vec3 toCam = cameraPosition - vWorldPos;
    float camDist = length(toCam);
    vec3 V = toCam / max(camDist, 0.001);
    vec3 sunDir = normalize(uSunDir);

    vec3 N = computeOceanNormal(vWorldPos.xz, camDist);

    // Sample world-space coastal shore proximity (0 = cliff/sea stack, 1 = open deep ocean)
    vec2 shoreUv = (vWorldPos.xz - uShoreBounds.xy) * uShoreBounds.zw;
    float inBounds = step(0.0, shoreUv.x) * step(shoreUv.x, 1.0) * step(0.0, shoreUv.y) * step(shoreUv.y, 1.0);
    float shoreDist = mix(1.0, texture2D(uShoreMap, clamp(shoreUv, 0.005, 0.995)).r, inBounds);

    // Depth-based turquoise shallow cove to rich deep sapphire ocean transition
    float shallowFactor = 1.0 - smoothstep(0.04, 0.46, shoreDist);
    vec3 waterBody = mix(uDeepColor, uShallowColor, shallowFactor);

    // Subtle subsurface turquoise glow through backlit wave crests
    float sss = pow(max(0.0001, dot(V, -sunDir + N * 0.45)), 3.0) * max(0.0, vWaveHeight + 0.35);
    float sunVis = smoothstep(-0.08, 0.14, sunDir.y);
    waterBody += uShallowColor * 0.42 * sss * sunVis;

    // Schlick Fresnel sky reflection
    float NdotV = max(dot(N, V), 0.001);
    float fresnel = 0.025 + 0.975 * pow(max(1.0 - NdotV, 0.0001), 4.6);

    vec3 R = reflect(-V, N);
    float reflElev = max(R.y, 0.0001);
    vec3 skyRefl = mix(uSkyHorizon, uSkyZenith, pow(reflElev, 0.55));
    float reflSun = pow(max(dot(R, sunDir), 0.0001), 6.0);
    skyRefl += uSunHaloColor * reflSun * 0.45 * sunVis;

    vec3 color = mix(waterBody * (0.45 + 0.55 * sunVis), skyRefl, clamp(fresnel * 0.92, 0.05, 0.95));

    // Shimmering sun specular glitter path across ocean waves (dual-lobe)
    vec3 H = normalize(sunDir + V);
    float NdotH = max(dot(N, H), 0.0001);
    float glitterTight = pow(NdotH, 320.0) * 3.8;
    float glitterBroad = pow(NdotH, 36.0) * 0.48;
    float moonOrSunVis = smoothstep(-0.12, 0.04, sunDir.y);
    color += uSunColor * (glitterTight + glitterBroad) * uSunGlint * (0.35 + 0.65 * moonOrSunVis);

    // Animated whitewater surf foam bands along rocky coastlines & sea stacks
    if (shoreDist < 0.24) {
      float foamNoise = vNoise(vWorldPos.xz * 0.11 + vec2(uTime * 0.15, -uTime * 0.12));
      float foamLace = vNoise(vWorldPos.xz * 0.36 - vec2(uTime * 0.22, uTime * 0.18));
      float surfWave = sin(shoreDist * 58.0 - uTime * 2.5 + foamNoise * 5.2);
      float surfBands = smoothstep(0.32, 0.85, surfWave) * (1.0 - smoothstep(0.03, 0.22, shoreDist));
      float edgeCrash = (1.0 - smoothstep(0.0, 0.075, shoreDist)) * (0.55 + 0.45 * foamLace);
      float foam = clamp((surfBands * (0.5 + 0.5 * foamLace) + edgeCrash * 1.15), 0.0, 1.0);
      foam *= smoothstep(0.24, 0.04, shoreDist);

      vec3 foamLit = mix(uSkyHorizon * 0.55, vec3(0.95, 0.97, 1.0), 0.35 + 0.55 * sunVis) * (0.65 + 0.35 * uSunColor);
      color = mix(color, foamLit, foam * 0.88);
    }

    // Subtle open-ocean whitecap flecks on tallest wave crests
    float crestFoam = smoothstep(0.62, 0.95, vWaveHeight + vNoise(vWorldPos.xz * 0.08 + uTime * 0.1) * 0.35) * 0.16;
    color = mix(color, mix(uSkyHorizon, vec3(0.92, 0.96, 1.0), 0.5), crestFoam * smoothstep(900.0, 80.0, camDist));

    // Exact FogExp2 horizon match
    float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * camDist * camDist);
    color = mix(color, uFogColor, clamp(fogFactor, 0.0, 1.0));

    gl_FragColor = vec4(color, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createOceanMaterial(
  preset: AtmospherePreset,
  palette: RouteMetadata['palette']
): THREE.ShaderMaterial {
  const sunDir = sunDirFromPreset(preset);
  return new THREE.ShaderMaterial({
    vertexShader: OCEAN_VERTEX_SHADER,
    fragmentShader: OCEAN_FRAGMENT_SHADER,
    fog: false,
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: sunDir },
      uSunColor: { value: new THREE.Color(preset.sunColor) },
      uSunHaloColor: { value: new THREE.Color(preset.sunHaloColor) },
      uSkyZenith: { value: new THREE.Color(preset.skyZenithColor) },
      uSkyHorizon: { value: new THREE.Color(preset.skyHorizonColor) },
      uFogColor: { value: new THREE.Color(preset.fogColor) },
      uFogDensity: { value: 0.00062 * preset.fogDensityScale },
      uShallowColor: { value: new THREE.Color(palette.oceanShallow) },
      uDeepColor: { value: new THREE.Color(palette.oceanDeep) },
      uSunGlint: { value: preset.oceanSunGlint },
      uShoreMap: { value: getFallbackShoreTexture() },
      uShoreBounds: { value: new THREE.Vector4(-2500, -2500, 1 / 5000, 1 / 5000) },
    },
  });
}

// ============================================================================
// 3. HIGH-DETAIL PROCEDURAL ASPHALT SHADER
// ============================================================================

const ASPHALT_VERTEX_SHADER = /* glsl */ `
  attribute float aDampness;
  attribute vec3 aTangent;

  varying vec2 vUv;
  varying float vDampness;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  varying vec3 vWorldTangent;

  void main() {
    vUv = uv;
    vDampness = aDampness;

    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    vWorldTangent = normalize(mat3(modelMatrix) * aTangent);

    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const ASPHALT_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uAsphaltColor;
  uniform sampler2D uAsphaltNormal;
  uniform sampler2D uAsphaltRoughness;

  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform float uSunIntensity;
  uniform vec3 uAmbientSky;
  uniform vec3 uAmbientGround;
  uniform float uAmbientIntensity;
  uniform vec3 uSkyZenith;
  uniform vec3 uSkyHorizon;
  uniform vec3 uFogColor;
  uniform float uFogDensity;

  uniform float uEuroMarkings;
  uniform vec3 uHeadlightPos;
  uniform vec3 uHeadlightDir;
  uniform float uHeadlightIntensity;
  uniform vec3 uBrakeLightPos;
  uniform float uBrakeIntensity;

  varying vec2 vUv;
  varying float vDampness;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  varying vec3 vWorldTangent;

  float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.5);
    return fract(p.x * p.y);
  }

  float vNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  void main() {
    vec3 toCam = cameraPosition - vWorldPos;
    float camDist = length(toCam);
    vec3 V = toCam / max(camDist, 0.001);

    // Dual-scale procedural asphalt sampling to eliminate repetition at speed
    vec2 fineUv = vec2(vUv.x * 2.8, vUv.y * 0.24);
    vec2 macroUv = vec2(vUv.x * 0.65, vUv.y * 0.032);

    vec3 texFine = texture2D(uAsphaltColor, fineUv).rgb;
    vec3 texMacro = texture2D(uAsphaltColor, macroUv).rgb;
    vec3 albedo = mix(texFine, texFine * (0.72 + texMacro * 0.95), 0.55);

    float roughFine = texture2D(uAsphaltRoughness, fineUv).r;
    float roughMacro = texture2D(uAsphaltRoughness, macroUv).r;
    float roughness = clamp(mix(roughFine, roughMacro, 0.32), 0.22, 0.94);

    // Tangent-space normal map perturbation
    vec3 nMap = texture2D(uAsphaltNormal, fineUv).rgb * 2.0 - 1.0;
    nMap.xy *= 0.68;
    vec3 Nbase = normalize(vWorldNormal);
    vec3 T = normalize(vWorldTangent - Nbase * dot(vWorldTangent, Nbase));
    vec3 B = normalize(cross(T, Nbase));
    vec3 N = normalize(B * nMap.x + T * nMap.y + Nbase * max(nMap.z, 0.2));

    // Subtle worn dark dual tire-track polish in left & right lanes
    float laneL = exp(-pow((vUv.x - 0.265) / 0.085, 2.0));
    float laneR = exp(-pow((vUv.x - 0.735) / 0.085, 2.0));
    float rutL = exp(-pow((abs(vUv.x - 0.265) - 0.048) / 0.026, 2.0));
    float rutR = exp(-pow((abs(vUv.x - 0.735) - 0.048) / 0.026, 2.0));
    float tirePolish = clamp((laneL + laneR) * 0.42 + (rutL + rutR) * 0.48, 0.0, 1.0);
    albedo *= 1.0 - tirePolish * 0.14;
    roughness = mix(roughness, roughness * 0.68, tirePolish);

    // Subtle snaking procedural tar-sealed cracks
    float crackWiggle = vNoise(vec2(vUv.x * 3.5, vUv.y * 0.055)) * 0.28;
    float crackLine = abs(vNoise(vec2(vUv.x * 2.2 + crackWiggle, vUv.y * 0.042)) - 0.5);
    float tarCrack = 1.0 - smoothstep(0.004, 0.015, crackLine);
    albedo = mix(albedo, vec3(0.018, 0.019, 0.022), tarCrack * 0.65);
    roughness = mix(roughness, 0.24, tarCrack * 0.75);

    // Anti-aliased crisp road markings (US double-yellow vs European white dashed)
    float dx = max(fwidth(vUv.x), 0.0012);
    float paintWear = 0.76 + 0.24 * smoothstep(0.28, 0.78, vNoise(vec2(vUv.x * 18.0, vUv.y * 0.35)));

    // White edge fog lines
    float edgeDistL = abs(vUv.x - mix(0.052, 0.046, uEuroMarkings));
    float edgeDistR = abs(vUv.x - mix(0.948, 0.954, uEuroMarkings));
    float edgeLine = max(
      1.0 - smoothstep(0.007 - dx, 0.007 + dx, edgeDistL),
      1.0 - smoothstep(0.007 - dx, 0.007 + dx, edgeDistR)
    );

    // Centerline markings
    float centerOff = abs(vUv.x - 0.5);
    // US double yellow
    float usYellow = 1.0 - smoothstep(0.006 - dx, 0.006 + dx, abs(centerOff - 0.0145));
    // European crisp white dashed line (3.8m paint, 4.2m gap)
    float euroDash = smoothstep(0.02, 0.06, fract(vUv.y * 0.125)) * (1.0 - smoothstep(0.46, 0.50, fract(vUv.y * 0.125)));
    float euroWhite = (1.0 - smoothstep(0.0085 - dx, 0.0085 + dx, centerOff)) * euroDash;

    float yellowMask = usYellow * (1.0 - uEuroMarkings) * paintWear;
    float whiteMask = clamp(edgeLine + euroWhite * uEuroMarkings, 0.0, 1.0) * paintWear;

    vec3 yellowPaint = vec3(0.76, 0.50, 0.04);
    vec3 whitePaint = vec3(0.78, 0.79, 0.76);
    albedo = mix(albedo, yellowPaint, yellowMask * 0.92);
    albedo = mix(albedo, whitePaint, whiteMask * 0.92);
    float paintAny = max(yellowMask, whiteMask);
    roughness = mix(roughness, 0.42, paintAny * 0.7);

    // Subtle dusty gravel edge bleed at outer 3% of road
    float edgeDust = smoothstep(0.042, 0.0, min(vUv.x, 1.0 - vUv.x));
    albedo = mix(albedo, vec3(0.24, 0.22, 0.19), edgeDust * 0.5);
    roughness = mix(roughness, 0.92, edgeDust * 0.6);

    // Coastal mist / redwood damp sheen patches
    float dampPatch = smoothstep(0.22, 0.78, vNoise(vec2(vUv.x * 2.1, vUv.y * 0.022)) * 0.65 + vNoise(vec2(vUv.x * 6.0, vUv.y * 0.08)) * 0.35);
    float wetness = clamp(vDampness * (0.45 + 0.85 * dampPatch), 0.0, 1.0);
    albedo *= 1.0 - wetness * 0.42;
    roughness = mix(roughness, 0.14, wetness * 0.85);
    N = normalize(mix(N, Nbase, wetness * 0.62));

    // Real-time directional sun lighting + hemisphere ambient
    vec3 sunDir = normalize(uSunDir);
    float NdotL = max(dot(N, sunDir), 0.0);
    vec3 Hsun = normalize(sunDir + V);
    float NdotH = max(dot(N, Hsun), 0.0001);

    float specPow = mix(180.0, 14.0, roughness * roughness);
    float specNorm = (specPow + 8.0) / 25.1327;
    float sunSpec = pow(NdotH, specPow) * specNorm * mix(0.04, 0.34, wetness) * NdotL;

    vec3 hemi = mix(uAmbientGround, uAmbientSky, N.y * 0.5 + 0.5) * uAmbientIntensity;
    vec3 lit = albedo * (hemi * 0.65 + uSunColor * uSunIntensity * NdotL * 0.62) + uSunColor * uSunIntensity * sunSpec * 0.52;

    // Fresnel sky reflection on damp / polished asphalt
    float NdotV = max(dot(N, V), 0.001);
    float fresnel = 0.03 + 0.97 * pow(max(1.0 - NdotV, 0.0001), 4.4);
    vec3 R = reflect(-V, N);
    vec3 skyRefl = mix(uSkyHorizon, uSkyZenith, pow(max(R.y, 0.0001), 0.6));
    float sheenStrength = mix(0.06, 0.56, wetness) * (1.0 - roughness * 0.45);
    lit += skyRefl * fresnel * sheenStrength;

    // Dynamic Car Headlight Illumination Cones (dual-beam sculptural throw)
    if (uHeadlightIntensity > 0.01) {
      vec3 hlFwd = normalize(uHeadlightDir);
      vec3 hlRight = normalize(cross(hlFwd, vec3(0.0, 1.0, 0.0)));
      vec3 posL = uHeadlightPos - hlRight * 0.72;
      vec3 posR = uHeadlightPos + hlRight * 0.72;

      vec3 toFragL = vWorldPos - posL;
      vec3 toFragR = vWorldPos - posR;
      float distL = length(toFragL);
      float distR = length(toFragR);

      if (min(distL, distR) < 135.0) {
        vec3 dirL = toFragL / max(distL, 0.001);
        vec3 dirR = toFragR / max(distR, 0.001);
        float cosL = dot(dirL, hlFwd);
        float cosR = dot(dirR, hlFwd);

        float coneL = smoothstep(0.76, 0.965, cosL) + smoothstep(0.93, 0.992, cosL) * 0.85;
        float coneR = smoothstep(0.76, 0.965, cosR) + smoothstep(0.93, 0.992, cosR) * 0.85;
        float attenL = 1.0 / (1.0 + 0.0014 * distL * distL + 0.025 * distL);
        float attenR = 1.0 / (1.0 + 0.0014 * distR * distR + 0.025 * distR);
        float beam = (coneL * attenL + coneR * attenR) * uHeadlightIntensity;

        // Grazing specular glint from headlights on damp asphalt & reflective paint
        vec3 Lhl = normalize(-toFragL - toFragR);
        vec3 Hhl = normalize(Lhl + V);
        float hlSpec = pow(max(dot(N, Hhl), 0.0001), mix(95.0, 18.0, roughness)) * (0.28 + wetness * 0.85 + paintAny * 0.45);
        vec3 hlColor = vec3(1.0, 0.95, 0.84);
        lit += (albedo * 1.45 + hlSpec * 0.55) * hlColor * beam * 2.15;
      }
    }

    // Glowing Red Brake-Light Reflection on wet & dry asphalt behind car
    if (uBrakeIntensity > 0.01) {
      vec3 toBrake = vWorldPos - uBrakeLightPos;
      float bDist = length(toBrake);
      if (bDist < 22.0) {
        float bAtten = exp(-bDist * 0.24) / (1.0 + 0.08 * bDist * bDist);
        vec3 Lbr = -toBrake / max(bDist, 0.001);
        vec3 Hbr = normalize(Lbr + V);
        float brSpec = pow(max(dot(N, Hbr), 0.0001), mix(64.0, 12.0, roughness)) * (0.35 + wetness * 1.35);
        vec3 redGlow = vec3(1.0, 0.07, 0.04);
        lit += (albedo * 0.85 + vec3(brSpec * 0.85)) * redGlow * bAtten * uBrakeIntensity * (1.25 + wetness * 1.4);
      }
    }

    // Exact FogExp2 horizon-matched fog
    float fogFactor = 1.0 - exp(-uFogDensity * uFogDensity * camDist * camDist);
    lit = mix(lit, uFogColor, clamp(fogFactor, 0.0, 1.0));

    gl_FragColor = vec4(lit, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createAsphaltMaterial(
  textures: ProceduralTextureSet,
  preset: AtmospherePreset
): THREE.ShaderMaterial {
  const sunDir = sunDirFromPreset(preset);
  return new THREE.ShaderMaterial({
    vertexShader: ASPHALT_VERTEX_SHADER,
    fragmentShader: ASPHALT_FRAGMENT_SHADER,
    fog: false,
    uniforms: {
      uAsphaltColor: { value: textures.asphaltColor },
      uAsphaltNormal: { value: textures.asphaltNormal },
      uAsphaltRoughness: { value: textures.asphaltRoughness },
      uSunDir: { value: sunDir },
      uSunColor: { value: new THREE.Color(preset.sunColor) },
      uSunIntensity: { value: preset.sunIntensity },
      uAmbientSky: { value: new THREE.Color(preset.ambientSkyColor) },
      uAmbientGround: { value: new THREE.Color(preset.ambientGroundColor) },
      uAmbientIntensity: { value: preset.ambientIntensity },
      uSkyZenith: { value: new THREE.Color(preset.skyZenithColor) },
      uSkyHorizon: { value: new THREE.Color(preset.skyHorizonColor) },
      uFogColor: { value: new THREE.Color(preset.fogColor) },
      uFogDensity: { value: 0.00062 * preset.fogDensityScale },
      uEuroMarkings: { value: 0.0 },
      uHeadlightPos: { value: new THREE.Vector3(0, 1, 0) },
      uHeadlightDir: { value: new THREE.Vector3(0, 0, -1) },
      uHeadlightIntensity: { value: preset.headlightsOn ? 1.0 : 0.0 },
      uBrakeLightPos: { value: new THREE.Vector3(0, 1, 0) },
      uBrakeIntensity: { value: 0.0 },
    },
  });
}

// ============================================================================
// 4. VOLUMETRIC-STYLE REDWOOD SUNBEAM GOD-RAY SHADER
// ============================================================================

const GODRAY_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;

  void main() {
    vUv = uv;
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldPos = worldPos.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const GODRAY_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform vec3 uColor;
  uniform float uIntensity;

  varying vec2 vUv;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;

  void main() {
    vec3 V = normalize(cameraPosition - vWorldPos);
    float camDist = length(cameraPosition - vWorldPos);

    // Smooth vertical fade (soft canopy entry at top, gentle mist fade at ground)
    float vertFade = smoothstep(0.0, 0.28, vUv.y) * smoothstep(1.0, 0.58, vUv.y);
    // Soft lateral beam envelope
    float horizFade = pow(max(sin(vUv.x * 3.14159265), 0.0001), 1.6);

    // Dappled internal shaft streaks drifting subtly through forest mist
    float streaks = 0.58 + 0.42 * sin(vUv.x * 18.8 + vUv.y * 2.5 + uTime * 0.28)
                  * (0.65 + 0.35 * sin(vUv.x * 31.4 - uTime * 0.19));

    // Edge-on Fresnel fade so crossed cards dissolve invisibly at grazing angles
    float facing = pow(max(abs(dot(normalize(vWorldNormal), V)), 0.0001), 0.85);

    // Fade gently when very close to camera or very far away
    float distFade = smoothstep(6.0, 26.0, camDist) * smoothstep(420.0, 120.0, camDist);

    float alpha = vertFade * horizFade * streaks * facing * distFade * uIntensity;
    if (alpha < 0.002) discard;

    gl_FragColor = vec4(uColor * alpha, alpha);
  }
`;

export function createGodRayMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: GODRAY_VERTEX_SHADER,
    fragmentShader: GODRAY_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    fog: false,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color('#ffe0a8') },
      uIntensity: { value: 0.19 },
    },
  });
}
