import * as THREE from 'three';
import type { CarSpec, VehicleTelemetry } from '../types';

const WHEEL_RADIUS = 0.345;

interface WheelVisualRig {
  steerPivot: THREE.Group;
  spinGroup: THREE.Group;
  rotorMat: THREE.MeshStandardMaterial;
  baseY: number;
  isFront: boolean;
}

/**
 * Generates a soft grounded ambient-occlusion contact shadow texture.
 */
function createContactShadowTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, 256, 512);
    // Soft outer penumbra
    const gradOuter = ctx.createRadialGradient(128, 256, 30, 128, 256, 220);
    gradOuter.addColorStop(0, 'rgba(0, 0, 0, 0.72)');
    gradOuter.addColorStop(0.55, 'rgba(0, 0, 0, 0.42)');
    gradOuter.addColorStop(0.85, 'rgba(0, 0, 0, 0.10)');
    gradOuter.addColorStop(1, 'rgba(0, 0, 0, 0.0)');
    ctx.save();
    ctx.scale(0.56, 1.0);
    ctx.translate(100, 0);
    ctx.fillStyle = gradOuter;
    ctx.fillRect(-100, 0, 456, 512);
    ctx.restore();

    // Tight dark core directly under chassis
    ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
    ctx.filter = 'blur(14px)';
    ctx.beginPath();
    ctx.roundRect(54, 62, 148, 388, 52);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates a soft axial-gradient texture for volumetric headlight beams.
 */
function createBeamTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const grad = ctx.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0.0, 'rgba(255, 250, 232, 0.42)');
    grad.addColorStop(0.18, 'rgba(255, 248, 225, 0.24)');
    grad.addColorStop(0.55, 'rgba(235, 242, 255, 0.08)');
    grad.addColorStop(1.0, 'rgba(220, 235, 255, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 256);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Extrudes a 2D automotive side profile (shape X = car Z front/rear, shape Y = car Y up)
 * along car width (X), then applies parametric plan-view & crown sculpting so bodywork
 * has true Coke-bottle haunches, tapered noses, tumblehome, and fluid specular highlights.
 */
function createSculptedBodyGeometry(
  shape: THREE.Shape,
  width: number,
  bevelSize: number,
  bevelThickness: number,
  sculptFn: (x: number, y: number, z: number) => [number, number, number]
): THREE.BufferGeometry {
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: width,
    bevelEnabled: true,
    bevelSegments: 5,
    steps: 6,
    bevelSize,
    bevelThickness,
    curveSegments: 22,
  });

  // Center extrusion around Z=0, then rotate -90 deg around Y so:
  // shape X -> +Z (car forward), shape Y -> +Y (car up), extrude Z -> -X (car left/right)
  geo.translate(0, 0, -width * 0.5);
  geo.rotateY(-Math.PI / 2);

  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const [nx, ny, nz] = sculptFn(x, y, z);
    pos.setXYZ(i, nx, ny, nz);
  }
  pos.needsUpdate = true;
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a rounded-profile realistic tire geometry via LatheGeometry,
 * oriented so its rotational axle lies along local X (rolling around X).
 */
function createTireGeometry(radius: number, width: number): THREE.BufferGeometry {
  const hw = width * 0.5;
  const rimR = radius * 0.66;
  const shoulderR = radius * 0.965;
  const pts: THREE.Vector2[] = [
    new THREE.Vector2(rimR, -hw * 0.86),
    new THREE.Vector2(radius * 0.82, -hw * 0.98),
    new THREE.Vector2(shoulderR, -hw * 0.92),
    new THREE.Vector2(radius, -hw * 0.68),
    new THREE.Vector2(radius * 1.005, 0),
    new THREE.Vector2(radius, hw * 0.68),
    new THREE.Vector2(shoulderR, hw * 0.92),
    new THREE.Vector2(radius * 0.82, hw * 0.98),
    new THREE.Vector2(rimR, hw * 0.86),
  ];
  const geo = new THREE.LatheGeometry(pts, 28);
  // Lathe revolves around Y; rotate Z by PI/2 so axle lies along local X
  geo.rotateZ(Math.PI / 2);
  geo.computeVertexNormals();
  return geo;
}

export class VehicleMesh {
  public readonly root: THREE.Group;

  private spec: CarSpec;
  private bodyRoot: THREE.Group;
  private wheelRigs: WheelVisualRig[] = [];

  // Tracked resources for clean disposal on setCar / dispose
  private geometries: THREE.BufferGeometry[] = [];
  private materials: THREE.Material[] = [];
  private textures: THREE.Texture[] = [];
  private envMappedMaterials: (THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial)[] = [];
  private lastEnvMap: THREE.Texture | null | undefined = undefined;

  // Dynamic visual elements updated every frame
  private headlightLensMat: THREE.MeshStandardMaterial | null = null;
  private fogLensMat: THREE.MeshStandardMaterial | null = null;
  private beamMeshes: THREE.Mesh[] = [];
  private beamMat: THREE.MeshBasicMaterial | null = null;
  private taillightMat: THREE.MeshStandardMaterial | null = null;
  private thirdBrakeMat: THREE.MeshStandardMaterial | null = null;
  private steeringWheelMesh: THREE.Object3D | null = null;

  // Anchors for world-space light/target queries
  private leftHeadlightAnchor = new THREE.Object3D();
  private rightHeadlightAnchor = new THREE.Object3D();
  private taillightAnchor = new THREE.Object3D();

  // Reusable vectors for target queries
  private readonly tmpLeftHL = new THREE.Vector3();
  private readonly tmpRightHL = new THREE.Vector3();
  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpTail = new THREE.Vector3();

  constructor(spec: CarSpec) {
    this.spec = spec;
    this.root = new THREE.Group();
    this.root.name = 'hero-vehicle-root';
    this.bodyRoot = new THREE.Group();
    this.bodyRoot.name = 'hero-vehicle-body';
    this.root.add(this.bodyRoot);

    this.buildVehicle(spec);
  }

  private trackGeo<T extends THREE.BufferGeometry>(g: T): T {
    this.geometries.push(g);
    return g;
  }

  private trackMat<T extends THREE.Material>(m: T, usesEnvMap = false): T {
    this.materials.push(m);
    if (
      usesEnvMap &&
      (m instanceof THREE.MeshPhysicalMaterial || m instanceof THREE.MeshStandardMaterial)
    ) {
      this.envMappedMaterials.push(m);
    }
    return m;
  }

  private trackTex<T extends THREE.Texture>(t: T): T {
    this.textures.push(t);
    return t;
  }

  public setCar(spec: CarSpec): void {
    this.spec = spec;
    this.clearCurrentVehicle();
    this.buildVehicle(spec);
    if (this.lastEnvMap !== undefined) {
      this.applyEnvMap(this.lastEnvMap);
    }
  }

  private clearCurrentVehicle(): void {
    this.root.remove(this.bodyRoot);
    this.bodyRoot = new THREE.Group();
    this.bodyRoot.name = 'hero-vehicle-body';
    this.root.add(this.bodyRoot);

    this.wheelRigs = [];
    this.beamMeshes = [];
    this.envMappedMaterials = [];
    this.headlightLensMat = null;
    this.fogLensMat = null;
    this.beamMat = null;
    this.taillightMat = null;
    this.thirdBrakeMat = null;
    this.steeringWheelMesh = null;

    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    for (const t of this.textures) t.dispose();
    this.geometries = [];
    this.materials = [];
    this.textures = [];
  }

  private applyEnvMap(envMap: THREE.Texture | null): void {
    for (const m of this.envMappedMaterials) {
      m.envMap = envMap;
      m.needsUpdate = true;
    }
  }

  private buildVehicle(spec: CarSpec): void {
    const isApex = spec.id === 'apex-gt';
    const isSpider = spec.id === 'pacifica-spider';
    const isStrada = spec.id === 'strada-rs';

    const halfWB = spec.wheelbaseM * 0.5;
    const zFront = halfWB;
    const zRear = -halfWB;
    const halfTrack = spec.trackWidthM * 0.5 + 0.055;

    // --- Core PBR Automotive Materials ---
    const paintMat = this.trackMat(
      new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(spec.paintHex),
        metalness: 0.72,
        roughness: 0.2,
        clearcoat: 1.0,
        clearcoatRoughness: 0.08,
        envMapIntensity: 1.35,
      }),
      true
    );

    const carbonMat = this.trackMat(
      new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(spec.accentHex),
        metalness: 0.35,
        roughness: 0.36,
        clearcoat: 0.55,
        clearcoatRoughness: 0.18,
        envMapIntensity: 1.0,
      }),
      true
    );

    const glassMat = this.trackMat(
      new THREE.MeshPhysicalMaterial({
        color: new THREE.Color('#090e16'),
        metalness: 0.15,
        roughness: 0.06,
        clearcoat: 1.0,
        clearcoatRoughness: 0.04,
        transparent: true,
        opacity: isSpider ? 0.52 : 0.84,
        envMapIntensity: 1.75,
      }),
      true
    );

    const aluminumMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#dce3ec'),
        metalness: 0.92,
        roughness: 0.18,
        envMapIntensity: 1.4,
      }),
      true
    );

    const exhaustMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#9aa3ae'),
        metalness: 0.95,
        roughness: 0.22,
        envMapIntensity: 1.3,
      }),
      true
    );

    const darkMatteMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#0b0d10'),
        metalness: 0.1,
        roughness: 0.92,
      })
    );

    const interiorMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(spec.interiorHex),
        metalness: 0.05,
        roughness: 0.72,
      })
    );

    const caliperMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(spec.caliperHex),
        metalness: 0.45,
        roughness: 0.26,
      }),
      true
    );

    this.headlightLensMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#eef5ff'),
        emissive: new THREE.Color('#fff9eb'),
        emissiveIntensity: 0.9,
        roughness: 0.1,
        metalness: 0.2,
      })
    );

    this.fogLensMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#fff2cc'),
        emissive: new THREE.Color('#ffd580'),
        emissiveIntensity: 0.5,
        roughness: 0.12,
        metalness: 0.15,
      })
    );

    this.taillightMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#7f0a0a'),
        emissive: new THREE.Color('#ff1818'),
        emissiveIntensity: 1.4,
        roughness: 0.14,
        metalness: 0.15,
      })
    );

    this.thirdBrakeMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#660808'),
        emissive: new THREE.Color('#ff1414'),
        emissiveIntensity: 0.4,
        roughness: 0.2,
      })
    );

    // --- 1. Grounded Contact Ambient Occlusion Shadow Plane ---
    const shadowTex = this.trackTex(createContactShadowTexture());
    const shadowMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        opacity: 0.86,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      })
    );
    const shadowPlane = new THREE.Mesh(this.trackGeo(new THREE.PlaneGeometry(2.55, 5.15)), shadowMat);
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = 0.024;
    shadowPlane.renderOrder = 1;
    this.bodyRoot.add(shadowPlane);

    // --- 2. Sculpted Main Fuselage (Distinct Silhouette per Car) ---
    const bodyShape = new THREE.Shape();
    if (isApex) {
      // Low-nose Porsche GT silhouette with rising muscular rear haunches
      bodyShape.moveTo(-2.14, 0.25);
      bodyShape.lineTo(2.14, 0.18);
      bodyShape.quadraticCurveTo(2.26, 0.24, 2.24, 0.42);
      bodyShape.bezierCurveTo(2.18, 0.62, 1.85, 0.72, 1.42, 0.76);
      bodyShape.bezierCurveTo(1.05, 0.79, 0.78, 0.80, 0.60, 0.82);
      bodyShape.lineTo(-0.98, 0.86);
      bodyShape.bezierCurveTo(-1.42, 0.90, -1.84, 0.88, -2.08, 0.82);
      bodyShape.quadraticCurveTo(-2.20, 0.72, -2.18, 0.48);
      bodyShape.closePath();
    } else if (isSpider) {
      // Long-hood coastal V8 roadster with swooping beltline & ducktail rear
      bodyShape.moveTo(-2.10, 0.24);
      bodyShape.lineTo(2.18, 0.19);
      bodyShape.quadraticCurveTo(2.28, 0.28, 2.25, 0.46);
      bodyShape.bezierCurveTo(2.15, 0.66, 1.72, 0.75, 1.18, 0.79);
      bodyShape.bezierCurveTo(0.84, 0.81, 0.62, 0.81, 0.44, 0.78);
      // Slight dip along roadster door beltline, rising gracefully over rear fenders
      bodyShape.bezierCurveTo(0.05, 0.73, -0.42, 0.75, -0.82, 0.84);
      bodyShape.bezierCurveTo(-1.32, 0.91, -1.82, 0.89, -2.12, 0.86);
      bodyShape.quadraticCurveTo(-2.20, 0.70, -2.16, 0.44);
      bodyShape.closePath();
    } else {
      // Muscular rally coupe (Strada RS) with taut wedge hood & aggressive rear deck
      bodyShape.moveTo(-2.10, 0.26);
      bodyShape.lineTo(2.12, 0.20);
      bodyShape.quadraticCurveTo(2.22, 0.28, 2.20, 0.50);
      bodyShape.bezierCurveTo(2.12, 0.70, 1.76, 0.78, 1.28, 0.82);
      bodyShape.lineTo(0.68, 0.86);
      bodyShape.lineTo(-1.12, 0.90);
      bodyShape.bezierCurveTo(-1.58, 0.92, -1.92, 0.90, -2.10, 0.84);
      bodyShape.quadraticCurveTo(-2.16, 0.66, -2.14, 0.44);
      bodyShape.closePath();
    }

    const baseWidth = isStrada ? 1.66 : 1.62;
    const bodyGeo = this.trackGeo(
      createSculptedBodyGeometry(bodyShape, baseWidth, 0.13, 0.15, (x, y, z) => {
        // Nose & tail plan-view aerodynamic taper
        const noseTaper = z > 1.35 ? 1 - 0.17 * Math.pow((z - 1.35) / 0.95, 1.85) : 1;
        const tailTaper = z < -1.45 ? 1 - 0.11 * Math.pow((-1.45 - z) / 0.8, 1.8) : 1;

        // Coke-bottle sculpted waist + flared haunches over front & rear axles
        const frontFlare = Math.exp(-Math.pow((z - zFront) / 0.56, 2)) * (isStrada ? 0.08 : 0.045);
        const rearFlare = Math.exp(-Math.pow((z - zRear) / 0.62, 2)) * (isApex ? 0.085 : isStrada ? 0.09 : 0.065);
        const waistPinch = -0.032 * Math.exp(-Math.pow((z + 0.05) / 0.65, 2));

        // Rocker panel inward tuck near the bottom & gentle upper shoulder roll-in
        const lowerTuck = y < 0.36 ? 1 - 0.08 * ((0.36 - y) / 0.22) : 1;
        const upperTumble = y > 0.72 ? 1 - 0.055 * ((y - 0.72) / 0.25) : 1;

        const scaleX = noseTaper * tailTaper * lowerTuck * upperTumble * (1 + frontFlare + rearFlare + waistPinch);
        const nx = x * scaleX;

        // Subtle crown camber across hood & rear deck (higher in center, curves down at edges)
        const edgeRatio = Math.min(1, Math.abs(x) / 0.95);
        const crownDrop = y > 0.65 ? -0.032 * edgeRatio * edgeRatio : 0;
        return [nx, y + crownDrop, z];
      })
    );

    const mainBodyMesh = new THREE.Mesh(bodyGeo, paintMat);
    mainBodyMesh.castShadow = true;
    mainBodyMesh.receiveShadow = true;
    this.bodyRoot.add(mainBodyMesh);

    // Dark recessed chassis undertray (prevents light leaking beneath body)
    const undertray = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.52, 0.14, 3.85)),
      darkMatteMat
    );
    undertray.position.set(0, 0.24, 0.0);
    this.bodyRoot.add(undertray);

    // --- 3. Sculpted Greenhouse / Open Roadster Cockpit ---
    if (isApex) {
      this.buildApexGreenhouse(paintMat, glassMat, carbonMat, aluminumMat);
    } else if (isSpider) {
      this.buildSpiderCockpit(paintMat, glassMat, interiorMat, aluminumMat, carbonMat, darkMatteMat);
    } else {
      this.buildStradaGreenhouse(paintMat, glassMat, carbonMat, aluminumMat);
    }

    // --- 4. Wheel Arches, Flared Fender Lips & Inner Liners ---
    const archPositions: [number, number, boolean][] = [
      [halfTrack - 0.06, zFront, true],
      [-(halfTrack - 0.06), zFront, true],
      [halfTrack - 0.06, zRear, false],
      [-(halfTrack - 0.06), zRear, false],
    ];

    const archOuterR = WHEEL_RADIUS + 0.065;
    const wellGeo = this.trackGeo(
      new THREE.CylinderGeometry(archOuterR, archOuterR, 0.36, 20, 1, false, 0, Math.PI * 2)
    );
    wellGeo.rotateZ(Math.PI / 2);

    const flareGeo = this.trackGeo(
      new THREE.TorusGeometry(archOuterR + 0.025, isStrada ? 0.065 : 0.042, 10, 22, Math.PI * 1.06)
    );
    flareGeo.rotateY(Math.PI / 2);

    for (const [ax, az, isFront] of archPositions) {
      const sideSign = Math.sign(ax);
      // Dark wheel well cavity behind tire
      const well = new THREE.Mesh(wellGeo, darkMatteMat);
      well.position.set(sideSign * (halfTrack - 0.14), WHEEL_RADIUS + 0.04, az);
      this.bodyRoot.add(well);

      // Sculpted fender lip flare
      const flare = new THREE.Mesh(flareGeo, isStrada ? paintMat : paintMat);
      flare.position.set(sideSign * (halfTrack + (isStrada ? 0.075 : 0.055)), WHEEL_RADIUS + 0.02, az);
      flare.rotation.x = -0.03;
      flare.scale.set(isStrada ? 1.55 : 1.0, 1.0, isFront ? 1.02 : 1.06);
      flare.castShadow = true;
      this.bodyRoot.add(flare);

      // Strada RS muscular box-fender blister extensions
      if (isStrada) {
        const blister = new THREE.Mesh(
          this.trackGeo(new THREE.BoxGeometry(0.11, 0.36, 0.94)),
          paintMat
        );
        blister.position.set(sideSign * (halfTrack + 0.045), 0.56, az);
        blister.castShadow = true;
        this.bodyRoot.add(blister);
      }
    }

    // --- 5. Front Aero Splitter, Grille, Headlights & Volumetric Beams ---
    this.buildFrontEnd(spec, carbonMat, darkMatteMat, aluminumMat);

    // --- 6. Rear Diffuser, Exhausts, Taillight Bar & Aero Wing ---
    this.buildRearEnd(spec, paintMat, carbonMat, exhaustMat, aluminumMat, darkMatteMat);

    // --- 7. Sculpted Side Mirrors & Side Air Intakes ---
    this.buildSideDetails(spec, paintMat, carbonMat, darkMatteMat);

    // --- 8. Four Independent Wheel Assemblies (Tire + 10-Spoke Rim + Glowing Rotor + Caliper) ---
    this.buildWheelAssemblies(spec, halfTrack, zFront, zRear, caliperMat, aluminumMat);

    // Add world-space query anchors
    this.bodyRoot.add(this.leftHeadlightAnchor);
    this.bodyRoot.add(this.rightHeadlightAnchor);
    this.bodyRoot.add(this.taillightAnchor);
  }

  private buildApexGreenhouse(
    paintMat: THREE.Material,
    glassMat: THREE.Material,
    carbonMat: THREE.Material,
    aluminumMat: THREE.Material
  ): void {
    // Sleek Porsche fastback greenhouse teardrop
    const cabinShape = new THREE.Shape();
    cabinShape.moveTo(-1.82, 0.80);
    cabinShape.lineTo(0.84, 0.78);
    // Raked windshield
    cabinShape.bezierCurveTo(0.56, 1.02, 0.24, 1.22, -0.14, 1.24);
    // Flowing fastback roofline sloping seamlessly into rear haunches
    cabinShape.bezierCurveTo(-0.56, 1.25, -1.16, 1.08, -1.82, 0.84);
    cabinShape.closePath();

    const cabinGeo = this.trackGeo(
      createSculptedBodyGeometry(cabinShape, 1.18, 0.08, 0.12, (x, y, z) => {
        const heightNorm = Math.max(0, (y - 0.78) / 0.48);
        const tumblehome = 1 - 0.24 * Math.pow(heightNorm, 1.15);
        const frontPinch = z > 0.25 ? 1 - 0.14 * ((z - 0.25) / 0.65) : 1;
        const rearPinch = z < -0.6 ? 1 - 0.22 * ((-0.6 - z) / 1.25) : 1;
        const dome = (1 - Math.min(1, (x * x) / 0.55)) * 0.03 * heightNorm;
        return [x * tumblehome * frontPinch * rearPinch, y + dome, z];
      })
    );
    const cabinMesh = new THREE.Mesh(cabinGeo, glassMat);
    cabinMesh.castShadow = true;
    this.bodyRoot.add(cabinMesh);

    // Painted roof canopy cap & C-pillar spine over the glass greenhouse
    const roofShape = new THREE.Shape();
    roofShape.moveTo(-1.42, 0.96);
    roofShape.bezierCurveTo(-0.92, 1.15, -0.46, 1.26, -0.12, 1.255);
    roofShape.bezierCurveTo(0.08, 1.25, 0.20, 1.21, 0.28, 1.17);
    roofShape.lineTo(0.24, 1.13);
    roofShape.bezierCurveTo(-0.18, 1.20, -0.78, 1.14, -1.38, 0.92);
    roofShape.closePath();

    const roofGeo = this.trackGeo(
      createSculptedBodyGeometry(roofShape, 0.88, 0.04, 0.06, (x, y, z) => {
        const rearTaper = z < -0.5 ? 1 - 0.16 * ((-0.5 - z) / 1.0) : 1;
        const dome = (1 - Math.min(1, (x * x) / 0.35)) * 0.025;
        return [x * rearTaper, y + dome, z];
      })
    );
    const roofMesh = new THREE.Mesh(roofGeo, paintMat);
    roofMesh.castShadow = true;
    this.bodyRoot.add(roofMesh);

    // Rear engine deck dark louvers
    for (let i = 0; i < 5; i++) {
      const slat = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.84 - i * 0.04, 0.018, 0.055)),
        carbonMat
      );
      slat.position.set(0, 0.93 - i * 0.02, -1.35 - i * 0.11);
      slat.rotation.x = 0.24;
      this.bodyRoot.add(slat);
    }

    // Swan-neck GT Rear Wing (airfoil mounted from above by twin aluminum uprights)
    const wingBlade = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.72, 0.036, 0.27)),
      carbonMat
    );
    wingBlade.position.set(0, 1.11, -1.96);
    wingBlade.rotation.x = -0.10;
    wingBlade.castShadow = true;
    this.bodyRoot.add(wingBlade);

    // Wing endplates
    const endplateGeo = this.trackGeo(new THREE.BoxGeometry(0.024, 0.16, 0.34));
    for (const s of [-1, 1]) {
      const ep = new THREE.Mesh(endplateGeo, carbonMat);
      ep.position.set(s * 0.86, 1.09, -1.97);
      ep.rotation.x = -0.08;
      this.bodyRoot.add(ep);

      // Swan-neck curved upright
      const pylon = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.026, 0.27, 0.10)),
        aluminumMat
      );
      pylon.position.set(s * 0.34, 0.98, -1.88);
      pylon.rotation.x = -0.26;
      this.bodyRoot.add(pylon);

      const swanHook = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.028, 0.03, 0.14)),
        aluminumMat
      );
      swanHook.position.set(s * 0.34, 1.13, -1.94);
      this.bodyRoot.add(swanHook);
    }
  }

  private buildSpiderCockpit(
    paintMat: THREE.Material,
    glassMat: THREE.Material,
    interiorMat: THREE.Material,
    aluminumMat: THREE.Material,
    carbonMat: THREE.Material,
    darkMatteMat: THREE.Material
  ): void {
    // Recessed open-top cockpit surround & leather tub
    const tubFloor = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.36, 0.14, 1.32)),
      darkMatteMat
    );
    tubFloor.position.set(0, 0.42, -0.08);
    this.bodyRoot.add(tubFloor);

    // Tan leather cockpit side bolsters & rear bulkhead
    const bulkhead = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.38, 0.36, 0.18)),
      interiorMat
    );
    bulkhead.position.set(0, 0.68, -0.72);
    this.bodyRoot.add(bulkhead);

    // Center console tunnel with aluminum shifter
    const consoleTunnel = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.24, 0.26, 1.18)),
      interiorMat
    );
    consoleTunnel.position.set(0, 0.56, -0.02);
    this.bodyRoot.add(consoleTunnel);

    const shiftKnob = new THREE.Mesh(
      this.trackGeo(new THREE.SphereGeometry(0.032, 12, 10)),
      aluminumMat
    );
    shiftKnob.position.set(0, 0.76, 0.12);
    this.bodyRoot.add(shiftKnob);

    // Sculpted dashboard cowl
    const dash = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.38, 0.24, 0.40)),
      interiorMat
    );
    dash.position.set(0, 0.72, 0.46);
    this.bodyRoot.add(dash);

    const dashTop = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.36, 0.06, 0.42)),
      carbonMat
    );
    dashTop.position.set(0, 0.84, 0.48);
    this.bodyRoot.add(dashTop);

    // Steering wheel (left-hand drive: driver sits at +X = left!)
    const swGroup = new THREE.Group();
    swGroup.position.set(0.35, 0.79, 0.26);
    swGroup.rotation.x = 0.32;
    const swRim = new THREE.Mesh(
      this.trackGeo(new THREE.TorusGeometry(0.145, 0.018, 10, 22)),
      darkMatteMat
    );
    const swHub = new THREE.Mesh(
      this.trackGeo(new THREE.CylinderGeometry(0.045, 0.045, 0.03, 12)),
      aluminumMat
    );
    swHub.rotation.x = Math.PI / 2;
    swGroup.add(swRim, swHub);
    for (const ang of [0, Math.PI, -Math.PI / 2]) {
      const spoke = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.12, 0.022, 0.014)),
        aluminumMat
      );
      spoke.position.set(Math.cos(ang) * 0.065, Math.sin(ang) * 0.065, 0);
      spoke.rotation.z = ang;
      swGroup.add(spoke);
    }
    this.bodyRoot.add(swGroup);
    this.steeringWheelMesh = swGroup;

    // Dual sculpted tan leather bucket seats (left +X and right -X)
    for (const sx of [0.35, -0.35]) {
      const seatBase = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.46, 0.12, 0.48)),
        interiorMat
      );
      seatBase.position.set(sx, 0.54, -0.18);
      this.bodyRoot.add(seatBase);

      const seatBack = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.44, 0.52, 0.11)),
        interiorMat
      );
      seatBack.position.set(sx, 0.79, -0.44);
      seatBack.rotation.x = -0.24;
      seatBack.castShadow = true;
      this.bodyRoot.add(seatBack);

      const headrest = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.24, 0.17, 0.09)),
        interiorMat
      );
      headrest.position.set(sx, 1.07, -0.52);
      headrest.rotation.x = -0.16;
      this.bodyRoot.add(headrest);

      // Sculpted aerodynamic speedster fairing buttress behind each seat
      const buttress = new THREE.Mesh(
        this.trackGeo(new THREE.CylinderGeometry(0.12, 0.21, 0.88, 14)),
        paintMat
      );
      buttress.rotation.x = Math.PI / 2 + 0.14;
      buttress.scale.set(1.05, 1.0, 0.65);
      buttress.position.set(sx, 0.88, -1.10);
      buttress.castShadow = true;
      this.bodyRoot.add(buttress);

      // Brushed-aluminum roll hoop behind each headrest
      const hoop = new THREE.Mesh(
        this.trackGeo(new THREE.TorusGeometry(0.15, 0.022, 10, 20, Math.PI)),
        aluminumMat
      );
      hoop.position.set(sx, 0.94, -0.66);
      hoop.rotation.x = -0.12;
      this.bodyRoot.add(hoop);
    }

    // Raked frameless curved roadster windshield
    const wsShape = new THREE.Shape();
    wsShape.moveTo(0.32, 0.78);
    wsShape.lineTo(0.84, 0.78);
    wsShape.quadraticCurveTo(0.56, 1.06, 0.26, 1.14);
    wsShape.lineTo(0.20, 1.11);
    wsShape.quadraticCurveTo(0.46, 0.98, 0.72, 0.80);
    wsShape.closePath();

    const wsGeo = this.trackGeo(
      createSculptedBodyGeometry(wsShape, 1.32, 0.015, 0.02, (x, y, z) => {
        const h = Math.max(0, (y - 0.78) / 0.36);
        const curveBack = -0.14 * Math.pow(x / 0.72, 2);
        return [x * (1 - 0.14 * h), y, z + curveBack];
      })
    );
    const windshield = new THREE.Mesh(wsGeo, glassMat);
    this.bodyRoot.add(windshield);

    // Brushed-aluminum A-pillar windshield surround bars
    for (const s of [-1, 1]) {
      const pillar = new THREE.Mesh(
        this.trackGeo(new THREE.CylinderGeometry(0.018, 0.024, 0.64, 10)),
        aluminumMat
      );
      pillar.position.set(s * 0.62, 0.97, 0.44);
      pillar.rotation.x = -0.96;
      pillar.rotation.z = s * 0.18;
      this.bodyRoot.add(pillar);
    }
    const headerBar = new THREE.Mesh(
      this.trackGeo(new THREE.CylinderGeometry(0.015, 0.015, 1.12, 10)),
      aluminumMat
    );
    headerBar.rotation.z = Math.PI / 2;
    headerBar.position.set(0, 1.14, 0.23);
    this.bodyRoot.add(headerBar);

    // Subtle integrated coastal roadster ducktail lip
    const ducktail = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.54, 0.055, 0.16)),
      paintMat
    );
    ducktail.position.set(0, 0.89, -2.06);
    ducktail.rotation.x = 0.22;
    this.bodyRoot.add(ducktail);
  }

  private buildStradaGreenhouse(
    paintMat: THREE.Material,
    glassMat: THREE.Material,
    carbonMat: THREE.Material,
    _aluminumMat: THREE.Material
  ): void {
    // Taut rally-coupe cabin greenhouse
    const cabinShape = new THREE.Shape();
    cabinShape.moveTo(-1.58, 0.85);
    cabinShape.lineTo(0.82, 0.82);
    cabinShape.bezierCurveTo(0.58, 1.08, 0.34, 1.28, 0.04, 1.30);
    cabinShape.lineTo(-0.78, 1.29);
    cabinShape.bezierCurveTo(-1.12, 1.26, -1.38, 1.06, -1.58, 0.86);
    cabinShape.closePath();

    const cabinGeo = this.trackGeo(
      createSculptedBodyGeometry(cabinShape, 1.26, 0.06, 0.09, (x, y, z) => {
        const h = Math.max(0, (y - 0.82) / 0.48);
        const tumble = 1 - 0.19 * Math.pow(h, 1.1);
        const frontPinch = z > 0.3 ? 1 - 0.10 * ((z - 0.3) / 0.6) : 1;
        return [x * tumble * frontPinch, y, z];
      })
    );
    const cabinMesh = new THREE.Mesh(cabinGeo, glassMat);
    cabinMesh.castShadow = true;
    this.bodyRoot.add(cabinMesh);

    // Painted rally roof panel
    const roof = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.06, 0.045, 0.96)),
      paintMat
    );
    roof.position.set(0, 1.305, -0.38);
    roof.castShadow = true;
    this.bodyRoot.add(roof);

    // Roof rally air scoop
    const scoop = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.26, 0.075, 0.38)),
      paintMat
    );
    scoop.position.set(0, 1.345, -0.08);
    this.bodyRoot.add(scoop);

    const scoopOpening = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.21, 0.05, 0.04)),
      carbonMat
    );
    scoopOpening.position.set(0, 1.345, 0.105);
    this.bodyRoot.add(scoopOpening);

    // Recessed carbon hood extraction vent
    const hoodVent = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.68, 0.025, 0.42)),
      carbonMat
    );
    hoodVent.position.set(0, 0.82, 1.34);
    hoodVent.rotation.x = 0.08;
    this.bodyRoot.add(hoodVent);

    // Prominent alpine rally bi-plane rear wing with body-colored side plates
    const upperPlane = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.66, 0.04, 0.30)),
      paintMat
    );
    upperPlane.position.set(0, 1.24, -1.96);
    upperPlane.rotation.x = -0.10;
    upperPlane.castShadow = true;
    this.bodyRoot.add(upperPlane);

    const lowerPlane = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.60, 0.03, 0.20)),
      carbonMat
    );
    lowerPlane.position.set(0, 1.04, -1.94);
    lowerPlane.rotation.x = -0.04;
    this.bodyRoot.add(lowerPlane);

    for (const s of [-1, 1]) {
      const sidePlate = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.04, 0.40, 0.38)),
        paintMat
      );
      sidePlate.position.set(s * 0.83, 1.08, -1.94);
      sidePlate.castShadow = true;
      this.bodyRoot.add(sidePlate);
    }
  }

  private buildFrontEnd(
    spec: CarSpec,
    carbonMat: THREE.Material,
    darkMatteMat: THREE.Material,
    aluminumMat: THREE.Material
  ): void {
    const isStrada = spec.id === 'strada-rs';
    const isApex = spec.id === 'apex-gt';

    // Front carbon splitter lip
    const splitter = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.84, 0.035, 0.32)),
      carbonMat
    );
    splitter.position.set(0, 0.175, 2.16);
    this.bodyRoot.add(splitter);

    // Lower front intake grille cavity
    const grille = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.38, 0.20, 0.08)),
      darkMatteMat
    );
    grille.position.set(0, 0.32, 2.22);
    this.bodyRoot.add(grille);

    // Sculpted LED Headlight Assemblies (Left +X and Right -X)
    const beamTex = this.trackTex(createBeamTexture());
    this.beamMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        map: beamTex,
        color: new THREE.Color('#fff9e6'),
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );

    const hlX = 0.67;
    const hlY = isApex ? 0.59 : 0.57;
    const hlZ = 2.08;

    this.leftHeadlightAnchor.position.set(hlX, hlY, hlZ + 0.12);
    this.rightHeadlightAnchor.position.set(-hlX, hlY, hlZ + 0.12);

    for (const s of [1, -1]) {
      // Dark housing bezel
      const housing = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.36, 0.11, 0.26)),
        darkMatteMat
      );
      housing.position.set(s * hlX, hlY, hlZ);
      housing.rotation.y = s * -0.22;
      housing.rotation.x = 0.16;
      this.bodyRoot.add(housing);

      // Glowing LED lens + crisp DRL signature bar
      const lens = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.32, 0.068, 0.08)),
        this.headlightLensMat!
      );
      lens.position.set(s * hlX, hlY + 0.005, hlZ + 0.10);
      lens.rotation.y = s * -0.22;
      lens.rotation.x = 0.16;
      this.bodyRoot.add(lens);

      // Volumetric additive headlight cone projecting forward (+Z)
      const coneLen = 22.0;
      const coneGeo = this.trackGeo(new THREE.ConeGeometry(2.8, coneLen, 20, 1, true));
      // Cone tip is at +Y, base at -Y; translate so tip is at origin and point base along +Z
      coneGeo.translate(0, -coneLen * 0.5, 0);
      coneGeo.rotateX(-Math.PI / 2);

      const beam = new THREE.Mesh(coneGeo, this.beamMat);
      beam.position.set(s * hlX, hlY - 0.02, hlZ + 0.16);
      beam.rotation.x = 0.06; // subtle downward dip onto asphalt
      beam.rotation.y = s * 0.03;
      beam.visible = false;
      beam.renderOrder = 10;
      this.bodyRoot.add(beam);
      this.beamMeshes.push(beam);
    }

    // Strada RS iconic quad rally auxiliary fog pods
    if (isStrada) {
      const podXs = [-0.46, -0.22, 0.22, 0.46];
      const podGeo = this.trackGeo(new THREE.CylinderGeometry(0.068, 0.074, 0.06, 16));
      podGeo.rotateX(Math.PI / 2);
      const rimGeo = this.trackGeo(new THREE.TorusGeometry(0.07, 0.01, 8, 16));
      for (const px of podXs) {
        const pod = new THREE.Mesh(podGeo, this.fogLensMat!);
        pod.position.set(px, 0.36, 2.23);
        const bezel = new THREE.Mesh(rimGeo, aluminumMat);
        bezel.position.set(px, 0.36, 2.255);
        this.bodyRoot.add(pod, bezel);
      }
    }
  }

  private buildRearEnd(
    spec: CarSpec,
    _paintMat: THREE.Material,
    carbonMat: THREE.Material,
    exhaustMat: THREE.Material,
    _aluminumMat: THREE.Material,
    darkMatteMat: THREE.Material
  ): void {
    const isApex = spec.id === 'apex-gt';
    const isSpider = spec.id === 'pacifica-spider';

    // Rear aerodynamic carbon diffuser with vertical strakes
    const diffuser = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.66, 0.21, 0.24)),
      carbonMat
    );
    diffuser.position.set(0, 0.26, -2.14);
    this.bodyRoot.add(diffuser);

    for (const fx of [-0.52, -0.18, 0.18, 0.52]) {
      const fin = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.022, 0.16, 0.26)),
        carbonMat
      );
      fin.position.set(fx, 0.24, -2.16);
      this.bodyRoot.add(fin);
    }

    // Exhaust tips (distinct layout per car)
    const pipeGeo = this.trackGeo(new THREE.CylinderGeometry(0.048, 0.052, 0.18, 14));
    pipeGeo.rotateX(Math.PI / 2);
    const pipeInnerGeo = this.trackGeo(new THREE.CylinderGeometry(0.036, 0.036, 0.04, 12));
    pipeInnerGeo.rotateX(Math.PI / 2);

    const pipeXs = isApex
      ? [-0.085, 0.085] // GT center twin titanium pipes
      : isSpider
        ? [-0.58, -0.45, 0.45, 0.58] // V8 quad chrome exhausts
        : [-0.54, 0.54]; // Rally wide-bore dual cans

    for (const px of pipeXs) {
      const pipe = new THREE.Mesh(pipeGeo, exhaustMat);
      pipe.position.set(px, 0.25, -2.22);
      const inner = new THREE.Mesh(pipeInnerGeo, darkMatteMat);
      inner.position.set(px, 0.25, -2.30);
      this.bodyRoot.add(pipe, inner);
    }

    // Taillight dark recess fascia
    const tailFascia = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(1.68, 0.13, 0.08)),
      darkMatteMat
    );
    tailFascia.position.set(0, 0.72, -2.17);
    this.bodyRoot.add(tailFascia);

    // Glowing LED Taillight bar / clusters
    if (isApex) {
      // Full-width sculpted Porsche-style glowing crimson light bar
      const lightBar = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(1.62, 0.055, 0.055)),
        this.taillightMat!
      );
      lightBar.position.set(0, 0.725, -2.20);
      this.bodyRoot.add(lightBar);
    } else {
      // Twin wide sculpted LED taillight blades + slim connecting bridge
      for (const s of [-1, 1]) {
        const blade = new THREE.Mesh(
          this.trackGeo(new THREE.BoxGeometry(0.52, 0.072, 0.06)),
          this.taillightMat!
        );
        blade.position.set(s * 0.56, 0.725, -2.20);
        this.bodyRoot.add(blade);
      }
      const bridge = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.58, 0.022, 0.05)),
        this.taillightMat!
      );
      bridge.position.set(0, 0.725, -2.195);
      this.bodyRoot.add(bridge);
    }

    // Center high-mounted third brake light strip
    const chmsl = new THREE.Mesh(
      this.trackGeo(new THREE.BoxGeometry(0.36, 0.024, 0.04)),
      this.thirdBrakeMat!
    );
    chmsl.position.set(0, isSpider ? 0.87 : 0.90, -2.06);
    this.bodyRoot.add(chmsl);

    this.taillightAnchor.position.set(0, 0.72, -2.24);
  }

  private buildSideDetails(
    spec: CarSpec,
    paintMat: THREE.Material,
    carbonMat: THREE.Material,
    darkMatteMat: THREE.Material
  ): void {
    // Carbon side rocker skirts
    for (const s of [-1, 1]) {
      const skirt = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.08, 0.05, 1.88)),
        carbonMat
      );
      skirt.position.set(s * 0.89, 0.19, 0.0);
      this.bodyRoot.add(skirt);

      // Aerodynamic sculpted side mirrors
      const stalk = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.11, 0.028, 0.055)),
        carbonMat
      );
      stalk.position.set(s * 0.86, 0.85, 0.54);
      stalk.rotation.z = s * 0.25;
      this.bodyRoot.add(stalk);

      const mirrorCap = new THREE.Mesh(
        this.trackGeo(new THREE.BoxGeometry(0.16, 0.075, 0.11)),
        paintMat
      );
      mirrorCap.position.set(s * 0.96, 0.885, 0.52);
      mirrorCap.rotation.y = s * -0.18;
      mirrorCap.castShadow = true;
      this.bodyRoot.add(mirrorCap);

      // Subtle side vent gill behind front arch
      if (spec.id !== 'strada-rs') {
        const gill = new THREE.Mesh(
          this.trackGeo(new THREE.BoxGeometry(0.03, 0.20, 0.14)),
          darkMatteMat
        );
        gill.position.set(s * 0.905, 0.52, 0.64);
        gill.rotation.x = 0.22;
        this.bodyRoot.add(gill);
      }
    }
  }

  private buildWheelAssemblies(
    spec: CarSpec,
    halfTrack: number,
    zFront: number,
    zRear: number,
    caliperMat: THREE.Material,
    aluminumMat: THREE.Material
  ): void {
    const tireMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color('#141619'),
        roughness: 0.84,
        metalness: 0.06,
      })
    );

    const rimMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(spec.id === 'strada-rs' ? '#d4b46a' : '#cfd6df'),
        metalness: 0.88,
        roughness: 0.2,
        envMapIntensity: 1.45,
      }),
      true
    );

    const frontTireGeo = this.trackGeo(createTireGeometry(WHEEL_RADIUS, 0.265));
    const rearTireGeo = this.trackGeo(createTireGeometry(WHEEL_RADIUS, 0.295));

    const rimBarrelGeo = this.trackGeo(
      new THREE.CylinderGeometry(WHEEL_RADIUS * 0.67, WHEEL_RADIUS * 0.67, 0.21, 24, 1, true)
    );
    rimBarrelGeo.rotateZ(Math.PI / 2);

    const rimLipGeo = this.trackGeo(new THREE.TorusGeometry(WHEEL_RADIUS * 0.665, 0.015, 10, 28));
    rimLipGeo.rotateY(Math.PI / 2);

    const hubGeo = this.trackGeo(new THREE.CylinderGeometry(0.068, 0.074, 0.07, 16));
    hubGeo.rotateZ(Math.PI / 2);

    const spokeGeo = this.trackGeo(new THREE.BoxGeometry(0.022, WHEEL_RADIUS * 0.57, 0.024));

    const rotorGeo = this.trackGeo(
      new THREE.CylinderGeometry(WHEEL_RADIUS * 0.54, WHEEL_RADIUS * 0.54, 0.032, 24)
    );
    rotorGeo.rotateZ(Math.PI / 2);

    const caliperGeo = this.trackGeo(new THREE.BoxGeometry(0.078, 0.14, 0.088));

    // Wheel order matches telemetry: FL (+X, +Z), FR (-X, +Z), RL (+X, -Z), RR (-X, -Z)
    const wheelConfigs: { x: number; z: number; isFront: boolean; isLeft: boolean }[] = [
      { x: halfTrack, z: zFront, isFront: true, isLeft: true },
      { x: -halfTrack, z: zFront, isFront: true, isLeft: false },
      { x: halfTrack, z: zRear, isFront: false, isLeft: true },
      { x: -halfTrack, z: zRear, isFront: false, isLeft: false },
    ];

    for (const cfg of wheelConfigs) {
      const sideSign = cfg.isLeft ? 1 : -1;

      const steerPivot = new THREE.Group();
      steerPivot.position.set(cfg.x, WHEEL_RADIUS, cfg.z);

      // Non-spinning brake caliper mounted to knuckle (rotates with steering, never spins!)
      const caliper = new THREE.Mesh(caliperGeo, caliperMat);
      caliper.position.set(
        -sideSign * 0.032,
        0.04,
        cfg.isFront ? -WHEEL_RADIUS * 0.42 : WHEEL_RADIUS * 0.42
      );
      steerPivot.add(caliper);

      const spinGroup = new THREE.Group();
      steerPivot.add(spinGroup);

      // Rounded rubber tire
      const tire = new THREE.Mesh(cfg.isFront ? frontTireGeo : rearTireGeo, tireMat);
      tire.castShadow = true;
      spinGroup.add(tire);

      // Alloy rim barrel, outer lip & hub
      const barrel = new THREE.Mesh(rimBarrelGeo, rimMat);
      spinGroup.add(barrel);

      const outerLip = new THREE.Mesh(rimLipGeo, aluminumMat);
      outerLip.position.x = sideSign * 0.11;
      spinGroup.add(outerLip);

      const hub = new THREE.Mesh(hubGeo, rimMat);
      hub.position.x = sideSign * 0.075;
      spinGroup.add(hub);

      // 10 sculpted spokes arranged radially around wheel axle (local X)
      const spokeCount = 10;
      for (let s = 0; s < spokeCount; s++) {
        const ang = (s / spokeCount) * Math.PI * 2;
        const spoke = new THREE.Mesh(spokeGeo, rimMat);
        const rMid = WHEEL_RADIUS * 0.35;
        spoke.position.set(
          sideSign * 0.082,
          Math.cos(ang) * rMid,
          Math.sin(ang) * rMid
        );
        spoke.rotation.x = ang;
        spinGroup.add(spoke);
      }

      // Metallic brake rotor with per-wheel emissive heat glow material
      const rotorMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: new THREE.Color('#7a828c'),
          metalness: 0.85,
          roughness: 0.35,
          emissive: new THREE.Color('#ff3d00'),
          emissiveIntensity: 0.0,
        }),
        true
      );
      const rotor = new THREE.Mesh(rotorGeo, rotorMat);
      rotor.position.x = -sideSign * 0.012;
      spinGroup.add(rotor);

      this.bodyRoot.add(steerPivot);
      this.wheelRigs.push({
        steerPivot,
        spinGroup,
        rotorMat,
        baseY: WHEEL_RADIUS,
        isFront: cfg.isFront,
      });
    }
  }

  public updateFromTelemetry(
    pose: { position: THREE.Vector3; quaternion: THREE.Quaternion },
    telemetry: VehicleTelemetry,
    headlightsOn: boolean,
    envMap?: THREE.Texture | null
  ): void {
    this.root.position.copy(pose.position);
    this.root.quaternion.copy(pose.quaternion);

    // Apply environment map lazily whenever it changes
    if (envMap !== undefined && envMap !== this.lastEnvMap) {
      this.lastEnvMap = envMap;
      this.applyEnvMap(envMap);
    }

    // Update 4 independent wheel assemblies (compression, steering, spin, brake glow)
    const travel = this.spec.suspensionRestLength * 0.72;
    for (let i = 0; i < 4 && i < this.wheelRigs.length; i++) {
      const rig = this.wheelRigs[i];
      const wt = telemetry.wheels[i];

      // Higher compression moves the wheel hub upward into the wheel arch
      const compOffset = (wt.compression - 0.48) * travel;
      rig.steerPivot.position.y = rig.baseY + compOffset;

      // Local +X = left, +Z = forward -> positive Y rotation steers LEFT, so negate steerAngleRad (right = +)
      if (rig.isFront) {
        rig.steerPivot.rotation.y = -wt.steerAngleRad;
      }

      // Rolling forward (+Z) is positive rotation around local +X (left axle)
      rig.spinGroup.rotation.x = wt.spinAngleRad;

      // Glowing orange-red brake discs under sustained heavy braking
      const glow = Math.max(0, (wt.brakeTemp - 0.12) / 0.88);
      rig.rotorMat.emissiveIntensity = glow * glow * 3.8;
    }

    // Roadster visible steering wheel rotation
    if (this.steeringWheelMesh) {
      this.steeringWheelMesh.rotation.z = telemetry.steerAngle * 2.8;
    }

    // Headlight lenses & volumetric beam cones (active in twilight/night or tunnels)
    const beamsActive = headlightsOn || telemetry.tunnelFactor > 0.25;
    const beamStrength = headlightsOn ? 1.0 : telemetry.tunnelFactor;

    if (this.headlightLensMat) {
      this.headlightLensMat.emissiveIntensity = beamsActive ? 1.2 + beamStrength * 3.4 : 0.9;
    }
    if (this.fogLensMat) {
      this.fogLensMat.emissiveIntensity = beamsActive ? 0.6 + beamStrength * 2.8 : 0.35;
    }
    if (this.beamMat) {
      this.beamMat.opacity = beamsActive ? 0.45 * beamStrength : 0.0;
      for (let i = 0; i < this.beamMeshes.length; i++) {
        this.beamMeshes[i].visible = beamsActive && beamStrength > 0.05;
      }
    }

    // Taillight & third brake light intense braking flare
    const braking = telemetry.brake > 0.07;
    if (this.taillightMat) {
      const baseTail = beamsActive ? 1.85 : 1.05;
      this.taillightMat.emissiveIntensity = braking
        ? baseTail + 4.4 * Math.min(1, telemetry.brake * 1.4)
        : baseTail;
    }
    if (this.thirdBrakeMat) {
      this.thirdBrakeMat.emissiveIntensity = braking ? 5.2 : 0.12;
    }
  }

  public getHeadlightTargets(): {
    positions: [THREE.Vector3, THREE.Vector3];
    direction: THREE.Vector3;
  } {
    this.root.updateMatrixWorld(true);
    this.leftHeadlightAnchor.getWorldPosition(this.tmpLeftHL);
    this.rightHeadlightAnchor.getWorldPosition(this.tmpRightHL);
    this.tmpFwd.set(0, 0, 1).applyQuaternion(this.root.quaternion).normalize();
    return {
      positions: [this.tmpLeftHL.clone(), this.tmpRightHL.clone()],
      direction: this.tmpFwd.clone(),
    };
  }

  public getTaillightWorldPos(): THREE.Vector3 {
    this.root.updateMatrixWorld(true);
    this.taillightAnchor.getWorldPosition(this.tmpTail);
    return this.tmpTail.clone();
  }

  public dispose(): void {
    this.clearCurrentVehicle();
  }
}
