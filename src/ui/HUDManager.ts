/// <reference types="vite/client" />
import './styles.css';
import { ATMOSPHERE_PRESETS, TOD_LIST } from '../config/atmosphere';
import { CAR_LIST } from '../config/cars';
import { ROUTES, ROUTE_LIST } from '../config/routes';
import type {
  AssistMode,
  CameraMode,
  CarId,
  ControlScheme,
  GameSettings,
  RouteId,
  TimeOfDayId,
  TrafficDensity,
  TransmissionMode,
  VehicleTelemetry,
} from '../types';
import type { InputManager } from './InputManager';

export interface HUDCallbacks {
  onStartDrive: () => void;
  onSelectRoute: (routeId: RouteId) => void;
  onSelectCar: (carId: CarId) => void;
  onSelectTimeOfDay: (tod: TimeOfDayId) => void;
  onSelectAssistMode: (mode: AssistMode) => void;
  onSelectControlScheme: (scheme: ControlScheme) => void;
  onSelectTransmission: (mode: TransmissionMode) => void;
  onSelectTraffic: (density: TrafficDensity) => void;
  onCycleCamera: () => void;
  onTogglePhotoMode: () => void;
  onResetCar: () => void;
  onToggleMute: () => void;
  onVolumeChange: (volume: number) => void;
  onDrawerToggle?: (open: boolean) => void;
}

interface PedalState {
  pointerId: number | null;
  startY: number;
  analogMode: boolean;
  startTimeMs: number;
  baseValue: number;
  currentValue: number;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function safeSetCapture(el: Element, pointerId: number): void {
  try {
    el.setPointerCapture(pointerId);
  } catch {
    // Synthetic events in automated browsers may not have an active pointerId
  }
}

function safeReleaseCapture(el: Element, pointerId: number): void {
  try {
    if (el.hasPointerCapture(pointerId)) {
      el.releasePointerCapture(pointerId);
    }
  } catch {
    // Ignore if already released
  }
}

const CAMERA_SHORT_LABEL: Record<CameraMode, string> = {
  chase: 'CHS',
  sport: 'SPT',
  hood: 'HOD',
  photo: 'PHT',
};

const TOD_SHORT_LABEL: Record<TimeOfDayId, string> = {
  'golden-hour': 'Golden',
  'coastal-dawn': 'Dawn',
  'high-noon': 'Noon',
  'pacific-sunset': 'Sunset',
  'twilight-night': 'Night',
};

export class HUDManager {
  private readonly container: HTMLElement;
  private readonly input: InputManager;
  private readonly callbacks: HUDCallbacks;

  private rootEl!: HTMLElement;
  private splashEl!: HTMLElement;
  private drawerEl!: HTMLElement;
  private drawerBackdropEl!: HTMLElement;
  private toastEl!: HTMLElement;
  private toastTitleEl!: HTMLElement;
  private toastSubEl!: HTMLElement;
  private toastTimer: number | null = null;

  // Top bar refs
  private routeNameEl!: HTMLElement;
  private tourBadgeEl!: HTMLElement;
  private progressFillEl!: HTMLElement;
  private distanceTextEl!: HTMLElement;
  private qualityDotEl!: HTMLElement;
  private fpsTextEl!: HTMLElement;
  private camTagEl!: HTMLElement;
  private muteBtnEl!: HTMLButtonElement;
  private muteIconEl!: SVGSVGElement;
  private photoBtnEl!: HTMLButtonElement;

  // Steering refs
  private steerZoneEl!: HTMLElement;
  private steerSliderEl!: HTMLElement;
  private sliderKnobEl!: HTMLElement;
  private sliderFillEl!: HTMLElement;
  private steerLeftBtnEl!: HTMLButtonElement;
  private steerRightBtnEl!: HTMLButtonElement;
  private gyroBarEl!: HTMLElement;
  private gyroLabelEl!: HTMLElement;

  // Cluster refs
  private clusterEl!: HTMLElement;
  private speedNumEl!: HTMLElement;
  private gearBadgeEl!: HTMLElement;
  private tachFillEl!: SVGPathElement;
  private gballDotEl!: HTMLElement;
  private gballTextEl!: HTMLElement;
  private suspBarEls: HTMLElement[] = [];
  private flagAbsEl!: HTMLElement;
  private flagTcsEl!: HTMLElement;
  private flagDriftEl!: HTMLElement;
  private flagSurfaceEl!: HTMLElement;

  // Pedal refs
  private gasPedalEl!: HTMLElement;
  private gasFillEl!: HTMLElement;
  private brakePedalEl!: HTMLElement;
  private brakeFillEl!: HTMLElement;
  private hbBtnEl!: HTMLButtonElement;

  // Drawer / Volume refs
  private volumeInputEl!: HTMLInputElement;
  private volumePctEl!: HTMLElement;

  // Multi-touch pointer state
  private steerPointerId: number | null = null;
  private leftSteerPointerId: number | null = null;
  private rightSteerPointerId: number | null = null;
  private handbrakePointerId: number | null = null;

  private readonly gasState: PedalState = {
    pointerId: null,
    startY: 0,
    analogMode: false,
    startTimeMs: 0,
    baseValue: 0,
    currentValue: 0,
  };

  private readonly brakeState: PedalState = {
    pointerId: null,
    startY: 0,
    analogMode: false,
    startTimeMs: 0,
    baseValue: 0,
    currentValue: 0,
  };

  private drawerOpen = false;
  private photoMode = false;
  private lastSpeedInt = -1;
  private lastGear = -99;
  private lastFpsUpdate = 0;

  private readonly cleanups: Array<() => void> = [];

  constructor(
    container: HTMLElement,
    input: InputManager,
    initialSettings: GameSettings,
    callbacks: HUDCallbacks
  ) {
    this.container = container;
    this.input = input;
    this.callbacks = callbacks;

    this.buildDOM(initialSettings);
    this.bindEvents();
    this.syncSettings(initialSettings);
  }

  private buildDOM(settings: GameSettings): void {
    const routeChipsHtml = ROUTE_LIST.map(
      (r) =>
        `<button type="button" class="ac-chip" data-splash-route="${r.id}">${r.shortName}</button>`
    ).join('');

    const carChipsHtml = CAR_LIST.map(
      (c) =>
        `<button type="button" class="ac-chip" data-splash-car="${c.id}">
          <span class="ac-chip-dot" style="background:${c.paintHex}"></span>
          <span>${c.name}</span>
        </button>`
    ).join('');

    const drawerRoutesHtml = ROUTE_LIST.map((r) => {
      const isTour = r.id === 'grand-pacific-tour';
      return `<button type="button" class="ac-card-btn${isTour ? ' is-tour' : ''}" data-drawer-route="${r.id}">
        <span class="ac-card-title">
          <span>${r.shortName}</span>
          <span class="ac-card-sub">${r.lengthKm.toFixed(1)} km</span>
        </span>
        <span class="ac-card-sub">${r.region}</span>
      </button>`;
    }).join('');

    const drawerCarsHtml = CAR_LIST.map(
      (c) => `<button type="button" class="ac-card-btn ac-car-btn" data-drawer-car="${c.id}">
        <span class="ac-car-swatch" style="background:${c.paintHex}"></span>
        <span class="ac-car-info">
          <span class="ac-card-title">${c.name}</span>
          <span class="ac-card-sub">${c.subtitle}</span>
        </span>
        <span class="ac-car-spec-tag">${c.drivetrain} · ${c.peakPowerHp}hp</span>
      </button>`
    ).join('');

    const drawerTodHtml = TOD_LIST.map(
      (t) =>
        `<button type="button" class="ac-chip" data-drawer-tod="${t.id}">${t.label}</button>`
    ).join('');

    const photoTodHtml = TOD_LIST.map(
      (t) =>
        `<button type="button" class="ac-photo-tod-btn" data-photo-tod="${t.id}">${TOD_SHORT_LABEL[t.id]}</button>`
    ).join('');

    this.container.innerHTML = `
      <div class="ac-hud" id="ac-hud-root">
        <!-- TOP BAR -->
        <div class="ac-top-bar ac-drive-ui">
          <div class="ac-route-pill ac-glass">
            <div class="ac-route-meta">
              <div class="ac-route-row">
                <span class="ac-route-name" id="hud-route-name">${ROUTES[settings.routeId].shortName}</span>
                <span class="ac-tour-badge" id="hud-tour-badge"></span>
              </div>
              <div class="ac-progress-row">
                <div class="ac-progress-track">
                  <div class="ac-progress-fill" id="hud-progress-fill"></div>
                </div>
                <span class="ac-distance-text" id="hud-distance">0.0 km</span>
              </div>
            </div>
            <div class="ac-quality-chip" title="Performance Tier & FPS">
              <span class="ac-quality-dot" id="hud-quality-dot" data-tier="${settings.qualityTier}"></span>
              <span id="hud-fps">60</span>
            </div>
          </div>

          <div class="ac-action-bar ac-glass ac-interactive">
            <button type="button" class="ac-icon-btn" id="btn-camera" aria-label="Cycle Camera" title="Cycle Camera (C)">
              <svg viewBox="0 0 24 24"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
              <span class="ac-cam-tag" id="hud-cam-tag">${CAMERA_SHORT_LABEL[settings.cameraMode]}</span>
            </button>
            <button type="button" class="ac-icon-btn" id="btn-photo" aria-label="Photo Mode" title="Photo Mode (P)">
              <svg viewBox="0 0 24 24"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
            </button>
            <button type="button" class="ac-icon-btn" id="btn-reset" aria-label="Reset to Road" title="Reset to Road (R)">
              <svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
            </button>
            <button type="button" class="ac-icon-btn" id="btn-mute" aria-label="Toggle Audio Mute" title="Mute Audio">
              <svg id="hud-mute-icon" viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>
            </button>
            <button type="button" class="ac-icon-btn" id="btn-drawer" aria-label="Menu & Garage" title="Garage & Settings">
              <svg viewBox="0 0 24 24"><line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/></svg>
            </button>
          </div>
        </div>

        <!-- PORTRAIT ROTATE SUGGESTION -->
        <div class="ac-rotate-pill ac-glass ac-drive-ui ac-interactive" id="ac-rotate-pill">
          <span>Rotate for Landscape</span>
          <button type="button" id="btn-dismiss-rotate" aria-label="Dismiss rotate hint">&times;</button>
        </div>

        <!-- TOAST BANNER -->
        <div class="ac-toast ac-glass" id="toast-banner" role="status" aria-live="polite">
          <div class="ac-toast-title" id="toast-title"></div>
          <div class="ac-toast-sub" id="toast-sub"></div>
        </div>

        <!-- BOTTOM DRIVING DECK -->
        <div class="ac-bottom-deck ac-drive-ui">
          <!-- Bottom-Left: Multi-Mode Steering Zone -->
          <div class="ac-steer-zone" id="ac-steer-zone" data-scheme="${settings.controlScheme}">
            <!-- Analog Thumb Slider -->
            <div class="ac-steer-slider ac-glass ac-interactive" id="steer-slider" role="slider" aria-label="Steering Slider" aria-valuemin="-100" aria-valuemax="100" aria-valuenow="0">
              <div class="ac-slider-labels"><span>L</span><span>R</span></div>
              <div class="ac-slider-track">
                <div class="ac-slider-center-tick"></div>
                <div class="ac-slider-fill" id="ac-slider-fill"></div>
              </div>
              <div class="ac-slider-knob" id="ac-slider-knob">
                <span></span><span></span><span></span>
              </div>
            </div>

            <!-- Left / Right Progressive Buttons -->
            <div class="ac-steer-buttons">
              <button type="button" class="ac-steer-btn ac-glass ac-interactive" id="btn-steer-left" aria-label="Steer Left">
                <svg viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg>
              </button>
              <button type="button" class="ac-steer-btn ac-glass ac-interactive" id="btn-steer-right" aria-label="Steer Right">
                <svg viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></svg>
              </button>
            </div>

            <!-- Gyro Tilt Horizon Indicator -->
            <div class="ac-gyro-widget ac-glass">
              <div class="ac-gyro-horizon-wrap">
                <div class="ac-gyro-horizon-bar" id="ac-gyro-bar"></div>
              </div>
              <span class="ac-gyro-label" id="ac-gyro-label">TILT TO STEER</span>
            </div>
          </div>

          <!-- Bottom-Center: Minimalist Instrument Cluster -->
          <div class="ac-cluster ac-glass" id="ac-cluster">
            <!-- Left Wing: Live G-Force Ball -->
            <div class="ac-gball-col">
              <div class="ac-gball-ring">
                <div class="ac-gball-inner-ring"></div>
                <div class="ac-gball-dot" id="hud-gball-dot"></div>
              </div>
              <span class="ac-mini-caption" id="hud-gball-text">0.0G</span>
            </div>

            <!-- Center Core: Tachometer Arc + Speed + Gear + Paddles -->
            <div class="ac-dial-core">
              <svg class="ac-tach-svg" viewBox="0 0 146 62" aria-hidden="true">
                <path class="ac-tach-bg" d="M 14 54 A 66 66 0 0 1 132 54" pathLength="100" />
                <path class="ac-tach-redzone" d="M 14 54 A 66 66 0 0 1 132 54" pathLength="100" stroke-dasharray="13 100" stroke-dashoffset="-87" />
                <path class="ac-tach-fill" id="hud-rpm-arc" d="M 14 54 A 66 66 0 0 1 132 54" pathLength="100" stroke-dasharray="100" stroke-dashoffset="100" />
              </svg>
              <div class="ac-speed-readout">
                <span class="ac-speed-num" id="hud-speed">0</span>
                <span class="ac-speed-unit">MPH</span>
              </div>
              <div class="ac-gear-row">
                <button type="button" class="ac-paddle-btn ac-interactive" id="btn-shift-down" aria-label="Shift Down">&minus;</button>
                <span class="ac-gear-badge" id="hud-gear">1</span>
                <button type="button" class="ac-paddle-btn ac-interactive" id="btn-shift-up" aria-label="Shift Up">+</button>
              </div>
              <div class="ac-status-strip">
                <span class="ac-flag" id="hud-flag-abs">ABS</span>
                <span class="ac-flag" id="hud-flag-tcs">TCS</span>
                <span class="ac-flag" id="hud-flag-drift">DRF</span>
                <span class="ac-flag" id="hud-flag-surface">DRY</span>
              </div>
            </div>

            <!-- Right Wing: 4-Wheel Suspension Travel Bars -->
            <div class="ac-susp-col">
              <div class="ac-susp-grid" title="4-Wheel Suspension & Grip">
                <div class="ac-susp-slot"><div class="ac-susp-bar" id="hud-susp-0"></div></div>
                <div class="ac-susp-slot"><div class="ac-susp-bar" id="hud-susp-1"></div></div>
                <div class="ac-susp-slot"><div class="ac-susp-bar" id="hud-susp-2"></div></div>
                <div class="ac-susp-slot"><div class="ac-susp-bar" id="hud-susp-3"></div></div>
              </div>
              <span class="ac-mini-caption">SUSP</span>
            </div>
          </div>

          <!-- Bottom-Right: Progressive Gas & Brake Pedals + Handbrake -->
          <div class="ac-pedal-zone">
            <button type="button" class="ac-hb-pill ac-glass ac-interactive" id="btn-handbrake" aria-label="Handbrake">HB</button>
            <div class="ac-pedals-row">
              <div class="ac-pedal ac-pedal-brake ac-glass ac-interactive" id="pedal-brake" role="button" aria-label="Brake Pedal">
                <div class="ac-pedal-fill" id="pedal-brake-fill"></div>
                <div class="ac-pedal-grooves"><span></span><span></span><span></span></div>
                <span class="ac-pedal-label">BRK</span>
              </div>
              <div class="ac-pedal ac-pedal-gas ac-glass ac-interactive" id="pedal-gas" role="button" aria-label="Gas Pedal">
                <div class="ac-pedal-fill" id="pedal-gas-fill"></div>
                <div class="ac-pedal-grooves"><span></span><span></span><span></span><span></span></div>
                <span class="ac-pedal-label">GAS</span>
              </div>
            </div>
          </div>
        </div>

        <!-- PHOTO MODE OVERLAY -->
        <div class="ac-photo-overlay" id="photo-overlay">
          <div class="ac-photo-hint">Drag to Orbit &middot; Pinch to Zoom</div>
          <div class="ac-photo-bar ac-glass ac-interactive">
            ${photoTodHtml}
            <button type="button" class="ac-photo-exit-btn" id="btn-photo-exit">Exit Photo</button>
          </div>
        </div>

        <!-- QUICK SLIDE-OVER GARAGE & SETTINGS DRAWER -->
        <div class="ac-drawer-backdrop" id="drawer-backdrop"></div>
        <aside class="ac-drawer" id="drawer-panel" aria-label="Garage and Drive Settings">
          <div class="ac-drawer-header">
            <span class="ac-drawer-title">Apex Coast &middot; Setup</span>
            <button type="button" class="ac-drawer-close" id="btn-drawer-close" aria-label="Close menu">&times;</button>
          </div>
          <div class="ac-drawer-body">
            <div>
              <div class="ac-section-label">Route &amp; Grand Tour</div>
              <div class="ac-route-grid">${drawerRoutesHtml}</div>
            </div>
            <div>
              <div class="ac-section-label">Garage</div>
              <div class="ac-car-list">${drawerCarsHtml}</div>
            </div>
            <div>
              <div class="ac-section-label">Atmosphere</div>
              <div class="ac-pill-group">${drawerTodHtml}</div>
            </div>
            <div>
              <div class="ac-section-label">Driving Assist</div>
              <div class="ac-seg-group">
                <button type="button" class="ac-seg-btn" data-drawer-assist="touring">Touring</button>
                <button type="button" class="ac-seg-btn" data-drawer-assist="sport">Sport</button>
                <button type="button" class="ac-seg-btn" data-drawer-assist="pure">Pure</button>
              </div>
            </div>
            <div>
              <div class="ac-section-label">Controls</div>
              <div class="ac-seg-group">
                <button type="button" class="ac-seg-btn" data-drawer-control="slider">Slider</button>
                <button type="button" class="ac-seg-btn" data-drawer-control="buttons">Buttons</button>
                <button type="button" class="ac-seg-btn" data-drawer-control="gyro">Gyro</button>
              </div>
            </div>
            <div>
              <div class="ac-section-label">Transmission</div>
              <div class="ac-seg-group">
                <button type="button" class="ac-seg-btn" data-drawer-trans="auto">Automatic</button>
                <button type="button" class="ac-seg-btn" data-drawer-trans="manual">Manual</button>
              </div>
            </div>
            <div>
              <div class="ac-section-label">Scenic Traffic</div>
              <div class="ac-seg-group">
                <button type="button" class="ac-seg-btn" data-drawer-traffic="off">Off</button>
                <button type="button" class="ac-seg-btn" data-drawer-traffic="light">Light</button>
              </div>
            </div>
            <div>
              <div class="ac-section-label">Engine &amp; Coastal Audio</div>
              <div class="ac-volume-row">
                <input type="range" class="ac-range" id="drawer-volume" min="0" max="100" step="1" value="${Math.round(settings.volume * 100)}" aria-label="Master Volume" />
                <span class="ac-volume-pct" id="drawer-volume-pct">${Math.round(settings.volume * 100)}%</span>
              </div>
            </div>
            <div class="ac-kbd-hints">
              Desktop: W/S or &uarr;/&darr; Pedals &middot; A/D or &larr;/&rarr; Steer &middot; Space Handbrake &middot; C Camera &middot; P Photo &middot; R Reset &middot; Q/E Shift
            </div>
          </div>
        </aside>

        <!-- MINIMAL LAUNCH SPLASH OVERLAY -->
        <div class="ac-splash" id="splash-overlay">
          <div class="ac-splash-card">
            <div class="ac-brand-wrap">
              <h1 class="ac-brand-title">APEX COAST</h1>
              <div class="ac-brand-rule"></div>
              <p class="ac-brand-tagline">Coastal &amp; Alpine Open-Road Driving</p>
            </div>
            <div class="ac-splash-pickers">
              <div class="ac-splash-row">${routeChipsHtml}</div>
              <div class="ac-splash-row">${carChipsHtml}</div>
            </div>
            <button type="button" class="ac-drive-btn" id="btn-drive">DRIVE</button>
          </div>
        </div>
      </div>
    `;

    // Cache DOM references
    this.rootEl = this.q('#ac-hud-root');
    this.splashEl = this.q('#splash-overlay');
    this.drawerEl = this.q('#drawer-panel');
    this.drawerBackdropEl = this.q('#drawer-backdrop');
    this.toastEl = this.q('#toast-banner');
    this.toastTitleEl = this.q('#toast-title');
    this.toastSubEl = this.q('#toast-sub');

    this.routeNameEl = this.q('#hud-route-name');
    this.tourBadgeEl = this.q('#hud-tour-badge');
    this.progressFillEl = this.q('#hud-progress-fill');
    this.distanceTextEl = this.q('#hud-distance');
    this.qualityDotEl = this.q('#hud-quality-dot');
    this.fpsTextEl = this.q('#hud-fps');
    this.camTagEl = this.q('#hud-cam-tag');
    this.muteBtnEl = this.q('#btn-mute') as HTMLButtonElement;
    this.muteIconEl = this.q('#hud-mute-icon') as unknown as SVGSVGElement;
    this.photoBtnEl = this.q('#btn-photo') as HTMLButtonElement;

    this.steerZoneEl = this.q('#ac-steer-zone');
    this.steerSliderEl = this.q('#steer-slider');
    this.sliderKnobEl = this.q('#ac-slider-knob');
    this.sliderFillEl = this.q('#ac-slider-fill');
    this.steerLeftBtnEl = this.q('#btn-steer-left') as HTMLButtonElement;
    this.steerRightBtnEl = this.q('#btn-steer-right') as HTMLButtonElement;
    this.gyroBarEl = this.q('#ac-gyro-bar');
    this.gyroLabelEl = this.q('#ac-gyro-label');

    this.clusterEl = this.q('#ac-cluster');
    this.speedNumEl = this.q('#hud-speed');
    this.gearBadgeEl = this.q('#hud-gear');
    this.tachFillEl = this.q('#hud-rpm-arc') as unknown as SVGPathElement;
    this.gballDotEl = this.q('#hud-gball-dot');
    this.gballTextEl = this.q('#hud-gball-text');
    this.suspBarEls = [
      this.q('#hud-susp-0'),
      this.q('#hud-susp-1'),
      this.q('#hud-susp-2'),
      this.q('#hud-susp-3'),
    ];
    this.flagAbsEl = this.q('#hud-flag-abs');
    this.flagTcsEl = this.q('#hud-flag-tcs');
    this.flagDriftEl = this.q('#hud-flag-drift');
    this.flagSurfaceEl = this.q('#hud-flag-surface');

    this.gasPedalEl = this.q('#pedal-gas');
    this.gasFillEl = this.q('#pedal-gas-fill');
    this.brakePedalEl = this.q('#pedal-brake');
    this.brakeFillEl = this.q('#pedal-brake-fill');
    this.hbBtnEl = this.q('#btn-handbrake') as HTMLButtonElement;

    this.volumeInputEl = this.q('#drawer-volume') as HTMLInputElement;
    this.volumePctEl = this.q('#drawer-volume-pct');
  }

  private q(selector: string): HTMLElement {
    const el = this.container.querySelector<HTMLElement>(selector);
    if (!el) throw new Error(`HUDManager missing required element: ${selector}`);
    return el;
  }

  private addListener<K extends keyof HTMLElementEventMap>(
    el: EventTarget,
    type: K,
    handler: (ev: HTMLElementEventMap[K]) => void,
    options?: AddEventListenerOptions
  ): void {
    el.addEventListener(type, handler as EventListener, options);
    this.cleanups.push(() => el.removeEventListener(type, handler as EventListener, options));
  }

  private bindEvents(): void {
    // 1. Launch Splash
    const driveBtn = this.q('#btn-drive');
    this.addListener(driveBtn, 'click', () => {
      this.splashEl.classList.add('is-hidden');
      this.callbacks.onStartDrive();
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-splash-route]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const id = btn.dataset.splashRoute as RouteId | undefined;
        if (id) this.callbacks.onSelectRoute(id);
      });
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-splash-car]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const id = btn.dataset.splashCar as CarId | undefined;
        if (id) this.callbacks.onSelectCar(id);
      });
    });

    // 2. Top Action Bar
    this.addListener(this.q('#btn-camera'), 'click', () => this.callbacks.onCycleCamera());
    this.addListener(this.photoBtnEl, 'click', () => this.callbacks.onTogglePhotoMode());
    this.addListener(this.q('#btn-reset'), 'click', () => this.callbacks.onResetCar());
    this.addListener(this.muteBtnEl, 'click', () => this.callbacks.onToggleMute());
    this.addListener(this.q('#btn-drawer'), 'click', () => this.setDrawerOpen(!this.drawerOpen));

    // Portrait rotate hint dismiss
    const rotatePill = this.q('#ac-rotate-pill');
    this.addListener(this.q('#btn-dismiss-rotate'), 'click', () => {
      rotatePill.classList.add('dismissed');
    });

    // 3. Photo Mode Bar
    this.addListener(this.q('#btn-photo-exit'), 'click', () => this.callbacks.onTogglePhotoMode());
    this.container.querySelectorAll<HTMLButtonElement>('[data-photo-tod]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const tod = btn.dataset.photoTod as TimeOfDayId | undefined;
        if (tod) this.callbacks.onSelectTimeOfDay(tod);
      });
    });

    // 4. Drawer Open/Close & Controls
    this.addListener(this.q('#btn-drawer-close'), 'click', () => this.setDrawerOpen(false));
    this.addListener(this.drawerBackdropEl, 'click', () => this.setDrawerOpen(false));

    this.container.querySelectorAll<HTMLButtonElement>('[data-drawer-route]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const id = btn.dataset.drawerRoute as RouteId | undefined;
        if (id) {
          this.callbacks.onSelectRoute(id);
          this.setDrawerOpen(false);
        }
      });
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-drawer-car]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const id = btn.dataset.drawerCar as CarId | undefined;
        if (id) this.callbacks.onSelectCar(id);
      });
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-drawer-tod]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const id = btn.dataset.drawerTod as TimeOfDayId | undefined;
        if (id) this.callbacks.onSelectTimeOfDay(id);
      });
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-drawer-assist]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const mode = btn.dataset.drawerAssist as AssistMode | undefined;
        if (mode) this.callbacks.onSelectAssistMode(mode);
      });
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-drawer-control]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const scheme = btn.dataset.drawerControl as ControlScheme | undefined;
        if (!scheme) return;
        if (scheme === 'gyro') {
          void this.input.requestGyroPermission().then((granted) => {
            if (granted) {
              this.callbacks.onSelectControlScheme('gyro');
              this.showToast('Gyro Steering Active', 'Tilt device smoothly to steer');
            } else {
              this.showToast('Gyro Unavailable', 'Grant motion access or use Slider');
            }
          });
        } else {
          this.callbacks.onSelectControlScheme(scheme);
        }
      });
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-drawer-trans]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const mode = btn.dataset.drawerTrans as TransmissionMode | undefined;
        if (mode) this.callbacks.onSelectTransmission(mode);
      });
    });

    this.container.querySelectorAll<HTMLButtonElement>('[data-drawer-traffic]').forEach((btn) => {
      this.addListener(btn, 'click', () => {
        const density = btn.dataset.drawerTraffic as TrafficDensity | undefined;
        if (density) this.callbacks.onSelectTraffic(density);
      });
    });

    this.addListener(this.volumeInputEl, 'input', () => {
      const pct = Number(this.volumeInputEl.value);
      this.volumePctEl.textContent = `${pct}%`;
      this.callbacks.onVolumeChange(clamp(pct / 100, 0, 1));
    });

    // 5. Manual Shift Paddles
    this.addListener(this.q('#btn-shift-down'), 'pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.input.triggerShift(-1);
    });
    this.addListener(this.q('#btn-shift-up'), 'pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.input.triggerShift(1);
    });

    // 6. Multi-Touch Analog Steering Slider
    this.bindSteerSlider();

    // 7. Multi-Touch Steering Buttons
    this.bindSteerButtons();

    // 8. Multi-Touch Progressive Gas & Brake Pedals + Handbrake
    this.bindPedal(this.gasPedalEl, this.gasFillEl, this.gasState, (v) =>
      this.input.setTouchThrottle(v)
    );
    this.bindPedal(this.brakePedalEl, this.brakeFillEl, this.brakeState, (v) =>
      this.input.setTouchBrake(v)
    );
    this.bindHandbrake();
  }

  private bindSteerSlider(): void {
    const updateFromClientX = (clientX: number): void => {
      const rect = this.steerSliderEl.getBoundingClientRect();
      if (rect.width <= 0) return;
      const raw = clamp(((clientX - rect.left) / rect.width) * 2 - 1, -1, 1);
      const deadzone = 0.06;
      const val =
        Math.abs(raw) < deadzone
          ? 0
          : Math.sign(raw) * ((Math.abs(raw) - deadzone) / (1 - deadzone));

      this.input.setTouchSteer(val);
      this.renderSliderVisual(val);
    };

    const releaseSlider = (e: PointerEvent): void => {
      if (this.steerPointerId !== e.pointerId) return;
      safeReleaseCapture(this.steerSliderEl, e.pointerId);
      this.steerPointerId = null;
      this.steerSliderEl.classList.remove('is-active');
      this.input.setTouchSteer(0);
      this.renderSliderVisual(0);
    };

    this.addListener(this.steerSliderEl, 'pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.steerPointerId = e.pointerId;
      safeSetCapture(this.steerSliderEl, e.pointerId);
      this.steerSliderEl.classList.add('is-active');
      updateFromClientX(e.clientX);
    });

    this.addListener(this.steerSliderEl, 'pointermove', (e) => {
      if (this.steerPointerId !== e.pointerId) return;
      e.preventDefault();
      updateFromClientX(e.clientX);
    });

    this.addListener(this.steerSliderEl, 'pointerup', releaseSlider);
    this.addListener(this.steerSliderEl, 'pointercancel', releaseSlider);
    this.addListener(this.steerSliderEl, 'lostpointercapture', releaseSlider);
  }

  private renderSliderVisual(val: number): void {
    const knobLeftPct = 50 + val * 39;
    this.sliderKnobEl.style.left = `${knobLeftPct.toFixed(2)}%`;

    const absPct = Math.abs(val) * 50;
    if (val >= 0) {
      this.sliderFillEl.style.left = '50%';
      this.sliderFillEl.style.width = `${absPct.toFixed(2)}%`;
    } else {
      this.sliderFillEl.style.left = `${(50 - absPct).toFixed(2)}%`;
      this.sliderFillEl.style.width = `${absPct.toFixed(2)}%`;
    }
    this.steerSliderEl.setAttribute('aria-valuenow', String(Math.round(val * 100)));
  }

  private bindSteerButtons(): void {
    const syncButtons = (): void => {
      const dir =
        (this.rightSteerPointerId !== null ? 1 : 0) -
        (this.leftSteerPointerId !== null ? 1 : 0);
      this.input.setTouchSteer(dir);
    };

    const bindOne = (
      btn: HTMLButtonElement,
      getId: () => number | null,
      setId: (id: number | null) => void
    ): void => {
      const release = (e: PointerEvent): void => {
        if (getId() !== e.pointerId) return;
        safeReleaseCapture(btn, e.pointerId);
        setId(null);
        btn.classList.remove('is-active');
        syncButtons();
      };

      this.addListener(btn, 'pointerdown', (e) => {
        e.preventDefault();
        e.stopPropagation();
        setId(e.pointerId);
        safeSetCapture(btn, e.pointerId);
        btn.classList.add('is-active');
        syncButtons();
      });
      this.addListener(btn, 'pointerup', release);
      this.addListener(btn, 'pointercancel', release);
      this.addListener(btn, 'lostpointercapture', release);
    };

    bindOne(
      this.steerLeftBtnEl,
      () => this.leftSteerPointerId,
      (id) => {
        this.leftSteerPointerId = id;
      }
    );
    bindOne(
      this.steerRightBtnEl,
      () => this.rightSteerPointerId,
      (id) => {
        this.rightSteerPointerId = id;
      }
    );
  }

  private bindPedal(
    el: HTMLElement,
    fillEl: HTMLElement,
    state: PedalState,
    applyValue: (v: number) => void
  ): void {
    const calcHeightVal = (clientY: number): number => {
      const rect = el.getBoundingClientRect();
      if (rect.height <= 0) return 1;
      return clamp(1 - (clientY - rect.top) / rect.height, 0.08, 1.0);
    };

    const release = (e: PointerEvent): void => {
      if (state.pointerId !== e.pointerId) return;
      safeReleaseCapture(el, e.pointerId);
      state.pointerId = null;
      state.analogMode = false;
      state.currentValue = 0;
      el.classList.remove('is-active');
      fillEl.style.height = '0%';
      applyValue(0);
    };

    this.addListener(el, 'pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      state.pointerId = e.pointerId;
      state.startY = e.clientY;
      state.analogMode = false;
      state.startTimeMs = performance.now();
      const posVal = calcHeightVal(e.clientY);
      state.baseValue = Math.max(0.55, posVal);
      state.currentValue = state.baseValue;

      safeSetCapture(el, e.pointerId);
      el.classList.add('is-active');
      fillEl.style.height = `${Math.round(state.currentValue * 100)}%`;
      applyValue(state.currentValue);
    });

    this.addListener(el, 'pointermove', (e) => {
      if (state.pointerId !== e.pointerId) return;
      e.preventDefault();
      if (!state.analogMode && Math.abs(e.clientY - state.startY) > 8) {
        state.analogMode = true;
      }
      if (state.analogMode) {
        state.currentValue = calcHeightVal(e.clientY);
        fillEl.style.height = `${Math.round(state.currentValue * 100)}%`;
        applyValue(state.currentValue);
      }
    });

    this.addListener(el, 'pointerup', release);
    this.addListener(el, 'pointercancel', release);
    this.addListener(el, 'lostpointercapture', release);
  }

  private bindHandbrake(): void {
    const release = (e: PointerEvent): void => {
      if (this.handbrakePointerId !== e.pointerId) return;
      safeReleaseCapture(this.hbBtnEl, e.pointerId);
      this.handbrakePointerId = null;
      this.hbBtnEl.classList.remove('is-active');
      this.input.setTouchHandbrake(false);
    };

    this.addListener(this.hbBtnEl, 'pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.handbrakePointerId = e.pointerId;
      safeSetCapture(this.hbBtnEl, e.pointerId);
      this.hbBtnEl.classList.add('is-active');
      this.input.setTouchHandbrake(true);
    });

    this.addListener(this.hbBtnEl, 'pointerup', release);
    this.addListener(this.hbBtnEl, 'pointercancel', release);
    this.addListener(this.hbBtnEl, 'lostpointercapture', release);
  }

  private setDrawerOpen(open: boolean): void {
    this.drawerOpen = open;
    this.drawerEl.classList.toggle('open', open);
    this.drawerBackdropEl.classList.toggle('open', open);
    this.callbacks.onDrawerToggle?.(open);
  }

  private updateProgressiveHoldPedals(): void {
    const now = performance.now();

    const stepPedal = (
      state: PedalState,
      fillEl: HTMLElement,
      apply: (v: number) => void
    ): void => {
      if (state.pointerId === null || state.analogMode) return;
      const elapsedSec = (now - state.startTimeMs) / 1000;
      const rampT = clamp(elapsedSec / 0.24, 0, 1);
      const nextVal = state.baseValue + (1.0 - state.baseValue) * rampT;
      if (Math.abs(nextVal - state.currentValue) > 0.005) {
        state.currentValue = nextVal;
        fillEl.style.height = `${Math.round(nextVal * 100)}%`;
        apply(nextVal);
      }
    };

    stepPedal(this.gasState, this.gasFillEl, (v) => this.input.setTouchThrottle(v));
    stepPedal(this.brakeState, this.brakeFillEl, (v) => this.input.setTouchBrake(v));
  }

  public updateTelemetry(
    telemetry: VehicleTelemetry,
    settings: GameSettings,
    tourStageLabel?: string
  ): void {
    this.updateProgressiveHoldPedals();

    // 1. Speedometer (integer MPH, tabular)
    const speedInt = Math.max(0, Math.round(telemetry.speedMph));
    if (speedInt !== this.lastSpeedInt) {
      this.lastSpeedInt = speedInt;
      this.speedNumEl.textContent = String(speedInt);
    }

    // 2. Gear indicator
    if (telemetry.gear !== this.lastGear) {
      this.lastGear = telemetry.gear;
      this.gearBadgeEl.textContent =
        telemetry.gear < 0 ? 'R' : telemetry.gear === 0 ? 'N' : String(telemetry.gear);
    }

    // 3. Sweeping SVG Tachometer Arc
    const maxRpm = Math.max(1000, telemetry.redlineRpm * 1.04);
    const rpmFrac = clamp(telemetry.rpm / maxRpm, 0.03, 1.0);
    this.tachFillEl.style.strokeDashoffset = (100 - rpmFrac * 100).toFixed(2);
    if (rpmFrac >= 0.9) {
      this.tachFillEl.style.stroke = '#ef4444';
      this.tachFillEl.style.filter = 'drop-shadow(0 0 6px rgba(239, 68, 68, 0.75))';
    } else if (rpmFrac >= 0.76) {
      this.tachFillEl.style.stroke = '#f59e0b';
      this.tachFillEl.style.filter = 'drop-shadow(0 0 5px rgba(245, 158, 11, 0.55))';
    } else {
      this.tachFillEl.style.stroke = '#f8fafc';
      this.tachFillEl.style.filter = 'none';
    }

    // 4. Live G-Force Ball
    const gScale = 1.45;
    let gx = clamp(telemetry.lateralG / gScale, -1, 1);
    let gy = clamp(-telemetry.longitudinalG / gScale, -1, 1);
    const gMag = Math.hypot(gx, gy);
    if (gMag > 1) {
      gx /= gMag;
      gy /= gMag;
    }
    const px = gx * 14;
    const py = gy * 14;
    this.gballDotEl.style.transform = `translate(calc(-50% + ${px.toFixed(1)}px), calc(-50% + ${py.toFixed(1)}px))`;
    const totalG = Math.hypot(telemetry.lateralG, telemetry.longitudinalG);
    this.gballTextEl.textContent = `${totalG.toFixed(1)}G`;

    // 5. 4-Wheel Suspension Travel & Grip Bars
    for (let i = 0; i < 4; i++) {
      const w = telemetry.wheels[i];
      const bar = this.suspBarEls[i];
      const pct = clamp(w.compression, 0.08, 1.0) * 100;
      bar.style.height = `${pct.toFixed(0)}%`;
      if (w.skidIntensity > 0.56) {
        bar.style.background = '#ef4444';
      } else if (w.skidIntensity > 0.26) {
        bar.style.background = '#f59e0b';
      } else {
        bar.style.background = '#e2e8f0';
      }
    }

    // 6. Status micro-flags (ABS, TCS, DRIFT, SURFACE / TUNNEL)
    this.flagAbsEl.className = `ac-flag${telemetry.absActive ? ' on-red' : ''}`;
    this.flagTcsEl.className = `ac-flag${telemetry.tcsActive ? ' on-amber' : ''}`;
    this.flagDriftEl.className = `ac-flag${telemetry.isDrifting ? ' on-amber' : ''}`;

    if (telemetry.inTunnel) {
      this.flagSurfaceEl.textContent = 'TUN';
      this.flagSurfaceEl.className = 'ac-flag on-amber';
    } else if (telemetry.surface === 'damp') {
      this.flagSurfaceEl.textContent = 'WET';
      this.flagSurfaceEl.className = 'ac-flag on-ice';
    } else if (telemetry.surface === 'gravel') {
      this.flagSurfaceEl.textContent = 'GRV';
      this.flagSurfaceEl.className = 'ac-flag on-red';
    } else {
      this.flagSurfaceEl.textContent = 'DRY';
      this.flagSurfaceEl.className = 'ac-flag';
    }

    // 7. Route Progress, Distance & Tour Stage Badge
    this.progressFillEl.style.width = `${clamp(telemetry.progress01 * 100, 0, 100).toFixed(1)}%`;
    this.distanceTextEl.textContent = `${telemetry.distanceKm.toFixed(1)} km`;

    if (tourStageLabel) {
      this.tourBadgeEl.textContent = tourStageLabel;
      this.tourBadgeEl.classList.add('visible');
    } else {
      this.tourBadgeEl.classList.remove('visible');
    }

    // 8. Mirror keyboard pedals visually when touch isn't holding them
    if (this.gasState.pointerId === null) {
      this.gasFillEl.style.height = `${Math.round(clamp(telemetry.throttle, 0, 1) * 100)}%`;
      this.gasPedalEl.classList.toggle('is-active', telemetry.throttle > 0.05);
    }
    if (this.brakeState.pointerId === null) {
      this.brakeFillEl.style.height = `${Math.round(clamp(telemetry.brake, 0, 1) * 100)}%`;
      this.brakePedalEl.classList.toggle('is-active', telemetry.brake > 0.05);
    }

    // 9. Gyro horizon indicator update
    if (settings.controlScheme === 'gyro') {
      const steer = this.input.getGyroSteer();
      const deg = steer * 24;
      this.gyroBarEl.style.transform = `rotate(${deg.toFixed(1)}deg)`;
      this.gyroLabelEl.textContent = this.input.isGyroActive()
        ? `GYRO ${Math.round(steer * 100)}%`
        : 'TILT TO STEER';
    }

    // 10. Throttled FPS / Quality dot update (~4 Hz)
    const now = performance.now();
    if (now - this.lastFpsUpdate > 250) {
      this.lastFpsUpdate = now;
      this.fpsTextEl.textContent = String(Math.round(settings.fpsEstimate));
      this.qualityDotEl.dataset.tier = settings.qualityTier;
    }
  }

  public showToast(title: string, subtitle?: string): void {
    this.toastTitleEl.textContent = title;
    this.toastSubEl.textContent = subtitle ?? '';
    this.toastSubEl.style.display = subtitle ? 'block' : 'none';
    this.toastEl.classList.add('visible');

    if (this.toastTimer !== null) {
      window.clearTimeout(this.toastTimer);
    }
    this.toastTimer = window.setTimeout(() => {
      this.toastEl.classList.remove('visible');
      this.toastTimer = null;
    }, 2600);
  }

  public syncSettings(settings: GameSettings): void {
    const route = ROUTES[settings.routeId];
    this.routeNameEl.textContent = route.shortName;
    this.camTagEl.textContent = CAMERA_SHORT_LABEL[settings.cameraMode];
    this.qualityDotEl.dataset.tier = settings.qualityTier;
    this.steerZoneEl.dataset.scheme = settings.controlScheme;
    this.clusterEl.classList.toggle('is-manual', settings.transmission === 'manual');
    this.photoBtnEl.classList.toggle('is-active', settings.cameraMode === 'photo');

    // Mute icon state
    this.muteBtnEl.classList.toggle('is-active', settings.muted);
    this.muteIconEl.innerHTML = settings.muted
      ? '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/>'
      : '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>';

    // Volume slider
    const volPct = Math.round(clamp(settings.volume, 0, 1) * 100);
    this.volumeInputEl.value = String(volPct);
    this.volumePctEl.textContent = `${volPct}%`;

    // Sync selected chips & buttons
    const markSelected = (selector: string, attr: string, expected: string): void => {
      this.container.querySelectorAll<HTMLElement>(selector).forEach((el) => {
        el.classList.toggle('is-selected', el.dataset[attr] === expected);
      });
    };

    markSelected('[data-splash-route]', 'splashRoute', settings.routeId);
    markSelected('[data-splash-car]', 'splashCar', settings.carId);
    markSelected('[data-drawer-route]', 'drawerRoute', settings.routeId);
    markSelected('[data-drawer-car]', 'drawerCar', settings.carId);
    markSelected('[data-drawer-tod]', 'drawerTod', settings.timeOfDay);
    markSelected('[data-photo-tod]', 'photoTod', settings.timeOfDay);
    markSelected('[data-drawer-assist]', 'drawerAssist', settings.assistMode);
    markSelected('[data-drawer-control]', 'drawerControl', settings.controlScheme);
    markSelected('[data-drawer-trans]', 'drawerTrans', settings.transmission);
    markSelected('[data-drawer-traffic]', 'drawerTraffic', settings.trafficDensity);

    // Ensure photo mode class stays aligned with atmosphere preset existence
    void ATMOSPHERE_PRESETS[settings.timeOfDay];
  }

  public setPhotoMode(active: boolean): void {
    this.photoMode = active;
    this.rootEl.classList.toggle('is-photo-mode', active);
    this.photoBtnEl.classList.toggle('is-active', active);
    if (active) {
      this.setDrawerOpen(false);
      // Release any active touch controls cleanly when entering photo mode
      this.steerPointerId = null;
      this.leftSteerPointerId = null;
      this.rightSteerPointerId = null;
      this.handbrakePointerId = null;
      this.gasState.pointerId = null;
      this.brakeState.pointerId = null;
      this.input.setTouchSteer(0);
      this.input.setTouchThrottle(0);
      this.input.setTouchBrake(0);
      this.input.setTouchHandbrake(false);
      this.renderSliderVisual(0);
    }
  }

  public dispose(): void {
    if (this.toastTimer !== null) {
      window.clearTimeout(this.toastTimer);
      this.toastTimer = null;
    }
    for (const cleanup of this.cleanups) {
      cleanup();
    }
    this.cleanups.length = 0;
    this.container.innerHTML = '';
  }
}
