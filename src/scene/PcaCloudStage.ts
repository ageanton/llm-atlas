import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { TokenizerData } from '../engine/types';
import {
  createLabelSpriteTexture,
  formatToken,
  formatTokenExplicit,
} from '../utils/math';
import { findCosineNeighbors, type PcaCloudData } from '../utils/pass2Math';

export interface PcaHoverTooltip {
  x: number;
  y: number;
  title: string;
  detail: string;
}

export interface PcaCloudSnapshot {
  cloud: PcaCloudData | null;
  wteWeights: Float32Array | null;
  tokenizer: TokenizerData;
  dModel: number;
  focusVocabId: number;
  promptVocabIds: number[];
}

export interface PcaCloudCallbacks {
  onPickVocabId: (vocabId: number) => void;
  onHover: (tip: PcaHoverTooltip | null) => void;
}

export class PcaCloudStage {
  private readonly container: HTMLElement;
  private readonly callbacks: PcaCloudCallbacks;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2(-10, -10);
  private readonly envRT: THREE.WebGLRenderTarget;
  private readonly resizeObserver: ResizeObserver;

  private readonly root = new THREE.Group();
  private pickMesh: THREE.InstancedMesh | null = null;
  private currentSnap: PcaCloudSnapshot | null = null;

  private geometries: THREE.BufferGeometry[] = [];
  private materials: THREE.Material[] = [];
  private textures: THREE.Texture[] = [];

  private readonly defaultPos = new THREE.Vector3(4.5, 3.2, 7.2);
  private readonly defaultLook = new THREE.Vector3(0, 0.2, 0);
  private needsFlight = false;
  private isDragging = false;
  private animFrameId = 0;
  private clock = new THREE.Clock();
  private disposed = false;

  constructor(container: HTMLElement, callbacks: PcaCloudCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(
      Math.max(1, container.clientWidth),
      Math.max(1, container.clientHeight)
    );
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog('#f1f4f9', 16, 36);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
    this.scene.environment = this.envRT.texture;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(
      36,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.1,
      60
    );
    this.camera.position.copy(this.defaultPos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = true;
    this.controls.screenSpacePanning = true;
    this.controls.minDistance = 2.6;
    this.controls.maxDistance = 18;
    this.controls.target.copy(this.defaultLook);
    this.controls.addEventListener('start', () => {
      this.isDragging = true;
      this.needsFlight = false;
    });
    this.controls.addEventListener('end', () => {
      this.isDragging = false;
    });

    const hemi = new THREE.HemisphereLight('#ffffff', '#dbe4f0', 1.2);
    hemi.position.set(0, 12, 0);
    this.scene.add(hemi);

    const sun = new THREE.DirectionalLight('#fffaf2', 1.15);
    sun.position.set(7, 12, 9);
    this.scene.add(sun);

    this.scene.add(this.root);

    this.renderer.domElement.addEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.addEventListener('pointerleave', this.onPointerLeave);
    this.renderer.domElement.addEventListener('click', this.onClick);
    window.addEventListener('resize', this.onResize);
    this.resizeObserver = new ResizeObserver(() => this.onResize());
    this.resizeObserver.observe(this.container);

    this.animate();
  }

  private trackGeo<T extends THREE.BufferGeometry>(g: T): T {
    this.geometries.push(g);
    return g;
  }

  private trackMat<T extends THREE.Material>(m: T): T {
    this.materials.push(m);
    return m;
  }

  private trackTex<T extends THREE.Texture>(t: T): T {
    this.textures.push(t);
    return t;
  }

  private clear(): void {
    this.root.clear();
    this.pickMesh = null;
    for (const t of this.textures) t.dispose();
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.textures = [];
    this.geometries = [];
    this.materials = [];
  }

  private addLabel(
    primary: string,
    secondary: string | undefined,
    pos: [number, number, number],
    scale: number,
    accent: string
  ): void {
    const tex = this.trackTex(
      createLabelSpriteTexture(primary, secondary, accent, false)
    );
    const mat = this.trackMat(
      new THREE.SpriteMaterial({ map: tex, transparent: true })
    );
    const sp = new THREE.Sprite(mat);
    const aspect = secondary ? 128 / 440 : 88 / 440;
    sp.scale.set(scale, scale * aspect, 1);
    sp.position.set(pos[0], pos[1], pos[2]);
    this.root.add(sp);
  }

  resetCamera(): void {
    this.needsFlight = true;
  }

  update(snap: PcaCloudSnapshot): void {
    this.currentSnap = snap;
    this.clear();

    if (!snap.cloud || !snap.wteWeights) return;

    const { points } = snap.cloud;
    const neighbors = findCosineNeighbors(
      snap.wteWeights,
      snap.tokenizer.vocab,
      snap.dModel,
      snap.focusVocabId,
      5
    );
    const neighborMap = new Map(neighbors.map((n) => [n.id, n]));
    const promptSet = new Set(snap.promptVocabIds);

    // Subtle 3D reference axes
    const axisMat = this.trackMat(
      new THREE.LineBasicMaterial({ color: '#cbd5e1', transparent: true, opacity: 0.7 })
    );
    const drawAxis = (a: [number, number, number], b: [number, number, number]) => {
      const geo = this.trackGeo(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(...a),
          new THREE.Vector3(...b),
        ])
      );
      this.root.add(new THREE.Line(geo, axisMat));
    };
    drawAxis([-3.4, 0, 0], [3.4, 0, 0]);
    drawAxis([0, -2.4, 0], [0, 2.4, 0]);
    drawAxis([0, 0, -3.4], [0, 0, 3.4]);

    // All 512 vocabulary embeddings as pickable instanced spheres
    const sphereGeo = this.trackGeo(new THREE.SphereGeometry(0.068, 12, 12));
    const sphereMat = this.trackMat(
      new THREE.MeshStandardMaterial({ roughness: 0.34, metalness: 0.05 })
    );
    const inst = new THREE.InstancedMesh(sphereGeo, sphereMat, points.length);
    const dummy = new THREE.Object3D();
    const cMuted = new THREE.Color('#94a3b8');
    const cPrompt = new THREE.Color('#60a5fa');
    const cFocus = new THREE.Color('#1d4ed8');
    const cNeighbor = new THREE.Color('#d97706');

    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const isFocus = p.id === snap.focusVocabId;
      const isNb = neighborMap.has(p.id);
      const isPrompt = promptSet.has(p.id);
      dummy.position.set(p.x, p.y * 0.78 + 0.2, p.z);
      dummy.scale.setScalar(isFocus ? 2.8 : isNb ? 2.1 : isPrompt ? 1.4 : 0.88);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      inst.setColorAt(
        i,
        isFocus ? cFocus : isNb ? cNeighbor : isPrompt ? cPrompt : cMuted
      );
    }
    inst.instanceMatrix.needsUpdate = true;
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    this.root.add(inst);
    this.pickMesh = inst;

    // Cosine similarity connector lines + crisp labels
    const fp = points[snap.focusVocabId];
    if (fp) {
      const fPos = new THREE.Vector3(fp.x, fp.y * 0.78 + 0.2, fp.z);
      this.addLabel(
        `“${formatToken(fp.text)}”`,
        `Token #${fp.id}`,
        [fPos.x, fPos.y + 0.42, fPos.z],
        1.35,
        '#1d4ed8'
      );

      const lineMat = this.trackMat(
        new THREE.LineBasicMaterial({
          color: '#d97706',
          transparent: true,
          opacity: 0.85,
        })
      );
      for (const nb of neighbors) {
        const np = points[nb.id];
        if (!np) continue;
        const nPos = new THREE.Vector3(np.x, np.y * 0.78 + 0.2, np.z);
        const geo = this.trackGeo(
          new THREE.BufferGeometry().setFromPoints([fPos, nPos])
        );
        this.root.add(new THREE.Line(geo, lineMat));
        this.addLabel(
          `“${formatToken(np.text)}”`,
          `cos ${nb.cosine.toFixed(2)}`,
          [nPos.x, nPos.y + 0.34, nPos.z],
          1.02,
          '#b45309'
        );
      }
    }
  }

  private pickInstance(event: PointerEvent | MouseEvent): number | null {
    if (!this.pickMesh) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObject(this.pickMesh, false);
    if (hits.length > 0 && typeof hits[0].instanceId === 'number') {
      return hits[0].instanceId;
    }
    return null;
  }

  private readonly onPointerMove = (event: PointerEvent): void => {
    const id = this.pickInstance(event);
    this.renderer.domElement.style.cursor = id !== null ? 'pointer' : 'grab';
    if (id === null || !this.currentSnap?.cloud) {
      this.callbacks.onHover(null);
      return;
    }
    const pt = this.currentSnap.cloud.points[id];
    if (!pt) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.callbacks.onHover({
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
      title: `“${formatTokenExplicit(pt.text)}” · #${pt.id}`,
      detail: `||wte|| = ${pt.norm.toFixed(3)} · Click sphere for 128D neighbors`,
    });
  };

  private readonly onPointerLeave = (): void => {
    this.callbacks.onHover(null);
  };

  private readonly onClick = (event: MouseEvent): void => {
    const id = this.pickInstance(event);
    if (id !== null) this.callbacks.onPickVocabId(id);
  };

  private readonly onResize = (): void => {
    if (this.disposed) return;
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  };

  private readonly animate = (): void => {
    if (this.disposed) return;
    this.animFrameId = requestAnimationFrame(this.animate);
    const dt = Math.min(0.05, this.clock.getDelta());

    if (this.needsFlight && !this.isDragging) {
      const ease = 1 - Math.exp(-6 * dt);
      this.camera.position.lerp(this.defaultPos, ease);
      this.controls.target.lerp(this.defaultLook, ease);
      if (
        this.camera.position.distanceTo(this.defaultPos) < 0.03 &&
        this.controls.target.distanceTo(this.defaultLook) < 0.03
      ) {
        this.needsFlight = false;
      }
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.animFrameId);
    this.resizeObserver.disconnect();
    window.removeEventListener('resize', this.onResize);
    this.renderer.domElement.removeEventListener('pointermove', this.onPointerMove);
    this.renderer.domElement.removeEventListener('pointerleave', this.onPointerLeave);
    this.renderer.domElement.removeEventListener('click', this.onClick);
    this.clear();
    this.controls.dispose();
    this.envRT.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
