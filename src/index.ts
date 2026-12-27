import {
  JupyterFrontEnd,
  JupyterFrontEndPlugin
} from '@jupyterlab/application';
import { ServerConnection } from '@jupyterlab/services';
import { Widget } from '@lumino/widgets';

interface IBoxRecord {
  id: string;
  name: string;
  state: string;
  region?: string;
  gpu_label?: string;
  cores?: number;
  memory_mb?: number;
}

interface IBoxesResponse {
  boxes: IBoxRecord[];
}

interface IConnectResponse {
  box_id: string;
  kernel_name: string;
  region?: string;
}

type JsonObject = Record<string, unknown>;

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function optString(obj: JsonObject, key: string): string | undefined {
  const value = obj[key];
  return typeof value === 'string' && value.length > 0 ? value : undefined;
}

function optNumber(obj: JsonObject, key: string): number | undefined {
  const value = obj[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

/** Validate one server box record; malformed entries are dropped, not rendered. */
function parseBoxRecord(value: unknown): IBoxRecord | null {
  if (!isObject(value)) {
    return null;
  }
  const id = optString(value, 'id');
  if (id === undefined) {
    return null;
  }
  return {
    id,
    name: optString(value, 'name') ?? '',
    state: optString(value, 'state') ?? 'unknown',
    region: optString(value, 'region'),
    gpu_label: optString(value, 'gpu_label'),
    cores: optNumber(value, 'cores'),
    memory_mb: optNumber(value, 'memory_mb')
  };
}

function parseBoxesResponse(data: unknown): IBoxesResponse {
  if (!isObject(data) || !Array.isArray(data.boxes)) {
    throw new Error('Unexpected response from /rsibox/boxes');
  }
  const boxes: IBoxRecord[] = [];
  for (const item of data.boxes as unknown[]) {
    const box = parseBoxRecord(item);
    if (box !== null) {
      boxes.push(box);
    }
  }
  return { boxes };
}

function parseConnectResponse(data: unknown): IConnectResponse {
  const boxId = isObject(data) ? optString(data, 'box_id') : undefined;
  const kernelName = isObject(data) ? optString(data, 'kernel_name') : undefined;
  if (!isObject(data) || boxId === undefined || kernelName === undefined) {
    throw new Error('Unexpected response from /rsibox/connect');
  }
  return {
    box_id: boxId,
    kernel_name: kernelName,
    region: optString(data, 'region')
  };
}

type StatusTone = 'idle' | 'attached' | 'busy' | 'error';

const PENDING_STATES = new Set([
  'requested',
  'queued',
  'scheduled',
  'starting',
  'pending',
  'provisioning',
  'creating'
]);

function isAttachableState(state: string): boolean {
  const normalized = state.trim().toLowerCase();
  return normalized === 'running' || PENDING_STATES.has(normalized);
}

function stateBadgeClass(state: string): string {
  const normalized = state.trim().toLowerCase();
  if (normalized === 'running') {
    return 'rsibox-badge rsibox-badge-running';
  }
  if (PENDING_STATES.has(normalized)) {
    return 'rsibox-badge rsibox-badge-pending';
  }
  if (
    normalized === 'failed' ||
    normalized === 'error' ||
    normalized === 'stopped' ||
    normalized === 'terminated'
  ) {
    return 'rsibox-badge rsibox-badge-error';
  }
  return 'rsibox-badge';
}

function formatBoxCount(count: number): string {
  return count === 1 ? '1 box' : `${count} boxes`;
}

function formatResources(box: IBoxRecord): string {
  const parts: string[] = [];
  if (typeof box.cores === 'number' && box.cores > 0) {
    parts.push(`${box.cores} vCPU`);
  }
  if (typeof box.memory_mb === 'number' && box.memory_mb > 0) {
    const gb = box.memory_mb / 1024;
    parts.push(Number.isInteger(gb) ? `${gb} GB` : `${gb.toFixed(1)} GB`);
  }
  return parts.join(' · ');
}

async function requestAPI(
  endPoint: string,
  init: RequestInit = {}
): Promise<unknown> {
  const settings = ServerConnection.makeSettings();
  const url = `${settings.baseUrl.replace(/\/$/, '')}/${endPoint.replace(/^\//, '')}`;
  const response = await ServerConnection.makeRequest(url, init, settings);
  const raw = await response.text();
  let data: unknown = {};
  if (raw.length > 0) {
    try {
      data = JSON.parse(raw) as unknown;
    } catch {
      data = {};
    }
  }
  if (!response.ok) {
    // `/rsibox/*` handlers report `error`; Jupyter Server's APIHandler reports
    // `message` (e.g. for 400/403 raised via tornado.web.HTTPError).
    const detail = isObject(data)
      ? (optString(data, 'error') ?? optString(data, 'message'))
      : undefined;
    throw new Error(detail ?? `Request failed with status ${response.status}`);
  }
  return data;
}

class RSIBoxSidebarWidget extends Widget {
  private readonly listEl: HTMLDivElement;
  private readonly statusEl: HTMLDivElement;
  private readonly statusTextEl: HTMLSpanElement;
  private readonly statusCountEl: HTMLSpanElement;
  private readonly refreshBtn: HTMLButtonElement;
  private readonly createBtn: HTMLButtonElement;
  private busy = false;
  private boxes: IBoxRecord[] = [];
  private attachedBoxId: string | null = null;
  private attachedRegion: string | null = null;

  constructor(private readonly app: JupyterFrontEnd) {
    super();
    this.id = 'rsibox-jupyter-sidebar';
    this.title.label = 'RSIBox';
    this.title.caption = 'RSIBox GPU Sandboxes';
    this.title.closable = false;
    this.addClass('rsibox-sidebar');

    const header = document.createElement('div');
    header.className = 'rsibox-header';

    const title = document.createElement('h3');
    title.className = 'rsibox-title';
    title.textContent = 'RSIBox Sandboxes';

    const actions = document.createElement('div');
    actions.className = 'rsibox-actions';

    this.refreshBtn = document.createElement('button');
    this.refreshBtn.type = 'button';
    this.refreshBtn.className = 'rsibox-btn rsibox-btn-ghost';
    this.refreshBtn.textContent = 'Refresh';
    this.refreshBtn.addEventListener('click', () => {
      void this.refresh();
    });

    this.createBtn = document.createElement('button');
    this.createBtn.type = 'button';
    this.createBtn.className = 'rsibox-btn rsibox-btn-primary';
    this.createBtn.textContent = '+ GPU Box';
    this.createBtn.addEventListener('click', () => {
      void this.connectBox(undefined, 'class=cuda:1');
    });

    actions.appendChild(this.refreshBtn);
    actions.appendChild(this.createBtn);
    header.appendChild(title);
    header.appendChild(actions);

    this.statusEl = document.createElement('div');
    this.statusEl.className = 'rsibox-status';
    this.statusEl.dataset.tone = 'idle';

    const statusMain = document.createElement('span');
    statusMain.className = 'rsibox-status-main';

    const statusDot = document.createElement('span');
    statusDot.className = 'rsibox-status-dot';
    statusDot.setAttribute('aria-hidden', 'true');

    this.statusTextEl = document.createElement('span');
    this.statusTextEl.className = 'rsibox-status-text';
    this.statusTextEl.textContent = 'Ready';

    statusMain.appendChild(statusDot);
    statusMain.appendChild(this.statusTextEl);

    this.statusCountEl = document.createElement('span');
    this.statusCountEl.className = 'rsibox-status-count';

    this.statusEl.appendChild(statusMain);
    this.statusEl.appendChild(this.statusCountEl);

    this.listEl = document.createElement('div');
    this.listEl.className = 'rsibox-list';

    this.node.appendChild(header);
    this.node.appendChild(this.statusEl);
    this.node.appendChild(this.listEl);
  }

  private setStatus(tone: StatusTone, text: string, tooltip?: string): void {
    this.statusEl.dataset.tone = tone;
    this.statusTextEl.textContent = text;
    this.statusEl.title = tooltip ?? text;
  }

  private setBusy(busy: boolean, statusText?: string): void {
    this.busy = busy;
    this.refreshBtn.disabled = busy;
    this.createBtn.disabled = busy;
    const actionBtns = this.listEl.querySelectorAll<HTMLButtonElement>(
      '.rsibox-card-action'
    );
    actionBtns.forEach(btn => {
      btn.disabled = busy;
    });
    if (statusText !== undefined) {
      this.setStatus(busy ? 'busy' : 'idle', statusText);
    }
  }

  private updateIdleStatus(): void {
    this.statusCountEl.textContent = formatBoxCount(this.boxes.length);
    if (this.attachedBoxId) {
      const attached = this.boxes.find(b => b.id === this.attachedBoxId);
      const label = attached?.name || this.attachedBoxId;
      const region = attached?.region || this.attachedRegion;
      const tooltip = region
        ? `Attached: ${label} (${this.attachedBoxId}, ${region})`
        : `Attached: ${label} (${this.attachedBoxId})`;
      this.setStatus('attached', `Attached · ${label}`, tooltip);
      return;
    }
    this.setStatus(
      'idle',
      this.boxes.length === 0 ? 'No active sandboxes' : 'Ready'
    );
  }

  private isWidgetDisposed(): boolean {
    return this.isDisposed;
  }

  async refresh(): Promise<void> {
    if (this.busy || this.isWidgetDisposed()) {
      return;
    }
    this.setBusy(true, 'Loading sandboxes…');
    try {
      const data = parseBoxesResponse(await requestAPI('rsibox/boxes'));
      if (this.isWidgetDisposed()) {
        return;
      }
      this.boxes = data.boxes;
      if (
        this.attachedBoxId &&
        !this.boxes.some(
          box => box.id === this.attachedBoxId && isAttachableState(box.state)
        )
      ) {
        this.attachedBoxId = null;
        this.attachedRegion = null;
      }
      this.renderBoxes(this.boxes);
      this.setBusy(false);
      this.updateIdleStatus();
    } catch (err) {
      if (this.isWidgetDisposed()) {
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      this.setBusy(false);
      this.setStatus('error', `Error: ${msg}`, msg);
    }
  }

  private async connectBox(
    boxId?: string,
    accelerator?: string
  ): Promise<void> {
    if (this.busy || this.isWidgetDisposed()) {
      return;
    }
    const label = boxId ? 'Attaching…' : 'Creating GPU box…';
    this.setBusy(true, label);
    try {
      const body: Record<string, unknown> = {};
      if (boxId) {
        body.box_id = boxId;
      } else if (accelerator) {
        body.accelerator = accelerator;
      }
      const res = parseConnectResponse(
        await requestAPI('rsibox/connect', {
          method: 'POST',
          body: JSON.stringify(body)
        })
      );
      if (this.isWidgetDisposed()) {
        return;
      }
      this.attachedBoxId = res.box_id;
      this.attachedRegion = res.region ?? null;
      if (this.boxes.length > 0) {
        this.renderBoxes(this.boxes);
      }
      if (this.app.commands.hasCommand('notebook:create-new')) {
        this.setStatus('busy', 'Opening notebook…');
        await this.app.serviceManager.kernelspecs.refreshSpecs();
        if (this.isWidgetDisposed()) {
          return;
        }
        await this.app.commands.execute('notebook:create-new', {
          kernelName: res.kernel_name
        });
        if (this.isWidgetDisposed()) {
          return;
        }
      }
      this.setBusy(false);
      this.updateIdleStatus();
      await this.refresh();
    } catch (err) {
      if (this.isWidgetDisposed()) {
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      this.setBusy(false);
      this.setStatus('error', `Connect failed: ${msg}`, msg);
    }
  }

  private renderBoxes(boxes: IBoxRecord[]): void {
    this.listEl.replaceChildren();
    if (boxes.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'rsibox-empty';
      empty.textContent =
        'No RSIBox sandboxes found. Click "+ GPU Box" to start one.';
      this.listEl.appendChild(empty);
      return;
    }

    for (const box of boxes) {
      const attachable = isAttachableState(box.state);
      const isAttached = attachable && this.attachedBoxId === box.id;

      const card = document.createElement('div');
      card.className = isAttached
        ? 'rsibox-card rsibox-card-attached'
        : 'rsibox-card';

      const top = document.createElement('div');
      top.className = 'rsibox-card-top';

      const name = document.createElement('span');
      name.className = 'rsibox-card-name';
      name.textContent = box.name || box.id;
      name.title = `${box.name || box.id} (${box.id})`;

      top.appendChild(name);

      if (attachable) {
        const attachBtn = document.createElement('button');
        attachBtn.type = 'button';
        attachBtn.disabled = this.busy;
        if (isAttached) {
          attachBtn.className =
            'rsibox-btn rsibox-btn-attached rsibox-card-action';
          attachBtn.textContent = 'Attached ✓';
          attachBtn.setAttribute('aria-pressed', 'true');
          attachBtn.title =
            'Attached — click to open a new notebook on this sandbox';
        } else {
          attachBtn.className = 'rsibox-btn rsibox-card-action';
          attachBtn.textContent = 'Attach';
          attachBtn.setAttribute('aria-pressed', 'false');
          attachBtn.title = 'Attach to this sandbox';
        }
        attachBtn.addEventListener('click', () => {
          void this.connectBox(box.id);
        });
        top.appendChild(attachBtn);
      }

      const badges = document.createElement('div');
      badges.className = 'rsibox-badges';

      const stateBadge = document.createElement('span');
      stateBadge.className = stateBadgeClass(box.state);
      stateBadge.textContent = box.state;
      badges.appendChild(stateBadge);

      const hwBadge = document.createElement('span');
      hwBadge.className = box.gpu_label
        ? 'rsibox-badge rsibox-badge-gpu'
        : 'rsibox-badge rsibox-badge-cpu';
      hwBadge.textContent = box.gpu_label || 'CPU';
      badges.appendChild(hwBadge);

      if (box.region) {
        const regionBadge = document.createElement('span');
        regionBadge.className = 'rsibox-badge rsibox-badge-region';
        regionBadge.textContent = box.region;
        badges.appendChild(regionBadge);
      }

      const meta = document.createElement('div');
      meta.className = 'rsibox-card-meta';

      const idSpan = document.createElement('span');
      idSpan.className = 'rsibox-card-id';
      idSpan.textContent = box.id;
      idSpan.title = box.id;
      meta.appendChild(idSpan);

      const resources = formatResources(box);
      if (resources) {
        const resSpan = document.createElement('span');
        resSpan.className = 'rsibox-card-resources';
        resSpan.textContent = resources;
        meta.appendChild(resSpan);
      }

      card.appendChild(top);
      card.appendChild(badges);
      card.appendChild(meta);
      this.listEl.appendChild(card);
    }
  }
}

const plugin: JupyterFrontEndPlugin<void> = {
  id: '@rsibox/jupyter:plugin',
  description: 'RSIBox GPU Sandbox sidebar and remote kernel launcher.',
  autoStart: true,
  activate: (app: JupyterFrontEnd) => {
    const widget = new RSIBoxSidebarWidget(app);
    app.shell.add(widget, 'left', { rank: 600 });
    void widget.refresh();
  }
};

export default plugin;
