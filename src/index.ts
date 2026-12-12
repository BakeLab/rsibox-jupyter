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

type StatusTone = 'idle' | 'busy' | 'error';

function stateBadgeClass(state: string): string {
  const normalized = state.trim().toLowerCase();
  if (normalized === 'running') {
    return 'rsibox-badge rsibox-badge-running';
  }
  if (
    normalized === 'starting' ||
    normalized === 'pending' ||
    normalized === 'provisioning' ||
    normalized === 'creating'
  ) {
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
  private readonly refreshBtn: HTMLButtonElement;
  private readonly boxInput: HTMLInputElement;
  private readonly viewBtn: HTMLButtonElement;
  private selectedId = '';
  private requestVersion = 0;
  private busy = false;

  constructor() {
    super();
    this.id = 'rsibox-jupyter-sidebar';
    this.title.label = 'RSIBox';
    this.title.caption = 'RSIBox sandbox status';
    this.title.closable = false;
    this.addClass('rsibox-sidebar');

    const header = document.createElement('div');
    header.className = 'rsibox-header';

    const title = document.createElement('h3');
    title.className = 'rsibox-title';
    title.textContent = 'RSIBox Sandbox';

    const actions = document.createElement('div');
    actions.className = 'rsibox-actions';

    this.refreshBtn = document.createElement('button');
    this.refreshBtn.type = 'button';
    this.refreshBtn.className = 'rsibox-btn rsibox-btn-ghost';
    this.refreshBtn.textContent = 'Refresh';
    this.refreshBtn.addEventListener('click', () => {
      void this.refresh();
    });

    actions.appendChild(this.refreshBtn);
    header.appendChild(title);
    header.appendChild(actions);

    const selection = document.createElement('form');
    selection.className = 'rsibox-selection';
    const label = document.createElement('label');
    label.textContent = 'Sandbox ID';
    label.htmlFor = 'rsibox-sandbox-id';
    this.boxInput = document.createElement('input');
    this.boxInput.id = label.htmlFor;
    this.boxInput.type = 'text';
    this.boxInput.placeholder = 'Enter a sandbox ID';
    this.boxInput.autocomplete = 'off';
    this.boxInput.spellcheck = false;
    this.boxInput.addEventListener('input', () => {
      this.clearResult();
    });
    this.viewBtn = document.createElement('button');
    this.viewBtn.type = 'submit';
    this.viewBtn.className = 'rsibox-btn rsibox-btn-primary';
    this.viewBtn.textContent = 'View';
    const clearBtn = document.createElement('button');
    clearBtn.type = 'button';
    clearBtn.className = 'rsibox-btn rsibox-btn-ghost';
    clearBtn.textContent = 'Clear';
    clearBtn.addEventListener('click', () => {
      this.boxInput.value = '';
      this.clearResult();
    });
    const selectionActions = document.createElement('div');
    selectionActions.className = 'rsibox-actions';
    selectionActions.append(this.viewBtn, clearBtn);
    selection.append(label, this.boxInput, selectionActions);
    selection.addEventListener('submit', event => {
      event.preventDefault();
      this.selectedId = this.boxInput.value.trim();
      void this.refresh();
    });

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

    this.statusEl.appendChild(statusMain);

    this.listEl = document.createElement('div');
    this.listEl.className = 'rsibox-list';

    this.node.appendChild(header);
    this.node.appendChild(selection);
    this.node.appendChild(this.statusEl);
    this.node.appendChild(this.listEl);
    this.clearResult();
  }

  private setStatus(tone: StatusTone, text: string, tooltip?: string): void {
    this.statusEl.dataset.tone = tone;
    this.statusTextEl.textContent = text;
    this.statusEl.title = tooltip ?? text;
  }

  private setBusy(busy: boolean, statusText?: string): void {
    this.busy = busy;
    this.refreshBtn.disabled = busy || !this.selectedId;
    this.viewBtn.disabled = busy || !this.boxInput.value.trim();
    if (statusText !== undefined) {
      this.setStatus(busy ? 'busy' : 'idle', statusText);
    }
  }

  private clearResult(): void {
    ++this.requestVersion;
    this.selectedId = '';
    this.renderBoxes([]);
    this.setBusy(false, 'No sandbox selected');
  }

  async refresh(): Promise<void> {
    if (this.busy || !this.selectedId) {
      return;
    }
    const version = ++this.requestVersion;
    this.listEl.replaceChildren();
    this.setBusy(true, 'Loading sandbox…');
    try {
      const data = parseBoxesResponse(
        await requestAPI(`rsibox/boxes?box_id=${encodeURIComponent(this.selectedId)}`)
      );
      if (version !== this.requestVersion) {
        return;
      }
      this.renderBoxes(data.boxes);
      this.setBusy(false, 'Ready');
    } catch (err) {
      if (version !== this.requestVersion) {
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      this.listEl.replaceChildren();
      this.setBusy(false);
      this.setStatus('error', `Error: ${msg}`, msg);
    }
  }

  private renderBoxes(boxes: IBoxRecord[]): void {
    this.listEl.replaceChildren();
    if (boxes.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'rsibox-empty';
      empty.textContent =
        'Enter the sandbox ID you use for this notebook to view its status.';
      this.listEl.appendChild(empty);
      return;
    }

    for (const box of boxes) {
      const card = document.createElement('div');
      card.className = 'rsibox-card';

      const top = document.createElement('div');
      top.className = 'rsibox-card-top';

      const name = document.createElement('span');
      name.className = 'rsibox-card-name';
      name.textContent = box.name || box.id;
      name.title = `${box.name || box.id} (${box.id})`;

      top.appendChild(name);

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
  description: 'RSIBox sandbox status and resources sidebar.',
  autoStart: true,
  activate: (app: JupyterFrontEnd) => {
    const widget = new RSIBoxSidebarWidget();
    app.shell.add(widget, 'left', { rank: 600 });
  }
};

export default plugin;
