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
  region?: string;
  created?: boolean;
  workspace?: string;
}

async function requestAPI<T>(
  endPoint: string,
  init: RequestInit = {}
): Promise<T> {
  const settings = ServerConnection.makeSettings();
  const url = `${settings.baseUrl.replace(/\/$/, '')}/${endPoint.replace(/^\//, '')}`;
  const response = await ServerConnection.makeRequest(url, init, settings);
  const raw = await response.text();
  let data: unknown = {};
  if (raw.length > 0) {
    try {
      data = JSON.parse(raw);
    } catch {
      data = { message: raw };
    }
  }
  if (!response.ok) {
    const errMsg =
      typeof data === 'object' && data !== null && 'error' in data
        ? String((data as { error: unknown }).error)
        : `Request failed with status ${response.status}`;
    throw new Error(errMsg);
  }
  return data as T;
}

class RSIBoxSidebarWidget extends Widget {
  private readonly listEl: HTMLDivElement;
  private readonly statusEl: HTMLDivElement;
  private readonly refreshBtn: HTMLButtonElement;
  private readonly createBtn: HTMLButtonElement;
  private busy = false;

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
    this.refreshBtn.className = 'rsibox-btn';
    this.refreshBtn.textContent = 'Refresh';
    this.refreshBtn.addEventListener('click', () => {
      void this.refresh();
    });

    this.createBtn = document.createElement('button');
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
    this.statusEl.textContent = 'Ready';

    this.listEl = document.createElement('div');
    this.listEl.className = 'rsibox-list';

    this.node.appendChild(header);
    this.node.appendChild(this.statusEl);
    this.node.appendChild(this.listEl);
  }

  private setBusy(busy: boolean, statusText: string): void {
    this.busy = busy;
    this.refreshBtn.disabled = busy;
    this.createBtn.disabled = busy;
    this.statusEl.textContent = statusText;
  }

  async refresh(): Promise<void> {
    if (this.busy) {
      return;
    }
    this.setBusy(true, 'Loading sandboxes...');
    try {
      const data = await requestAPI<IBoxesResponse>('rsibox/boxes');
      this.renderBoxes(data.boxes ?? []);
      this.setBusy(false, `${data.boxes?.length ?? 0} sandbox(es)`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setBusy(false, `Error: ${msg}`);
    }
  }

  private async connectBox(
    boxId?: string,
    accelerator?: string
  ): Promise<void> {
    if (this.busy) {
      return;
    }
    const label = boxId ? `Attaching to ${boxId}...` : 'Creating GPU sandbox...';
    this.setBusy(true, label);
    try {
      const body: Record<string, unknown> = {};
      if (boxId) {
        body.box_id = boxId;
      } else if (accelerator) {
        body.accelerator = accelerator;
      }
      const res = await requestAPI<IConnectResponse>('rsibox/connect', {
        method: 'POST',
        body: JSON.stringify(body)
      });
      const regionSuffix = res.region ? ` [${res.region}]` : '';
      this.setBusy(
        false,
        `Connected: ${res.box_id}${regionSuffix} (${res.created ? 'created' : 'attached'})`
      );
      if (this.app.commands.hasCommand('notebook:create-new')) {
        await this.app.commands.execute('notebook:create-new', {
          kernelName: accelerator ? 'rsibox-gpu' : 'rsibox-cpu'
        });
      }
      await this.refresh();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setBusy(false, `Connect failed: ${msg}`);
    }
  }

  private renderBoxes(boxes: IBoxRecord[]): void {
    this.listEl.replaceChildren();
    if (boxes.length === 0) {
      const empty = document.createElement('div');
      empty.textContent = 'No RSIBox sandboxes found. Click "+ GPU Box" to start one.';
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
      name.title = `${box.name} (${box.id})`;

      const attachBtn = document.createElement('button');
      attachBtn.className = 'rsibox-btn';
      attachBtn.textContent = 'Attach';
      attachBtn.addEventListener('click', () => {
        void this.connectBox(box.id, box.gpu_label);
      });

      top.appendChild(name);
      top.appendChild(attachBtn);

      const badges = document.createElement('div');
      badges.className = 'rsibox-badges';

      const stateBadge = document.createElement('span');
      stateBadge.className =
        box.state === 'running'
          ? 'rsibox-badge rsibox-badge-running'
          : 'rsibox-badge';
      stateBadge.textContent = box.state;
      badges.appendChild(stateBadge);

      const hwBadge = document.createElement('span');
      hwBadge.className = 'rsibox-badge';
      hwBadge.textContent = box.gpu_label || 'CPU';
      badges.appendChild(hwBadge);

      if (box.region) {
        const regionBadge = document.createElement('span');
        regionBadge.className = 'rsibox-badge rsibox-badge-region';
        regionBadge.textContent = `[${box.region}]`;
        badges.appendChild(regionBadge);
      }

      const meta = document.createElement('div');
      meta.className = 'rsibox-card-meta';
      const idSpan = document.createElement('span');
      idSpan.textContent = box.id;
      meta.appendChild(idSpan);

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
