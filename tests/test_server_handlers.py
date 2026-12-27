"""Tests for authenticated Jupyter Server v2 REST handlers (`/rsibox/*`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import tornado.httpserver
import tornado.netutil
import tornado.web
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client.provisioning.factory import KernelProvisionerFactory
from jupyter_server.auth.identity import IdentityProvider, User
from tornado.httpclient import AsyncHTTPClient, HTTPRequest

from rsibox_jupyter.cli import (
    REDACTED,
    AcceleratorInfo,
    BoxInfo,
    JupyterConnectionInfo,
    OfferInfo,
    RSIBoxCLI,
    RSIBoxCLIError,
)
from rsibox_jupyter.provisioner import RSIBoxKernelProvisioner
from rsibox_jupyter.server_handlers import setup_handlers


@pytest.fixture
def kernel_spec_manager(tmp_path: Path) -> KernelSpecManager:
    manager = KernelSpecManager(
        kernel_dirs=[str(tmp_path)], user_kernel_dir=str(tmp_path),
        ensure_native_kernel=False,
    )
    manager.install_kernel_spec(
        str(Path(__file__).parents[1] / "kernelspecs" / "rsibox-cpu"),
        kernel_name="rsibox-cpu", user=True,
    )
    return manager


class _StubIdentityProvider(IdentityProvider):
    """Minimal authenticated user identity provider for tornado APIHandler tests."""

    token = ""

    def get_user(self, handler: Any) -> User:
        return User(username="tester")


class _FakeCLI(RSIBoxCLI):
    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.secret = "9999aaaa8888bbbb7777cccc6666dddd9999aaaa8888bbbb7777cccc6666dddd"
        self.calls: list[tuple[str, Any]] = []

    async def alist_boxes(self, **kwargs: Any) -> list[BoxInfo]:
        self.calls.append(("list_boxes", kwargs))
        if self.fail:
            raise RSIBoxCLIError(
                f"Authorization: token {self.secret} failed",
                secrets=(self.secret,),
            )
        return [
            BoxInfo(
                id="sbx_gpu_1",
                name="train-h100",
                state="running",
                project_id="proj_1",
                region="us-west-2",
                accelerator=AcceleratorInfo(model="H100", count=1, gpu_class="cuda"),
            )
        ]

    async def aget_box(self, box_id: str) -> BoxInfo:
        self.calls.append(("get_box", box_id))
        if self.fail:
            raise RSIBoxCLIError(
                f"Authorization: token {self.secret} failed",
                secrets=(self.secret,),
            )
        return BoxInfo(
            id=box_id,
            name="train-h100",
            state="running",
            project_id="proj_1",
            region="us-west-2",
            accelerator=AcceleratorInfo(model="H100", count=1, gpu_class="cuda"),
        )

    async def alist_offers(self, project: str | None = None) -> list[OfferInfo]:
        self.calls.append(("list_offers", None))
        return [
            OfferInfo(
                id="h100-1x",
                name="1x H100",
                accelerator="H100:1",
                gpu_model="H100",
                gpu_count=1,
                region="us-west-2",
            )
        ]

    async def astart_jupyter(
        self, box_id: str | None = None, **kwargs: Any
    ) -> JupyterConnectionInfo:
        self.calls.append(("start_jupyter", (box_id, kwargs)))
        raw_py = kwargs.get("python_path")
        return JupyterConnectionInfo(
            box_id=box_id or "sbx_new_1",
            url="https://abc.tunnel.test",
            ws_url="wss://abc.tunnel.test",
            token=self.secret,
            port=8888,
            region="us-west-2",
            workspace="/root/workspace",
            python_path=raw_py if isinstance(raw_py, str) else None,
            created=box_id is None,
        )

    async def aupload(
        self, box_id: str, source: str, destination: str, *, mode: str | None = None
    ) -> str:
        self.calls.append(("upload", (box_id, source, destination, mode)))
        return "uploaded 1 file"

    async def adownload(self, box_id: str, source: str, destination: str | None = None) -> str:
        self.calls.append(("download", (box_id, source, destination)))
        return "downloaded 1 file"


@pytest.mark.asyncio
async def test_server_handlers_end_to_end(
    kernel_spec_manager: KernelSpecManager, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _FakeCLI()
    web_app = tornado.web.Application(
        base_url="/",
        xsrf_cookies=False,
        disable_check_xsrf=True,
        identity_provider=_StubIdentityProvider(),
        allow_remote_access=True,
        kernel_spec_manager=kernel_spec_manager,
    )
    setup_handlers(web_app, cli=cli)

    sockets = tornado.netutil.bind_sockets(0, "127.0.0.1")
    port = sockets[0].getsockname()[1]
    server = tornado.httpserver.HTTPServer(web_app)
    server.add_sockets(sockets)
    client = AsyncHTTPClient()

    try:
        base = f"http://127.0.0.1:{port}"

        # GET /rsibox/boxes
        res = await client.fetch(f"{base}/rsibox/boxes")
        assert res.code == 200
        boxes_payload = json.loads(res.body.decode("utf-8"))
        assert len(boxes_payload["boxes"]) == 1
        assert boxes_payload["boxes"][0]["region"] == "us-west-2"
        assert boxes_payload["boxes"][0]["gpu_label"] == "H100"

        # GET /rsibox/boxes?box_id=... (explicit single-sandbox lookup)
        res = await client.fetch(f"{base}/rsibox/boxes?box_id=sbx_gpu_1")
        assert res.code == 200
        single_payload = json.loads(res.body.decode("utf-8"))
        assert [box["id"] for box in single_payload["boxes"]] == ["sbx_gpu_1"]
        assert ("get_box", "sbx_gpu_1") in cli.calls

        # GET /rsibox/offers
        res = await client.fetch(f"{base}/rsibox/offers")
        assert res.code == 200
        offers_payload = json.loads(res.body.decode("utf-8"))
        assert offers_payload["offers"][0]["id"] == "h100-1x"

        # POST /rsibox/connect (MUST NOT leak token in HTTP response!)
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/connect",
                method="POST",
                body=json.dumps({"accelerator": "class=cuda:1"}),
                headers={"Content-Type": "application/json"},
            )
        )
        assert res.code == 200
        conn_payload = json.loads(res.body.decode("utf-8"))
        assert conn_payload["box_id"] == "sbx_new_1"
        assert conn_payload["region"] == "us-west-2"
        assert "token" not in conn_payload
        assert cli.secret not in res.body.decode("utf-8")
        assert "rsibox_connections" not in web_app.settings
        assert "url" not in conn_payload
        assert "ws_url" not in conn_payload

        # A second attach must not overwrite the first notebook's target.
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/connect", method="POST",
                body=json.dumps({"box_id": "sbx_gpu_1"}),
                headers={"Content-Type": "application/json"},
            )
        )
        attached_payload = json.loads(res.body.decode("utf-8"))
        assert attached_payload["kernel_name"] != conn_payload["kernel_name"]
        monkeypatch.setenv("RSIBOX_JUPYTER_BOX_ID", "unrelated-default-box")

        async def remote_kernel(conn: JupyterConnectionInfo) -> tuple[str, bool]:
            return "remote-kernel", True

        for payload in (conn_payload, attached_payload):
            spec = kernel_spec_manager.get_kernel_spec(payload["kernel_name"])
            assert cli.secret not in json.dumps(spec.to_dict())
            provisioner = KernelProvisionerFactory.instance().create_provisioner_instance(
                "local-kernel", spec, None,
            )
            assert isinstance(provisioner, RSIBoxKernelProvisioner)
            monkeypatch.setattr(provisioner, "_get_cli", lambda: cli)
            monkeypatch.setattr(provisioner, "_ensure_remote_kernel", remote_kernel)
            await provisioner.pre_launch()
            assert cli.calls[-1][1][0] == payload["box_id"]

        # Only the initial + GPU Box request creates a sandbox.
        starts = [call for call in cli.calls if call[0] == "start_jupyter"]
        assert sum(call[1][0] is None for call in starts) == 1

        # POST /rsibox/upload
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/upload",
                method="POST",
                body=json.dumps(
                    {
                        "box_id": "sbx_gpu_1",
                        "source": "./a.py",
                        "destination": "/root/workspace/a.py",
                    }
                ),
                headers={"Content-Type": "application/json"},
            )
        )
        assert res.code == 200
        assert json.loads(res.body.decode("utf-8"))["ok"] is True

        # POST /rsibox/download
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/download",
                method="POST",
                body=json.dumps({"box_id": "sbx_gpu_1", "source": "/root/workspace/b.pt"}),
                headers={"Content-Type": "application/json"},
            )
        )
        assert res.code == 200
        assert json.loads(res.body.decode("utf-8"))["ok"] is True

        # Validation error -> 400
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/upload",
                method="POST",
                body=json.dumps({"box_id": "sbx_gpu_1"}),
                headers={"Content-Type": "application/json"},
            ),
            raise_error=False,
        )
        assert res.code == 400

        # CLI failure -> 502 with token redacted
        cli.fail = True
        res = await client.fetch(f"{base}/rsibox/boxes", raise_error=False)
        assert res.code == 502
        body_str = res.body.decode("utf-8")
        assert cli.secret not in body_str
        assert REDACTED in body_str
    finally:
        client.close()
        server.stop()


@pytest.mark.asyncio
async def test_server_handlers_validation_for_allow_cidrs_and_upload_mode(
    kernel_spec_manager: KernelSpecManager,
) -> None:
    cli = _FakeCLI()
    web_app = tornado.web.Application(
        base_url="/",
        xsrf_cookies=False,
        disable_check_xsrf=True,
        identity_provider=_StubIdentityProvider(),
        allow_remote_access=True,
        kernel_spec_manager=kernel_spec_manager,
    )
    setup_handlers(web_app, cli=cli)

    sockets = tornado.netutil.bind_sockets(0, "127.0.0.1")
    port = sockets[0].getsockname()[1]
    server = tornado.httpserver.HTTPServer(web_app)
    server.add_sockets(sockets)
    client = AsyncHTTPClient()

    try:
        base = f"http://127.0.0.1:{port}"

        # Non-list allow_cidrs -> 400
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/connect",
                method="POST",
                body=json.dumps({"allow_cidrs": "0.0.0.0/0"}),
                headers={"Content-Type": "application/json"},
            ),
            raise_error=False,
        )
        assert res.code == 400

        # Removed security settings must be rejected, never silently ignored.
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/connect",
                method="POST",
                body=json.dumps({"accelerator": "class=cuda:1", "allow_cidrs": ["10.0.0.0/8"]}),
                headers={"Content-Type": "application/json"},
            ),
            raise_error=False,
        )
        assert res.code == 400
        assert not cli.calls

        # Invalid python_path or network -> 400
        for bad_body in (
            {"python_path": "relative/python"},
            {"python_path": 123},
            {"network": "public"},
            {"network": ["none"]},
        ):
            res = await client.fetch(
                HTTPRequest(
                    f"{base}/rsibox/connect",
                    method="POST",
                    body=json.dumps(bad_body),
                    headers={"Content-Type": "application/json"},
                ),
                raise_error=False,
            )
            assert res.code == 400
        assert not cli.calls

        # Valid python_path + network=none persists python_path in box kernelspec
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/connect",
                method="POST",
                body=json.dumps({"network": "none", "python_path": "/opt/conda/bin/python"}),
                headers={"Content-Type": "application/json"},
            )
        )
        assert res.code == 200
        ok_payload = json.loads(res.body.decode("utf-8"))
        assert ok_payload["python_path"] == "/opt/conda/bin/python"
        spec = kernel_spec_manager.get_kernel_spec(ok_payload["kernel_name"]).to_dict()
        prov_cfg = spec["metadata"]["kernel_provisioner"]["config"]
        assert prov_cfg["python_path"] == "/opt/conda/bin/python"
        assert cli.calls[-1][1][1]["network"] == "none"
        assert cli.calls[-1][1][1]["python_path"] == "/opt/conda/bin/python"
    finally:
        client.close()
        server.stop()
