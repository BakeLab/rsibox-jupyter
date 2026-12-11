"""Tests for authenticated Jupyter Server v2 REST handlers (`/rsibox/*`)."""

from __future__ import annotations

import json
from typing import Any

import pytest
import tornado.httpserver
import tornado.netutil
import tornado.web
from jupyter_server.auth.identity import IdentityProvider, User
from tornado.httpclient import AsyncHTTPClient, HTTPRequest

from rsibox_jupyter.attach import get_attached_box, set_attached_box
from rsibox_jupyter.cli import (
    REDACTED,
    AcceleratorInfo,
    BoxInfo,
    JupyterConnectionInfo,
    OfferInfo,
    RSIBoxCLI,
    RSIBoxCLIError,
    TunnelInfo,
)
from rsibox_jupyter.server_handlers import setup_handlers


@pytest.fixture(autouse=True)
def _reset_attachment() -> Any:
    set_attached_box(None)
    yield
    set_attached_box(None)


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
                tunnels=(TunnelInfo(port=8888, host="abc.tunnel.test"),),
            )
        ]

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
        return JupyterConnectionInfo(
            box_id=box_id or "sbx_new_1",
            url="https://abc.tunnel.test",
            ws_url="wss://abc.tunnel.test",
            token=self.secret,
            tunnel_host="abc.tunnel.test",
            port=8888,
            region="us-west-2",
            workspace="/root/workspace",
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
async def test_server_handlers_end_to_end() -> None:
    cli = _FakeCLI()
    web_app = tornado.web.Application(
        base_url="/",
        xsrf_cookies=False,
        disable_check_xsrf=True,
        identity_provider=_StubIdentityProvider(),
        allow_remote_access=True,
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
        # Token is retained server-side only.
        assert web_app.settings["rsibox_connections"]["sbx_new_1"].token == cli.secret

        # Refresh keeps the selected box even if a list page omits it.
        assert get_attached_box() == "sbx_new_1"
        res = await client.fetch(f"{base}/rsibox/boxes")
        assert json.loads(res.body)["attached_box_id"] == "sbx_new_1"

        # Reject malformed parameter types rather than silently coercing them.
        for payload in ({"port": True}, {"no_install": "false"}, {"cores": 2.5}):
            previous_calls = len(cli.calls)
            res = await client.fetch(
                HTTPRequest(
                    f"{base}/rsibox/connect",
                    method="POST",
                    body=json.dumps(payload),
                    headers={"Content-Type": "application/json"},
                ),
                raise_error=False,
            )
            assert res.code == 400
            assert isinstance(json.loads(res.body)["error"], str)
            assert len(cli.calls) == previous_calls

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
async def test_server_handlers_validation_for_allow_cidrs_and_upload_mode() -> None:
    cli = _FakeCLI()
    web_app = tornado.web.Application(
        base_url="/",
        xsrf_cookies=False,
        disable_check_xsrf=True,
        identity_provider=_StubIdentityProvider(),
        allow_remote_access=True,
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

        # Valid list allow_cidrs -> forwarded to astart_jupyter
        res = await client.fetch(
            HTTPRequest(
                f"{base}/rsibox/connect",
                method="POST",
                body=json.dumps({"accelerator": "class=cuda:1", "allow_cidrs": ["10.0.0.0/8"]}),
                headers={"Content-Type": "application/json"},
            )
        )
        assert res.code == 200
        _, (_, kwargs) = cli.calls[-1]
        assert kwargs["allow_cidrs"] == ["10.0.0.0/8"]
    finally:
        client.close()
        server.stop()
