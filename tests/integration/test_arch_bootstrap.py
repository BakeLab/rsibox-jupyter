"""Exercise the real bootstrap and Arch packages in a disposable root environment."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import stat
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any

BOOTSTRAP = Path(__file__).parents[2] / "rsibox_jupyter" / "jupyter_remote.sh"
ENABLED = os.environ.get("RSIBOX_TEST_ARCH_BOOTSTRAP") == "1"


@unittest.skipUnless(ENABLED, "requires an explicitly enabled disposable Arch root environment")
class ArchBootstrapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assertEqual(os.geteuid(), 0)
        self.assertTrue(Path("/etc/arch-release").is_file())
        self.temp = tempfile.TemporaryDirectory(prefix="rsibox-bootstrap-test-")
        self.workspace = Path(self.temp.name)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.state = Path("/run/rsibox-jupyter")
        self.pid_file = self.state / f"port-{self.port}.pid"
        self.assertFalse(self.pid_file.exists())
        self.token = ""
        self.kernel_id = ""

    def tearDown(self) -> None:
        if self.kernel_id:
            self.api(f"/api/kernels/{self.kernel_id}", "DELETE")
        if self.pid_file.exists():
            pid = int(self.pid_file.read_text())
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
        for suffix in ("pid", "token", "meta", "lock", "log"):
            (self.state / f"port-{self.port}.{suffix}").unlink(missing_ok=True)
        self.temp.cleanup()

    def api(self, path: str, method: str = "GET", data: Any = None) -> Any:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method=method,
            headers={"Authorization": f"token {self.token}", "Content-Type": "application/json"},
            data=None if data is None else json.dumps(data).encode(),
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 -- loopback only
            body = response.read()
        return json.loads(body) if body else None

    def bootstrap(
        self,
        mode: str,
        *,
        workspace: Path | None = None,
        explicit_python: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = ["/bin/sh", str(BOOTSTRAP), str(self.port), str(workspace or self.workspace), mode]
        if explicit_python is not None:
            cmd.append(explicit_python)
        return subprocess.run(  # noqa: S603 -- repository script and test-owned arguments
            cmd,
            capture_output=True, text=True, timeout=600, check=False,
        )

    def ready(self, result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
        self.assertEqual(result.returncode, 0, "bootstrap failed; output withheld to protect token")
        lines = [line for line in result.stdout.splitlines() if line.startswith("RSIBOX_JUPYTER_READY ")]
        self.assertEqual(len(lines), 1)
        payload: dict[str, Any] = json.loads(lines[0].split(" ", 1)[1])
        return payload

    def execute(self, code: str) -> str:
        # Connect to the real kernel created by Jupyter Server, not a mocked shell.
        probe = """
import sys
from pathlib import Path
from jupyter_client import BlockingKernelClient
from jupyter_core.paths import jupyter_runtime_dir
path = Path(jupyter_runtime_dir()) / ('kernel-' + sys.argv[1] + '.json')
client = BlockingKernelClient(connection_file=str(path))
client.load_connection_file()
client.start_channels()
try:
    client.wait_for_ready(timeout=30)
    def output(message):
        if message['header']['msg_type'] == 'stream':
            print(message['content']['text'], end='')
    reply = client.execute_interactive(sys.argv[2], timeout=30, output_hook=output)
    assert reply['content']['status'] == 'ok'
finally:
    client.stop_channels()
"""
        result = subprocess.run(  # noqa: S603 -- fixed probe and test-owned kernel
            ["/usr/bin/python", "-c", probe, self.kernel_id, code],
            capture_output=True, text=True, timeout=90, check=False,
        )
        self.assertEqual(result.returncode, 0, "system Python kernel execution failed")
        return result.stdout.strip()

    def test_install_root_start_and_reuse_running_kernel(self) -> None:
        installed = subprocess.run(
            ["/usr/bin/pacman", "-Q", "jupyter-server", "python-ipykernel"],
            capture_output=True, check=False,
        )
        if installed.returncode:
            self.assertNotEqual(self.bootstrap("no-install").returncode, 0)
            self.assertFalse(self.pid_file.exists())

        first = self.ready(self.bootstrap("auto"))
        self.assertIs(first["reused"], False)
        self.token = first["token"]
        self.assertTrue(len(self.token) == 64 and all(c in "0123456789abcdef" for c in self.token))
        pid = self.pid_file.read_text()
        self.assertEqual(stat.S_IMODE(self.state.stat().st_mode), 0o700)
        for suffix in ("token", "log"):
            self.assertEqual(stat.S_IMODE((self.state / f"port-{self.port}.{suffix}").stat().st_mode), 0o600)
        self.assertEqual(self.api("/api/status")["kernels"], 0)
        kernel = self.api("/api/kernels", "POST", {"name": "python3"})
        self.kernel_id = kernel["id"]
        self.execute("marker = 41")

        second = self.ready(self.bootstrap("no-install"))
        self.assertIs(second["reused"], True)
        self.assertTrue(second["token"] == self.token, "reattach changed the token")
        self.assertEqual(self.pid_file.read_text(), pid)
        self.assertEqual(self.api(f"/api/kernels/{self.kernel_id}")["id"], self.kernel_id)
        self.assertEqual(self.execute("print(marker + 1)"), "42")
        executable = self.execute("import sys; print(sys.executable)")
        self.assertEqual(Path(executable).resolve(), Path("/usr/bin/python").resolve())

        # Re-attach with mismatched workspace or explicit Python must fail fast without disturbing kernel.
        bad_ws = self.bootstrap("no-install", workspace=self.workspace / "other")
        self.assertNotEqual(bad_ws.returncode, 0)
        bad_py = self.bootstrap("no-install", explicit_python="/usr/bin/false")
        self.assertNotEqual(bad_py.returncode, 0)
        self.assertEqual(self.execute("print(marker + 2)"), "43")
        print("Arch bootstrap: package install, root start, system kernel, and live-kernel reuse passed.")


if __name__ == "__main__":
    unittest.main()
