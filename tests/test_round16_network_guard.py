"""The suite's network guard (``tests/conftest.py::NetworkGuard``) is itself tested.

The guard is the only thing standing between "hermetic" and "green because
the dev-box proxy happened to be up", so each of its transport layers gets a
test that fails if that layer stops being covered. Every transport a vendor in
this project can sit on is exercised through the API a caller would really
use, never by poking the patched names.

The classes are taken from the autouse fixture's own instance rather than
imported from ``conftest``: pytest's module name for a conftest file depends
on the import mode, and a second copy of the module would mean a second,
different ``NetworkAccessError``.
"""
from __future__ import annotations

import asyncio
import os
import re
import socket
import sys

import pytest
import requests

# Port 9 (discard). Nothing listens there; the guard must refuse before the
# OS is asked, so a refusal that regresses surfaces as ConnectionRefusedError
# or a timeout — never as a pass.
_NOWHERE = ("127.0.0.1", 9)
# A loopback proxy on a port nothing listens on, standing in for the dev
# box's machine-wide proxy (127.0.0.1:8086).
_PROXY_PORT = 65123
_PROXY_URL = f"http://127.0.0.1:{_PROXY_PORT}"
_GUARD_MESSAGE = "real network I/O"


def _swallow(fn):
    """Call ``fn`` and swallow the guard's error, exactly like a vendor whose
    ``except Exception`` degrades to NO_DATA would."""
    try:
        fn()
    except RuntimeError as exc:
        assert _GUARD_MESSAGE in str(exc), f"not the guard: {exc!r}"


@pytest.mark.unit
class TestGuardRefusesEachTransport:
    def test_r16_plain_socket_connect_and_connect_ex(self, _hermetic_no_network):
        sock = socket.socket()
        try:
            with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                sock.connect(_NOWHERE)
            # connect_ex must raise too: an errno return would read as a
            # "connection failed" result instead of a hermeticity failure.
            with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                sock.connect_ex(_NOWHERE)
        finally:
            sock.close()
        assert len(_hermetic_no_network.attempts) == 2
        assert "connect to ('127.0.0.1', 9)" in _hermetic_no_network.attempts[0]
        _hermetic_no_network.attempts.clear()  # this test IS the attempt

    def test_r16_requests_library(self, _hermetic_no_network):
        # trust_env=False pins WHERE the connect is aimed. Left at the default
        # the client consults the machine's proxy settings first, and whether
        # a loopback target is sent to the proxy depends on the host's
        # NO_PROXY / registry override list (green on the dev box, red on a
        # scrubbed CI runner). The proxy case has its own test below.
        with requests.Session() as session:
            session.trust_env = False
            with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                session.get("http://127.0.0.1:9/", timeout=1)
        assert "connect to ('127.0.0.1', 9)" in _hermetic_no_network.attempts[0]
        _hermetic_no_network.attempts.clear()

    def test_r16_httpx_sync_client(self, _hermetic_no_network):
        httpx = pytest.importorskip("httpx")
        with (
            httpx.Client(trust_env=False, timeout=1) as client,
            pytest.raises(RuntimeError, match=_GUARD_MESSAGE),
        ):
            client.get("http://127.0.0.1:9/")
        [attempt] = _hermetic_no_network.attempts
        assert "connect to ('127.0.0.1', 9)" in attempt
        _hermetic_no_network.attempts.clear()

    def test_r16_asyncio_connect(self, _hermetic_no_network):
        """``asyncio.open_connection`` on Windows' default Proactor loop goes
        through ``ConnectEx`` and never calls ``socket.connect``."""
        async def connect():
            await asyncio.open_connection(*_NOWHERE)

        with (
            asyncio.Runner() as runner,
            pytest.raises(RuntimeError, match=_GUARD_MESSAGE),
        ):
            runner.run(connect())
        [attempt] = _hermetic_no_network.attempts
        assert "('127.0.0.1', 9)" in attempt
        if sys.platform == "win32":
            assert "asyncio connect" in attempt
        _hermetic_no_network.attempts.clear()

    def test_r16_httpx_async_client(self, _hermetic_no_network):
        httpx = pytest.importorskip("httpx")

        async def fetch():
            async with httpx.AsyncClient(trust_env=False, timeout=1) as client:
                await client.get("http://127.0.0.1:9/")

        with asyncio.Runner() as runner, pytest.raises(BaseException) as excinfo:
            runner.run(fetch())
        # anyio reports the failure from inside a TaskGroup, i.e. wrapped in
        # an ExceptionGroup; the guard's error must be one of its leaves.
        assert excinfo.group_contains(RuntimeError, match=_GUARD_MESSAGE)
        [attempt] = _hermetic_no_network.attempts
        assert "connect to ('127.0.0.1', 9)" in attempt
        _hermetic_no_network.attempts.clear()

    @pytest.fixture
    def _loopback_proxy_env(self, monkeypatch):
        """Route every request through a proxy on an unused loopback port,
        with NO_PROXY cleared — deterministic on any machine."""
        monkeypatch.setenv("HTTP_PROXY", _PROXY_URL)
        monkeypatch.setenv("HTTPS_PROXY", _PROXY_URL)
        for var in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(var, raising=False)
        return _PROXY_URL

    def test_r16_loopback_proxy_hop_is_refused_requests(
        self, _hermetic_no_network, _loopback_proxy_env
    ):
        """A machine-wide proxy is usually loopback too (127.0.0.1:8086 on the
        dev box). The hop TO that proxy is real network access and must be
        refused: a guard that whitelisted loopback addresses would wave
        through every proxied request."""
        with (  # requests.Session(): trust_env=True (default)
            requests.Session() as session,
            pytest.raises(RuntimeError, match=_GUARD_MESSAGE),
        ):
            session.get("http://example.invalid/", timeout=1)
        [attempt] = _hermetic_no_network.attempts
        assert attempt.startswith(f"connect to ('127.0.0.1', {_PROXY_PORT})")
        _hermetic_no_network.attempts.clear()

    def test_r16_loopback_proxy_hop_is_refused_httpx(
        self, _hermetic_no_network, _loopback_proxy_env
    ):
        """Same hop for httpx — the transport every LLM SDK in this project
        sits on (openai / anthropic / google-genai all use it)."""
        httpx = pytest.importorskip("httpx")
        with (
            httpx.Client(timeout=1) as client,  # trust_env=True (default)
            pytest.raises(RuntimeError, match=_GUARD_MESSAGE),
        ):
            client.get("https://example.invalid/")
        [attempt] = _hermetic_no_network.attempts
        assert attempt.startswith(f"connect to ('127.0.0.1', {_PROXY_PORT})")
        _hermetic_no_network.attempts.clear()

    def test_r16_curl_cffi_session(self, _hermetic_no_network):
        """libcurl opens its own sockets: the socket layer never sees it."""
        curl_requests = pytest.importorskip("curl_cffi.requests")
        with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
            curl_requests.Session().get("https://example.invalid/", timeout=1)
        [attempt] = _hermetic_no_network.attempts
        assert "curl_cffi GET https://example.invalid/" in attempt
        _hermetic_no_network.attempts.clear()

    def test_r16_yfinance_default_session_is_guarded(self, _hermetic_no_network):
        """The seam that matters: yfinance builds a curl_cffi session whenever
        curl_cffi is installed, and curl_cffi is a hard yfinance dependency."""
        pytest.importorskip("yfinance")
        from yfinance import data as yf_data

        with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
            yf_data.new_session().get(
                "https://query1.finance.yahoo.com/v8/finance/chart/X", timeout=1
            )
        [attempt] = _hermetic_no_network.attempts
        assert "curl_cffi GET " in attempt
        _hermetic_no_network.attempts.clear()


@pytest.mark.unit
class TestGuardPlumbing:
    def test_r16_socketpair_is_not_network_access(self, _hermetic_no_network):
        """anyio's TestClient portal and asyncio's self-pipe rely on
        ``socket.socketpair()``; on Windows that is a loopback ``connect()``."""
        left, right = socket.socketpair()
        try:
            left.sendall(b"ping")
            assert right.recv(4) == b"ping"
        finally:
            left.close()
            right.close()
        assert _hermetic_no_network.attempts == []

    def test_r16_socketpair_failure_leaves_no_blanket_permission(
        self, _hermetic_no_network
    ):
        """A ``socketpair()`` that dies midway must not leave its thread
        whitelisted for real connections (the flag is cleared in ``finally``).

        A second guard is installed on its own MonkeyPatch *after* the flaky
        socketpair is in place, so that guard captures the flaky one; the
        flaky one delegates to the autouse guard's wrapper when healthy."""
        guard = type(_hermetic_no_network)()
        patcher = pytest.MonkeyPatch()
        outer_socketpair = socket.socketpair  # the autouse guard's wrapper
        calls = {"n": 0}

        def _flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("simulated socketpair failure")
            return outer_socketpair(*args, **kwargs)

        patcher.setattr(socket, "socketpair", _flaky)
        guard.install(patcher)
        try:
            with pytest.raises(OSError, match="simulated socketpair failure"):
                socket.socketpair()
            sock = socket.socket()
            try:
                with pytest.raises(RuntimeError, match=_GUARD_MESSAGE):
                    sock.connect(_NOWHERE)
            finally:
                sock.close()
            # A healthy socketpair still passes through both guards.
            left, right = socket.socketpair()
            left.close()
            right.close()
        finally:
            patcher.undo()
        assert calls["n"] == 2
        [attempt] = guard.attempts
        assert "connect to" in attempt
        # The outer guard saw no attempt of its own: the nested one refused.
        assert _hermetic_no_network.attempts == []


@pytest.mark.unit
class TestGuardTeardown:
    def test_r16_swallowed_attempt_still_fails_the_test(self, _hermetic_no_network):
        """A second, independent guard on its own MonkeyPatch; the autouse one
        around this test stays installed and must record nothing (the nested
        guard refuses the call before the outer one is reached)."""
        guard = type(_hermetic_no_network)()
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            _swallow(lambda: socket.create_connection(_NOWHERE, timeout=1))
            assert len(guard.attempts) == 1, "the attempt must have been recorded"
            with pytest.raises(pytest.fail.Exception, match="1 real network attempt"):
                guard.assert_offline()
            # The check is on the record, not on what the body caught.
            guard.attempts.clear()
            guard.assert_offline()
        finally:
            patcher.undo()
        assert _hermetic_no_network.attempts == []

    def test_r16_record_names_the_calling_line(self, _hermetic_no_network):
        guard = type(_hermetic_no_network)()
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            _swallow(lambda: socket.create_connection(_NOWHERE, timeout=1))
        finally:
            patcher.undo()
        [attempt] = guard.attempts
        frames = attempt.split(" via ", 1)[1].split(" <- ")
        # Innermost project frame first: the line that made the call.
        assert re.match(
            r"tests[\\/]test_round16_network_guard\.py:\d+ <lambda>$", frames[0]
        ), frames[0]
        # ...and the chain ends at the test itself. pytest / plugin internals
        # are not project frames even when the virtualenv lives INSIDE the
        # repo tree (its site-packages is then "under the project root").
        assert frames[-1].endswith("test_r16_record_names_the_calling_line"), frames[-1]
        assert not any(
            "site-packages" in frame or "dist-packages" in frame for frame in frames
        ), frames

    def test_r16_clean_guard_passes(self, _hermetic_no_network):
        type(_hermetic_no_network)().assert_offline()


def _conftest_of(guard):
    """The conftest module ``guard``'s class was defined in (see the docstring
    on why it is looked up rather than imported)."""
    return sys.modules[type(guard).__module__]


def _flip_first_letter(path):
    """The same directory under the other spelling of its drive letter
    (``C:\\…`` vs ``c:\\…``). On a POSIX path the first letter is ``/``, so
    this returns ``path`` unchanged."""
    return path[0].swapcase() + path[1:]


@pytest.mark.unit
class TestProjectFrameSpelling:
    """A project frame is recognised by WHERE its file is, not by how the path
    that reached it was spelled.

    ``_PROJECT_ROOT`` is the resolved spelling. The package under test is
    imported through the entry ``python -m`` / pytest put first on
    ``sys.path`` — the working directory as the shell spells it, which can be
    ``c:\\…`` where ``resolve()`` says ``C:\\…`` — so its frames carried a
    spelling the prefix test did not recognise. The guards still refused, but
    their record named the test (or nothing) instead of the product call that
    made the touch, which is the one line the record exists to give.
    """

    def test_project_frame_follows_the_platforms_own_path_rules(
        self, _hermetic_no_network
    ):
        is_project_frame = _conftest_of(_hermetic_no_network)._is_project_frame
        root = _conftest_of(_hermetic_no_network)._PROJECT_ROOT
        inside = root + os.path.join("yialpha", "_spelling_probe_.py")
        in_venv = root + os.path.join(".venv", "site-packages", "pkg", "mod.py")
        assert is_project_frame(inside) is True
        assert is_project_frame(in_venv) is False
        # Code objects without a file are never project frames.
        assert is_project_frame("<frozen runpy>") is False
        assert is_project_frame("") is False
        assert is_project_frame(None) is False  # type: ignore[arg-type]

        for respelled in (_flip_first_letter, lambda p: p.replace(os.sep, "/")):
            spelled = respelled(inside)
            # What counts as "the same path" is the platform's rule, read off
            # ``os.path.normcase`` — folding on Windows, exact on POSIX — so a
            # fix that folded on every platform would be caught here too.
            same_file = os.path.normcase(spelled) == os.path.normcase(inside)
            assert is_project_frame(spelled) is same_file, spelled
            if same_file:
                # The exclusion holds under the other spelling as well.
                assert is_project_frame(respelled(in_venv)) is False, spelled

    def test_conftest_frames_are_skipped_by_identity_not_by_path(
        self, _hermetic_no_network
    ):
        # 2026-12-13: the conftest's own frames used to be excluded by comparing
        # their file name with __file__. A frame carries the spelling of the
        # FIRST compile of conftest in this checkout, so a checkout entered
        # later by another spelling (8.3 short name, junction) named the
        # conftest's own frames as the product call. The file itself IS a
        # project file; what is skipped is the namespace.
        conftest = _conftest_of(_hermetic_no_network)
        own_file = os.path.abspath(conftest.__file__)
        assert conftest._is_project_frame(own_file) is True
        frames = conftest._project_frames()
        # Called from this test: the innermost project frame is the test, and
        # nothing from conftest.py is listed.
        assert frames[0].endswith("test_conftest_frames_are_skipped_by_identity_not_by_path"), frames
        assert not any(frame.startswith(os.path.join("tests", "conftest.py")) for frame in frames), frames

    @pytest.mark.skipif(
        sys.platform != "win32",
        reason="only Windows keeps a path's spelling; elsewhere the respelled "
               "path is another file",
    )
    def test_record_names_the_call_under_the_other_spelling(
        self, _hermetic_no_network
    ):
        mod = _conftest_of(_hermetic_no_network)
        plain = mod._PROJECT_ROOT + os.path.join("yialpha", "_spelling_probe_.py")
        spelled = _flip_first_letter(plain)
        assert spelled != plain
        assert os.path.normcase(spelled) == os.path.normcase(plain)
        source = (
            "import socket\n"
            "def touch():\n"
            "    socket.create_connection(('127.0.0.1', 9), timeout=1)\n"
        )
        namespace = {}
        exec(compile(source, spelled, "exec"), namespace)

        guard = type(_hermetic_no_network)()
        patcher = pytest.MonkeyPatch()
        guard.install(patcher)
        try:
            _swallow(namespace["touch"])
        finally:
            patcher.undo()
        [attempt] = guard.attempts
        frames = attempt.split(" via ", 1)[1].split(" <- ")
        # Innermost project frame first, under the project-root-relative name
        # whatever case the drive letter came in.
        assert re.fullmatch(r"yialpha[\\/]_spelling_probe_\.py:3 touch", frames[0]), frames[0]


    @pytest.mark.skipif(
        sys.platform != "win32",
        reason="directory junctions exist only on Windows",
    )
    def test_project_frame_follows_a_junction(self, _hermetic_no_network, tmp_path):
        # 2026-12-13: the normcase fix folded case and slashes, nothing else. A
        # checkout entered through a junction was not recognised as project
        # code, so a guard's record named the conftest's own frames — or
        # nothing at all.
        import _winapi

        conftest = _conftest_of(_hermetic_no_network)
        root = conftest._PROJECT_ROOT
        junction = tmp_path / "linked_root"
        _winapi.CreateJunction(root, str(junction))
        try:
            via_junction = os.path.join(str(junction), "yialpha", "__init__.py")
            assert os.path.normcase(via_junction).startswith(
                os.path.normcase(str(tmp_path))
            )
            assert conftest._is_project_frame(via_junction) is True
            # The virtualenv exclusion holds through the junction as well.
            in_venv = os.path.join(str(junction), ".venv", "site-packages", "pkg", "mod.py")
            assert conftest._is_project_frame(in_venv) is False
            # A junction to somewhere ELSE is not project code.
            elsewhere = tmp_path / "elsewhere"
            elsewhere.mkdir()
            other_link = tmp_path / "linked_elsewhere"
            _winapi.CreateJunction(str(elsewhere), str(other_link))
            try:
                assert conftest._is_project_frame(
                    os.path.join(str(other_link), "yialpha", "__init__.py")
                ) is False
            finally:
                os.rmdir(other_link)
        finally:
            os.rmdir(junction)  # removes the link, never what it points to
        assert os.path.isfile(os.path.join(root, "yialpha", "__init__.py"))
        assert not junction.exists()

    @pytest.mark.skipif(
        sys.platform != "win32",
        reason="8.3 short names exist only on Windows",
    )
    def test_project_frame_follows_8_3_short_names(self, _hermetic_no_network):
        # The other spelling normcase cannot fold. Whether one exists is a
        # per-directory property of the volume, so the test skips where the
        # checkout has none (seen on the same machine: Temp has them, the
        # project directory does not).
        import ctypes

        conftest = _conftest_of(_hermetic_no_network)
        existing = os.path.join(conftest._PROJECT_ROOT, "yialpha", "__init__.py")
        buffer = ctypes.create_unicode_buffer(1024)
        got = ctypes.windll.kernel32.GetShortPathNameW(existing, buffer, len(buffer))
        assert got, ctypes.GetLastError()
        short = buffer.value
        if os.path.normcase(short) == os.path.normcase(existing):
            pytest.skip(reason="this directory has no 8.3 short name")
        assert conftest._is_project_frame(short) is True, short
