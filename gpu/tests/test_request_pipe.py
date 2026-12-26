"""Transport preserves JSON and closes anonymous descriptors on setup failure."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from request_pipe import THRESHOLD, as_message, receive, receive_channel, request_channel


@pytest.mark.parametrize("value", ["@", "@1", "@12z", "@-1", "@１２", "@0", "@8192", "@123456789"])
def test_invalid_marker(value: str) -> None:
    with pytest.raises(ValueError):
        receive(value, None)


def test_small_or_unavailable_uses_pipe() -> None:
    with request_channel(False) as (fds, region):
        assert not fds and region is None and receive_channel(None) is None
        for text in ("", "文档" * THRESHOLD):
            data = json.dumps(dict(input=text)).encode()
            assert json.loads(receive(as_message(data, region).decode(), None))["input"] == text


@pytest.mark.skipif(sys.platform != "linux", reason="Requires a Linux anonymous shared file")
def test_worker_reads_the_announced_length_from_a_read_only_mapping() -> None:
    with request_channel(True) as (fds, region):
        assert region is not None and len(fds) == 1
        with region:
            assert as_message(b"{}", region) == b"{}\n"
            region[:65000] = b"!" * 65000
            data = json.dumps({"goal": "看图" * THRESHOLD}).encode()
            msg = as_message(data, region)
            assert msg.startswith(b"@") and len(msg) < 10
            child = (
                "import sys, json\n"
                "from request_pipe import receive_channel, receive\n"
                "with receive_channel(int(sys.argv[1])) as region:\n"
                "    body = receive(sys.stdin.readline(), region)\n"
                "    print(len(json.loads(body)['goal']))\n"
                "    try:\n"
                "        region[:1] = b'!'\n"
                "    except TypeError:\n"
                "        print('read only')\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", child, str(fds[0])],
                input=msg,
                stdout=subprocess.PIPE,
                cwd=Path(__file__).resolve().parents[1],
                pass_fds=fds,
                check=True,
                timeout=8,
            )
            assert result.stdout.splitlines() == [str(THRESHOLD * 2).encode(), b"read only"]
            assert receive(msg.decode(), region) == data
            with pytest.raises(ValueError):
                receive(f"@{len(region) + 1}\n", region)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_start_failure_closes_private_channel() -> None:
    with pytest.raises(RuntimeError), request_channel(True) as (fds, memory):
        raise RuntimeError("startup failure")
    assert memory is not None and memory.closed
    with pytest.raises(OSError):
        os.fstat(fds[0])
