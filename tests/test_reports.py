import asyncio
import threading

from pydantic import BaseModel
from starlette.requests import Request

from app.reports import SharedSnapshot


class Counter(BaseModel):
    builds: int


def test_simultaneous_viewers_share_one_rebuild():
    builds = []

    def build():
        builds.append(1)
        return Counter(builds=len(builds))

    async def visit_together():
        snapshot = SharedSnapshot(build, refresh_seconds=60)
        request = Request({"type": "http", "headers": []})
        return await asyncio.gather(*(snapshot.respond(request) for _ in range(100)))

    responses = asyncio.run(visit_together())
    assert {response.body for response in responses} == {b'{"builds":1}'}


def test_viewers_do_not_wait_for_a_refresh():
    release = threading.Event()
    builds = []

    def build():
        if builds:
            release.wait(5)
        builds.append(1)
        return Counter(builds=len(builds))

    async def visit_twice():
        snapshot = SharedSnapshot(build, refresh_seconds=0.2)
        request = Request({"type": "http", "headers": []})
        await snapshot.respond(request)
        await asyncio.sleep(0.25)
        stale = await asyncio.wait_for(snapshot.respond(request), timeout=0.2)
        release.set()
        return stale

    assert asyncio.run(visit_twice()).body == b'{"builds":1}'
