"""Live screen updates: what counts as a change, which parts are sent, and
how soon the result of an action reaches a one-frame-a-second model."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from freefall.live.agent import LiveAgent
from freefall.live.changes import CARET_PX, regions
from freefall.live.fake import FakeLiveBackend
from freefall.live.openai import OpenAIRealtimeBackend
from freefall.types import Frame

W, H = 1440, 900


def jpeg(im, quality=70):
    buf = BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def page(draw=None):
    """A window full of text, through JPEG as every client frame is."""
    im = Image.new("RGB", (W, H), (246, 246, 248))
    d = ImageDraw.Draw(im)
    for y in range(80, 860, 24):
        d.text((60, y), "The quick brown fox jumps over the lazy dog " * 2, fill=(40, 40, 40))
    if draw:
        draw(d)
    with Image.open(BytesIO(jpeg(im))) as out:
        return out.convert("RGB")


@pytest.mark.parametrize(
    ("name", "draw"),
    [
        ("one typed letter", lambda d: d.text((700, 300), "a", fill=(20, 20, 20))),
        ("a ticked checkbox", lambda d: d.line((700, 306, 711, 301), fill=(20, 20, 20), width=2)),
        ("a selection outline", lambda d: d.rectangle((700, 300, 860, 324), outline=(60, 130, 250))),
        ("a colour of the same brightness", lambda d: d.rectangle((700, 300, 720, 320), fill=(246, 246, 180))),
    ],
)
def test_small_changes_are_seen_and_sent_small(name, draw):
    found = regions(page(), page(draw))
    assert found, name
    assert found.fraction < 0.01
    x0, y0, x1, y1 = found.boxes[0]
    assert 690 <= x0 <= 702 and 290 <= y0 <= 310 and x1 <= 875 and y1 <= 335


def test_an_unchanged_screen_and_a_blinking_caret_are_no_change():
    assert not regions(page(), page())
    caret = page(lambda d: d.rectangle((700, 300, 700 + CARET_PX - 2, 317), fill=(0, 0, 0)))
    assert not regions(page(), caret)
    assert not regions(caret, page())


def test_two_far_apart_changes_are_two_regions_not_the_whole_screen():
    both = page(
        lambda d: (
            d.rectangle((20, 20, 90, 40), fill=(200, 30, 30)),
            d.rectangle((1340, 860, 1420, 885), fill=(30, 120, 30)),
        )
    )
    found = regions(page(), both)
    assert len(found.boxes) == 2
    assert found.fraction < 0.01  # one box around both was 95% of the screen


def test_many_changes_are_joined_and_every_changed_pixel_is_covered():
    spots = [(10, 10), (1400, 10), (10, 870), (1400, 870), (700, 450), (300, 200)]
    found = regions(page(), page(lambda d: [d.rectangle((x, y, x + 20, y + 20), fill=(200, 30, 30)) for x, y in spots]))
    assert 1 <= len(found.boxes) <= 3
    for x, y in spots:
        assert any(b[0] <= x + 2 and b[1] <= y + 2 and b[2] >= x + 18 and b[3] >= y + 18 for b in found.boxes)


def test_first_frame_and_a_new_size_are_the_whole_screen():
    im = page()
    assert regions(None, im).fraction == 1.0
    assert regions(im.resize((720, 450)), im).boxes == ((0, 0, W, H),)


@pytest.mark.parametrize("spots", [40, 41, 300])
def test_a_busy_screen_never_holds_up_the_brain(spots):
    """The compare runs on the event loop, next to the user's Stop."""
    import time

    big = Image.new("RGB", (2560, 1600), "white")
    busy, cells = big.copy(), [(x, y) for x in range(20, 2500, 120) for y in range(20, 1560, 70)]
    for x, y in cells[:: max(1, len(cells) // spots)][:spots]:
        ImageDraw.Draw(busy).rectangle((x, y, x + 20, y + 12), fill="black")
    t0 = time.perf_counter()
    assert 1 <= len(regions(big, busy).boxes) <= 3
    assert time.perf_counter() - t0 < 1.0  # about 0.05 s; a loaded CI machine gets room


def test_noise_everywhere_is_one_box_and_stays_quick():
    import random

    rng = random.Random(1)
    noisy = page(lambda d: [d.point((rng.randrange(W), rng.randrange(H)), fill=(255, 0, 0)) for _ in range(6000)])
    assert len(regions(page(), noisy).boxes) <= 3


# ------------------------------------------------------------ OpenAI Realtime
def crop(w, h, seq=2):
    return Frame(b"x", w, h, 0.0, seq=seq, meta={"crop": [0, 0, w, h]})


def test_regions_of_one_moment_are_one_item_with_a_note_each():
    async def run():
        b = OpenAIRealtimeBackend(api_key="k")
        b._ws = AsyncMock()
        await b.send_frame(Frame(b"x", 1000, 1000, 0.0, seq=1))
        assert await b.send_regions([(crop(100, 50), "one"), (crop(60, 40), "two")])
        import json

        return [json.loads(c.args[0]) for c in b._ws.send.await_args_list]

    first, second = asyncio.run(run())
    assert [c["type"] for c in first["item"]["content"]] == ["input_image"]
    assert [c["type"] for c in second["item"]["content"]] == ["input_text", "input_image"] * 2


def test_updates_never_add_up_to_more_than_one_screen_before_a_fresh_one():
    async def run():
        b = OpenAIRealtimeBackend(api_key="k")
        b._ws = AsyncMock()
        await b.send_frame(Frame(b"x", 1000, 1000, 0.0, seq=1))
        sizes = []
        while b.prefers_crops:
            assert await b.send_regions([(crop(1000, 290), "n")])  # 29% of the screen
            sizes.append(0.29)
        assert not await b.send_regions([(crop(10, 10), "n")])  # a whole screen is due
        return b, sizes

    b, sizes = asyncio.run(run())
    assert sum(sizes) < 1.3 and len(b._images) <= b.keep_images


# ------------------------------------------------------------------- pacing
def run_frames(monkeypatch, backend, change, *, until, busy=True, act=None):
    """`LiveAgent._frames` on a simulated clock; the client pushes a frame
    every 0.25 s (its 4 fps cap). `change(i)` draws frame i. `act` is
    (start, end): a line is on its way from start and has run at end."""
    now = [0.0]
    frames: list[Frame] = []
    images: dict[int, bytes] = {}
    real_sleep = asyncio.sleep

    class Done(Exception):
        pass

    def tick():
        if act:
            agent.posting = act[0] <= now[0] < act[1]
            if now[0] >= act[1]:
                agent.last_act_t = act[1]
        if busy:
            agent.last_tool_t = now[0]
        while len(frames) + 1 <= now[0] / 0.25 + 1e-9:
            i = len(frames) + 1
            frames.append(Frame(images.setdefault(i, change(i)), 320, 200, i * 0.25, seq=i))
        if now[0] >= until:
            raise Done

    async def sleep(d):
        now[0] += max(d, 1e-3)
        tick()
        await real_sleep(0)

    async def wait_for(pred, timeout=5):
        end = now[0] + timeout
        while now[0] < end:
            for f in reversed(frames):
                if pred(f):
                    return f
            await sleep(0.01)
        return None

    session = Mock()
    session.clock.now = lambda: now[0]
    session.frames_held = None
    session.ring.wait_for = wait_for
    session.ring.newest = lambda: frames[-1] if frames else None
    session.frame_hold = lambda f: None
    sent: list[tuple[float, float, bool]] = []  # when, captured at, crop

    async def send_frame(frame, note=""):
        sent.append((now[0], frame.t, "crop" in frame.meta))
        return True

    backend.send_frame = send_frame
    agent = LiveAgent(session, backend, None, None)
    monkeypatch.setattr("freefall.live.agent.asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr("freefall.live.agent.time", SimpleNamespace(monotonic=lambda: now[0]))

    async def go():
        try:
            await agent._frames()
        except Done:
            pass

    asyncio.run(go())
    return sent


def small(i):
    """A small mark that moves each frame, so no two frames are alike."""
    im = Image.new("RGB", (320, 200), "white")
    x, y = 20 + (i % 8) * 6, 20 + (i // 8) * 6
    ImageDraw.Draw(im).rectangle((x, y, x + 20, y + 20), fill=(0, 0, 0))
    return jpeg(im)


def test_small_updates_go_several_times_a_second_where_the_model_takes_them(monkeypatch):
    b = FakeLiveBackend()
    b.max_fps, b.crop_fps, b.prefers_crops = 0.5, 3.0, True
    sent = run_frames(monkeypatch, b, small, until=6.0)
    crops = [t for t, _, c in sent if c]
    assert len(crops) / 6.0 >= 2.0  # was one every two seconds
    assert all(y - x >= 1 / 3.0 - 1e-6 for x, y in zip(crops, crops[1:]))


def test_whole_screens_keep_the_slower_pace(monkeypatch):
    def flip(i):
        return jpeg(Image.new("RGB", (320, 200), "white" if i % 2 else "black"))

    b = FakeLiveBackend()
    b.max_fps, b.crop_fps, b.prefers_crops = 0.5, 3.0, True
    sent = run_frames(monkeypatch, b, flip, until=9.0)
    assert not any(c for _, _, c in sent)
    times = [t for t, _, _ in sent]
    assert len(times) >= 3 and all(y - x >= 2.0 - 1e-6 for x, y in zip(times, times[1:]))


def test_at_rest_small_updates_are_not_sped_up(monkeypatch):
    b = FakeLiveBackend()
    b.max_fps, b.crop_fps, b.prefers_crops = 0.5, 3.0, True
    sent = run_frames(monkeypatch, b, small, until=10.0, busy=False)
    times = [t for t, _, _ in sent]
    assert all(y - x >= 3.0 - 1e-6 for x, y in zip(times, times[1:]))


@pytest.mark.parametrize("start", [1.05, 1.3, 1.6, 1.9])
def test_a_one_frame_a_second_model_sees_the_result_of_an_action_at_once(monkeypatch, start):
    b = FakeLiveBackend()
    b.max_fps = b.burst_fps = 1.0
    end = start + 0.3  # the gate and the client take a moment
    sent = run_frames(monkeypatch, b, small, until=5.0, act=(start, end))
    times = [t for t, _, _ in sent]
    assert all(y - x >= 1.0 - 1e-6 for x, y in zip(times, times[1:]))  # never above the API's cap
    seen = next(t for t, captured, _ in sent if captured > end)
    before = [t for t in times if t < end]
    # As soon as a frame from after the action exists, or the cap allows one.
    assert seen <= max(end + 0.3, before[-1] + 1.05)


def test_a_line_waiting_for_the_users_answer_does_not_stop_the_picture(monkeypatch):
    b = FakeLiveBackend()
    b.max_fps = b.burst_fps = 1.0
    sent = run_frames(monkeypatch, b, small, until=12.0, act=(1.0, 11.0))
    assert len([t for t, _, _ in sent if 1.0 < t < 11.0]) >= 4
