"""Click by number: the words, the numbering, and a click that goes through
the same gate as any other (freefall/numbers.py, server/session.py)."""

import asyncio
import json

import pytest

from freefall import numbers
from freefall.config import Config
from freefall.numbers import Ask, find_again, match, number, spoken_number
from freefall.server.session import Session
from freefall.types import Frame

from brain_host import as_brain_host
from test_live import jpeg


def el(title, x, y, w=80, h=24, role="AXButton", **more):
    return dict(role=role, title=title, x=x, y=y, w=w, h=h, **more)


SCREEN = [
    el("Delete selected", 500, 100),
    el("Search", 20, 102),
    el("Notes", 300, 104),
    el("Open", 20, 300),
    el("", 200, 300, role="AXButton", id="gear"),
    el("Just text", 20, 500, role="AXStaticText"),
    el("Greyed out", 20, 600, enabled=False),
    el("Off screen", 5000, 100),
    el("Tiny", 700, 700, 2, 2),
]


# ----------------------------------------------------------------- the words
@pytest.mark.parametrize(
    "text",
    ["show numbers", "Show numbers.", "please show numbers", "number the buttons", "display button numbers please"],
)
def test_show(text):
    assert match(text, shown=False) == Ask("show")


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("click 7", Ask("click", 7)),
        ("click number seven", Ask("click", 7)),
        ("Click on twenty-one.", Ask("click", 21)),
        ("number 12", Ask("click", 12)),
        ("double click 3", Ask("double", 3)),
        ("right-click #4", Ask("right", 4)),
        ("tap the number two please", Ask("click", 2)),
        ("hide numbers", Ask("hide")),
    ],
)
def test_choices_count_only_while_numbers_are_on_screen(text, want):
    assert match(text, shown=True) == want
    assert match(text, shown=False) is None


@pytest.mark.parametrize(
    "text",
    [
        "click Save",
        "click",
        "click here",
        "click 0",
        "click 7 and then 8",
        "press 7",
        "click the third result",
        "7",
        "show numbers in the sheet",
        "show me the numbers",
        "display the numbers",
        "show me the numbers from last quarter",
        "click 12345",
        "pick a number",
        "type 7",
    ],
)
def test_everything_else_goes_on_as_before(text):
    assert match(text, shown=True) is None


def test_spoken_numbers():
    assert [spoken_number(t) for t in ("7", "seven", "twenty", "forty two", "sixty-nine", "eleven")] == [
        7,
        7,
        20,
        42,
        69,
        11,
    ]
    assert [spoken_number(t) for t in ("twenty eleven", "seventh", "one hundred", "", "-3", "1.5")] == [None] * 6


# ------------------------------------------------------------- the numbering
def test_reading_order_and_only_what_can_be_clicked():
    found = number(SCREEN, 1280, 831)
    assert [e["title"] for e in found.values()] == ["Search", "Notes", "Delete selected", "Open", ""]
    assert list(found) == [1, 2, 3, 4, 5]


def test_a_row_and_the_button_that_fills_it_are_one_number():
    row, button = el("Row", 0, 0, 400, 40, role="AXRow"), el("Open", 100, 10, 200, 20)
    assert [e["title"] for e in number([row, button], 1280, 831).values()] == ["Open"]


def test_find_again_needs_the_same_name_role_and_place():
    save = el("Save", 100, 100)
    assert find_again(save, [el("Save", 104, 98)])["x"] == 104
    assert find_again(save, [el("Save", 160, 100)]) is None  # moved
    assert find_again(save, [el("Delete", 100, 100)]) is None  # another button took its place
    assert find_again(save, [el("Save", 100, 100, enabled=False)]) is None


# --------------------------------------------------------------- the session
def session(monkeypatch, screen=SCREEN, *, confirmations=True, caps=("ax.query", "numbers")):
    from freefall.server import dispatch

    as_brain_host(monkeypatch, "macos")
    monkeypatch.setattr(dispatch, "SCRIPTED_VENDORS", set())
    s = Session(Config(provider="fake:scripted", decider="local", grounder="", confirmations=confirmations))
    s.local, s.platform = False, "macos"
    s.modes, s.mode = {"dry-run", "background"}, "background"
    s.capabilities = set(caps)
    s.screen, s.events = list(screen), []
    s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now()))

    async def emit(kind, **data):
        s.events.append((kind, data))
        if kind == "ax.query":
            s.resolve(data["query_id"], {"elements": s.screen, "frame": [1280, 831]})
        elif kind == "computer.commands":
            s.resolve(data["cmds"][0]["cmd_id"], {"ok": True})
        elif kind == "confirm.request":
            s.resolve(data["confirm_id"], s.answer)

    s.emit, s.answer = emit, False
    return s


async def say(s, text):
    await s.start(text, user=True)
    async with asyncio.timeout(5):
        await s.job


def lines(s):
    return [d["cmds"][0]["line"] for k, d in s.events if k == "computer.commands"]


def errors(s):
    return [d["message"] for k, d in s.events if k == "error"]


def badges(s):
    return [d["params"]["items"] for k, d in s.events if k == "ink.draw" and d["shape"] == "badges"]


def test_show_then_click_by_number(monkeypatch):
    async def run():
        s = session(monkeypatch)
        await say(s, "show numbers")
        await say(s, "click two")
        await s.close()
        return s

    s = asyncio.run(run())
    assert badges(s)[0] == [[20, 102, "1"], [300, 104, "2"], [500, 100, "3"], [20, 300, "4"], [200, 300, "5"]]
    assert lines(s) == ["click 340 116"]
    assert badges(s)[-1] == [] and errors(s) == []  # the numbers go away with the choice


@pytest.mark.parametrize("answer", [False, True])
def test_a_number_on_a_risky_button_asks_with_its_name(monkeypatch, answer):
    async def run():
        s = session(monkeypatch)
        s.answer = answer
        await say(s, "show numbers")
        await say(s, "click 3")
        await s.close()
        return s

    s = asyncio.run(run())
    asked = [d["summary"] for k, d in s.events if k == "confirm.request"]
    assert len(asked) == 1 and "Delete selected" in asked[0]
    assert lines(s) == (["click 540 112"] if answer else [])


def test_nothing_is_clicked_when_the_screen_changed_since(monkeypatch):
    async def run():
        s = session(monkeypatch)
        await say(s, "show numbers")
        s.screen = [el("Delete everything", 20, 102), *SCREEN[2:]]  # took the place of Search
        await say(s, "click 1")
        await s.close()
        return s

    s = asyncio.run(run())
    assert lines(s) == [] and "moved or changed" in errors(s)[0]


def test_unknown_number_and_numbers_that_timed_out(monkeypatch):
    async def run():
        s = session(monkeypatch)
        await say(s, "show numbers")
        await say(s, "click 40")
        assert "no number 40" in errors(s)[0]
        await say(s, "show numbers")
        monkeypatch.setattr(numbers, "SHOWN_S", 0.0)
        await asyncio.sleep(0.01)
        assert s.number_intent("click 1") is None  # an ordinary request again
        await s.close()
        return s

    assert lines(asyncio.run(run())) == []


def test_an_app_without_buttons_says_so(monkeypatch):
    async def run():
        s = session(monkeypatch, screen=[])
        await say(s, "show numbers")
        await s.close()
        return errors(s)

    assert "No buttons to number" in asyncio.run(run())[0]


def test_a_client_without_labels_sends_the_request_to_the_model(monkeypatch):
    s = session(monkeypatch, caps=("ax.query",))
    assert s.number_intent("show numbers") is None
    asyncio.run(s.close())


def test_what_is_sent_matches_the_protocol(monkeypatch):
    import jsonschema

    schema = json.loads(
        (__import__("pathlib").Path(__file__).parents[1] / "protocol/freefall-protocol.v1.json").read_text()
    )

    async def run():
        s = session(monkeypatch)
        await say(s, "show numbers")
        await say(s, "hide numbers")
        await s.close()
        return s

    ink = {**schema["$defs"]["InkDraw"], "$defs": schema["$defs"]}
    drawn = [d for k, d in asyncio.run(run()).events if k == "ink.draw"]
    assert len(drawn) == 2
    for d in drawn:
        jsonschema.validate(d, ink)
