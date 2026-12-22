"""The always-on live session: one realtime model hears the user and watches
the screen; its function calls become Freefall line commands.

    mic PCM ──────────────┐
    screen frames (≤fps) ─┼─> LiveBackend (Gemini Live / OpenAI Realtime / Qwen)
                          │         │ tool calls          │ transcripts, audio
                          │         v                     v
                          │   act / find / check / say / task   -> client bubble, speaker
                          │     │      │      │            └─ delegate -> planner loop
                          │     │      │      └─ Decider (Decisions API)
                          │     │      └─ Resolver: AX tree -> grounding model
                          │     └─ Session.live_act -> safety gate -> computer.commands
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

from PIL import Image

from .. import draw
from ..audio.utterance import is_stop
from ..commands import POINTER, VERB_ALIASES, Command, Rejected, parse_line
from ..decide.base import Question
from ..types import Frame, ToolSpec
from .base import LiveBackend, LiveEvent, Usage, per_minute, priced_as
from .changes import Box, regions
from .resolve import Found, Resolver
from .talk import is_backchannel, is_echo, is_no, is_yes, words

LIVE_PROMPT = f"""You are Freefall, a voice and screen assistant on the user's {"Windows PC" if sys.platform == "win32" else "Mac"}. You hear the user live and see their screen as a video (about one frame per second; the newest frame is the current screen).

Act with tools as soon as the request is clear, even mid-sentence; harmless steps need no permission. Keep spoken replies to a few words and never read out coordinates.

Tools:
- act(lines): run Freefall command lines in order, one per item:
    click @"target"    double @"target"    move @"target"    scroll @"target" 0 5
    type "text"        press enter         press {"ctrl" if sys.platform == "win32" else "cmd"}+a       wait 300
  @"target" is a short description of a visible element ("search field", "Search button", "second result"); Freefall locates it. A ref from find (@t1) also works. Never write pixel coordinates.
  To fill a field: click @"the field", then type "text", then press enter if it should submit.
- find(target): check whether an element exists and where; returns a ref like t1.
- check(question): yes/no question about the current screen, answered by a fast verifier. Use it to confirm an outcome instead of guessing.
- say(text): show a short message on screen (for things the user must read).
- draw(lines): draw on the user's screen to show where, never acting, one line per item:
    circle @"target" 30    step 1 @"target" "Type here"    label @"target" "This one"    arrow 40 40 @"target"
    answer "a written answer with details"    clear
  @"target" becomes the target's centre. Drawings fade after a few seconds; Esc clears them.
- task(op, text): op "delegate" hands long or multi-app jobs to the planner (it works while you keep talking; you get a note when it ends), "add" notes a task for later, "status" lists tasks, "stop" stops the delegated job.

If a tool fails, fix it or tell the user in a few words. If the user corrects you, follow the correction. Spelled letters ("J E V") mean that exact word."""

ACT_LINE_LIMIT = 12
OUT_RATE = 24_000  # the agent's voice, PCM16 mono, to the client
# Agent voice counts as still playing this long after its estimated end:
# the client starts playing a little after the audio arrives here.
PLAYBACK_SLACK_S = 1.0
# One-frame-a-second backends (`_spend_on_result`): how long the slot is held
# for a line that is on its way, and for the first frame after it ran.
RESULT_HOLD_S = 1.5
RESULT_FRAME_S = 0.5
NOT_PLAYING = float("-inf")
NOISE_S = 3.0  # loud for longer than this without any words: not speech
METER_S = 5.0  # how often the cost and the limits are checked
# A voice that delegates (GPT-Live): how long a delegation waits for the rest
# of the user's sentence, and how many words are enough to start without it.
DELEGATE_WAIT_S = 0.9
DELEGATE_EMPTY_WAIT_S = 2.5  # no words at all yet: the transcript trails the voice
EARLY_WORDS = 4
# Utterances at most this far apart are one request; a delegation this long
# after the last words is about nothing they said.
JOIN_GAP_S = 4.0
REQUEST_AGE_S = 15.0
ANSWER_WORDS = 4  # a reply of this many words answered what was said before it
# An echo is transcribed this long after the voice that made it.
ECHO_LAG_S = 0.8
NO_REQUEST = (
    "There is no new request in the user's words. The microphone may have heard your own voice. If the user did ask "
    "for something, have them say it again."
)
FILLER = frozenset({"please", "now", "and", "then", "so", "for", "me", "bitte", "por", "favor", "plz"})
NEEDS_BUTTON = (
    "The agent needs the user's approval before it goes on. Tell them to press the button on the screen: a spoken "
    "yes cannot approve it. If they say no, it is cancelled."
)
VOICE_CANNOT_APPROVE = "A spoken yes cannot approve this step. Ask the user to press the button on the screen."
BARGED_IN = "stopped: the user started talking over you"
HEARD_STOP = "refused: the user said stop; nothing runs until they ask again"

TOOLS = [
    ToolSpec(
        "act",
        'Run Freefall command lines in order (click @"target", type "text", press KEY, scroll, wait). Use @"description" or a find ref instead of coordinates.',
        {
            "type": "object",
            "properties": {
                "lines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": f"One command per item, at most {ACT_LINE_LIMIT} per call.",
                }
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "find",
        "Locate a visible UI element by description. Returns a ref (t1, t2...) for act, or found=false.",
        {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
    ),
    ToolSpec(
        "check",
        "Ask a fast verifier a yes/no question about the current screen, e.g. 'Does the result list show Jev?'.",
        {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    ),
    ToolSpec(
        "say",
        "Show a short message to the user on screen.",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    ),
    ToolSpec(
        "draw",
        'Draw on the user\'s screen to show where (circle, arrow, step badge, label, answer card, clear). Never acts. Use @"description" for a place.',
        {
            "type": "object",
            "properties": {
                "lines": {"type": "array", "items": {"type": "string"}, "description": "One draw line per item."}
            },
            "required": ["lines"],
        },
    ),
    ToolSpec(
        "task",
        "Task list and delegation. op: delegate (planner runs a long job in the background), add, status, stop.",
        {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["delegate", "add", "status", "stop"]},
                "text": {"type": "string"},
            },
            "required": ["op"],
        },
    ),
]

_VERB = re.compile(r"^\s*(?:[-*•>]+\s*|\d+[.)]\s+|`+)?([A-Za-z_]+)\b")
REF = re.compile(r'(?:(?<=^)|(?<=[\s(,]))@(?:"([^"]+)"|\'([^\']+)\'|(t\d+)\b)')
# Lines whose @"target" / @tN become coordinates: pointer actions, and
# Guide's `point` (it shows a place, never acts), whose target is only the
# word right after it: `point "instruction"` is text and stays verbatim.
REF_VERBS = POINTER | {"point"}
RAW_TOLERANCE_PX = 16


@dataclass
class Said:
    """One utterance of the user that no task was made of yet."""

    text: str
    start: float  # session clock
    end: float
    answered: bool = False  # the voice replied to it by itself


@dataclass
class LiveMetrics:
    started_t: float = 0.0
    frames_sent: int = 0
    frames_skipped: int = 0
    crops_sent: int = 0
    audio_s: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    decisions: int = 0
    decision_tokens: int = 0
    interrupts: int = 0
    errors: list[str] = field(default_factory=list)
    speech_events: list[tuple[float, bool]] = field(default_factory=list)


def voiced(pcm: bytes, threshold: float = 0.01) -> bool:
    """Cheap energy check on PCM16LE (RMS over full scale)."""
    import array
    import math

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2][:4800])  # first 100 ms is plenty
    if not a:
        return False
    return math.sqrt(sum(x * x for x in a[::4]) / len(a[::4])) / 32768 > threshold


QUEUED_AFTER_DENY = "skipped: an earlier action was denied, so this one did not run"

# Outcome words that mean the line did not run. They also appear inside text
# the user asked to type, so only the outcome is inspected, never the command.
_ACT_FAIL = ("denied", "error", "skipped", "busy", "refused")


def _escaped(text: str, i: int) -> bool:
    """Whether the quote at text[i] is escaped: an odd run of backslashes
    before it. quote() writes a name ending in a backslash as two backslashes
    and then the closing quote, which is not escaped."""
    n = 0
    while i - n - 1 >= 0 and text[i - n - 1] == "\\":
        n += 1
    return n % 2 == 1


def _trailing_group(text: str) -> str | None:
    """The text inside the last balanced parenthesis group at the end of
    `text`, or None. Parentheses inside double-quoted text (element names,
    typed text; inner quotes are backslash-escaped) do not count."""
    if not text.endswith(")"):
        return None
    depth, quoted = 0, False
    for i in range(len(text) - 1, -1, -1):
        c = text[i]
        if c == '"' and not _escaped(text, i):
            quoted = not quoted
        elif quoted:
            continue
        elif c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                return text[i + 1 : -1]
    return None


def act_denied(status: str) -> bool:
    """True when one `act` or `draw` result says the safety gate or the user
    denied that line: a bare `denied: ...` or the brain's trailing
    `(denied: ...)` group."""
    text = (status or "").strip()
    if text.startswith("denied"):
        return True
    return (_trailing_group(text) or "").startswith("denied")


def act_failed(status: str) -> bool:
    """True when one `act` result says that line did not run.

    A result is either a bare outcome (`busy: ...`, `denied: ...`) or a command
    plus the outcome the brain appends (`type "busy" (ok)`,
    `click 1 2 (denied: risk 1.00 (not confirmed))`).
    """
    text = (status or "").strip()
    if not text or text == "no result":
        return True
    # Only the brain's own trailing group counts: a reason can quote an
    # element name such as button "Send (ok)", which must never read as ok.
    outcome = _trailing_group(text)
    if outcome is None or not outcome.startswith((*_ACT_FAIL, "ok", "pointer ")):
        # No outcome group the brain wrote (bare "busy: ...", or a status
        # that cannot be read): fail closed, so it never lets a batch go on.
        return not text.endswith("(ok)")
    if outcome.startswith("ok"):
        return False
    if outcome.startswith("pointer "):
        kind = outcome.split()[1].rstrip(",") if len(outcome.split()) > 1 else ""
        return kind not in {"done", "pressed"}
    return outcome.startswith(_ACT_FAIL)


class LiveAgent:
    def __init__(
        self,
        session,
        backend: LiveBackend,
        resolver: Resolver,
        decider,
        *,
        crop_below: float = 0.3,
        keepalive_s: float = 60.0,
        idle_gap_s: float = 3.0,
        busy_hold_s: float = 4.0,
        burst_s: float = 2.0,
        speak: bool = False,
    ):
        self.s = session
        self.backend = backend
        self.resolver = resolver
        self.decider = decider
        self.crop_below = crop_below
        self.keepalive_s = keepalive_s
        # Frame pacing (LiveKit-style): the backend's max fps while the user
        # speaks or the agent acts, one frame per `idle_gap_s` otherwise.
        self.idle_gap_s = idle_gap_s
        self.busy_hold_s = busy_hold_s
        # For `burst_s` after an act line ran, changed frames go out at the
        # backend's `burst_fps` (public #71): the next step usually depends
        # on what the action just changed on screen.
        self.burst_s = burst_s
        # Spoken replies are opt-in: the model's voice goes to the client only
        # when it asked for it (live.start speak: true); transcripts always do.
        self.speak = speak
        # A backend that only talks hands requests to the planner
        # (`_delegate`) and may not take pictures at all.
        self.delegates = getattr(backend, "delegates", False) is True
        self.sees_screen = getattr(backend, "sees_screen", True) is not False
        self.voice: Any = backend  # its think() and tell(), used only when it delegates
        self.asks: list[Said] = []  # what the user said since the last delegation
        self.talk: deque[tuple[str, str]] = deque(maxlen=12)  # (who, text), the newest last
        self.spoken = ""  # Freefall's own recent words, to know its echo
        self._cut_voice = False  # this utterance already stopped the agent's voice
        self._delegating = asyncio.Lock()
        self._early: tuple[int, str] | None = None  # (task id, words) started mid-sentence
        self.speaking = False  # the user, by the backend's own detection
        self.utter_t = -1e9  # when their current (or last) utterance began
        self.last_words_t = -1e9
        self.last_voice_t = -1e9
        self.voice_run_t = -1e9  # when the current stretch of loud audio began
        self._skip_utterance = False  # the user pressed Stop while saying it
        self.last_tool_t = -1e9
        self.trace: list[dict[str, Any]] = []
        self.metrics = LiveMetrics()
        self.refs: dict[str, Found] = {}
        self.tasks: set[asyncio.Task] = set()
        self._tool_tasks: dict[str, asyncio.Task] = {}
        self._cancelled_calls: set[str] = set()
        # Answers to finished calls by id (the newest 64): a call the
        # server delivers again, after a reconnect, gets its answer again
        # and never runs a second time.
        self._answered: dict[str, dict] = {}
        self.repeated_calls = 0
        self.loops: list[asyncio.Task] = []
        self.audio_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=500)
        self.act_lock = asyncio.Lock()
        # Bumped when an act or draw line is denied. A call queued behind the
        # denied one (waiting on act_lock) sees it change and does not run.
        self.denials = 0
        self.last_act_t: float | None = None
        # True while an act line is on its way (gate, user's answer, client).
        self.posting = False
        self.agent_text = ""
        self.user_text = ""
        self.closed = False
        # Full-duplex models (gemini-live-duplex-1) send no `interrupted` and
        # cancel no tool calls: the agent does both when the user talks.
        self.duplex = getattr(backend, "full_duplex", False) is True
        self.playing_until = NOT_PLAYING  # session clock: estimated end of the voice sent
        self.voice_until = NOT_PLAYING  # when its voice was last heard in the room (`_own_voice`)
        self._barged: set[str] = set()  # call ids cancelled by a barge-in
        # Set by a spoken "stop" until the user speaks again: the agent's
        # voice is dropped and its tool calls (duplex ones come late) refused.
        self.heard_stop = False

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        await self.backend.connect(LIVE_PROMPT, TOOLS)
        self.metrics.started_t = self.s.clock.now()
        self.loops = [
            asyncio.create_task(self._events()),
            asyncio.create_task(self._audio()),
            asyncio.create_task(self._meter()),
        ]
        if self.sees_screen:
            self.loops.append(asyncio.create_task(self._frames()))

    async def close(self) -> None:
        self.closed = True
        self.cancel_tools()
        # A provider disconnect initiates shutdown from the event loop task itself.
        others = [t for t in self.loops if t is not asyncio.current_task()]
        for t in others:
            t.cancel()
        await asyncio.gather(*others, return_exceptions=True)
        await self.backend.close()

    def forget_requests(self) -> None:
        """The user stopped everything: what they had said so far, and the
        sentence they are in the middle of, start nothing any more."""
        self.asks.clear()
        self._early = None
        self._skip_utterance = self.speaking
        if self.delegates and self.s.current is not None:
            # By voice, button, Esc or a hand on the mouse: the voice did not
            # see it, and would go on saying that it is being done.
            t = asyncio.create_task(self._quietly(self.voice.think, "The user stopped the agent. It stopped all work."))
            self.tasks.add(t)
            t.add_done_callback(self.tasks.discard)

    def cancel_tools(self) -> list[asyncio.Task]:
        """Cancel the running tool calls and return them, so a caller can wait
        until they have let go of the session. The calling task is left
        alone: `task stop` is itself a tool and has to finish Session.stop
        and send its reply."""
        caller = asyncio.current_task()
        cancelled = [t for t in list(self.tasks) if t is not caller and not t.done()]
        for t in cancelled:
            t.cancel()
        return cancelled

    def feed_audio(self, pcm: bytes) -> None:
        """Client mic PCM16 24 kHz. Never blocks the receive loop."""
        try:
            self.audio_q.put_nowait(pcm)
        except asyncio.QueueFull:
            pass

    # ------------------------------------------------------------------- pumps
    async def _audio(self) -> None:
        while True:
            pcm = await self.audio_q.get()
            if pcm is None:
                return
            self.metrics.audio_s += len(pcm) / 2 / 24000
            if voiced(pcm):
                now = self.s.clock.now()
                if now - self.last_voice_t > 1.0:
                    self.voice_run_t = now
                self.last_voice_t = now
            await self.backend.send_audio(pcm, 24000)

    def user_talking(self) -> bool:
        """The user is speaking right now: by the backend's own detection, or
        by the microphone's level while Freefall itself is silent."""
        now = self.s.clock.now()
        if self.speaking:
            # An end that never arrived must not count for good.
            return now - max(self.last_words_t, self.last_voice_t) < 3.0
        if now < self.playing_until + PLAYBACK_SLACK_S:
            return False  # most likely its own voice in the microphone
        # The level comes before the first words of a transcript do. A fan or
        # a street is loud without a pause and never becomes words: it must
        # not hold up every risky step.
        return now - self.last_voice_t < 0.5 and now - self.voice_run_t < NOISE_S

    # ------------------------------------------------------------------- cost
    def minutes(self) -> float:
        billed = getattr(self.backend, "billed_minutes", None)
        open_for = max(0.0, (self.s.clock.now() - self.metrics.started_t) / 60)
        # The provider's own count comes now and then: never show, or limit,
        # less than the time the session has been open.
        return max(float(billed), open_for) if isinstance(billed, (int, float)) else open_for

    def cost_usd(self) -> float:
        """What this live session has cost so far, by the list prices in
        base.py. The planner and the safety check are billed on their own."""
        model = self.backend.model
        return self.metrics.usage.cost(priced_as(model)) + self.minutes() * per_minute(model)

    def limit_reached(self) -> str | None:
        """Why Live should end now, in words for the user, or None."""
        cfg, now = self.s.cfg, self.s.clock.now()
        cap = cfg.live_max_usd
        if cap > 0 and self.cost_usd() >= cap:
            return f"Live stopped: it reached your limit of ${cap:.2f} for one session"
        quiet = cfg.live_idle_off_min
        if quiet > 0 and not self.tasks and not self.s.turn_busy():
            last = max(self.metrics.started_t, self.last_words_t, self.last_tool_t)
            if now - last >= quiet * 60:
                return f"Live stopped: nobody spoke for {quiet:g} minutes"
        return None

    async def _meter(self) -> None:
        while True:
            await asyncio.sleep(METER_S)
            if why := self.limit_reached():
                if self.s.live is self:
                    await self.s.live_stop(reason=why)
                return
            await self.s.live_cost(self)

    def frame_gap(self) -> float:
        """Seconds between frames right now (see __init__)."""
        now = self.s.clock.now()
        fast = 1.0 / max(0.05, self.backend.max_fps)
        if self.last_act_t is not None and now - self.last_act_t < self.burst_s:
            burst = getattr(self.backend, "burst_fps", self.backend.max_fps)
            return min(fast, 1.0 / max(0.05, burst))
        busy = now - self.last_voice_t < 1.0 or now - self.last_tool_t < self.busy_hold_s or bool(self.tasks)
        return fast if busy else max(fast, self.idle_gap_s)

    def frame_held(self, f: Frame) -> bool:
        """True while the client holds frames, or for a frame from before the
        hold cleared (Session.frame_hold): such a frame is never sent, at any
        rate. Without a session hold check, nothing counts as held."""
        hold = getattr(self.s, "frame_hold", None)
        return hold is not None and hold(f) is not None

    def crop_gap(self) -> float:
        """Seconds between updates that carry only changed regions. They are a
        few percent of a screen, so a backend may name a faster pace for them
        (`crop_fps`), used while the user speaks or the agent acts."""
        gap = self.frame_gap()
        fps = getattr(self.backend, "crop_fps", 0.0)
        fps = fps if isinstance(fps, (int, float)) else 0.0
        if not self.backend.prefers_crops or fps <= 0 or gap > 1.0 / max(0.05, self.backend.max_fps):
            return gap  # at rest nothing goes faster
        return min(gap, 1.0 / fps)

    async def _spend_on_result(self, seen: bool) -> None:
        """A backend that takes one frame a second should get the screen after
        an action, not the moment before it: with the slot just spent, the
        model would wait up to a second to see what its click did. While a
        line is on its way hold the slot (briefly: the user may be answering a
        confirmation), then prefer a frame from after the line ran."""
        if not seen or getattr(self.backend, "burst_fps", self.backend.max_fps) > 1.0 or not self.posting:
            return
        until = time.monotonic() + RESULT_HOLD_S
        while self.posting and time.monotonic() < until:
            await asyncio.sleep(0.03)
        done = self.last_act_t
        if not self.posting and done is not None:
            await self.s.ring.wait_for(lambda f: f.t > done, timeout=RESULT_FRAME_S)

    async def _frames(self) -> None:
        """Changed frames only, paced by activity (`frame_gap`). A backend that
        bills or keeps each image separately gets just the changed regions of
        a small change (changes.py), several times a second while it matters."""
        ring = self.s.ring
        last_seq, last_sent, prev = 0, -1e9, None
        while True:
            f = await ring.wait_for(lambda f, after=last_seq: f.seq > after, timeout=5)
            if f is None:
                f = ring.newest()
                idle = getattr(self.backend, "idle_s", 0.0)
                # While the client holds frames the newest one may be stale:
                # never resend it as if it were the screen now.
                held = getattr(self.s, "frames_held", None) is not None or (f is not None and self.frame_held(f))
                if f is not None and prev is not None and idle > self.keepalive_s and not held:
                    await self.backend.send_frame(f)  # keeps the 120 s idle timer away
                continue
            while True:
                # Wait out the gap, but wake early when the user starts talking.
                while (wait := self.crop_gap() - (time.monotonic() - last_sent)) > 0:
                    await asyncio.sleep(min(wait, 0.1))
                await self._spend_on_result(prev is not None)
                f = ring.newest()
                last_seq = f.seq
                if self.frame_held(f):
                    self.metrics.frames_skipped += 1
                    break
                try:
                    with Image.open(BytesIO(f.jpeg)) as im:
                        img = im.convert("RGB")
                except Exception:
                    break
                changed = regions(prev, img)
                if not changed:
                    self.metrics.frames_skipped += 1
                    break
                crop = self.backend.prefers_crops and prev is not None and changed.fraction < self.crop_below
                wait = self.frame_gap() - (time.monotonic() - last_sent)
                if not crop and wait > 0:
                    # A whole screen keeps the slower pace. Look again after a
                    # moment: the newest screen is what the model should get.
                    await asyncio.sleep(min(wait, 0.25))
                    continue
                if crop:
                    ok = await self._send_regions(f, img, changed.boxes)
                else:
                    ok = await self.backend.send_frame(f, "")
                if ok:
                    self.metrics.frames_sent += 1
                    self.metrics.crops_sent += len(changed.boxes) if crop else 0
                    last_sent = time.monotonic()
                    prev = img
                break

    async def _send_regions(self, f: Frame, img: Image.Image, boxes: tuple[Box, ...]) -> bool:
        parts = [self._crop(f, img, box) for box in boxes]
        together = getattr(self.backend, "send_regions", None)
        if together is not None:
            return await together(parts)
        ok = False
        for frame, note in parts:
            ok = await self.backend.send_frame(frame, note) or ok
        return ok

    def _crop(self, f: Frame, img: Image.Image, box: Box) -> tuple[Frame, str]:
        x0, y0, x1, y1 = box
        pad = 24
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
        buf = BytesIO()
        img.crop((x0, y0, x1, y1)).save(buf, "JPEG", quality=75)
        note = f"Screen update: only the region x={x0} y={y0} w={x1 - x0} h={y1 - y0} of the {img.width}x{img.height} screen changed; this image is that region."
        return Frame(
            buf.getvalue(), x1 - x0, y1 - y0, f.t, seq=f.seq, meta=dict(f.meta, crop=[x0, y0, x1 - x0, y1 - y0])
        ), note

    async def _events(self) -> None:
        async for ev in self.backend.events():
            try:
                await self._on_event(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.metrics.errors.append(f"{type(exc).__name__}: {exc}"[:200])
            if ev.kind == "closed":
                if self.s.live is self:
                    await self.s.live_stop(disconnected=True)
                return

    async def _on_event(self, ev: LiveEvent) -> None:
        s = self.s
        if ev.kind == "tool_call":
            if ev.call_id and (ev.call_id in self._tool_tasks or ev.call_id in self._answered):
                # The same call again (a reconnect that resends it): never a
                # second click. A running call answers when it finishes.
                self.repeated_calls += 1
                self.trace.append({"t": round(s.clock.now(), 3), "repeated_call": ev.name})
                if ev.call_id in self._answered:
                    await self._reply(ev, self._answered[ev.call_id])
                return
            if self.heard_stop:
                self.trace.append({"t": round(s.clock.now(), 3), "refused_after_stop": ev.name})
                await self._reply(ev, {"ok": False, "error": HEARD_STOP})
                return
            t = asyncio.create_task(self._tool(ev))
            self.tasks.add(t)
            if ev.call_id:
                self._tool_tasks[ev.call_id] = t

            def _done(task: asyncio.Task, cid: str = ev.call_id) -> None:
                self.tasks.discard(task)
                if cid:
                    self._cancelled_calls.discard(cid)
                    self._barged.discard(cid)
                    # Cancelled before it answered: still never run again.
                    self._answered.setdefault(cid, {"ok": False, "error": "cancelled"})
                    if self._tool_tasks.get(cid) is task:
                        self._tool_tasks.pop(cid, None)

            t.add_done_callback(_done)
        elif ev.kind == "tool_cancel":
            for cid in ev.args.get("ids") or ():
                cid_str = str(cid)
                task = self._tool_tasks.get(cid_str)
                if task is not None and not task.done():
                    self._cancelled_calls.add(cid_str)
                    task.cancel()
        elif ev.kind == "delegate":
            t = asyncio.create_task(self._delegate(ev.call_id))
            self.tasks.add(t)
            t.add_done_callback(self.tasks.discard)
        elif ev.kind == "transcript_in":
            self.last_words_t = s.clock.now()
            self.user_text = (self.user_text + ev.text) if not ev.final else ev.text
            if ev.final and getattr(s, "confirming", None) and is_no(ev.text):
                s.deny_pending()  # a spoken no is always enough; a yes never is
            elif self.delegates:
                if ev.final:
                    self.speaking = False  # before anyone reads the finished sentence
                await self._heard(ev)
            self.trace.append({"t": round(s.clock.now(), 3), "user": self.user_text[-200:]})
            await s.emit("live.transcript", role="user", text=self.user_text[-400:], final=ev.final)
            if ev.final and self.duplex and is_stop(ev.text):
                await self._spoken_stop()
        elif ev.kind == "transcript_out":
            if self.heard_stop:
                return
            self.agent_text += ev.text
            self.spoken = (self.spoken + ev.text)[-800:]
            await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=False)
        elif ev.kind == "audio_out":
            if self.speak and not self.heard_stop:
                now = s.clock.now()
                self.playing_until = max(now, self.playing_until) + len(ev.audio) / 2 / OUT_RATE
                self.voice_until = self.playing_until
                await s.emit_media(3, ev.audio)
        elif ev.kind == "activity":
            self.metrics.speech_events.append((s.clock.now(), ev.active))
            self.trace.append({"t": round(s.clock.now(), 3), "vad": "start" if ev.active else "end"})
            self.speaking = ev.active
            if ev.active:
                self.utter_t = s.clock.now()
                self.user_text = ""
                self._skip_utterance = False  # a new sentence counts again
                if self.delegates:
                    self._cut_voice = False  # decided on the words (`_heard`)
                elif self.duplex:
                    self.heard_stop = False
                    await self._barge_in()
            await s.emit("live.activity", who="user", active=ev.active)
        elif ev.kind == "interrupted":
            # Discard the partial reply before either turn_complete or the next reply arrives.
            self.agent_text = ""
            self._voice_off()
            self.metrics.interrupts += 1
            await s.emit("live.activity", who="agent", active=False, interrupted=True)
        elif ev.kind == "turn_complete":
            if self.agent_text.strip():
                self.trace.append({"t": round(s.clock.now(), 3), "agent": self.agent_text[-200:]})
                self.talk.append(("Freefall", self.agent_text.strip()[:300]))
                if len(words(self.agent_text)) >= ANSWER_WORDS:
                    for said in self.asks:
                        said.answered = True
                self.spoken = (self.spoken + " ")[-800:]
                await s.emit("live.transcript", role="agent", text=self.agent_text[-400:], final=True)
            self.agent_text = ""
        elif ev.kind == "usage" and ev.usage:
            self.metrics.usage.add(ev.usage)
        elif ev.kind == "error":
            self.metrics.errors.append(ev.text[:200])

    async def _barge_in(self) -> None:
        """The user started talking on a full-duplex backend, which sends no
        `interrupted` and cancels nothing itself: tool calls still running
        stop before their next line and answer that the user talked over
        them, and while the agent's voice is still playing the client is
        told to drop it (`interrupted`), as the server does on other models."""
        s = self.s
        # (A voice that delegates runs no tools itself. Its planner keeps
        # working while the user talks; a correction arrives as a new request.)
        for cid, task in list(self._tool_tasks.items()):
            if not task.done():
                self._barged.add(cid)
                task.cancel()
        if s.clock.now() < self.playing_until + PLAYBACK_SLACK_S:
            self._voice_off()
            self.agent_text = ""
            self.metrics.interrupts += 1
            self.trace.append({"t": round(s.clock.now(), 3), "barge_in": True})
            await s.emit("live.activity", who="agent", active=False, interrupted=True)

    async def _spoken_stop(self) -> None:
        """The user's whole utterance was a stop word ("stop", "arrête"...):
        stop like Esc twice (tools, a delegated job), drop the agent's queued
        voice, and refuse its tool calls until the user speaks again."""
        s = self.s
        self.heard_stop = True
        self._voice_off()
        self.agent_text = ""
        self.trace.append({"t": round(s.clock.now(), 3), "spoken_stop": True})
        await s.emit("live.activity", who="agent", active=False, interrupted=True)
        await s.stop()

    # ------------------------------------------------- a voice that delegates
    async def _quietly(self, send, *args) -> None:
        """A note to the voice model that must never fail the work itself."""
        try:
            await send(*args)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.metrics.errors.append(f"voice note: {exc}"[:200])

    def _voice_off(self) -> None:
        """The agent's voice stops now: nothing of it plays any more."""
        self.playing_until = NOT_PLAYING
        self.voice_until = min(self.voice_until, self.s.clock.now())

    def _own_voice(self, text: str) -> bool:
        """The microphone heard Freefall itself: this utterance began while
        its voice was playing, and it is made of the words it just said. A
        user who repeats them after it finished is not an echo."""
        return self.utter_t <= self.voice_until + ECHO_LAG_S and is_echo(text, self.spoken)

    async def _heard(self, ev: LiveEvent) -> None:
        """The user's words on a voice that delegates. They stop the agent's
        voice (unless they are only "mm-hm", or its own echo), and they are
        the only thing a request is made of."""
        said = self.user_text
        if not self._cut_voice and not is_backchannel(said) and not self._own_voice(said):
            self._cut_voice = True
            self.heard_stop = False
            await self._barge_in()
        if not ev.final:
            return
        if self._skip_utterance:
            self._skip_utterance = False
            return
        if self._own_voice(said):
            self.trace.append({"t": round(self.s.clock.now(), 3), "echo_ignored": len(said)})
            return
        if self.s.confirming and is_yes(said):
            await self._quietly(self.voice.tell, VOICE_CANNOT_APPROVE)
            return
        self.talk.append(("User", said[:300]))
        if self._early is not None:
            self._sentence_over(said)
            return
        self.asks.append(Said(said, self.utter_t, self.last_words_t))
        del self.asks[:-12]

    def _sentence_over(self, said: str) -> None:
        """The user finished the sentence whose first half already started a
        job: hand that job the whole request. When it was done before they
        were, what is left becomes a job of its own."""
        s = self.s
        early, self._early = self._early, None
        if early is None or s.finish_request(early[0], said):
            return
        first, whole = words(early[1]), words(said)
        rest = whole[len(first) :] if whole[: len(first)] == first else whole
        if not [w for w in rest if w not in FILLER and not is_backchannel(w)]:
            return  # "please", "thanks": nothing was left to do
        self.asks.append(Said(said, self.utter_t, self.last_words_t))
        note = ""
        if s.running_request() is None:  # else `_delegate` says what is running
            ended = s.describe(s.tasks.get(early[0]))
            done = s.outcomes.get(early[0]) or (ended.get("notes") or [""])[-1] or ended["state"]
            note = (
                f"Work on the first part of this request ({early[1]!r}) already ended while the user was still "
                f"speaking ({ended['state']}: {done}). Do only what is left, and undo it only if the rest says so."
            )
        t = asyncio.create_task(self._delegate(None, note, goes_on=True))
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    def _pending(self) -> list[Said]:
        """The utterances that make the request now: the newest one and those
        just before it. Talk from longer ago, or that the voice answered
        itself, is context and never a part of the task."""
        now, chain = self.s.clock.now(), []
        for said in reversed(self.asks):
            if said.answered:
                break
            later = chain[-1].start if chain else (self.utter_t if self.speaking else now)
            if later - said.end > (JOIN_GAP_S if chain or self.speaking else REQUEST_AGE_S):
                break
            chain.append(said)
        return chain[::-1]

    async def _request(self) -> tuple[str, bool]:
        """What the user asks for now, and whether they are still in the
        middle of saying it."""
        waited = 0.0
        while waited < (DELEGATE_WAIT_S if self._pending() or self.speaking else DELEGATE_EMPTY_WAIT_S):
            if self._pending() and not self.speaking:
                break
            await asyncio.sleep(0.05)
            waited += 0.05
        half = self.user_text.strip() if self.speaking and not self._skip_utterance else ""
        if half and (is_backchannel(half) or self._own_voice(half)):
            half = ""
        while half and len(words(half)) < EARLY_WORDS and self.speaking and waited < 8.0:
            await asyncio.sleep(0.05)  # "could you": not a request yet
            waited += 0.05
            half = self.user_text.strip()
        if half and not self.speaking:
            half = ""  # it ended meanwhile and is in `asks`
        parts = [said.text for said in self._pending()]
        if not parts and not half and self.asks and self.s.clock.now() - self.asks[-1].end <= REQUEST_AGE_S:
            # The voice said "sure, doing that now" before it handed it over.
            parts = [self.asks[-1].text]
        self.asks.clear()
        return " ".join([*parts, half]).strip(), bool(half)

    async def _delegate(self, delegation_id: str | None, note: str = "", goes_on: bool = False) -> None:
        """The voice model handed over a request: run it as a planner task.
        The model names no task (gpt_live.py); the user's own words are it.
        `goes_on`: the rest of a sentence whose first half already ran."""
        s, b = self.s, self.voice
        async with self._delegating:
            if self._early is not None and self.speaking:
                # The same sentence again: its first half is running or done,
                # and its end brings the rest (`_sentence_over`).
                await self._quietly(b.think, "The agent is already working on this sentence.", delegation_id)
                return
            ask, half = await self._request()
            if not ask:
                self.trace.append({"t": round(s.clock.now(), 3), "delegated_nothing": True})
                await self._quietly(b.think, NO_REQUEST, delegation_id)
                return
            context = self._context(ask) + ([note] if note else [])
            earlier = s.job_brain
            running = s.running_request()
            if running is not None:
                # The user corrects or adds to what is running: one job knows both.
                context.append(running)
                goes_on = True
                await s.stop(notify=False)
            self.trace.append({"t": round(s.clock.now(), 3), "delegated": ask[-200:], "early": half})
            self.last_tool_t = s.clock.now()
            try:
                t = await s.start(ask, user=False, context=context, partial=half, earlier=earlier, same_job=goes_on)
            except Exception as exc:
                why = str(exc) or type(exc).__name__
                await s.emit("error", code=s.start_error_code(exc), message=why[:300])
                await self._quietly(b.tell, f"The agent could not start: {why}", delegation_id)
                return
            self._early = (t["task_id"], ask) if half else None
            if half and not self.speaking and self.asks:
                self._sentence_over(self.asks.pop().text)  # it ended while the job was starting
            watcher = asyncio.create_task(self._watch_delegate(t["task_id"], delegation_id))
            self.tasks.add(watcher)
            watcher.add_done_callback(self.tasks.discard)
        await self._quietly(b.think, "The agent is working on it.", delegation_id)

    def _context(self, ask: str) -> list[str]:
        """The talk before this request, so "the second one" means something."""
        before = [(who, text) for who, text in self.talk if text not in ask][-6:]
        if not before:
            return []
        lines = "; ".join(f"{who}: {json.dumps(text, ensure_ascii=False)}" for who, text in before)
        return [f"Earlier in this spoken conversation (context only, the task is the request): {lines}"[:1200]]

    def announce_confirm(self) -> None:
        """A confirmation is on screen: say so, since the user may not look.
        Never waits: the question must not depend on the voice model."""
        if self.delegates:
            t = asyncio.create_task(self._quietly(self.voice.tell, NEEDS_BUTTON))
            self.tasks.add(t)
            t.add_done_callback(self.tasks.discard)

    # ------------------------------------------------------------------- tools
    async def _tool(self, ev: LiveEvent) -> None:
        t0 = self.s.clock.now()
        self.last_tool_t = t0
        handler = {
            "act": self.tool_act,
            "find": self.tool_find,
            "check": self.tool_check,
            "say": self.tool_say,
            "task": self.tool_task,
            "draw": self.tool_draw,
        }.get(ev.name)
        try:
            result = await handler(**ev.args) if handler else {"ok": False, "error": f"unknown tool {ev.name}"}
        except asyncio.CancelledError:
            if ev.call_id in self._cancelled_calls:
                self._cancelled_calls.discard(ev.call_id)
                raise
            barged = ev.call_id in self._barged
            self._barged.discard(ev.call_id)
            result = {"ok": False, "error": BARGED_IN if barged else "stopped by the user"}
            await self._reply(ev, result)
            raise
        except TypeError as exc:
            result = {"ok": False, "error": f"bad arguments: {exc}"[:200]}
        except Exception as exc:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
        done = self.s.clock.now()
        self.last_tool_t = done
        self.metrics.tool_calls.append(
            {"t": t0, "done_t": done, "name": ev.name, "args": ev.args, "ok": bool(result.get("ok", True))}
        )
        self.trace.append(
            {"t": round(t0, 3), "ms": round((done - t0) * 1000), "tool": ev.name, "args": ev.args, "result": result}
        )
        await self._reply(ev, result)

    async def _reply(self, ev: LiveEvent, result: dict) -> None:
        if ev.call_id:
            self._answered[ev.call_id] = result
            while len(self._answered) > 64:
                self._answered.pop(next(iter(self._answered)))
        try:
            await self.backend.send_tool_result(ev.call_id, ev.name, result)
        except Exception as exc:
            self.metrics.errors.append(f"tool reply: {exc}"[:200])

    def _ref(self, found: Found) -> str:
        key = f"t{len(self.refs) + 1}"
        self.refs[key] = found
        return key

    async def tool_find(self, target: str = "") -> dict:
        f = await self.resolver.find(target, wait_s=0.6)
        if f is None:
            return {"ok": True, "found": False, "target": target}
        await self.s.emit(
            "ink.draw",
            shape="circle",
            params={"x": f.x - 14, "y": f.y - 14, "w": 28, "h": 28},
            color="#4285ff",
            ttl_ms=900,
        )
        return {"ok": True, "found": True, "ref": self._ref(f), "label": f.label, "via": f.via}

    async def _resolve_line(self, line: str) -> tuple[str | None, str | None]:
        """Replace @"target" / @tN with coordinates. Returns (line, error)."""
        m_verb = _VERB.match(line)
        verb = VERB_ALIASES.get(m_verb.group(1).lower(), m_verb.group(1).lower()) if m_verb else ""
        resolved = line
        if verb in REF_VERBS and REF.search(resolved):
            parts: list[str] = []
            pos = 0
            target_at = len(line) - len(line[m_verb.end() :].lstrip())
            for m in REF.finditer(resolved):
                if verb == "point" and m.start() != target_at:
                    continue
                parts.append(resolved[pos : m.start()])
                desc = m.group(1) or m.group(2)
                if desc:
                    f = await self.resolver.find(desc)
                    if f is None:
                        return None, f"could not find {desc!r} on screen"
                    self._ref(f)
                else:
                    f = self.refs.get(m.group(3))
                    if f is None:
                        return None, f"unknown ref {m.group(3)}"
                parts.append(f"{f.x} {f.y}")
                pos = m.end()
            parts.append(resolved[pos:])
            resolved = "".join(parts)
        frame = self.s.ring.newest()
        p = parse_line(resolved, width=frame.width if frame else None, height=frame.height if frame else None)
        if isinstance(p, Rejected):
            return None, f"bad line {line!r}: {p.reason}"
        if p is None:
            return None, f"not a command: {line!r}"
        if p.verb in POINTER:
            pts = (
                [(p.args["x1"], p.args["y1"]), (p.args["x2"], p.args["y2"])]
                if p.verb == "drag"
                else [(p.args["x"], p.args["y"])]
            )
            for x, y in pts:
                near = any(
                    abs(f.x - x) <= RAW_TOLERANCE_PX and abs(f.y - y) <= RAW_TOLERANCE_PX for f in self.refs.values()
                )
                if not near:
                    return None, f'{line!r}: use @"description" or a find ref, not raw coordinates'
        return resolved, None

    async def tool_act(self, lines: list[str] | str = ()) -> dict:
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        # Refuse an oversized batch before taking the turn or sending a line.
        # Running only its first lines and reporting success would make the
        # model retry the whole batch and repeat the part that already ran.
        if len(lines) > ACT_LINE_LIMIT:
            return {"ok": False, "done": [], "error": f"act accepts at most {ACT_LINE_LIMIT} lines. No lines ran."}
        batch = tuple(lines)  # the checked batch, unchanged across awaits
        done: list[str] = []
        denials = self.denials
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": done, "error": QUEUED_AFTER_DENY}
            # One turn for the whole batch: a typed request, an instant
            # command or a delegated task cannot start between two lines
            # (while the next target is looked up) and act in the middle.
            with self.s.live_turn() as held:
                if not held:
                    return {
                        "ok": False,
                        "done": done,
                        "error": "busy: another action is running (task stop to cancel it)",
                    }
                for line in batch:
                    self.posting = True
                    try:
                        resolved, err = await self._resolve_line(line.strip())
                        if err:
                            return {"ok": False, "done": done, "error": err}
                        out = await self.s.live_act([resolved])
                        self.last_act_t = self.s.clock.now()
                    finally:
                        self.posting = False
                    status = out[-1] if out else "no result"
                    done.append(status)
                    if act_failed(status):
                        if act_denied(status):
                            self.denials += 1
                        return {"ok": False, "done": done, "error": status}
        return {"ok": True, "done": done}

    async def tool_draw(self, lines: list[str] | str = ()) -> dict:
        """Draw lines only (draw.py), through the same path as act: the brain's
        draw limits, the client's checks. @"target" becomes its centre."""
        if isinstance(lines, str):
            lines = [l for l in lines.splitlines() if l.strip()]
        if not lines:
            return {"ok": False, "error": "no lines"}
        frame = self.s.ring.newest()
        ready: list[str] = []
        for line in lines[:12]:
            line = line.strip()
            while m := REF.search(line):
                desc = m.group(1) or m.group(2)
                f = await self.resolver.find(desc) if desc else self.refs.get(m.group(3))
                if f is None:
                    return {"ok": False, "error": f"could not find {desc or m.group(3)!r} on screen"}
                if desc:
                    self._ref(f)
                line = line[: m.start()] + f"{f.x} {f.y}" + line[m.end() :]
            p = parse_line(line, width=frame.width if frame else None, height=frame.height if frame else None)
            if not isinstance(p, Command) or p.verb not in draw.ALL_DRAW_VERBS:
                reason = p.reason if isinstance(p, Rejected) else "not a draw line"
                return {"ok": False, "error": f"{line!r}: {reason}"}
            ready.append(p.raw)
        denials = self.denials
        async with self.act_lock:
            if self.denials != denials:
                return {"ok": False, "done": [], "error": QUEUED_AFTER_DENY}
            out = await self.s.live_act(ready)
            if any(act_denied(o) for o in out):
                self.denials += 1
        failed = any(o.startswith("busy") or "denied" in o or "error" in o or "not drawn" in o for o in out)
        return {"ok": not failed, "done": out}

    async def tool_check(self, question: str = "") -> dict:
        if self.last_act_t is not None:
            # look at a frame taken after the last action
            await self.s.ring.wait_for(lambda f: f.t > self.last_act_t + 0.15, timeout=1.2)
        frame = self.s.ring.newest()
        if frame is None:
            return {"ok": False, "error": "no screen frame"}
        q = Question(name="check", kind="predicate", instructions=question or "Is the task done?")
        async with asyncio.timeout(8):
            answers = await self.decider.decide([q], images=[frame])
        self.metrics.decisions += 1
        p = answers[0].probability if answers else None
        if p is None:
            return {"ok": False, "error": "no answer"}
        return {"ok": True, "answer": "yes" if p >= 0.5 else "no", "probability": round(p, 2)}

    async def tool_say(self, text: str = "") -> dict:
        await self.s.emit("say", text=text[:300])
        return {"ok": True}

    async def tool_task(self, op: str = "status", text: str = "") -> dict:
        s = self.s
        if op == "delegate":
            if not text.strip():
                return {"ok": False, "error": "delegate needs text"}
            try:
                # The live model wrote this text: never a user task for memory.
                t = await s.start(text, user=False)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            watcher = asyncio.create_task(self._watch_delegate(t["task_id"]))
            self.tasks.add(watcher)
            watcher.add_done_callback(self.tasks.discard)
            return {
                "ok": True,
                "task_id": t["task_id"],
                "state": t["state"],
                "note": "the planner is working; you will get a note when it ends",
            }
        if op == "add":
            t = s.tasks.add(text)
            await s.publish_tasks()
            return {"ok": True, "task_id": t.id}
        if op == "stop":
            await s.stop()
            return {"ok": True}
        return {"ok": True, "tasks": [s.describe(t) for t in s.tasks.recent(8)]}

    async def _watch_delegate(self, task_id: int, delegation_id: str | None = None) -> None:
        job = self.s.job
        if job is not None:
            await asyncio.gather(job, return_exceptions=True)
        d = self.s.describe(self.s.tasks.get(task_id))
        note = (d.get("notes") or [""])[-1]
        self.last_tool_t = self.s.clock.now()
        if self.delegates:
            state = "asked" if task_id in self.s.asked else d["state"]
            outcome = self.s.outcomes.get(task_id) or note
            lead = {
                "done": "The agent finished. Its report",
                "asked": "The agent has a question for the user",
            }.get(state, "The agent stopped before it was finished. The reason")
            await self._quietly(self.voice.tell, f"{lead}: {outcome or 'done'}", delegation_id)
            return
        await self.backend.send_text(f"[Freefall note] Delegated task #{task_id} ended ({d['state']}): {note}"[:500])

    # ----------------------------------------------------------------- report
    def summary(self) -> dict[str, Any]:
        m = self.metrics
        mins = max(1e-6, (self.s.clock.now() - m.started_t) / 60)
        cost = self.cost_usd()
        return {
            "provider": self.backend.name,
            "frames_sent": m.frames_sent,
            "frames_per_min": round(m.frames_sent / mins, 1),
            "crops_sent": m.crops_sent,
            "audio_s": round(m.audio_s, 1),
            "tool_calls": len(m.tool_calls),
            "usage": json.loads(json.dumps(m.usage.__dict__)),
            "cost_usd": round(cost, 5),
            "resolver": dict(self.resolver.stats),
            "decisions": m.decisions,
            "interrupts": m.interrupts,
            "errors": m.errors[-5:],
        }
