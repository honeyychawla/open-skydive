# What this version adds

This is a custom version of [Freefall](https://github.com/walidboulanouar/freefall)
(MIT, based on commit e96ce3e of 22 December 2026). It adds what was missing next
to OpenAI Skydive and the best ideas of
[Opensky](https://github.com/saadkamal/opensky) (MIT). No Opensky code was copied.

## Build it on a Mac

You need a Mac with Apple silicon, macOS 14 or later, Apple's free Command Line
Tools and Python 3.11 or later. The script offers to install what is missing.

1. Quit any other Freefall that is running.
2. Open Terminal, type `sh` and a space, drag the file `build-mac.command` from
   this folder into the window, and press Return. (Double-clicking works too, but
   macOS blocks it the first time for a file that was downloaded.)
3. Freefall opens. Pick your model, paste its key and allow the three permissions.

Keep this folder: the app runs its brain from here. Building again keeps the
permissions, because every build is signed with the same identity on your Mac.

### The setup with three APIs

| Job | Where | Choice | Key |
| --- | --- | --- | --- |
| Brain | Settings > Models | Anthropic, `claude-sonnet-5-6` | Anthropic |
| Safety check | Settings > Models > Safety check | Gemini Decision | Gemini |
| Voice | Settings > Voice > Live | GPT-Live with your model | OpenAI |

Turn on Settings > Voice > Speak replies to hear it. Start in **Dry-run**, then
move to **Background**. Use a test account for your first sends and deletes.

## What is new

**Live screen.**
- Every pixel is compared. A single typed letter or a selection outline was
  missed before; both are seen now. A blinking text cursor is ignored.
- Only the parts that changed are sent (up to three regions). Two small changes
  in opposite corners sent 95% of the screen before, now under 1%.
- OpenAI Realtime gets up to 3 small updates a second while you talk or it works.
  Before, it got one every two seconds, and more only just after an action.
- Gemini Live takes one picture a second; that is Google's limit. Freefall now
  spends that picture on the result of an action, not on the moment before it.

**GPT-Live with your own model.** OpenAI's voice talks with you, and you can
interrupt it. Your model sees the screen and does the work.
- A task is made only of what the microphone heard, never of what the voice model
  makes up or reads in a report. Older talk, and questions the voice answered
  itself, are context and not part of the task.
- "mm-hm" does not interrupt it. When the microphone picks up Freefall's own voice,
  those words are left out. That is a filter on the words, not real echo
  cancellation: use headphones if you can, and always with the other voices.
- It starts on a clear half sentence and takes in the rest. A correction replaces
  the running job, which is told what was already done.

**Nothing risky in the middle of a sentence.** Safe steps may start while you
speak. A send, delete or payment waits until you finish, and then always asks,
even with confirmations turned off.

**No second send by mistake.** A follow-up like "and tell me when she answers"
does not send the same message again without asking.

**Yes needs a click, no does not.** A spoken yes never approves anything. A spoken
no cancels at once, if the voice you use writes down what you say.

**Click by number.** Say "show numbers", then "click 7". No AI and no cost. A
number on a Delete button still asks first, and nothing is clicked when the
button moved or changed meanwhile. Mac only.

**Live costs.** The popover shows what a session has cost. It ends at a spending
limit ($2 at first) and after 10 minutes without speech. Both are in Settings >
Voice. Your own model and the safety check are billed separately.

**Settings** for the live voice, the safety check and the limits.

**Updates** do not come from the original project, since that would remove these
changes.

## What to know

- The Mac app was changed on a Linux computer, where its windows cannot run. Its
  shared logic is compiled and tested; the first full Mac build is yours.
- No real AI service was called. The GPT-Live messages were checked against the
  definitions in OpenAI's official Python library (3.75.0).
- It is not signed for other people. To share it, set the Apple secrets listed at
  the top of `.github/workflows/release.yml` and give it your own name and icon:
  "Freefall" belongs to its authors.
