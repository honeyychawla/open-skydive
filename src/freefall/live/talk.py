"""Small judgments about live speech, made here and not by a model.

  is_backchannel(text)      "mm-hm", "okay": listening noises, no interruption
  is_echo(text, spoken)     the microphone heard Freefall's own voice
  is_yes(text), is_no(text) the whole utterance is a yes or a no

All of them look at whole utterances only, so "yes, but use the other one" is
a request and "no, the second one" is a correction.
"""

from __future__ import annotations

from difflib import SequenceMatcher

from ..audio.utterance import _norm, clean_transcript


def words(text: str) -> list[str]:
    return _norm(clean_transcript(text)).split()


def _phrases(*groups: str) -> frozenset[str]:
    return frozenset(_norm(p) for g in groups for p in g.split("|"))


_BACKCHANNEL = _phrases(
    "mm|mhm|mm-hm|mm hm|mmhm|hmm|hm|uh-huh|uh huh|uh|um|ah|oh|aha|yeah|yep|yes|ok|okay|right|sure|cool|nice|great|good"
    "|got it|i see|alright|all right|thanks|thank you|perfect|wow",
    "oui|d'accord|merci|si|sí|vale|gracias|claro|ja|genau|danke|sim|certo|obrigado|obrigada",
    "हाँ|हां|ठीक है|अच्छा|जी|धन्यवाद|शुक्रिया|نعم|طيب|حسنا|شكرا|嗯|好|好的|对|はい|うん|네|응|да|хорошо|спасибо",
)
_YES = _phrases(
    "yes|yeah|yep|yup|sure|ok|okay|do it|go ahead|go for it|confirm|confirmed|allow|allow it|approve|approved|send it"
    "|yes please|yes do it|yes go ahead|yes send it|delete it|pay|pay it|buy it",
    "oui|vas-y|sí|si|dale|adelante|ja|mach das|sim|हाँ|हां|कर दो|भेज दो|نعم|好|好的|はい|네|да",
)
_NO = _phrases(
    "no|nope|no no|don't|do not|don't do it|don't do that|don't send it|don't send|no don't|no thanks|not now|wait|no wait"
    "|hold on|deny|decline|reject",
    "non|attends|no lo hagas|espera|nein|warte|não|nao|espere|नहीं|मत करो|रुको|لا|不|不要|不行|いいえ|だめ|아니|아니요|нет|подожди",
)


def is_backchannel(text: str) -> bool:
    said = words(text)
    if not said or len(said) > 4:
        return False
    # "yeah yeah", "okay great": every part is a listening noise.
    return " ".join(said) in _BACKCHANNEL or all(w in _BACKCHANNEL for w in said)


def is_yes(text: str) -> bool:
    return " ".join(words(text)) in _YES


def is_no(text: str) -> bool:
    return " ".join(words(text)) in _NO


def is_echo(text: str, spoken: str) -> bool:
    """Whether `text` is made of Freefall's own recent words. The microphone
    mishears some of them, so for four words and more three quarters are
    enough; fewer must match exactly. Only the caller knows whether the voice
    was playing at the time (LiveAgent._own_voice)."""
    said, own = words(text), words(spoken)
    if not said or not own:
        return False
    if len(said) < 4:
        return any(own[i : i + len(said)] == said for i in range(len(own) - len(said) + 1))
    blocks = SequenceMatcher(None, said, own, autojunk=False).get_matching_blocks()
    # Runs of two words and more: single shared words ("the", "to") are not an echo.
    same = sum(b.size for b in blocks if b.size >= 2)
    return same / len(said) >= 0.75
