"""Local Prompt Enhancer: expands a short idea into ONE polished English prompt for the chosen target.
Locked phrases (locked_phrases) must appear VERBATIM in the output:
the LLM receives [[LOCKn]] placeholders, the code inserts the phrases; missing ones are added by the code and verified.
Body/proportion adjectives are forbidden to the LLM; the code checks the output and reports warnings."""
import json, re, socket, time, urllib.error, urllib.request
from . import log_activity, ERR_DOWN, TIMEOUT, DEFAULT_URL, DEFAULT_MODEL

BT = chr(96)
TARGETS = ["MiniMax video", "Ideogram still", "Kling video", "Generic"]
TARGET_STYLE = {
    "MiniMax video": ("a VIDEO prompt for the MiniMax video model. Describe the action and motion over time, "
                      "camera movement and framing, lighting, fabric movement and texture, and the environment. "
                      "Write flowing descriptive sentences in present tense."),
    "Kling video": ("a VIDEO prompt for the Kling video model. Describe the action and motion over time, "
                    "camera movement and framing, lighting, fabric movement and texture, and the environment. "
                    "Write flowing descriptive sentences in present tense."),
    "Ideogram still": ("a STILL IMAGE prompt for the Ideogram image model. Describe one frozen moment: composition, "
                       "framing, camera angle, lighting, outfit and fabric details, and the environment. "
                       "Do not describe motion over time or camera movement."),
    "Generic": ("a general photorealistic prompt. Describe the subject, action, composition, lighting, outfit and "
                "environment."),
}
BODY_WORDS = ["waist", "slim", "slender", "skinny", "thin", "petite", "curvy", "hourglass", "narrow", "wide hips",
              "hips", "figure", "body shape", "physique", "voluptuous", "thick", "tiny", "flat stomach", "toned",
              "athletic", "busty", "buxom", "huge bust", "large bust", "big breasts", "cleavage"]

SYS = ("You are a professional prompt writer for AI image and video generation. "
       "You turn a short rough idea into ONE polished prompt written ONLY in English. "
       "Reply with ONLY the prompt text: no preamble, no quotes, no markdown, no explanations, no translations.")

def _post(url, messages, temperature, seed, max_tokens, timeout, model=DEFAULT_MODEL):
    body = {"model": (model or "").strip() or DEFAULT_MODEL, "messages": messages, "temperature": float(temperature), "max_tokens": int(max_tokens),
            "seed": int(seed) & 0xFFFFFFFF, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    try:
        data = json.load(urllib.request.urlopen(req, timeout=max(5.0, timeout)))
    except urllib.error.HTTPError as e:
        raise RuntimeError("Local LLM server returned an error (HTTP %s). Check llm_url / llm_model and the server log." % e.code)
    except (socket.timeout, TimeoutError):
        raise RuntimeError("Local LLM did not answer within %d s (timeout)." % int(TIMEOUT))
    except (urllib.error.URLError, OSError) as e:
        if isinstance(getattr(e, "reason", None), (socket.timeout, TimeoutError)):
            raise RuntimeError("Local LLM did not answer within %d s (timeout)." % int(TIMEOUT))
        raise RuntimeError(ERR_DOWN % url)
    return data["choices"][0]["message"]["content"] or ""

def clean(txt):
    t = (txt or "").strip()
    fence = BT * 3
    if t.startswith(fence):
        t = t[3:]; t = re.sub(r"^[a-zA-Z]*\s*", "", t)
    if t.endswith(fence): t = t[:-3]
    t = t.strip()
    t = re.sub(r"^(prompt|output|enhanced prompt)\s*:\s*", "", t, flags=re.I).strip()
    if len(t) >= 2 and t[0] in "\"'" and t[-1] == t[0]: t = t[1:-1].strip()
    return re.sub(r"[ \t]+", " ", t)

def build_messages(idea, target, phrases, style_hints, max_words, strict=False):
    toks = ["[[LOCK%d]]" % (i + 1) for i in range(len(phrases))]
    user = "TARGET: Write " + TARGET_STYLE.get(target, TARGET_STYLE["Generic"]) + "\n\n"
    user += "ROUGH IDEA (any language; the answer must be English):\n" + idea.strip() + "\n\n"
    if phrases:
        user += "LOCKED PLACEHOLDERS (you MUST use every one of these tokens exactly once, unchanged, where it fits naturally in the sentence):\n"
        for tk, p in zip(toks, phrases):
            user += "%s = \"%s\"\n" % (tk, p)
        user += "Never write the text of a locked phrase yourself and never alter, translate or split a token.\n\n"
    user += ("BODY / PROPORTION RULE: Do NOT add any body-shape, body-size or proportion descriptors "
             "(for example waist, slim, slender, thin, petite, curvy, hourglass, hips, figure, bust size) "
             "beyond what the locked phrases already say. Only describe clothing, motion, camera, light and environment.\n")
    user += "LENGTH: at most about %d words.\n" % int(max_words)
    if target in ("MiniMax video", "Kling video"):
        from .scene_json import AUDIO_RULE, STRICT_DIALOGUE_RULE   # late import: avoid a circular import
        user += AUDIO_RULE + " " + STRICT_DIALOGUE_RULE + "\n"
    if (style_hints or "").strip():
        user += "STYLE HINTS FROM THE USER:\n" + style_hints.strip() + "\n"
    if strict:
        user += "\nIMPORTANT: your previous answer was invalid. Follow every rule exactly, use each placeholder token, and output only the English prompt.\n"
    user += "\nWrite the prompt now."
    return [{"role": "system", "content": SYS}, {"role": "user", "content": user}]

def assemble(raw, phrases):
    """Replace placeholders with the locked phrases; add missing ones. Returns (result, notes)."""
    notes = []
    text = clean(raw)
    if not text: raise ValueError("Local LLM returned an empty answer")
    for i, p in enumerate(phrases):
        tk = "[[LOCK%d]]" % (i + 1)
        text = re.sub(r"[\[\(\{]{1,2}\s*LOCK\s*_?\s*%d\s*[\]\)\}]{1,2}" % (i + 1), tk, text, flags=re.I)
        if tk in text:
            first, rest = text.split(tk, 1)
            rest = rest.replace(tk, "")
            text = first + p + rest
        elif p in text:
            notes.append("LOCK%d: the LLM wrote the phrase verbatim instead of the placeholder" % (i + 1))
        elif p.lower() in text.lower():
            j = text.lower().find(p.lower())
            text = text[:j] + p + text[j + len(p):]
            notes.append("LOCK%d: the LLM wrote the phrase with different capitalization; the code restored the exact letters" % (i + 1))
        else:
            notes.append("LOCK%d: placeholder was missing; the code added the phrase" % (i + 1))
            text = p + ". " + (text[0].upper() + text[1:] if text else "")   # phrase VERBATIM, letter case unchanged
    text = re.sub(r"\[\[?\s*LOCK\s*_?\s*\d+\s*\]?\]", "", text, flags=re.I)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    missing = [p for p in phrases if p not in text]
    if missing: raise ValueError("Locked phrase missing in output: " + " | ".join(missing))
    return text, notes

THIN_OK = re.compile(r"\bthin\s+(?:\w+\s+)?(?:straps?|spaghetti|belts?|heels?|chains?|necklaces?|bracelets?|lines?|frames?|borders?|fabric|silk|chiffon|trim|piping|stripes?)\b", re.I)

def body_warnings(result, phrases):
    rest = result
    for p in phrases: rest = rest.replace(p, " ")
    found = []
    for w in BODY_WORDS:
        if w == "thin":
            if re.search(r"\bthin\b", THIN_OK.sub(" ", rest), flags=re.I): found.append(w)
            continue
        if re.search(r"\b" + re.escape(w) + r"\b", rest, flags=re.I): found.append(w)
    return found

class LocalPromptEnhancer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "idea": ("STRING", {"multiline": True, "default": ""}),
                "target": (TARGETS, {"default": "MiniMax video"}),
                "locked_phrases": ("STRING", {"multiline": True, "default": "", "tooltip": "One locked phrase per line. Each must appear verbatim in the output."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_words": ("INT", {"default": 120, "min": 20, "max": 600}),
            },
            "optional": {
                "style_hints": ("STRING", {"multiline": True, "default": ""}),
                "llm_url": ("STRING", {"multiline": False, "default": DEFAULT_URL}),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "False = do not call the LLM; the prompt passes through unchanged."}),
                "llm_model": ("STRING", {"multiline": False, "default": DEFAULT_MODEL, "tooltip": "Model name sent to the server. llama.cpp ignores it; for Ollama / LM Studio use the loaded model name."}),
            },
        }
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = "AI Atelier/Scene"
    OUTPUT_NODE = True

    def run(self, idea, target, locked_phrases, seed, temperature, max_words=120, style_hints="", llm_url="", enabled=True, llm_model=DEFAULT_MODEL):
        if not enabled:
            return {"ui": {"text": ["(enhancer OFF - original prompt passed through)"]}, "result": (idea or "",)}
        t0 = time.time()
        url = (llm_url or "").strip() or DEFAULT_URL
        phrases = list(dict.fromkeys(l.strip() for l in (locked_phrases or "").splitlines() if l.strip()))
        sec = [("Source", "ComfyUI node: Local Prompt Enhancer"), ("Idea", idea or "(empty)"),
               ("Settings", {"target": target, "seed": int(seed), "temperature": float(temperature), "max_words": int(max_words),
                            "llm_url": url, "llm_model": llm_model, "timeout_s": int(TIMEOUT)}),
               ("Locked phrases", "\n".join(phrases) or "(none)"), ("Style hints", style_hints or "(none)")]
        raws = []
        try:
            if not (idea or "").strip() and not phrases:
                raise RuntimeError("The 'idea' box is empty; write an idea for the LLM.")
            if not (idea or "").strip():
                idea = "; ".join(phrases)
            deadline = t0 + TIMEOUT
            result, notes, last = None, [], None
            for attempt in range(2):
                left = deadline - time.time()
                if left < 5: break
                try:
                    raw = _post(url, build_messages(idea, target, phrases, style_hints, max_words, strict=attempt > 0),
                                temperature, int(seed) + attempt, max(200, int(max_words) * 3), left, llm_model)
                    raws.append(raw)
                    result, notes = assemble(raw, phrases)
                    if target in ("MiniMax video", "Kling video"):
                        from .scene_json import ensure_audio_line   # late import
                        fixed = ensure_audio_line(result)
                        if fixed != result: notes.append("Audio line check: escaped quotes fixed and/or no audio line present, appended at the end")
                        result = fixed
                        from .scene_json import speech_request, enforce_dialogue_policy
                        req = speech_request(idea, style_hints)
                        pl, dlg_info = enforce_dialogue_policy([result], req)
                        if pl[0] != result: notes.append("Dialogue check: " + dlg_info)
                        result = pl[0]
                    last = None
                    break
                except ValueError as e:
                    last = e; raws.append("(attempt %d invalid: %s)" % (attempt + 1, e))
            if result is None:
                raise RuntimeError("Local LLM did not produce a valid prompt: %s" % (last or "timeout"))
            warn = body_warnings(result, phrases)
            checks = {p: (p in result) for p in phrases}
            log_activity("Local Prompt Enhancer", sec + [
                ("LLM raw answer", "\n---\n".join(raws)), ("Locked phrase check (code)", checks or "(none)"),
                ("Notes", "\n".join(notes) or "(none)"),
                ("Body/proportion warning", ("found outside locked phrases: " + ", ".join(warn)) if warn else "none"),
                ("Word count", str(len(result.split()))), ("Time", "%.1f s" % (time.time() - t0)), ("Final prompt", result)])
            return {"ui": {"text": [result]}, "result": (result,)}
        except BaseException as e:
            log_activity("Local Prompt Enhancer", sec + [("LLM raw answer", "\n---\n".join(raws) or "(none)"),
                         ("ERROR", "%s: %s" % (type(e).__name__, e))])
            raise
