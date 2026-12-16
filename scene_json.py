"""Scene JSON: two nodes for multi-scene workflows.
 1) SceneJSON          - JSON box: sets scene prompts, seconds and scene count (empty JSON = manual values pass through unchanged).
 2) LocalSceneDirector - optional local LLM: writes a detailed scene JSON from a short brief (characters, place, mood, total seconds, scene count).
JSON schema is compatible with the ComfyUI-Easy-Media 'minimax_prompt_override' format:
  {"type":"minimax_prompt_override","version":1,"prompts":["...","..."],"duration":"6,6"}   (duration: number, "6,6,6" or list; last value repeats)
Alternative: {"sections":[{"prompt":"...","seconds":6}, ...]}
"""
import json, math, re, time
from .enhancer import _post, clean, assemble, body_warnings
from . import log_activity, ERR_DOWN, TIMEOUT, DEFAULT_URL, DEFAULT_MODEL

MAX_SCENES = 5
MIN_SEC, MAX_SEC = 2.0, 15.0
_REF_SUBS = [
    (re.compile(r"@(?:image|img|图像|图片|图)\s*(\d+)", re.I), r"<Picture \1>"),
    (re.compile(r"@(?:video|视频)\s*(\d+)", re.I), r"<Video \1>"),
    (re.compile(r"@(?:audio|auido|音频)\s*(\d+)", re.I), r"<Audio \1>"),
]


MARK = "\x00"   # temporary marker where a removed locked phrase was
# words that can act as a subject at the start of a sentence (if the next word is lowercase, 'She' is not inserted)
_SUBJECT_WORDS = {"she", "he", "they", "it", "her", "his", "hers", "their", "its", "the", "a", "an",
                  "this", "that", "these", "those", "there", "who", "which"}
# lowercase sentence starts that are not verbs (preposition, conjunction, adverb): 'She' is not inserted
_NONVERB_STARTS = {"in", "on", "at", "with", "from", "of", "to", "by", "through", "into", "onto", "over", "under", "near",
                   "beside", "behind", "before", "after", "along", "across", "around", "against", "about", "as", "for", "and",
                   "or", "but", "while", "then", "still", "now", "slowly", "gently", "again", "meanwhile", "finally", "next",
                   "wearing", "dressed", "holding", "carrying"}
# if the locked phrase was removed as an object in the middle of a sentence, 'her' is inserted
_OBJ_BEFORE = {"follows", "follow", "tracks", "track", "frames", "frame", "shows", "show", "keeps", "keep", "reveals",
               "reveal", "captures", "capture", "watches", "watch", "circles", "orbits", "films", "observes", "sees",
               "finds", "catches", "holds", "centers", "centres", "on", "of", "behind", "beside", "around", "toward",
               "towards", "at", "near", "past", "with", "before", "ahead"}

def _repair_removed(text):
    """If a removed locked phrase (MARK) was the subject of a sentence, insert 'She'; if it was an object, insert 'her'; remove remaining markers."""
    out, pos = [], 0
    for mt in re.finditer(MARK + "+", text):
        out.append(text[pos:mt.start()])
        pos = mt.end()
        before = "".join(out)
        after = text[pos:]
        b = before.rstrip()
        sent_start = (not b) or b[-1] in ".!?" or (b[-1] in '"\u201d' and len(b) > 1 and b[-2] in ".!?")
        a = after.lstrip()
        rep = ""
        if sent_start:
            a2 = a.lstrip(",;: ")
            w = re.match(r"[A-Za-z']+", a2)
            if w and a2[0].islower():
                word = w.group(0).lower()
                if word not in _SUBJECT_WORDS and word not in _NONVERB_STARTS:
                    rep = "She "
        else:
            pw = re.findall(r"[A-Za-z']+", b)
            if pw and pw[-1].lower() in _OBJ_BEFORE and b[-1].isalnum() and (not a or a[0] in ".,;:!?" or re.match(r"(in|into|from|through|as|while)\b", a)):
                rep = " her"
        if rep and out and out[-1] and not out[-1][-1].isspace() and not rep.startswith(" "):
            rep = " " + rep
        if rep.strip() == "She":
            # drop the comma after a repeated subject: 'She, strolls' -> 'She strolls'
            m2 = re.match(r"\s*[,;:]\s*(?=[a-z])", after)
            if m2: pos += m2.end()
        out.append(rep)
    out.append(text[pos:])
    return "".join(out)

def _fix_punct_caps(rest):
    rest = re.sub(r"\s+([,.;:!?])", r"\1", rest)
    rest = re.sub(r"[ \t]{2,}", " ", rest)
    for _ in range(3):
        rest = re.sub(r",\s*,", ",", rest)
        rest = re.sub(r"\.\s*,", ".", rest)
        rest = re.sub(r",\s*\.", ".", rest)
        rest = re.sub(r"\.\s*\.", ".", rest)
        rest = re.sub(r";\s*[,.]", ".", rest)
    rest = re.sub(r"(^|[.!?]\s+|[\n])\s*[,;:]+\s*", r"\1", rest)
    rest = re.sub(r"^[\s,.;:!?]+|[\s,;:]+$", "", rest).strip()
    # every sentence starts with a capital letter
    rest = re.sub(r"(^|[.!?][\"\u201d]?\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), rest)
    return rest

# ---- reference tag locks + audio line ----
_TAG_RX = re.compile(r"<\s*(?:Picture|Video|Audio)\s*\d+\s*>", re.I)

def is_tag_phrase(p):
    """Does the locked phrase consist only of reference tags (e.g. '<Picture 1>')?"""
    s = (p or "").strip()
    return bool(s) and not _TAG_RX.sub("", s).strip(" ,;&.+/") and not re.sub(r"\band\b", "", _TAG_RX.sub("", s), flags=re.I).strip(" ,;&.+/")

def _remove_phrase_plain(rest, p):
    """Remove the tag itself only (no 'She'/'her' inserted), leaving a space."""
    rest = rest.replace(p, " ")
    core = p.rstrip(" .;:,")
    if core and core != p: rest = rest.replace(core, " ")
    return rest

# sentences: period/question/exclamation + space; punctuation inside quotes does not split (simple approach)
def _split_sentences(text):
    parts, buf, q = [], "", False
    i = 0
    while i < len(text):
        c = text[i]
        buf += c
        if c in '"\u201c\u201d': q = not q if c == '"' else (c == '\u201c')
        prev_end = c in ".!?" or (c in '"\u201d' and buf[-2:-1] and buf[-2] in ".!?")
        if prev_end and (not q or c in '"\u201d'):
            j = i + 1
            while j < len(text) and text[j] in '"\u201d': buf += text[j]; j += 1
            if j >= len(text) or text[j].isspace():
                parts.append(buf); buf = ""
            i = j; continue
        i += 1
    if buf.strip(): parts.append(buf)
    return parts

# patterns that indicate a meta/instruction sentence about the references
_META_RX = re.compile(r"\b(?:consistent|consistency|unchanged|unaltered|identical|references?|referenced"
                      r"|continuous(?:ly)? (?:unbroken )?take|unbroken take|same take|continuity)", re.I)
# conjunctions that may follow tags
_TAG_JOIN = re.compile(r"^(?:\s|,|;|&|\band\b|\bplus\b)+", re.I)

def _strip_leading_tags(s):
    """Strip tags and the conjunctions between them at the start of a sentence; returns (rest, number of stripped tags)."""
    n = 0
    while True:
        m = _TAG_JOIN.match(s)
        if m and n: s = s[m.end():]
        m = _TAG_RX.match(s)
        if not m:
            if n == 0:
                m2 = _TAG_JOIN.match(s)
                if m2:
                    s2 = s[m2.end():]
                    if _TAG_RX.match(s2): s = s2; continue
            break
        s = s[m.end():]; n += 1
    return s.lstrip(" ,;:"), n

def _is_ref_meta_sentence(sent, tag_phrases):
    """Is this a sentence that contains reference tags and talks about / gives instructions about the references?
    - tag(s) are the subject: '<Picture 1> shows her face relaxed.' -> dropped
    - tag + meta word: '<Picture 1> and <Picture 2> remain consistent.' -> dropped
    - scene description follows the leading tags ('<Picture 1> <Video 1> Warm amber light...') -> kept."""
    has_tag = bool(_TAG_RX.search(sent)) or any(p in sent for p in tag_phrases)
    if not has_tag: return False
    s = sent.strip().lstrip('"\u201c')
    rest, n = _strip_leading_tags(s)
    if n:
        if not rest.strip(" .!?"): return True          # tags only
        if _META_RX.search(rest): return True
        w = re.match(r"[A-Za-z']+", rest)
        # if a lowercase verb follows the tag, the tag is the subject
        return bool(w and rest[0].islower())
    return bool(_META_RX.search(sent))

def drop_ref_meta_sentences(text, tag_phrases):
    """Drop whole meta sentences about reference tags; single tags elsewhere are removed by themselves later."""
    keep = []
    for s in _split_sentences(text):
        if _is_ref_meta_sentence(s, tag_phrases): continue
        keep.append(s.strip())
    return " ".join(k for k in keep if k)

def tidy_locked(text, phrases):
    """Keep each locked phrase once, at the very beginning, in the order given; remove repeats written by the LLM.
    Sentence-style locked phrases (e.g. character identity sentences): if a removed repeat was the sentence subject, 'She' is inserted
    (e.g. '...walls. <LOCK>, strolls' -> '...walls. She strolls'); if it was an object, 'her'.
    Locks that are only reference tags ('<Picture 1>' etc.): a repeated tag is removed by itself, no 'She' inserted;
    meta/instruction sentences about the tags ('<Picture 1> captures...', '... remain consistent.') are dropped entirely.
    Every sentence starts with a capital letter. Locked phrases stay VERBATIM."""
    rest = unescape_quotes(text)
    tags = [p for p in phrases if is_tag_phrase(p)]
    sents = [p for p in phrases if not is_tag_phrase(p)]
    if tags:
        rest = drop_ref_meta_sentences(rest, tags)
        for p in sorted(tags, key=len, reverse=True):
            rest = _remove_phrase_plain(rest, p)
        # if the LLM wrote the tag instead of the placeholder and the tag was the subject, a verb-led sentence may remain; leave it
    if sents:
        for p in sorted(sents, key=len, reverse=True):
            rest = rest.replace(p, " " + MARK + " ")
            core = p.rstrip(" .;:,")
            if core and core != p: rest = rest.replace(core, " " + MARK + " ")
        rest = _repair_removed(rest)
        rest = rest.replace(MARK, " ")
    rest = _fix_punct_caps(rest)
    return " ".join(list(phrases) + ([rest] if rest else []))

def unescape_quotes(text):
    """Fix backslash-escaped quotes in the text: backslash+quote -> quote."""
    t = text or ""
    for _ in range(3):
        n = t.replace(chr(92) + '"', '"').replace(chr(92) + "'", "'")
        if n == t: break
        t = n
    return t

NO_DIALOGUE = "No dialogue; only soft ambient room sound."
_SAYS_RX = re.compile(r'\bsays in English\s*:\s*["\u201c][^"\u201d]+?["\u201d]', re.I)
_NODLG_RX = re.compile(r"\bno (?:dialogue|speech|talking|spoken words)\b|\bambient (?:room )?sound only\b", re.I)
_SPEECH_VERB_RX = re.compile(r'\b(?:says?|said|murmurs?|whisper(?:s|ed)?|speaks?|spoke|replies|asks?|tells?|voice)\b[^"\u201c]{0,40}["\u201c][^"\u201d]+?["\u201d]', re.I)

def has_audio_line(text):
    t = text or ""
    return bool(_SAYS_RX.search(t) or _NODLG_RX.search(t) or _SPEECH_VERB_RX.search(t))

def ensure_audio_line(text):
    """Fix escaped quotes; if the prompt has no audio/dialogue line, append 'No dialogue; only soft ambient room sound.'"""
    t = unescape_quotes(text or "").strip()
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    if not t or has_audio_line(t): return t
    if t[-1] not in ".!?\"": t += "."
    return t + " " + NO_DIALOGUE

AUDIO_RULE = ("AUDIO (MANDATORY): every prompt must END with exactly one explicit audio line, on the same paragraph, in one of these two forms: "
              "She says in English: \"<short natural line>\"   OR   " + NO_DIALOGUE + " "
              "Use the dialogue form only in the scenes where the brief clearly implies she speaks; otherwise use the no-dialogue line. "
              "Never leave the audio unspecified, and never write dialogue in any other format.")
REF_TAG_RULE = ("Reference tags such as <Picture 1>, <Picture 2>, <Video 1> belong ONLY once at the very start of the prompt. "
                "Never mention them inside the text body, and never write instructions or comments about references, consistency or continuity "
                "(for example '<Picture 1> shows...', 'remain consistent', 'carry the continuous take'). Describe only what is seen and heard.")

def frames_for(sec):
    """17k+5 formula (valid MiniMax frame count) - 24 fps."""
    n = max(5, round(float(sec) * 24))
    return n + (5 - (n % 17)) % 17

def _durations(raw, count):
    if raw is None or raw == "": return None
    if isinstance(raw, (int, float)): vals = [float(raw)]
    elif isinstance(raw, list): vals = [float(x) for x in raw]
    else: vals = [float(p) for p in re.split(r"[,;\s]+", str(raw).strip()) if p]
    if not vals: return None
    return [vals[min(i, len(vals) - 1)] for i in range(count)]

def parse_scene_json(text):
    """Returns (prompts[list], seconds[list|None entries], notes[list]). Error -> ValueError."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError("Could not read JSON (line %d, column %d): %s. Maybe a comma/quote error; clear the box to use the manual scene boxes." % (e.lineno, e.colno, e.msg))
    if not isinstance(data, dict):
        raise ValueError("JSON must be a { } object.")
    notes = []
    prompts, secs = [], []
    if isinstance(data.get("sections"), list):
        for i, s in enumerate(data["sections"]):
            if isinstance(s, str): s = {"prompt": s}
            if not isinstance(s, dict): raise ValueError("sections[%d] must be an object." % i)
            prompts.append(str(s.get("prompt") or s.get("text") or "").strip())
            v = s.get("seconds", s.get("duration"))
            secs.append(float(v) if v not in (None, "") else None)
    elif isinstance(data.get("prompts"), list):
        prompts = [str(p if p is not None else "").strip() for p in data["prompts"]]
        try:
            d = _durations(data.get("duration", data.get("seconds")), len(prompts))
        except ValueError:
            raise ValueError("'duration' must be a number: e.g. 6 or \"6,6,4\".")
        secs = d if d else [None] * len(prompts)
    else:
        raise ValueError("No 'prompts' (list) or 'sections' (list) found in the JSON.")
    if not prompts: raise ValueError("The JSON contains no scenes.")
    for i, p in enumerate(prompts):
        if not p: raise ValueError("Scene %d prompt is empty." % (i + 1))
    if len(prompts) > MAX_SCENES:
        notes.append("The JSON has %d scenes; this workflow renders at most %d scenes, the rest were ignored." % (len(prompts), MAX_SCENES))
        prompts, secs = prompts[:MAX_SCENES], secs[:MAX_SCENES]
    out_p = []
    for p in prompts:
        for rx, rep in _REF_SUBS: p = rx.sub(rep, p)
        out_p.append(p)
    out_s = []
    for i, s in enumerate(secs):
        if s is None: out_s.append(None); continue
        if not math.isfinite(s) or s <= 0: raise ValueError("Scene %d duration is invalid." % (i + 1))
        c = min(MAX_SEC, max(MIN_SEC, s))
        if c != s: notes.append("Scene %d duration %.1f s -> %.1f s (allowed %d-%d s)." % (i + 1, s, c, MIN_SEC, MAX_SEC))
        out_s.append(c)
    return out_p, out_s, notes

class SceneJSON:
    CATEGORY = "AI Atelier/Scene"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",) * 5 + ("FLOAT",) * 5 + ("BOOLEAN",) * 4 + ("INT", "STRING")
    RETURN_NAMES = tuple("prompt_%d" % i for i in range(1, 6)) + tuple("seconds_%d" % i for i in range(1, 6)) + \
                   tuple("scene_%d_on" % i for i in range(2, 6)) + ("n_sections", "info")
    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        for i in range(1, 6): opt["manual_prompt_%d" % i] = ("STRING", {"forceInput": True})
        for i in range(1, 6): opt["manual_seconds_%d" % i] = ("FLOAT", {"forceInput": True})
        for i in range(2, 6): opt["manual_on_%d" % i] = ("BOOLEAN", {"forceInput": True})
        return {"required": {"json_text": ("STRING", {"multiline": True, "default": ""})}, "optional": opt}
    @classmethod
    def IS_CHANGED(cls, **kw): return json.dumps(kw, sort_keys=True, default=str)
    def run(self, json_text="", **kw):
        mp = [kw.get("manual_prompt_%d" % i, "") for i in range(1, 6)]
        ms = [float(kw.get("manual_seconds_%d" % i, 5.0)) for i in range(1, 6)]
        mo = [True] + [bool(kw.get("manual_on_%d" % i, True)) for i in range(2, 6)]
        if not (json_text or "").strip():
            n = 1
            for i in range(1, 5):
                if mo[i]: n = i + 1
            info = "JSON empty: using the manual scene boxes."
            return tuple(mp) + tuple(ms) + tuple(mo[1:]) + (n, info)
        prompts, secs, notes = parse_scene_json(json_text)
        n = len(prompts)
        P = [prompts[i] if i < n else mp[i] for i in range(5)]
        S = [(secs[i] if secs[i] is not None else ms[i]) if i < n else ms[i] for i in range(5)]
        ON = [(i < n) for i in range(1, 5)]
        lines = ["USING JSON: %d scenes." % n]
        tot = 0
        for i in range(n):
            f = frames_for(S[i]); tot += f
            lines.append("  Scene %d: %.1f s -> %d frames | %s" % (i + 1, S[i], f, P[i][:70].replace("\n", " ")))
        lines.append("  Total ~%.1f s (slightly less after the 22-frame overlaps are removed)." % (tot / 24.0))
        lines += ["  NOTE: " + x for x in notes]
        info = "\n".join(lines)
        log_activity("Scene JSON", [("Info", info)])
        return tuple(P) + tuple(S) + tuple(ON) + (n, info)

DIR_SYS = ("You are a film scene director writing shot prompts for the MiniMax H3 video model. "
           "Reply with ONLY one JSON object, no markdown, no commentary. Everything you write is ENGLISH.")

def _director_messages(characters, place, mood, total, n, notes, phrases, strict=False):
    toks = ["[[LOCK%d]]" % (i + 1) for i in range(len(phrases))]
    u = "Write a %d-section video script of about %d seconds total.\n" % (n, int(round(total)))
    u += "CHARACTERS: %s\nPLACE: %s\nMOOD / STYLE: %s\n" % (characters.strip() or "(none given)", place.strip() or "(free choice)", mood.strip() or "(free choice)")
    if (notes or "").strip(): u += "EXTRA NOTES: " + notes.strip() + "\n"
    u += "\nOUTPUT FORMAT (exactly): {\"sections\":[{\"seconds\":<number %d-%d>,\"prompt\":\"...\"}, ...]} with exactly %d sections.\n" % (MIN_SEC, MAX_SEC, n)
    u += "The seconds of all sections should add up to about %d.\n" % int(round(total))
    if phrases:
        u += "\nLOCKED PLACEHOLDERS: every section prompt MUST contain every one of these tokens exactly once, unchanged, where it fits naturally:\n"
        for tk, p in zip(toks, phrases): u += "%s = \"%s\"\n" % (tk, p)
        u += "Never write the text of a locked phrase yourself.\n"
        if all(is_tag_phrase(p) for p in phrases):
            u += "These locked placeholders are reference tags: put them together at the very beginning of each section prompt and never repeat them later.\n"
        u += "Do not repeat the locked phrases or their text anywhere else in the prompt; after the opening, refer to the character simply as \"She\" or by her name.\n"
    u += ("\nRULES FOR EACH PROMPT: one flowing paragraph of 70-130 words, present tense: action over time, one clear camera setup and framing, "
          "lighting, clothing detail and environment. No body-shape or proportion words (waist, slim, curvy, figure, bust size...). "
          + AUDIO_RULE + " " + STRICT_DIALOGUE_RULE + " " + REF_TAG_RULE + " "
          "Section 1 establishes the scene. Sections 2+ continue the SAME unbroken take from where the previous section ends: "
          "same location, same outfit, same lighting, same camera framing; do not describe a cut, do not introduce new props or a new setting, "
          "and write only what happens next.\n")
    if strict: u += "\nIMPORTANT: your previous answer was invalid. Output only the JSON object with exactly %d sections and every placeholder token.\n" % n
    return [{"role": "system", "content": DIR_SYS}, {"role": "user", "content": u}]

def _fit_seconds(vals, total, n):
    ok = [v for v in vals if isinstance(v, (int, float)) and v > 0]
    if len(ok) != n: vals = [total / n] * n
    s = sum(vals) or 1.0
    out = [min(MAX_SEC, max(MIN_SEC, round(v * total / s * 2) / 2)) for v in vals]
    return out

class LocalSceneDirector:
    CATEGORY = "AI Atelier/Scene"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("scene_json", "director_info")
    OUTPUT_NODE = False
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "enabled": ("BOOLEAN", {"default": False}),
            "characters": ("STRING", {"multiline": True, "default": ""}),
            "place": ("STRING", {"multiline": False, "default": ""}),
            "mood": ("STRING", {"multiline": False, "default": ""}),
            "total_seconds": ("FLOAT", {"default": 15.0, "min": 4.0, "max": 75.0, "step": 0.5}),
            "num_sections": ("INT", {"default": 3, "min": 1, "max": MAX_SCENES}),
            "notes": ("STRING", {"multiline": True, "default": ""}),
            "locked_phrases": ("STRING", {"multiline": False, "default": "<Picture 1>, <Picture 2>, <Video 1>"}),
            "seed": ("INT", {"default": 1, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.5, "step": 0.05}),
            "llm_url": ("STRING", {"multiline": False, "default": DEFAULT_URL}),
        }, "optional": {"manual_json": ("STRING", {"forceInput": True}),
                        "llm_model": ("STRING", {"multiline": False, "default": DEFAULT_MODEL, "tooltip": "Model name sent to the server. llama.cpp ignores it; for Ollama / LM Studio use the loaded model name."})}}
    @classmethod
    def IS_CHANGED(cls, **kw): return json.dumps(kw, sort_keys=True, default=str)
    def run(self, enabled, characters, place, mood, total_seconds, num_sections, notes, locked_phrases, seed, temperature, llm_url, manual_json="", llm_model=DEFAULT_MODEL):
        if not enabled:
            return (manual_json or "", "LLM director OFF: the JSON box passed through unchanged.")
        t0 = time.time()
        n = max(1, min(MAX_SCENES, int(num_sections)))
        phrases = [p.strip() for p in ((locked_phrases or "").splitlines() if chr(10) in (locked_phrases or "") else (locked_phrases or "").split(",")) if p.strip()]
        url = (llm_url or "").strip() or DEFAULT_URL
        if not (characters or "").strip() and not (place or "").strip():
            raise RuntimeError("LLM director is ON but 'characters' and 'place' are empty; fill in at least one.")
        raws, last, result = [], None, None
        for attempt in range(2):
            left = t0 + TIMEOUT - time.time()
            if left < 5: break
            try:
                raw = _post(url, _director_messages(characters, place, mood, total_seconds, n, notes, phrases, strict=attempt > 0),
                            temperature, int(seed) + attempt, 420 * n + 300, left, llm_model)
                raws.append(raw)
                m = re.search(r"\{.*\}", raw, re.S)
                if not m: raise ValueError("Local LLM did not return JSON")
                obj = json.loads(m.group(0))
                secs = obj.get("sections")
                if not isinstance(secs, list) or len(secs) < n: raise ValueError("Local LLM did not write %d scenes" % n)
                secs = secs[:n]
                prompts, vals, warns = [], [], []
                for s in secs:
                    p, _ = assemble(str(s.get("prompt", "")), phrases)
                    p = tidy_locked(p, phrases)
                    p = ensure_audio_line(p)
                    prompts.append(p); warns += body_warnings(p, phrases)
                    try: vals.append(float(s.get("seconds")))
                    except (TypeError, ValueError): vals.append(None)
                req = speech_request(characters, place, mood, notes)
                prompts, dlg_info = enforce_dialogue_policy(prompts, req)
                dur = _fit_seconds(vals, float(total_seconds), n)
                result = {"type": "minimax_prompt_override", "version": 1, "prompts": prompts,
                          "duration": ",".join(("%g" % d) for d in dur)}
                last = None; break
            except (ValueError, KeyError, AttributeError) as e:
                last = e; raws.append("(attempt %d invalid: %s)" % (attempt + 1, e))
        if result is None:
            log_activity("Local Scene Director", [("Raw", "\n---\n".join(raws)), ("ERROR", str(last))])
            raise RuntimeError("Local LLM did not produce a valid scene JSON: %s" % (last or "timeout"))
        txt = json.dumps(result, ensure_ascii=False, indent=2)
        info = "LLM director: %d scenes, durations %s s, took %.0f s.%s" % (n, result["duration"], time.time() - t0,
               (" Warning: body/proportion words found: " + ", ".join(sorted(set(warns)))) if warns else "") + " " + dlg_info
        log_activity("Local Scene Director", [("Brief", {"characters": characters, "place": place, "mood": mood, "total": total_seconds, "n": n}),
                     ("Raw", "\n---\n".join(raws)), ("JSON", txt), ("Info", info)])
        return (txt, info)
# ---- dialogue only if the user explicitly asked for speech ----
_QUOTE_TEXT_RX = re.compile(r'"([^"\n]{1,400})"|\u201c([^\u201d\n]{1,400})\u201d|\u201e([^\u201c\u201d\n]{1,400})[\u201c\u201d]')
_CUE_WORD_RX = re.compile(r"\b(?:says?|saying|speaks?|speaking|talks?|talking|dialogue|dialogs?|lines?|whisper(?:s|ing|ed)?|murmurs?|murmuring|"
                          r"tells?|telling|asks?|asking|sings?|singing)\b", re.I)
_SCENE_NUM_RX = re.compile(r"\b(?:scene|section)\s*#?\s*(\d+)\b|\b(\d+)\s*\.\s*(?:scene)\b|\b(first|second|third|fourth|fifth|last)\s+(?:scene|section)\w*", re.I)
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}

def speech_request(*texts):
    """Is there an explicit speech request in the user texts (brief/characters/place/mood/notes)?
    Returns dict(cue: bool, quotes: [str], scenes: [int] (1-based; -1 = last scene))."""
    t = unescape_quotes("\n".join(x or "" for x in texts))
    quotes = [next(g for g in m.groups() if g is not None).strip() for m in _QUOTE_TEXT_RX.finditer(t)]
    quotes = [q for q in quotes if q]
    cue = bool(quotes) or bool(_CUE_WORD_RX.search(t))
    scenes = []
    if cue:
        for m in _SCENE_NUM_RX.finditer(t):
            if m.group(1): k = int(m.group(1))
            elif m.group(2): k = int(m.group(2))
            else:
                w = m.group(3).lower(); k = -1 if w == "last" else _ORD.get(w, 0)
            if k and k not in scenes: scenes.append(k)
    return {"cue": cue, "quotes": quotes, "scenes": scenes}

_DLG_SENT_RX = re.compile(r'["\u201c][^"\u201d]+["\u201d]|\bsays in English\b|\b(?:says?|said|murmurs?|whisper(?:s|ed)?|speaks?|spoke|replies|replied|asks?|asked|tells?|told|sings?|shouts?|calls out)\b\s*[:,]?\s*$',
                         re.I)

def _is_dialogue_sentence(s):
    x = s.strip()
    if not x or _NODLG_RX.search(x): return False
    return bool(_DLG_SENT_RX.search(x))

def strip_dialogue(text):
    """Remove dialogue/speech sentences and any existing audio line; append 'No dialogue; only soft ambient room sound.'"""
    t = unescape_quotes(text or "").replace("\u201c", '"').replace("\u201d", '"')
    keep = []
    for s in _split_sentences(t):
        x = s.strip()
        if not x or _is_dialogue_sentence(x): continue
        if _NODLG_RX.search(x) and len(x) < 80: continue
        keep.append(x)
    body = " ".join(keep).strip()
    if body and body[-1] not in ".!?\"": body += "."
    return (body + " " + NO_DIALOGUE).strip()

def set_dialogue(text, line):
    """Remove other dialogue and append the user's line VERBATIM."""
    body = strip_dialogue(text)
    body = body[: -len(NO_DIALOGUE)].strip() if body.endswith(NO_DIALOGUE) else body
    return (body + ' She says in English: "' + line.strip() + '"').strip()

def _dialogue_sentences(text):
    return [s.strip() for s in _split_sentences(unescape_quotes(text or "").replace("\u201c", '"').replace("\u201d", '"')) if _is_dialogue_sentence(s)]

def _normalize_dialogue_scene(text):
    """In a permitted scene: if the LLM wrote dialogue, convert it to a single She-says-in-English line at the end; otherwise the no-dialogue line."""
    ds = _dialogue_sentences(text)
    if not ds: return strip_dialogue(text)
    m = None
    for d in ds:
        mm = re.search(r'"([^"]+)"', d)
        if mm: m = mm
    if not m: return strip_dialogue(text)
    return set_dialogue(text, m.group(1))

def enforce_dialogue_policy(prompts, req):
    """req = speech_request(...). No speech request: every scene is silent; otherwise dialogue only in the named scenes (last scene if none named).
    If the user gave a quoted line, that line is used VERBATIM. Returns (new prompts, info note)."""
    n = len(prompts)
    if not req or not req.get("cue"):
        return [strip_dialogue(p) for p in prompts], "No speech request: all scenes silent (No dialogue)."
    scenes = [n if k == -1 else k for k in req.get("scenes", [])]
    scenes = [k for k in scenes if 1 <= k <= n] or [n]
    quotes = req.get("quotes") or []
    out = []
    for i, p in enumerate(prompts, 1):
        if i not in scenes:
            out.append(strip_dialogue(p)); continue
        if quotes:
            j = scenes.index(i)
            line = quotes[j] if len(quotes) > 1 and j < len(quotes) else quotes[0]
            out.append(set_dialogue(p, line))
        else:
            out.append(_normalize_dialogue_scene(p))
    return out, "Speech request found: dialogue only in scene %s." % ", ".join(str(k) for k in scenes)

STRICT_DIALOGUE_RULE = ("DIALOGUE PERMISSION: the character speaks ONLY if the user's brief explicitly asks for speech (quoted words, or words like says, speaks, "
                        "talks, dialogue, whispers). If the brief does not explicitly ask for speech, NOBODY speaks: do not invent any spoken line, and end EVERY "
                        "scene with exactly: " + NO_DIALOGUE + " If the brief gives a quoted line, use that line verbatim in the form She says in English: \"<line>\" "
                        "in the scene the brief names (scene N), or in the last scene if none is named; all other scenes end with the no-dialogue line. "
                        "If the brief asks for speech without quoting a line and names no scene, put at most one short spoken line in the last scene.")
