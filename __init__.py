"""ComfyUI-LocalSceneDirector: local-LLM helpers for multi-scene video workflows.
Nodes:
  LocalSlotPrompt      - fills {SLOT} placeholders in a prompt template with a local LLM; the template text is kept verbatim.
  LocalPromptEnhancer  - expands a short idea into one polished English prompt with a local LLM.
  SceneJSON            - scene JSON box: sets scene prompts, seconds and scene count (empty JSON = manual values pass through).
  LocalSceneDirector   - optional: a local LLM writes a detailed multi-scene JSON from a short brief.
All LLM calls go to an OpenAI-compatible local server (llama.cpp, LM Studio, Ollama, ...)."""
import json, re, socket, time, urllib.error, urllib.request

TIMEOUT = 180.0
DEFAULT_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "local-model"
CATEGORY = "AI Atelier/Scene"

def log_activity(script, sections):
    """Kept as a no-op hook so the node logic stays identical to the original."""
    return None

SLOT_RE = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")
ERR_DOWN = "Local LLM server not reachable at %s. Start your OpenAI-compatible server (llama.cpp, LM Studio, Ollama, ...) or fix llm_url."

SYS_MSG = ("You fill in named slots for an image/video prompt template. Reply with ONLY a JSON object "
           "whose keys are exactly the requested slot names and whose values are strings. "
           "Write each value so it reads naturally in place of the slot inside the template. "
           "Do not rewrite or repeat the template. No commentary, no markdown.")

def parse_kv(text):
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1)
        k = k.strip().strip("{}").strip().upper()
        if k: out[k] = v.strip()
    return out

def fill(template, values):
    return SLOT_RE.sub(lambda m: values.get(m.group(1), m.group(0)), template)

def ask_llm(url, idea, slots, template, hints, temperature, seed, timeout, model=DEFAULT_MODEL):
    user = "TEMPLATE (for context only, do not modify):\n" + template + "\n\nIDEA FROM THE USER:\n" + idea + "\n\nSLOTS TO FILL: " + ", ".join(slots)
    if hints:
        user += "\n\nSLOT RULES:\n" + "\n".join(k + ": " + v for k, v in hints.items())
    body = {"model": (model or "").strip() or DEFAULT_MODEL, "messages": [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": user}],
            "temperature": float(temperature), "max_tokens": 800, "seed": int(seed) & 0xFFFFFFFF,
            "chat_template_kwargs": {"enable_thinking": False}}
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
    txt = data["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", txt, re.S)
    if not m: raise ValueError("Local LLM did not return JSON: " + txt[:200])
    obj = json.loads(m.group(0))
    out = {}
    for s in slots:
        v = obj.get(s)
        if isinstance(v, list): v = ", ".join(str(x) for x in v)
        if not isinstance(v, str) or not v.strip(): raise ValueError("Empty slot: " + s)
        out[s] = v.strip()
    return out, txt

class LocalSlotPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "template": ("STRING", {"multiline": True, "default": "A photorealistic portrait of a person wearing {OUTFIT}, standing in {LOCATION}."}),
                "idea": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "overrides": ("STRING", {"multiline": True, "default": "", "tooltip": "One SLOT=value per line. These slots are not sent to the LLM."}),
                "hints": ("STRING", {"multiline": True, "default": "", "tooltip": "One SLOT=rule per line (e.g. ANGLES=3 short angles, comma separated)."}),
                "llm_url": ("STRING", {"multiline": False, "default": DEFAULT_URL}),
                "llm_model": ("STRING", {"multiline": False, "default": DEFAULT_MODEL, "tooltip": "Model name sent to the server. llama.cpp ignores it; for Ollama / LM Studio use the loaded model name."}),
            },
        }
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "slots_json")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def run(self, template, idea, seed, temperature, overrides="", hints="", llm_url="", llm_model=DEFAULT_MODEL):
        t0 = time.time()
        url = (llm_url or "").strip() or DEFAULT_URL
        slots = list(dict.fromkeys(SLOT_RE.findall(template)))
        fixed_all = parse_kv(overrides)
        fixed = {k: v for k, v in fixed_all.items() if k in slots}
        hint_d = parse_kv(hints)
        todo = [s for s in slots if s not in fixed]
        values = dict(fixed)
        if not slots:
            result = template
        else:
            if todo:
                if not (idea or "").strip():
                    raise RuntimeError("The 'idea' box is empty; write what the LLM should fill in.")
                deadline = t0 + TIMEOUT
                last = None
                for attempt in range(2):
                    left = deadline - time.time()
                    if left < 5: break
                    try:
                        got, txt = ask_llm(url, idea, todo, template, hint_d, temperature, int(seed) + attempt, left, llm_model)
                        values.update(got); last = None; break
                    except ValueError as e:      # broken JSON / empty slot: retry once
                        last = e
                if last is not None: raise RuntimeError("Local LLM did not produce valid slot values: %s" % last)
            result = fill(template, values)
            pos = 0
            for p in SLOT_RE.split(template)[0::2]:      # fixed template parts
                i = result.find(p, pos)
                if i < 0: raise RuntimeError("ERROR: template text was changed, cancelled.")
                pos = i + len(p)
        slots_json = json.dumps(values if slots else {}, ensure_ascii=False)
        return {"ui": {"text": [result]}, "result": (result, slots_json)}

from .enhancer import LocalPromptEnhancer
from .scene_json import SceneJSON, LocalSceneDirector

NODE_CLASS_MAPPINGS = {"LocalSlotPrompt": LocalSlotPrompt, "LocalPromptEnhancer": LocalPromptEnhancer, "SceneJSON": SceneJSON, "LocalSceneDirector": LocalSceneDirector}
NODE_DISPLAY_NAME_MAPPINGS = {"LocalSlotPrompt": "Local Slot Prompt (LLM)", "LocalPromptEnhancer": "Local Prompt Enhancer (LLM)", "SceneJSON": "Scene JSON", "LocalSceneDirector": "Local Scene Director (LLM)"}
WEB_DIRECTORY = "./js"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
